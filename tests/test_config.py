"""Config files: reading, engine choice, engine v2 entries and settings, and the record written with each run."""
import hashlib
import json
import sys
import types
from dataclasses import FrozenInstanceError, fields
from pathlib import Path

import pytest

from motif_pipeline.config import (
    ConfigError, V2Marker, V2Settings, check_file_entries, is_enabled, load_config, marker_engine, parse_overrides,
    resolve_v2, select_marker, split_config,
)
from motif_pipeline.run_info import write_run_parameters

REFSEQ = "GACCTTGCAGTCATCGTAGCTTGACCATGC" + "AAAG" * 12 + "CTGTCCAATGACGTTAGTCCGAATGCTCAG"


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    """Two folders: "project" holds the config and its files; the current folder is "here"."""
    for name in ("project", "here"):
        (tmp_path / name).mkdir()
    for name in ("normal.fastq", "tumor_1.fastq", "tumor_2.fastq.gz"):
        (tmp_path / "project" / name).touch()
    (tmp_path / "project" / "locus.fa").write_text(">D20S82 a test locus\n" + REFSEQ[:50].lower() + "\n" + REFSEQ[50:] + "\n")
    monkeypatch.chdir(tmp_path / "here")
    return tmp_path


def entry(**changes):
    cfg = {"engine": "v2", "motif": "AAAG", "seq1": "GACCTTGCAGTCATCGTAGC", "seq2": "CTGAGCATTCGGACTAACGT",
           "reference": "locus.fa", "samples": {"Normal": "normal.fastq", "Tumor": ["tumor_1.fastq", "tumor_2.fastq.gz"]}}
    cfg.update(changes)
    return {k: v for k, v in cfg.items() if v is not None}


def resolve(cfg=None, file_cfg=None, overrides=None, **kw):
    kw.setdefault("config_dir", "../project")
    return resolve_v2("D20S82", entry() if cfg is None else cfg, file_cfg, overrides, **kw)


def problems(cfg=None, file_cfg=None, overrides=None, **kw) -> list:
    with pytest.raises(ConfigError) as e:
        resolve(cfg, file_cfg, overrides, **kw)
    return str(e.value).splitlines()[1:]


# ---------------------------------------------------------------- a complete marker
def test_complete_marker():
    m = resolve()
    assert isinstance(m, V2Marker)
    assert [f.name for f in fields(V2Marker)] == [
        "marker", "motif", "seq1", "seq2", "reference_seq", "reference_name", "repeat_region", "samples", "fastq_files",
        "group_map", "settings", "setting_sources"]
    assert (m.marker, m.motif, m.reference_seq, m.reference_name, m.repeat_region) == (
        "D20S82", "AAAG", REFSEQ, "D20S82", None)
    assert list(m.samples) == ["Normal", "Tumor"]
    assert [Path(f).name for f in m.samples["Tumor"]] == ["tumor_1.fastq", "tumor_2.fastq.gz"]
    assert all(Path(f).exists() for files in m.samples.values() for f in files)
    assert m.fastq_files == [] and m.group_map == {}
    assert m.settings == V2Settings(anchor_len=25, max_edits=3, min_read_q=0, max_tract_bp=None, min_depth=50, min_reads=5)
    assert set(m.setting_sources) == {f.name for f in fields(V2Settings)}
    assert set(m.setting_sources.values()) == {"default"}
    with pytest.raises(FrozenInstanceError):
        m.settings.min_depth = 3


def test_spaces_and_small_letters_are_accepted():
    m = resolve(entry(motif="aaag", seq1=" gaccttgcag tcatcgtagc\n"))
    assert m.motif == "AAAG" and m.seq1 == "GACCTTGCAGTCATCGTAGC"


def test_all_problems_are_reported_together():
    cfg = entry(seq1="", motif="AXAG", reference="lost.fa", samples={"Normal": "lost.fastq"},
                settings={"anchor_length": 30, "min_depth": "many"})
    with pytest.raises(ConfigError) as e:
        resolve(cfg)
    first, *lines = str(e.value).splitlines()
    assert first == 'Marker "D20S82" needs 6 corrections:'
    assert len(lines) == 6 and all(line.startswith("  - ") for line in lines)


# ---------------------------------------------------------------- blank and misspelled entries
@pytest.mark.parametrize("key, words", [("seq1", '"seq1" is blank'), ("seq2", '"seq2" is blank'), ("motif", '"motif" is blank'),
                                        ("reference", "no reference"), ("samples", "no samples")])
@pytest.mark.parametrize("value", ["", None])
def test_blank_or_missing_entry(key, words, value):
    line, = problems(entry(**{key: value}))
    assert words in line


UNKNOWN = [("refrence", "reference"), ("sampels", "samples"), ("setting", "settings"), ("Settings", "settings"),
           ("repeat_regoin", "repeat_region"), ("enable", "enabled"), ("disabled", "enabled"),
           ("region", "repeat_region"), ("repeat_position", "repeat_region"), ("repeat", "repeat_region"),
           ("tract_region", "repeat_region"), ("reference_region", "repeat_region"), ("reference_file", "reference")]


@pytest.mark.parametrize("wrong, right", UNKNOWN)
def test_unknown_entry(wrong, right):
    line, = problems({**entry(), wrong: "x"})
    assert line == f'  - There is no entry called "{wrong}". Did you mean "{right}"?'


def test_unknown_entry_without_a_similar_name():
    line, = problems({**entry(), "coordinates": "chr20:1-2"})
    assert '"coordinates"' in line and "The entries are: engine, enabled, motif" in line and '"note"' in line


def test_setting_outside_the_settings_block():
    lines = problems({**entry(), "min_depth": 30, "anchor_length": 30, "min_quality": 9})
    assert '"min_depth" belongs inside "settings": {"min_depth": ...}.' in lines[0]
    assert 'called "anchor_length". Did you mean "anchor_len"? It belongs inside "settings".' in lines[1]
    assert 'called "min_quality". Did you mean "min_read_q"? It belongs inside "settings".' in lines[2]


def test_entries_that_are_allowed(capsys):
    """Remarks, and entries of engine v1, for which run and check print a line."""
    resolve({**entry(), "_comment": "x", "source": "a paper", "note": 1, "notes": ["y"], "comment": "z",
             "filters": {}, "min_similarity": 0.85, "settings": {"_why": "y"}})
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------- entries at the top of the file
def top(*, marker=None, **entries):
    check_file_entries({"markers": {"BAT25": {"seq1": "A"}, "E1": marker or entry()}, **entries})


def test_entries_at_the_top_of_a_file_with_engine_v2():
    top(schema_version=2, settings={}, note="x", _why="y", filters={}, genotype={}, summary={}, match_threshold=1,
        min_similarity=0.85, anchor_units=3, max_subs=1)
    with pytest.raises(ConfigError) as e:
        top(setings={"min_depth": 3}, min_depth=3, motif="AAAG", xyz=1)
    first, *lines = str(e.value).splitlines()
    assert first == "The entries at the top of the config file (outside the markers) need 4 corrections:"
    assert 'called "setings". Did you mean "settings"?' in lines[0]
    assert '"min_depth" belongs inside "settings"' in lines[1] and '"motif" belongs inside a marker' in lines[2]
    assert "The entries are: schema_version, settings." in lines[3]


@pytest.mark.parametrize("marker", [{"seq1": "A"}, {"engine": "v1"}, {"engine": "v2", "enabled": False}])
def test_other_files_may_have_any_entry_at_the_top(marker):
    top(marker=marker, setings={}, min_depth=3, schema_version="abc")


def test_top_of_a_file_without_a_markers_block():
    e2 = {"BAT25": {"seq1": "A"}, "E1": entry(), "OFF": {}, "schema_version": 2, "settings": {}}
    check_file_entries(e2)
    check_file_entries(entry(schema_version=2))                                 # one marker without a name
    for wrong in ({"min_depth": 3}, {"Settings": {"min_depth": 3}}):
        with pytest.raises(ConfigError, match='"settings"'):
            check_file_entries({**e2, **wrong})


@pytest.mark.parametrize("value, ok", [(2, True), ("2", True), ("2.0", True), (2.0, True), (3, True), ("two", False),
                                       ("v2", False), (2.5, False), (None, False), (True, False), (float("inf"), False)])
def test_schema_version(value, ok):
    off = {"enabled": False}
    if ok:
        top(schema_version=value)
        assert not is_enabled(off, {"schema_version": value})
    else:
        with pytest.raises(ConfigError, match='"schema_version" is .* must be a whole number'):
            top(schema_version=value)
        assert is_enabled(off, {"schema_version": value})                       # engine v1 files run as before


# ---------------------------------------------------------------- motif, primers, names
@pytest.mark.parametrize("motif, words", [
    ("A", "engine v1"), ("AAAA", "run of one base"), ("ACAC", 'Write one unit: "motif": "AC"'),
    ("AAAGAAG", "2 to 6 bases"), ("AANG", "contains N"), (5, "text in quotes"),
    *[(m, 'Write only the unit: "motif": "AAAG"') for m in (
        "(AAAG)n", "[AAAG]n", "AAAGn", "(aaag)N", "(AAAG)", "[AAAG]12", "AAAG x 12", "(AAAG)10-20", "(AAAGAAAG)n")],
    ("(A)n", 'Write only the unit: "motif": "A"')])
def test_motifs_that_are_refused(motif, words):
    line, = problems(entry(motif=motif))
    assert words in line


@pytest.mark.parametrize("motif", ["AC", "AAT", "AAAG", "AAAAG", "AAAAAG"])
def test_motifs_that_are_accepted(motif):
    assert resolve(entry(motif=motif)).motif == motif


def test_marker_name_must_fit_in_a_file_name():
    with pytest.raises(ConfigError, match="cannot contain /"):
        resolve_v2("D20/S82", entry(), config_dir="../project")


# ---------------------------------------------------------------- reference
def test_reference_places(folder):
    """Next to the config file first, then the current folder."""
    (folder / "here" / "locus.fa").write_text(">other\n" + REFSEQ + "\n")
    assert resolve().reference_name == "D20S82"
    assert resolve(config_dir=None, require_samples=False).reference_name == "other"
    (folder / "project" / "locus.fa").unlink()
    assert resolve().reference_name == "other"
    assert resolve(entry(reference=str(folder / "here" / "locus.fa"))).reference_name == "other"


def test_reference_sequence_in_the_config():
    m = resolve(entry(reference=None, reference_seq=REFSEQ.lower()))
    assert m.reference_seq == REFSEQ and m.reference_name == "reference_seq"


def test_line_breaks_in_the_reference_sequence(capsys):
    pasted = REFSEQ[:40] + "\n" + REFSEQ[40:80] + " \r\n  " + REFSEQ[80:].lower() + "\n"
    assert resolve(entry(reference=None, reference_seq=pasted)).reference_seq == REFSEQ
    assert capsys.readouterr().out == ""
    m = resolve(entry(reference=None, reference_seq=" >hg38 range=chr20:1-2 5'pad=0\n" + pasted))
    assert m.reference_seq == REFSEQ
    assert capsys.readouterr().out == (
        "ℹ️  D20S82: the title line of \"reference_seq\" was left out (>hg38 range=chr20:1-2 5'pad=0).\n")


@pytest.mark.parametrize("text, words", [
    (">hg38 range=chr20:1-2 " + REFSEQ, "Leave out the title, which starts with >"),
    (">a\n" + REFSEQ + "\n>b\n" + REFSEQ, "more than one sequence"),
    ("1 " + REFSEQ[:60] + "\n61 " + REFSEQ[60:], "Remove the numbers"),
    (">a\n1 " + REFSEQ, "contains 1. "), ("5'-" + REFSEQ + "-3'", "without 5' and 3'"), (">a", "Leave out the title")])
def test_wrong_reference_sequences(text, words, capsys):
    line, = problems(entry(reference=None, reference_seq=text))
    assert words in line and capsys.readouterr().out == ""


def test_exactly_one_reference():
    line, = problems(entry(reference_seq=REFSEQ))
    assert "not both" in line


@pytest.mark.parametrize("text, words", [
    (">a\nACGT\n>b\nACGT\n", "more than one sequence"), ("ACGT\n", "not a FASTA file"), ("", "no sequence"), (">a\n", "no sequence"),
    (">a\nACG-T1\n", "contains - 1"), ("\x1f\x8b\x08".encode("latin-1"), "plain FASTA text")])
def test_wrong_reference_files(folder, text, words):
    path = folder / "project" / "locus.fa"
    path.write_bytes(text) if isinstance(text, bytes) else path.write_text(text)
    line, = problems()
    assert words in line


def test_reference_not_found():
    line, = problems(entry(reference="refs/none.fa"))
    assert "refs/none.fa" in line and "project" in line and "here" in line


@pytest.mark.parametrize("region, ok", [([31, 78], True), ([1, len(REFSEQ)], True), ([78, 31], False), ([0, 10], False),
                                        ([31], False), ("31-78", False), ([31.5, 78], False), ([31, 500], False)])
def test_repeat_region(region, ok):
    if ok:
        assert resolve(entry(repeat_region=region)).repeat_region == tuple(region)
    else:
        line, = problems(entry(repeat_region=region))
        assert "repeat_region" in line


# ---------------------------------------------------------------- samples
@pytest.mark.parametrize("samples, words", [
    ({"Normal": "lost.fastq"}, "file not found: lost.fastq"), ({"Normal": "locus.fa"}, "not a FASTQ file"),
    ({"Normal": []}, "a folder name, or a list"), ({"Normal": 3}, "a folder name, or a list"),
    ({" ": "normal.fastq"}, "has no name"), (["normal.fastq"], '"samples" must be a block'),
    ({"Normal": "normal.fastq", "Tumor": "../project/normal.fastq"}, "listed more than once")])
def test_wrong_samples(samples, words):
    line, = problems(entry(samples=samples))
    assert words in line


def test_spaces_around_sample_names():
    assert list(resolve(entry(samples={" Normal ": "normal.fastq"})).samples) == ["Normal"]
    line, = problems(entry(samples={"Normal": "normal.fastq", "Normal ": "tumor_1.fastq"}))
    assert 'Two samples have the name "Normal"' in line


def test_reference_and_reference_seq_are_swapped():
    line, = problems(entry(reference=REFSEQ.lower()))
    assert line == '  - "reference" holds a sequence. Write a sequence under "reference_seq".'
    for name in ("locus.fa", "refs/D20S82", r"C:\refs\locus.fasta"):
        line, = problems(entry(reference=None, reference_seq=name))
        assert line == f'  - "reference_seq" holds a file name ({name}). Write a file name under "reference".'
    line, = problems(entry(reference="ACGT.fa"))
    assert "Reference file not found: ACGT.fa" in line
    for text in (REFSEQ * 5, ">chr20\n" + REFSEQ, ">chr20 test\n" + REFSEQ * 5):           # also too long for a file name
        line, = problems(entry(reference=text))
        assert '"reference" holds a sequence' in line
    for name in ("locus.fas", "locus.fa.gz", "locus.seq", json.loads(r'"C:\new\ref.fa"')):
        line, = problems(entry(reference=None, reference_seq=name))
        assert '"reference_seq" holds a file name' in line
    for text, words in ((REFSEQ[:60] + "[A/G]" + REFSEQ[60:], "contains / [ ]"), (">chr20 a/b " + REFSEQ, "Leave out the title")):
        line, = problems(entry(reference=None, reference_seq=text))
        assert words in line and "file name" not in line


def test_reference_with_many_unknown_bases():
    many = "N" * 100 + REFSEQ + "RYSWKM" * 20
    for text in ("\n".join(many[i:i + 60] for i in range(0, len(many), 60)), many.lower(), many[:200] + "\t" + many[200:]):
        assert resolve(entry(reference=None, reference_seq=text)).reference_seq == many
        line, = problems(entry(reference=text))
        assert '"reference" holds a sequence' in line
    line, = problems(entry(reference=None, reference_seq="1 " + "n" * 60 + "\n61 " + REFSEQ))
    assert "Remove the numbers" in line


def test_very_long_file_name():
    line, = problems(entry(samples={"Normal": "n" * 300 + ".fastq"}))
    assert "file not found" in line


def test_folder_as_a_sample(folder, capsys):
    """All FASTQ files directly in the folder are used, in the order of their names."""
    run = folder / "project" / "pass" / "barcode01"
    (run / "older").mkdir(parents=True)
    for name in ("b.fastq", "a.fastq.gz", "c.fq", "d.FQ.GZ", "._b.fastq", "summary.txt", "older/e.fastq"):
        (run / name).touch()
    m = resolve(entry(samples={"Normal": "pass/barcode01", "Tumor": ["tumor_1.fastq", "pass/barcode01/older/"]}))
    assert [Path(f).name for f in m.samples["Normal"]] == ["a.fastq.gz", "b.fastq", "c.fq", "d.FQ.GZ"]
    assert [Path(f).name for f in m.samples["Tumor"]] == ["tumor_1.fastq", "e.fastq"]
    assert all(Path(f).exists() for files in m.samples.values() for f in files)
    assert capsys.readouterr().out.splitlines() == [
        'ℹ️  D20S82: Sample "Normal": 4 FASTQ files in the folder pass/barcode01.',
        'ℹ️  D20S82: Sample "Tumor": 1 FASTQ file in the folder pass/barcode01/older/.']
    assert "listed more than once" in problems(entry(samples={"N": "pass/barcode01", "T": "pass/barcode01/b.fastq"}))[0]
    (folder / "here" / "here_only").mkdir()
    for samples, words in (({"N": "here_only"}, "the folder here_only has no FASTQ files"),
                           ({"N": "pass/*.fastq"}, 'Write the folder name instead: "pass"'),
                           ({"N": "pass/bar*/*.fastq"}, 'Write the folder name instead: "pass"'),
                           ({"N": "*.fastq"}, 'Write the folder name instead: "."'),
                           ({"N": "pass/barcode99"}, "there is no folder with this name (looked in ")):
        for require in (True, False):
            line, = problems(entry(samples=samples), require_samples=require)
            assert words in line


def test_windows_paths_with_single_backslashes():
    r"""In JSON, "C:\new\tumor.fastq" with single backslashes holds a line break and a tab."""
    advice = "Write Windows paths with / instead of \\, for example C:/data/normal.fastq."
    path = json.loads(r'"C:\new\tumor.fastq"')
    for cfg in (entry(samples={"Normal": path}), entry(reference=path)):
        line, = problems(cfg)
        assert r"C:\new\tumor.fastq" in line and line.endswith(advice)
    assert advice not in problems(entry(samples={"Normal": "gone.fastq"}))[0]


def test_samples_are_optional_for_the_check():
    assert resolve(entry(samples=None), require_samples=False).samples == {}
    m = resolve(entry(samples={"Normal": "later.fastq"}), require_samples=False)
    assert m.samples == {"Normal": ["later.fastq"]}
    assert "has no name" in problems(entry(samples={"": "later.fastq"}), require_samples=False)[0]


def test_old_way_of_naming_samples():
    old = dict(samples=None, fastq_files=["normal.fastq", "tumor_1.fastq"])
    m = resolve(entry(**old, group_map={"N1": "Normal", "T1": "Tumor"}))
    assert m.samples == {} and m.group_map == {"N1": "Normal", "T1": "Tumor"}
    assert [Path(f).name for f in m.fastq_files] == ["normal.fastq", "tumor_1.fastq"]
    assert resolve(entry(**old, group_mapping={"N1": " Normal "})).group_map == {"N1": "Normal"}
    assert "more than one ID" in problems(entry(**old, group_map={"N1": "A", "T1": "A "}))[0]
    assert '"group_map" is missing' in problems(entry(**old))[0]
    assert '"fastq_files" is missing' in problems(entry(samples=None, group_map={"N1": "Normal"}))[0]
    assert "more than one ID" in problems(entry(**old, group_map={"N1": "A", "T1": "A"}))[0]
    assert "in one way only" in problems(entry(fastq_files=["normal.fastq"]))[0]


# ---------------------------------------------------------------- settings
def test_order_of_settings():
    """Command line, then marker, then file, then default; "auto" means the default."""
    file_cfg = {"settings": {"anchor_len": 20, "min_depth": 10, "min_reads": 2, "min_read_q": 7}}
    marker = entry(settings={"anchor_len": 30, "min_depth": 20, "min_reads": "auto"})
    m = resolve(marker, file_cfg, {"anchor_len": "35", "max_tract_bp": "300"})
    assert m.settings == V2Settings(anchor_len=35, max_edits=4, min_read_q=7.0, max_tract_bp=300, min_depth=20, min_reads=5)
    assert m.setting_sources == {"anchor_len": "command line", "max_edits": "default", "min_read_q": "file",
                                 "max_tract_bp": "command line", "min_depth": "marker", "min_reads": "default"}


@pytest.mark.parametrize("anchor_len, max_edits", [(15, 2), (20, 2), (25, 3), (30, 4), (40, 5)])
def test_automatic_max_edits(anchor_len, max_edits):
    assert resolve(entry(settings={"anchor_len": anchor_len})).settings.max_edits == max_edits
    assert resolve(entry(settings={"anchor_len": anchor_len, "max_edits": 1})).settings.max_edits == 1


@pytest.mark.parametrize("name, good, bad", [
    ("anchor_len", [15, 40, "30", 30.0], [14, 41, 25.5, "x", True, "", [25]]),
    ("max_edits", [0, 8], [-1, 1.5, 9]),
    ("min_read_q", [0, 12.5, "15"], [-1, "high", float("nan"), float("inf")]),
    ("max_tract_bp", [1, 500], [0, -4, "long"]),
    ("min_depth", [0, 1000], [-1, 2.5]),
    ("min_reads", [0, 3], [-2, {}]),
])
def test_values_of_settings(name, good, bad):
    for value in [*good, "auto", "AUTO", None]:
        resolve(entry(settings={name: value}))
        resolve(overrides={name: value})
        resolve(file_cfg={"settings": {name: value}})
    for value in bad:
        for lines in (problems(entry(settings={name: value})), problems(overrides={name: value}),
                      problems(file_cfg={"settings": {name: value}})):
            assert len(lines) == 1 and f'"{name}" is ' in lines[0]


def test_misspelled_settings():
    for lines in (problems(entry(settings={"anchor_length": 30})), problems(overrides={"anchor_length": 30}),
                  problems(file_cfg={"settings": {"anchor_length": 30}})):
        assert 'no setting called "anchor_length"' in lines[0] and 'Did you mean "anchor_len"?' in lines[0]
    assert "The settings are: anchor_len, max_edits" in problems(entry(settings={"xyz": 1}))[0]
    assert "must be a block" in problems(entry(settings=[1]))[0]


def test_parse_overrides():
    assert parse_overrides(None) == {}
    assert parse_overrides(["anchor_len=30", " min_read_q = 12.5", "max_edits=auto"]) == {
        "anchor_len": "30", "min_read_q": "12.5", "max_edits": "auto"}
    for items, words in ((["anchor_len"], "name=value"), (["min_dept=3"], 'Did you mean "min_depth"'),
                         (["anchor_len=3"], "from 15 to 40"), (["min_depth=3", "min_depth=4"], "more than once")):
        with pytest.raises(ConfigError, match=words):
            parse_overrides(items)


# ---------------------------------------------------------------- engine and enabled
def test_marker_engine():
    assert marker_engine({}) == marker_engine({"motif": "AAAG"}) == marker_engine({"engine": "v1"}) == "v1"
    assert marker_engine({"engine": "v2"}) == "v2"
    for value in ("v3", "V2", 2, None, "", ["v2"]):
        with pytest.raises(ConfigError, match='must be "v1" .* or "v2"'):
            marker_engine({"engine": value})


def test_is_enabled():
    off = {"enabled": False}
    assert is_enabled({}, {}) and is_enabled({"enabled": True, "engine": "v2"}, {})
    assert is_enabled(off, {}) and is_enabled(off, {"schema_version": 1}) and is_enabled(off)
    assert not is_enabled({**off, "engine": "v1"}, {}) and not is_enabled({**off, "engine": "v2"})
    assert not is_enabled(off, {"schema_version": 2}) and not is_enabled(off, {"schema_version": 3})
    with pytest.raises(ConfigError, match="true or false"):
        is_enabled({"engine": "v2", "enabled": "false"}, {})


# ---------------------------------------------------------------- reading the file
def write(text):
    Path("c.json").write_text(text, encoding="utf-8")
    return "c.json"


V2 = '{"engine": "v2", "seq1": "A"}'


@pytest.mark.parametrize("text, words", [
    ('{"markers": {"A": %s, "A": %s}}' % (V2, V2), 'marker name "A"'),
    ('{"markers": {"A": %s, "A": {"seq1": "C"}}}' % V2, 'marker name "A"'),
    ('{"schema_version": 2, "markers": {"A": {"seq1": "A"}, "A": {"seq1": "C"}}}', 'marker name "A"'),
    ('{"A": %s, "A": %s}' % (V2, V2), 'entry "A"'),
    ('{"markers": {"A": %s}, "markers": {"B": {}}}' % V2, 'entry "markers"'),
    ('{"markers": {"A": {"engine": "v2", "seq1": "A", "seq1": "C"}}}', 'entry "seq1"'),
    ('{"markers": {"A": {"engine": "v2", "samples": {"T": "a.fq", "T": "b.fq"}}}}', 'name "T" appears more than once in "samples"'),
    ('{"settings": {"min_depth": 1, "min_depth": 2}, "markers": {"A": %s}}' % V2, 'setting "min_depth"')])
def test_repeated_names_in_a_file_with_engine_v2(text, words):
    with pytest.raises(ConfigError) as e:
        load_config(write(text))
    assert words in str(e.value) and "more than once" in str(e.value)


def test_names_that_differ_only_in_capitals():
    a, b = {"seq1": "A"}, {"engine": "v2"}
    for data in ({"markers": {"d20s82": a, "D20S82": b}}, {"d20s82": a, "D20S82": b},
                 {"schema_version": "2", "markers": {"d20s82": a, "D20S82": a}}):
        with pytest.raises(ConfigError, match='names "d20s82" and "D20S82" differ only in capitals'):
            load_config(write(json.dumps(data)))
    for data in ({"markers": {"d20s82": a, "D20S82": a}}, {"markers": {"_x": "a", "_X": "b", "D20S82": b}}):
        assert load_config(write(json.dumps(data))) == data


def test_repeated_names_in_a_file_without_engine_v2():
    """As before, the last one counts."""
    for extra in ("", '"schema_version": "1.0", '):
        assert load_config(write('{%s"markers": {"A": {"seq1": "A"}, "A": {"seq1": "C"}}}' % extra))["markers"] == {
            "A": {"seq1": "C"}}


@pytest.mark.parametrize("text, words", [
    ('{"markers": {"A": {}},}', "line 1"), ('{"markers":\n {"A": {}}', "line 2"), ("", "is empty"), ("[1, 2]", "one block"),
    ('{"markers": ["A"]}', '"markers" must be a block'), ('{“markers”: {}}', "straight"),
    ('{"markers": {"A": {"seq1": "ACGT\nACGT"}}}', "a sequence must be on one line"),
    (r'{"markers": {"A": {"fastq_files": ["C:\Users\lab\n.fastq"]}}}', "write Windows paths with / instead of \\"),
    (r"{\rtf1\ansi {markers}}", "save the file as plain text")])
def test_broken_files(text, words, monkeypatch):
    monkeypatch.setitem(sys.modules, "json5", None)         # an optional package that forgives some of these
    with pytest.raises(ConfigError) as e:
        load_config(write(text))
    assert words in str(e.value) and "c.json" in str(e.value)


def test_optional_json5_reader():
    """As in earlier versions, comments and extra commas are accepted when the json5 package is installed."""
    pytest.importorskip("json5")
    assert load_config(write('{"markers": {"A": {}}, // a note\n}')) == {"markers": {"A": {}}}
    with pytest.raises(ConfigError, match='marker name "A" appears more than once'):
        load_config(write('{"markers": {"A": %s, "A": %s,}}' % (V2, V2)))
    with pytest.raises(ConfigError, match="write Windows paths with /"):
        load_config(write(r'{"markers": {"A": {"engine": "v2", "reference": "C:\Users\lab\r.fa"}}}'))


def test_empty_file():
    for text in ("", " \n"):
        Path("c.json").write_text(text)
        with pytest.raises(ConfigError, match="c.json is empty"):
            load_config("c.json")


def test_file_not_found():
    with pytest.raises(ConfigError, match="Config file not found: none.json"):
        load_config("none.json")


def test_file_saved_by_windows_notepad():
    Path("c.json").write_bytes(b"\xef\xbb\xbf" + '{"markers": {"A": {"group_map": {"x": "Prüfung"}}}}'.encode())
    assert load_config("c.json")["markers"]["A"]["group_map"]["x"] == "Prüfung"


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
def test_file_saved_as_utf_16(encoding):
    mark = {"utf-16": b"", "utf-16-le": b"\xff\xfe", "utf-16-be": b"\xfe\xff"}[encoding]
    Path("c.json").write_bytes(mark + '{"markers": {"Prüfung": {}}}'.encode(encoding))
    assert list(load_config("c.json")["markers"]) == ["Prüfung"]


@pytest.mark.parametrize("name", ["Markers", "marker", "my markers"])
def test_markers_block_with_another_name(name):
    for engine in ({}, {"engine": "v2"}):
        with pytest.raises(ConfigError, match=f'inside a block called "{name}". This block must be called "markers".'):
            split_config({"schema_version": 2, name: {"A": {"seq1": "ACGT", **engine}, "B": {"motif": "AAAG"}}})
        with pytest.raises(ConfigError, match='must be called "markers"'):
            split_config({name: {"note": "my markers", "A": {"seq1": "ACGT", **engine}}})
    assert split_config({"M1": {"seq1": "ACGT", "samples": {}}})[0]              # one ordinary marker
    assert split_config({"M1": {"seq1": "ACGT", "old": {"seq1": "ACGG"}}})[0]


def test_markers_at_the_wrong_level():
    group = {"A": {"seq1": "ACGT", "motif": "AAAG"}, "note": "x"}
    for data, words in (
            ({"markers": {"markers": group}}, 'inside a block called "markers". It must stand at the top'),
            ({"P01": {"markers": group}}, 'inside a block called "P01". It must stand at the top'),
            ({"P01": {"markers": group}, "P02": {"markers": group}}, 'inside a block called "P01"'),
            ({"markers": {"Group1": group}}, 'one level too deep, inside "Group1"'),
            ({"Group1": group, "Group2": group}, r'inside several blocks \(Group1, Group2\)')):
        with pytest.raises(ConfigError, match=words):
            split_config(data)
    # a marker in the right place: everything else in the file is a remark
    marker = {"seq1": "ACGT"}
    for data in ({"markers": {"M1": marker, "old": group}}, {"M1": marker, "old": group, "older": group},
                 {"markers": {"old": group}, "M1": marker}, {**marker, "old": group, "older": {"markers": group}},
                 {"markers": {}}, {"markers": {"M1": {}}}, {"markers": {"M1": {"settings": {}}}}):
        assert split_config(data)


def test_layouts():
    a, b = {"seq1": "A"}, {"seq1": "C"}
    assert split_config({"markers": {"A": a}, "filters": {}, "settings": {}}) == ({"A": a}, {"filters": {}, "settings": {}})
    assert split_config({"A": a, "B": b, "schema_version": 2, "settings": {}, "min_similarity": 1}) == (
        {"A": a, "B": b}, {"schema_version": 2, "settings": {}})
    assert select_marker({"markers": {"A": a}, "settings": {}}, "A") == (a, {"settings": {}})
    full = {"seq1": "A", "seq2": "C", "motif": "G"}                             # a marker, whatever its name
    assert split_config({"summary": full, "settings": full, "B": b, "schema_version": 1}) == (
        {"summary": full, "settings": full, "B": b}, {"schema_version": 1})
    assert select_marker({"A": a, "B": b}, "B") == (b, {})
    assert select_marker({**a, "schema_version": 2}, "any name") == (a, {"schema_version": 2})
    with pytest.raises(ConfigError, match='Did you mean "BAT25"'):
        select_marker({"markers": {"BAT25": a, "D2S123": b}}, "BAT52")


# ---------------------------------------------------------------- run_parameters.json
def test_run_parameters():
    from motif_pipeline import __version__
    m = resolve(entry(settings={"min_depth": 30}, repeat_region=[31, 78]), overrides={"anchor_len": 20})
    design = types.SimpleNamespace(
        motif_used="AAAG", tract_start=30, tract_end=78, ref_region=(31, 78), ref_tract_bp=48, ref_structure="[AAAG]12",
        left_anchor="L" * 20, right_anchor="R" * 20, max_edits_left=2, max_edits_right=2, max_tract_bp=248,
        warnings=("a warning",))
    path = write_run_parameters(".", m, design, command="msianalyzer run-marker D20S82 c.json")
    assert Path(path).name == "run_parameters.json"
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    assert (r["engine"], r["msianalyzer_version"], r["marker"], r["motif"]) == ("v2", __version__, "D20S82", "AAAG")
    assert r["command"] == "msianalyzer run-marker D20S82 c.json" and r["date"][:2] == "20"
    assert (r["seq1"], r["seq2"]) == (m.seq1, m.seq2)
    assert r["settings"]["anchor_len"] == {"value": 20, "source": "command line"}
    assert r["settings"]["min_depth"] == {"value": 30, "source": "marker"}
    assert r["settings"]["max_tract_bp"] == {"value": "auto", "source": "default"} and r["max_tract_bp_used"] == 248
    assert r["reference"]["sha256"] == hashlib.sha256(REFSEQ.encode()).hexdigest()
    assert r["reference"]["name"] == "D20S82" and r["reference"]["repeat_region_from_config"] == [31, 78]
    assert (r["repeat"]["first_base_in_amplicon"], r["repeat"]["last_base_in_amplicon"]) == (31, 78)
    assert r["repeat"]["repeat_region_in_reference"] == [31, 78]
    assert r["anchors"]["left"] == "L" * 20 and r["warnings"] == ["a warning"]
    assert [(f["sample"], Path(f["file"]).name) for f in r["input_files"]] == [
        ("Normal", "normal.fastq"), ("Tumor", "tumor_1.fastq"), ("Tumor", "tumor_2.fastq.gz")]


def test_run_parameters_without_design_or_command():
    r = json.loads(Path(write_run_parameters(".", resolve())).read_text(encoding="utf-8"))
    assert r["command"] == "started from Python" and "anchors" not in r
