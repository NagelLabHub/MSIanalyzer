"""Which engine runs: per marker, from the command line and from Python; engine v1 results do not depend on it."""
import gzip
import json
import os
import random
import shutil
import subprocess
import sys
import types
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from typer.testing import CliRunner

from motif_pipeline.config import ConfigError
from motif_pipeline.pipeline import driver
from motif_pipeline.pipeline.cli import app
from motif_pipeline.pipeline.driver import check_config, run_batch_pipeline, run_marker_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_v1_reference as reference  # noqa: E402
from test_v1_reference import mr, quick_figures  # noqa: E402,F401

REFSEQ = "GACCTTGCAGTCATCGTAGCTTGACCATGCTCCGATTACGGCATCAAAG" + "AAAG" * 12 + "CTGTCCAATGCGTTACCGATTGCACACGTTAGTCCGAATGCTCAG"
EMAST = {"engine": "v2", "motif": "AAAG", "seq1": "GACCTTGCAGTCATCGTAGC", "seq2": "CTGAGCATTCGGACTAACGT",
         "reference_seq": REFSEQ, "samples": {"Normal": "n.fastq", "Tumor": ["t.fastq"]}}


class DesignError(ValueError):
    pass


@pytest.fixture
def engine_v2(monkeypatch):
    """A small stand-in for engine v2 that records how it was called."""
    calls = types.SimpleNamespace(run=[], check=[], order=[], bad=set(), fail=set())

    def run_v2_marker(m, *, out_root="./output", threads=1, command=None, show_warnings=True):
        calls.run.append((m, dict(out_root=out_root, threads=threads, command=command, show_warnings=show_warnings)))
        calls.order.append(f"run {m.marker}")
        if m.marker in calls.fail:
            raise ConfigError(f"{m.marker}: no read has this ID")
        return {"out_dir": out_root, "samples": pd.DataFrame(), "lengths": pd.DataFrame(),
                "comparison": pd.DataFrame(), "files": []}

    def check_v2_marker(m):
        calls.check.append(m)
        calls.order.append(f"check {m.marker}")
        if m.marker in calls.bad:
            raise DesignError("primer seq1 is not in the reference")

    monkeypatch.setitem(sys.modules, "motif_pipeline.tract.pipeline", types.SimpleNamespace(
        run_v2_marker=run_v2_marker, check_v2_marker=check_v2_marker))
    monkeypatch.setitem(sys.modules, "motif_pipeline.tract.reference", types.SimpleNamespace(DesignError=DesignError))
    return calls


@pytest.fixture
def folder(tmp_path, monkeypatch, quick_figures):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    for name in ("n.fastq", "t.fastq"):
        Path(name).write_text("@1\nACGT\n+\nIIII\n")
    Path("AAAG_reads.fastq").write_bytes(gzip.decompress((reference.REFERENCE / "AAAG_reads.fastq.gz").read_bytes()))
    yield tmp_path
    plt.close("all")


def write(data, name="c.json"):
    Path(name).write_text(json.dumps(data))
    return name


def cli(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


# ---------------------------------------------------------------- engine v1 stays the default
def assert_aaag_reference(folder):
    for name in ("genotype_AAAG.tsv", "summary_AAAG_repeat_units.csv"):
        ref = mr.table_names("AAAG", "plain")[name]
        reference.assert_same_table(mr.output_folder(folder, "AAAG") / name, reference.REFERENCE / ref)


@pytest.mark.parametrize("command", [["run-marker", "AAAG", "c.json"], ["run-batch", "c.json"]])
def test_aaag_without_engine_entry_runs_engine_v1(folder, engine_v2, command):
    write({"markers": {"AAAG": mr.AAAG_CONFIG}})
    res = cli(*command, "--skip-variant-summary")
    assert res.exit_code == 0, res.output
    assert not engine_v2.run and not engine_v2.check
    assert_aaag_reference(folder)
    notice, *lines = mr.printed_lines(res.output)
    assert notice.startswith("ℹ️  AAAG:") and "Engine v2" in notice
    assert lines == reference.RUNS["run-marker AAAG plain"]["printed"]


def test_engine_v1_can_be_named(folder, engine_v2):
    """"engine": "v1" gives the same tables, without the line about engine v2."""
    write({"schema_version": 2, "settings": {"min_depth": 10},
           "markers": {"AAAG": {**mr.AAAG_CONFIG, "engine": "v1", "enabled": True}}})
    res = cli("run-batch", "c.json", "--skip-variant-summary")
    assert res.exit_code == 0, res.output
    assert_aaag_reference(folder)
    assert mr.printed_lines(res.output) == reference.RUNS["run-marker AAAG plain"]["printed"]


def test_short_motifs_print_no_line_about_engine_v2(folder, capsys):
    with pytest.raises(driver.MarkerError):
        run_marker_pipeline("X", {**mr.AAAG_CONFIG, "motif": "CCG"})
    assert "engine v2" not in capsys.readouterr().out.lower()


@pytest.mark.parametrize("command", [["run-marker", "M1", "c.json"], ["run-batch", "c.json"]])
def test_engine_v1_gets_the_same_arguments_as_before(folder, monkeypatch, command):
    seen = {}

    def reader(*args, **kw):
        seen.update(args=args, kw=kw)
        return []

    monkeypatch.setattr(driver, "process_fastq_parallel", reader)
    write({"match_threshold": 1, "settings": {"anchor_len": 40}, "markers": {"M1": mr.AAAG_CONFIG}})
    assert "no reads in" in cli(*command, "--threads", "3").output
    threshold = 1 if command[0] == "run-batch" else 0.85          # run-marker never read file-level entries
    c = mr.AAAG_CONFIG
    assert seen["args"] == (c["fastq_files"], c["seq1"], c["seq2"], c["motif"], threshold)
    assert seen["kw"] == {"num_workers": 3, "batch_size": 500}


# ---------------------------------------------------------------- engine v2 markers reach engine v2
def test_run_marker_command(folder, engine_v2):
    write({"schema_version": 2, "settings": {"min_depth": 80, "min_reads": 7},
           "markers": {"E1": {**EMAST, "settings": {"min_reads": 9, "anchor_len": 20}}}})
    res = cli("run-marker", "E1", "c.json", "--set", "anchor_len=30", "--set", "min_read_q=12", "--threads", 2,
              "--run-tests")
    assert res.exit_code == 0, res.output
    (m, kw), = engine_v2.run
    assert (m.settings.anchor_len, m.settings.min_reads, m.settings.min_depth, m.settings.min_read_q) == (30, 9, 80, 12)
    assert m.setting_sources["anchor_len"] == "command line" and m.setting_sources["min_depth"] == "file"
    assert kw["out_root"] == "./output" and kw["threads"] == 2 and kw["show_warnings"] is True
    assert kw["command"] == ("msianalyzer run-marker E1 c.json --set anchor_len=30 --set min_read_q=12 --threads 2")
    assert "statistical tests (--run-tests) and variant signatures are only made by engine v1" in res.output


def test_notice_about_tests_only_when_they_were_asked_for(folder, engine_v2):
    write({"markers": {"E1": EMAST}})
    for command in (["run-marker", "E1", "c.json"], ["run-batch", "c.json"]):
        assert "only made by engine v1" not in cli(*command).output
        assert cli(*command, "--run-tests").output.count("only made by engine v1") == 1


def test_run_batch_command(folder, engine_v2):
    """File-level settings, --threads and the command reach engine v2; the warnings were printed by the check before."""
    write({"schema_version": 2, "settings": {"min_depth": 80, "min_reads": 7}, "markers": {
        "E1": {**EMAST, "settings": {"min_reads": 9}}, "E2": EMAST}})
    res = cli("run-batch", "c.json", "--threads", 3)
    assert res.exit_code == 0, res.output
    assert [(m.settings.min_depth, m.settings.min_reads) for m, _ in engine_v2.run] == [(80, 9), (80, 7)]
    assert [m.setting_sources["min_depth"] for m, _ in engine_v2.run] == ["file", "file"]
    for _, kw in engine_v2.run:
        assert kw == dict(out_root="./output", threads=3, command="msianalyzer run-batch c.json --threads 3",
                          show_warnings=False)


def test_run_marker_from_python(folder, engine_v2, capsys):
    cfg = {**EMAST, "settings": {"anchor_len": 20}}
    before = json.dumps(cfg)
    result = run_marker_pipeline("E1", cfg, do_hierarchical_tests=False, do_variant_summary=False)
    assert set(result) == {"out_dir", "samples", "lengths", "comparison", "files"}
    assert json.dumps(cfg) == before
    assert "only made by engine v1" not in capsys.readouterr().out
    run_marker_pipeline("E1", cfg, overrides={"anchor_len": 32}, file_cfg={"settings": {"min_depth": 5}})
    m = engine_v2.run[-1][0]
    assert (m.settings.anchor_len, m.settings.min_depth) == (32, 5)


def test_group_map_option_reaches_engine_v2(folder, engine_v2):
    old_way = {k: v for k, v in EMAST.items() if k != "samples"}
    write({"markers": {"E1": {**old_way, "fastq_files": ["n.fastq"], "group_map": {"a": "A"}}, "E2": EMAST}})
    write({"b": "B"}, "map.json")
    assert cli("run-marker", "E1", "c.json", "--group-map", "map.json").exit_code == 0
    assert engine_v2.run[0][0].group_map == {"b": "B"}
    res = cli("run-marker", "E2", "c.json", "--group-map", "map.json")
    assert res.exit_code == 1 and "in one way only" in res.output


def test_files_are_found_next_to_the_config(folder, engine_v2):
    Path("project").mkdir()
    for name in ("n.fastq", "t.fastq"):
        shutil.move(name, Path("project", name))
    Path("project/ref.fa").write_text(">locus\n" + REFSEQ + "\n")
    write({"markers": {"E1": {**{k: v for k, v in EMAST.items() if k != "reference_seq"}, "reference": "ref.fa"}}},
          "project/c.json")
    for command in (["run-marker", "E1", "project/c.json"], ["run-batch", "project/c.json"]):
        assert cli(*command).exit_code == 0
        assert engine_v2.run[-1][0].samples["Normal"] == [str(Path("project/n.fastq"))]


def test_unused_entries_are_named(folder, engine_v2, capsys):
    run_marker_pipeline("E1", {**EMAST, "filters": {"min_sup_repeat": 3}, "outcome_cols": ["amplicon_len"]})
    assert "not used by engine v2: filters, --outcomes" in capsys.readouterr().out


# ---------------------------------------------------------------- a forgotten "engine" entry
NO_ENGINE = {k: v for k, v in EMAST.items() if k != "engine"}
COMMANDS = [["run-marker", "E1", "c.json"], ["run-batch", "c.json"], ["check", "c.json"]]


@pytest.mark.parametrize("command", COMMANDS)
def test_forgotten_engine_entry(folder, engine_v2, command):
    for cfg in (NO_ENGINE, {**NO_ENGINE, "fastq_files": []}, {"repeat_region": [1, 2]}):
        write({"markers": {"E1": cfg}})
        res = cli(*command)
        assert res.exit_code == 1 and 'Marker "E1" looks like an engine v2 marker' in res.output
        assert 'Add "engine": "v2" to it.' in res.output
        for words in ("No FASTQ", "group_map", "blank", "Traceback"):
            assert words not in res.output
    assert not engine_v2.run and not Path("output").exists()


def test_forgotten_engine_entry_does_not_stop_engine_v1_markers(folder, engine_v2):
    write({"markers": {"E1": NO_ENGINE, "AAAG": mr.AAAG_CONFIG}})
    res = cli("run-batch", "c.json", "--skip-variant-summary")
    assert res.exit_code == 1 and "1 of 2 markers gave no result: E1" in res.output
    assert_aaag_reference(folder)


@pytest.mark.parametrize("files", [{}, {"fastq_files": None}])
def test_engine_v1_marker_with_entries_of_engine_v2_runs_as_before(folder, engine_v2, files):
    """One line is printed; the FASTQ files may also be in the folder where engine v1 looks by itself."""
    if files:
        Path("fastq/AAAG").mkdir(parents=True)
        shutil.copy("AAAG_reads.fastq", "fastq/AAAG")
    cfg = {k: v for k, v in {**mr.AAAG_CONFIG, "reference": "x.fa", "samples": {"a": "b"}, **files}.items() if v}
    write({"markers": {"AAAG": cfg}})
    for command in (["run-marker", "AAAG", "c.json"], ["run-batch", "c.json"]):
        res = cli(*command, "--skip-variant-summary")
        assert res.exit_code == 0, res.output
        assert_aaag_reference(folder)
        notice, *lines = mr.printed_lines(res.output)
        assert notice == ('ℹ️  AAAG: engine v1 runs, because no engine is named. It does not use "samples", "reference". '
                          'For engine v2, add "engine": "v2".')
        assert [x.replace("./fastq/AAAG/", "") for x in lines] == reference.RUNS["run-marker AAAG plain"]["printed"]
    assert notice in cli("check", "c.json").output


# ---------------------------------------------------------------- entries that nothing reads
def test_unknown_entries_stop_everything(folder, engine_v2):
    markers = {"AAAG": mr.AAAG_CONFIG, "E1": EMAST}
    for data, words in (({"markers": {**markers, "E1": {**EMAST, "region": [1, 2]}}}, 'called "region"'),
                        ({"setings": {"min_depth": 3}, "markers": markers}, 'called "setings"'),
                        ({"schema_version": "two", "markers": markers}, '"schema_version" is "two"')):
        write(data)
        for command in COMMANDS:
            res = cli(*command)
            assert res.exit_code == 1 and words in res.output and "Traceback" not in res.output
    assert not engine_v2.run and not Path("output").exists()


def test_batch_and_check_list_problems_at_the_top_with_those_of_the_markers(folder, engine_v2):
    write({"min_depth": 3, "markers": {"E1": {**EMAST, "motif": "A"}, "E2": EMAST}})
    for res in (cli("run-batch", "c.json"), cli("check", "c.json")):
        assert '"min_depth" belongs inside "settings"' in res.output and "use engine v1" in res.output
    assert "2 marker(s) checked, 0 switched off, 1 with a problem: E1. The top of the file needs a correction." in res.output
    assert check_config("c.json") == ["top of the file", "E1"]


@pytest.mark.parametrize("value", ["1.0", "v1", "2.0", "abc", None, 2.5])
def test_engine_v1_files_run_with_any_schema_version(folder, engine_v2, value):
    """The original did not read this entry."""
    write({"schema_version": value, "setings": 1, "markers": {"AAAG": mr.AAAG_CONFIG}})
    for command in (["run-marker", "AAAG", "c.json"], ["run-batch", "c.json"]):
        res = cli(*command, "--skip-variant-summary")
        assert res.exit_code == 0, res.output
        assert_aaag_reference(folder)


def test_remarks_between_the_markers(folder, engine_v2):
    write({"markers": {"_comment": "a remark", "_old": {"seq1": "A"}, "AAAG": mr.AAAG_CONFIG}})
    res = cli("run-batch", "c.json", "--skip-variant-summary")
    assert res.exit_code == 0, res.output
    assert "_comment: skipped" in res.output and "_old: skipped" in res.output
    assert_aaag_reference(folder)
    write({"markers": {"_comment": "a remark", "_E0": EMAST, "_AAAG": mr.AAAG_CONFIG, "E1": EMAST}})
    assert cli("run-batch", "c.json").exit_code == 0
    assert engine_v2.order == ["check E1", "run E1"]
    res = cli("check", "c.json")
    assert res.exit_code == 0 and res.output.count("Skipped, because its name starts") == 3
    assert "1 marker(s) checked" in res.output


def test_engine_v1_marker_with_an_underscore_still_runs(folder, engine_v2):
    """In a file without engine v2 markers a complete marker runs whatever its name, as in the original."""
    write({"markers": {"_AAAG": mr.AAAG_CONFIG}})
    res = cli("run-batch", "c.json", "--skip-variant-summary")
    assert res.exit_code == 0, res.output
    assert (mr.output_folder(folder, "_AAAG") / "genotype__AAAG.tsv").exists()


def test_entry_that_is_not_a_marker(folder, engine_v2):
    """The markers before and after it run."""
    write({"markers": {"comment": "a remark", "AAAG": mr.AAAG_CONFIG}})
    res = cli("run-batch", "c.json", "--skip-variant-summary")
    assert res.exit_code == 1 and "Traceback" not in res.output
    assert 'Marker "comment" must be a block' in res.output and "1 of 2 markers gave no result: comment" in res.output
    assert_aaag_reference(folder)
    shutil.rmtree("output")
    write({"markers": {"comment": "a remark", "AAAG": mr.AAAG_CONFIG, "E1": EMAST}})
    res = cli("run-batch", "c.json")
    assert res.exit_code == 1 and "Nothing was run" in res.output and 'Marker "comment" must be a block' in res.output
    assert not Path("output").exists() and check_config("c.json") == ["comment"]


# ---------------------------------------------------------------- batches
def test_batch_checks_all_engine_v2_markers_first(folder, engine_v2):
    write({"markers": {"AAAG": mr.AAAG_CONFIG, "E1": EMAST, "E2": EMAST}})
    res = cli("run-batch", "c.json", "--skip-variant-summary")
    assert res.exit_code == 0, res.output
    assert engine_v2.order == ["check E1", "check E2", "run E1", "run E2"]
    assert_aaag_reference(folder)


def test_batch_lists_all_problems_and_runs_nothing(folder, engine_v2):
    engine_v2.bad.add("E2")
    write({"markers": {"AAAG": mr.AAAG_CONFIG, "E1": {**EMAST, "seq1": ""}, "E2": EMAST, "E3": {**EMAST, "motif": "A"},
                       "E4": {**EMAST, "engine": "v3"}}})
    res = cli("run-batch", "c.json")
    assert res.exit_code == 1 and "Traceback" not in res.output
    for words in ("Nothing was run", '"E1"', '"seq1" is blank', 'Marker "E2": primer seq1 is not in the reference',
                  '"E3"', "use engine v1", 'Marker "E4": "engine" is "v3", but it must be "v1"'):
        assert words in res.output
    assert not engine_v2.run and not Path("output").exists()


def test_batch_goes_on_when_an_engine_v2_marker_fails(folder, engine_v2):
    engine_v2.fail.add("E1")
    write({"markers": {"E1": EMAST, "E2": EMAST}})
    res = cli("run-batch", "c.json")
    assert res.exit_code == 1
    assert "E1: no read has this ID" in res.output and "1 of 2 markers gave no result: E1" in res.output
    assert engine_v2.order[-1] == "run E2"


def test_switched_off_markers(folder, engine_v2):
    off = {"engine": "v2", "enabled": False, "motif": "AAAG", "seq1": "", "seq2": ""}
    write({"schema_version": 2, "markers": {"E1": off, "V1": {**mr.AAAG_CONFIG, "enabled": False}, "E2": EMAST}})
    res = cli("run-batch", "c.json")
    assert res.exit_code == 0, res.output
    assert engine_v2.order == ["check E2", "run E2"]
    assert "E1: skipped" in res.output and "V1: skipped" in res.output
    for name in ("E1", "V1"):
        res = cli("run-marker", name, "c.json")
        assert res.exit_code == 1 and "switched off" in res.output and "true" in res.output


def test_every_marker_switched_off(folder, engine_v2):
    write({"schema_version": 2, "markers": {"E1": {**EMAST, "enabled": False}, "_x": "a remark"}})
    for extra in ([], ["--set", "min_depth=3"]):
        res = cli("run-batch", "c.json", *extra)
        assert res.exit_code == 0
        assert res.output.endswith('Nothing was run: all markers are switched off. Change "enabled" to true.\n')
    assert not engine_v2.check and not Path("output").exists()


def test_enabled_is_ignored_in_older_files(folder, engine_v2):
    write({"markers": {"AAAG": {**mr.AAAG_CONFIG, "enabled": False}}})
    assert cli("run-batch", "c.json", "--skip-variant-summary").exit_code == 0
    assert_aaag_reference(folder)


# ---------------------------------------------------------------- --set
@pytest.mark.parametrize("command", [["run-marker", "AAAG", "c.json"], ["run-batch", "c.json"]])
def test_set_without_engine_v2_marker_is_an_error(folder, command):
    write({"markers": {"AAAG": mr.AAAG_CONFIG}})
    res = cli(*command, "--set", "anchor_len=30")
    assert res.exit_code == 1 and "engine v" in res.output and "--set" in res.output
    assert not Path("output").exists()


@pytest.mark.parametrize("value, words", [
    ("anchorlen=30", 'Did you mean "anchor_len"'), ("anchor_len", "name=value"), ("anchor_len=", "name=value"),
    ("anchor_len=99", "from 15 to 40"), ("min_depth=many", "whole number")])
def test_wrong_set_values(folder, engine_v2, value, words):
    write({"markers": {"E1": EMAST}})
    for command in (["run-marker", "E1", "c.json"], ["run-batch", "c.json"]):
        res = cli(*command, "--set", value)
        assert res.exit_code == 1 and words in res.output and "Traceback" not in res.output
    assert not engine_v2.run


def test_check_of_a_file_without_markers(folder):
    write({"markers": {}})
    res = cli("check", "c.json")
    assert res.exit_code == 1 and "The file has no markers." in res.output


def test_set_changes_every_engine_v2_marker_only(folder, engine_v2):
    write({"markers": {"AAAG": mr.AAAG_CONFIG, "E1": EMAST, "E2": {**EMAST, "settings": {"min_depth": 5}}}})
    assert cli("run-batch", "c.json", "--set", "min_depth=20", "--skip-variant-summary").exit_code == 0
    assert [m.settings.min_depth for m, _ in engine_v2.run] == [20, 20]
    assert_aaag_reference(folder)


# ---------------------------------------------------------------- messages about the config file
def test_marker_name_not_in_file(folder):
    write({"markers": {"BAT25": mr.AAAG_CONFIG, "BAT26": mr.AAAG_CONFIG}})
    res = cli("run-marker", "BAT52", "c.json")
    assert res.exit_code == 1
    assert 'Marker "BAT52" is not in the config file' in res.output and "BAT25, BAT26" in res.output


def test_layouts_of_run_marker(folder):
    """With "markers", without it, and the entries of one marker directly."""
    for i, data in enumerate(({"markers": {"AAAG": mr.AAAG_CONFIG}}, {"AAAG": mr.AAAG_CONFIG, "min_similarity": 0.85},
                              mr.AAAG_CONFIG)):
        write(data)
        res = cli("run-marker", "AAAG", "c.json", "--skip-variant-summary")
        assert res.exit_code == 0, (i, res.output)
        assert_aaag_reference(folder)
        shutil.rmtree("output")
    res = cli("run-batch", "c.json")
    assert res.exit_code == 1 and "one marker without a name" in res.output


def test_missing_or_broken_config(folder):
    assert "Config file not found: no.json" in cli("run-batch", "no.json").output
    Path("bad.json").write_text('{"markers": {\n  "A": {"seq1": "ACGT"\n   "seq2": "ACGT"}}}')
    for command in (["run-marker", "A", "bad.json"], ["run-batch", "bad.json"], ["check", "bad.json"]):
        res = cli(*command)
        assert res.exit_code == 1 and "line 3" in res.output and "comma" in res.output and "Traceback" not in res.output


# ---------------------------------------------------------------- check
def test_check_command(folder, engine_v2):
    write({"markers": {"AAAG": mr.AAAG_CONFIG, "E1": EMAST, "OFF": {"engine": "v2", "enabled": False}}})
    res = cli("check", "c.json")
    assert res.exit_code == 0, res.output
    for words in ("Engine: v1", "Engine: v2", "AAAG_reads.fastq (found)", "Sample Tumor: t.fastq (found)",
                  "not checked", "2 marker(s) checked, 1 switched off, 0 with a problem"):
        assert words in res.output
    assert not engine_v2.run and not Path("output").exists()


def test_check_command_finds_problems(folder, engine_v2):
    engine_v2.bad.add("E3")
    write({"markers": {"V1": {**mr.AAAG_CONFIG, "seq1": "", "fastq_files": ["gone.fastq"]}, "E1": {**EMAST, "motif": ""},
                       "E2": {**EMAST, "samples": {"Normal": "gone.fastq"}}, "E3": EMAST,
                       "E4": {**EMAST, "samples": {}}}})
    res = cli("check", "c.json")
    assert res.exit_code == 1 and "Traceback" not in res.output
    for words in ('"seq1" (the first primer) is blank', "FASTQ file not found: gone.fastq", '"motif" is blank',
                  "gone.fastq (NOT FOUND)", "primer seq1 is not in the reference",
                  "4 with a problem: V1, E1, E2, E3. Without samples: E4."):
        assert words in res.output, words
    assert check_config("c.json") == ["V1", "E1", "E2", "E3"]


def test_check_says_ready_only_when_it_is(folder, engine_v2, capsys):
    write({"markers": {"E1": {**EMAST, "samples": {}}}})
    assert check_config("c.json") == []
    out = capsys.readouterr().out
    assert "The marker is fine, but no samples are listed yet." in out and "Ready" not in out
    write({"markers": {"E1": EMAST, "AAAG": mr.AAAG_CONFIG}})
    assert check_config("c.json") == [] and capsys.readouterr().out.count("Ready") == 2


READ = b"@1\nACGT\n+\nIIII\n"


@pytest.mark.parametrize("name, content, words, v1_words", [
    ("n.fastq", b"", "n.fastq is empty", "n.fastq is empty"),
    ("n.fastq", b">1\nACGT\n", "not a FASTQ file", "not a FASTQ file"),
    ("n.fastq", b"@1\nACGT\n+\nII", "damaged", "damaged"),
    ("n.fastq", b"PK\x03\x04\xff\xfe", "not a FASTQ file", "not a FASTQ file"),
    ("n.fastq", gzip.compress(b""), "n.fastq is empty", "n.fastq is zipped"),
    ("n.fastq.gz", gzip.compress(READ * 9)[:-20], "damaged", "is zipped"),
    ("n.fastq", READ + b"@2\nAC", "", ""),                          # only the first read is looked at
    ("n.fastq.gz", gzip.compress(READ), "", "is zipped. Engine v1 reads unzipped files"),
    ("n.fq", b"\xef\xbb\xbf" + READ.replace(b"\n", b"\r\n"), "", "not a FASTQ file"),
], ids=["empty", "fasta", "cut in the first read", "not text", "zipped and empty", "zipped and damaged", "cut later",
        "zipped", "saved by Windows"])
def test_check_reads_the_first_read_of_every_file(folder, engine_v2, capsys, name, content, words, v1_words):
    Path("n.fastq").unlink()
    Path(name).write_bytes(content)
    write({"markers": {"E1": {**EMAST, "samples": {"Tumor": "t.fastq", "Normal": name}},
                       "V1": {**mr.AAAG_CONFIG, "fastq_files": ["t.fastq", name]}}})
    bad = check_config("c.json")
    v2_out, v1_out = capsys.readouterr().out.split("\nV1\n")
    for marker, expected, out in (("E1", words, v2_out), ("V1", v1_words, v1_out)):
        assert (marker in bad) == bool(expected)
        assert expected in out and "t.fastq (found)" in out
        assert f"{name} ({'CANNOT BE USED' if expected else 'found'})" in out
        assert ("Ready" in out) == (not expected)


def test_check_counts_the_files_of_a_folder(folder, engine_v2, capsys):
    Path("pass").mkdir()
    for i in range(7):
        Path("pass", f"{i}.fastq").write_bytes(READ)
    write({"markers": {"E1": {**EMAST, "samples": {"Normal": "pass"}}}})
    assert check_config("c.json") == []
    out = capsys.readouterr().out
    assert "7 FASTQ files in the folder pass" in out and "Sample Normal: 7 files, all found" in out
    Path("pass", "3.fastq").write_text("")
    assert check_config("c.json") == ["E1"]
    out = capsys.readouterr().out
    assert f"{Path('pass', '3.fastq')} (CANNOT BE USED)" in out and f"{Path('pass', '4.fastq')} (found)" in out


def test_output_that_cannot_show_every_sign(folder, encoding="cp1252"):
    """With such an output (often on Windows, when it is sent to a file) such a sign would be a UnicodeEncodeError."""
    write({"markers": {"AAAG": mr.AAAG_CONFIG}})
    program = ("from motif_pipeline.pipeline.cli import app\n"
               "for args in (['--help'], ['check', 'c.json'], ['check', 'no.json']):\n"
               "    try:\n        app(args)\n    except SystemExit as e:\n        print('exit', e.code)\n")
    env = {**os.environ, "PYTHONIOENCODING": encoding, "PYTHONPATH": os.pathsep.join([str(ROOT), *sys.path])}
    done = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True)
    out = done.stdout.decode(encoding)
    assert done.returncode == 0, done.stderr.decode(encoding)
    assert "run-batch" in out and "? Ready" in out and [x for x in out.splitlines() if x.startswith("exit")] == [
        "exit 0", "exit 0", "exit 1"]
    assert "? Config file not found: no.json" in done.stderr.decode(encoding)


# ---------------------------------------------------------------- mixed MSI and EMAST batch
def mixed_config(folder):
    shutil.copytree(ROOT / "examples", folder / "examples")
    data = json.loads(Path(mr.CONFIG).read_text(encoding="utf-8"))
    markers = list(data["markers"].items())
    markers.insert(1, ("E1", EMAST))
    data.update(schema_version=2, settings={"min_depth": 20, "anchor_len": 22}, markers=dict(markers))
    return write(data, "mixed.json")


def test_mixed_batch_with_engine_v2(folder):
    """
    MSI tables of a mixed MSI + EMAST batch are those of the MSI-only batch, and the EMAST marker is measured. A marker that
    ends with an error does not stop the others.
    """
    rng = random.Random(5)
    turn = str.maketrans("ACGT", "TGCA")
    for name, repeats in (("n.fastq", (12,)), ("t.fastq", (12, 9))):
        out = []
        for i in range(60):
            seq = REFSEQ.replace("AAAG" * 13, "AAAG" * (repeats[i % len(repeats)] + 1))
            seq = seq[::-1].translate(turn) if rng.random() < 0.5 else seq
            out.append(f"@read{i}\n{seq}\n+\n{'5' * len(seq)}\n")
        Path(name).write_text("".join(out))
    res = mr.run_command(["run-batch", mixed_config(folder)], folder)
    stopped = [m for m in mr.MARKERS if reference.RUNS[f"run-marker {m} plain"]["stopped_by"]]
    assert res.exit_code == 1 and f"1 of 6 markers gave no result: {', '.join(stopped)}. " in res.output
    for marker in mr.MARKERS:
        reference.assert_marker_tables(folder, marker, "plain", signatures=marker not in stopped)
    made = list(Path("output").glob("E1_v2_*"))
    assert len(made) == 1
    samples = pd.read_csv(made[0] / "samples_E1.csv")
    assert len(samples) == 2
    record = json.loads((made[0] / "run_parameters.json").read_text(encoding="utf-8"))
    assert record["settings"]["min_depth"] == {"value": 20, "source": "file"}
    assert record["settings"]["anchor_len"] == {"value": 22, "source": "file"}
    assert record["settings"]["min_reads"] == {"value": 5, "source": "default"}
