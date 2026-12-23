"""
Engine v1: inputs that cannot be analysed give a clear message, and unusual inputs give a result.
Some cases name the Python error that the message replaces.
"""
import gzip
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure
from typer.testing import CliRunner

from motif_pipeline.pipeline.cli import app
from motif_pipeline.pipeline.driver import MarkerError, run_batch_pipeline, run_marker_pipeline

SEQ1, SEQ2 = "GACCTTGCAGTCATCGTAGC", "CTGAGCATTCGGACTAACGT"
SEQ2_TURNED = "ACGTTAGTCCGAATGCTCAG"


def write_reads(path, groups, *, motif="AAAG", changed=0, unmatched=1, seed=3):
    """
    A small FASTQ file. groups: {ID: (number of reads, number of units)}. In the first `changed` reads of every
    group the fifth unit has an extra base.
    `unmatched` reads hold no primer.
    """
    rng = random.Random(seed)
    records = []
    for gid, (n, units) in groups.items():
        for i in range(n):
            repeat = motif * units if i >= changed else motif * 4 + "AAACG" + motif * (units - 5)
            records.append((gid, SEQ1 + "TTGACCATGC" + repeat + "CTGTCCAATG" + SEQ2_TURNED))
        records += [(gid, "".join(rng.choice("ACGT") for _ in range(90))) for _ in range(unmatched)]
    Path(path).write_text("".join(f"@{i}_{gid}\n{s}\n+\n{'5' * len(s)}\n" for i, (gid, s) in enumerate(records)))


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Figure, "savefig", lambda self, path, **kw: Path(path).touch())
    write_reads("reads.fastq", {"N1": (30, 12), "T1": (30, 9)}, changed=6)
    yield tmp_path
    plt.close("all")


def config(**changes):
    cfg = {"seq1": SEQ1, "seq2": SEQ2, "motif": "AAAG", "fastq_files": ["reads.fastq"],
           "group_map": {"N1": "Normal", "T1": "Tumor"}}
    cfg.update(changes)
    return {k: v for k, v in cfg.items() if v is not None}


def files():
    return {p.name for p in Path("output").glob("*/*")} if Path("output").exists() else set()


def run(cfg, tests=False, **kw):
    return run_marker_pipeline("M1", cfg, do_hierarchical_tests=tests, **kw)


# ---------------------------------------------------------------- a clear message
def test_the_normal_case_runs():
    assert len(run(config())) == 4                  # 12 and 9 units, and 11 and 8 whole units with one changed unit
    assert {"summary_M1_repeat_units.csv", "genotype_M1.tsv", "variant_signatures_M1.csv"} <= files()


@pytest.mark.parametrize("changes, words", [
    # KeyError: 'group_id'
    (dict(fastq_files=["empty.fastq"]), ["no reads in empty.fastq", "file is empty"]),
    # KeyError: 'flank1_len'
    (dict(seq1="GGGGCCCCGGGGCCCCGG"), ["none of the 62 reads contains both primers", "seq1", "seq2"]),
    (dict(seq1=SEQ1.lower()), ["none of the 62 reads", "capital letters"]),
    (dict(motif="GCGC"), ["60 of 62 reads contain both primers", "GCGC", "motif"]),
    # ValueError: sequence has zero length / KeyError
    (dict(seq1=""), ['"seq1" (the first primer) is blank']),
    (dict(seq2="   "), ['"seq2" (the second primer) is blank']),
    (dict(seq1=None, seq2=None), ['"seq1"', '"seq2"', "blank"]),
    # ValueError: range() arg 3 must not be zero
    (dict(motif=""), ['"motif" (the repeat unit) is blank']),
    # IndexError: list index out of range
    (dict(group_map=None), ['no "group_map"', "N1, T1"]),
    # ValueError: Categorical categories must be unique
    (dict(group_map={"N1": "A", "T1": "A"}), ['the label "A" to more than one sample']),
    # FileNotFoundError without the place that was searched
    (dict(fastq_files=["reads.fastq", "gone.fastq"]), ["FASTQ file not found: gone.fastq", "looked in"]),
    (dict(fastq_files=None), ["No FASTQs found for marker 'M1'"]),
    # UnicodeDecodeError, ValueError
    (dict(fastq_files=["zipped.fastq.gz"]), ["not plain text", "unzip"]),
    (dict(fastq_files=["empty_read.fastq"]), ["a read without any bases"]),
    (dict(fastq_files=["cut.fastq"]), ["cut short or damaged"]),
    # FileNotFoundError with a file name over three lines
    (dict(fastq_files=["C:\new\tumor.fastq"]), [r"not found: C:\new\tumor.fastq", "Write Windows paths with / instead of \\"]),
    # ValueError: Categorical categories cannot be null, TypeError: unhashable type
    (dict(group_map={"N1": None, "T1": "Tumor"}), ['every label in "group_map" must be text in quotes']),
    (dict(group_map={"N1": ["Normal"], "T1": "Tumor"}), ['every label in "group_map" must be text in quotes']),
])
def test_message_instead_of_python_error(changes, words):
    Path("empty.fastq").touch()
    text = Path("reads.fastq").read_text()
    Path("zipped.fastq.gz").write_bytes(gzip.compress(text.encode()))
    Path("empty_read.fastq").write_text(text + "@99_N1\n\n+\n\n")
    Path("cut.fastq").write_text(text[:-20])
    cfg = config(**changes)
    with pytest.raises(MarkerError) as error:
        run(cfg)
    for word in words:
        assert word in str(error.value)
    assert files() == set()

    # the command line prints the same message without Python details and ends with exit code 1
    Path("c.json").write_text(json.dumps({"markers": {"M1": cfg}}))
    for command in (["run-marker", "M1", "c.json"], ["run-batch", "c.json"]):
        res = CliRunner().invoke(app, command)
        assert res.exit_code == 1
        assert isinstance(res.exception, SystemExit)
        assert str(error.value) in res.output and "Traceback" not in res.output


def test_missing_files_can_still_be_caught_as_before():
    with pytest.raises(FileNotFoundError):
        run(config(fastq_files=None))
    with pytest.raises(FileNotFoundError):
        run(config(fastq_files=["gone.fastq"]))


NAMES = "The possible names are: repeat_units, repeat_len, flank1_len, flank2_len, amplicon_len."


@pytest.mark.parametrize("outcomes, wrong", [
    ("repeat_unit", "repeat_unit"), ("x, y", "x, y"),               # ValueError: No objects to concatenate
    ("interruptions", "interruptions"),                             # TypeError: '>' not supported between ...
    ("repeat_units,strand,x", "strand")])
def test_outcomes_that_do_not_exist(outcomes, wrong):
    Path("c.json").write_text(json.dumps({"markers": {"M1": config()}}))
    for tests in ([], ["--run-tests"]):
        res = CliRunner().invoke(app, ["run-marker", "M1", "c.json", "--outcomes", outcomes, *tests])
        assert res.exit_code == 1 and isinstance(res.exception, SystemExit)
        assert f"M1: not a possible outcome (--outcomes): {wrong}. {NAMES}" in res.output
    assert files() == {"genotype_M1.tsv"}                           # made before the outcomes are used


@pytest.mark.parametrize("tests", [False, True])
def test_labels_with_and_without_quotes_together(tests):            # ArrowInvalid, or TypeError with the tests
    with pytest.raises(MarkerError, match='every label in "group_map" must be text in quotes'):
        run(config(group_map={"N1": 1, "T1": "Tumor"}), tests=tests)
    assert files() == {"genotype_M1.tsv"}


@pytest.mark.parametrize("labels", [{"N1": "Normal", "T1": "Tumor", "other": 3}, {"N1": 1, "T1": 2, "other": "x"}])
def test_the_label_of_a_sample_without_reads_does_not_matter(labels, capsys):
    """One list of labels for several markers."""
    run(config(group_map=labels))
    assert "Finished M1" in capsys.readouterr().out
    assert {"summary_M1_repeat_units.csv", "genotype_M1.tsv", "variant_signatures_M1.csv", "reads_M1.feather"} <= files()


def test_outcomes_that_ran_before_still_run(capsys):
    """A name that does not exist beside one that does: a line is printed and the run goes on."""
    run(config(outcome_cols=["nosuch", "repeat_len", "flank1_len", "flank2_len", "amplicon_len", "repeat_units"]))
    assert "Column 'nosuch' not in DataFrame" in capsys.readouterr().out
    assert {f"summary_M1_{c}.csv" for c in ("repeat_len", "flank1_len", "flank2_len", "amplicon_len", "repeat_units")} <= files()


# ---------------------------------------------------------------- a result
SIGNATURE_FILES = {"variant_signatures_M1.csv", "variant_signatures_dm_stats_M1.csv", "variant_signature_summary.png"}


def test_all_files_are_made():
    run(config())
    assert SIGNATURE_FILES | {"repeat_interruptions.png"} <= files()


def test_every_read_matches():
    """TypeError: descriptor 'is_integer' for 'float' objects doesn't apply to a 'int' object"""
    write_reads("reads.fastq", {"N1": (30, 12), "T1": (30, 9)}, changed=6, unmatched=0)
    all_match = run(config())
    write_reads("reads.fastq", {"N1": (30, 12), "T1": (30, 9)}, changed=6, unmatched=1)
    pd.testing.assert_frame_equal(all_match, run(config()))


def test_same_dictionary_twice():
    """The first run leaves the dictionary as it was, so a second run gives the same."""
    cfg = config(outcome_cols=["repeat_units"], _global_defaults_={"genotype": {"enabled": True}})
    before = json.dumps(cfg)
    first = run(cfg)
    assert json.dumps(cfg) == before
    pd.testing.assert_frame_equal(first, run(cfg))


@pytest.mark.parametrize("empty, words", [("T1", "statistical tests skipped"), ("N1", "statistical tests skipped")])
def test_sample_without_reads_and_tests(empty, words, capsys):
    """InvalidParameterError: The 'n_samples' parameter of resample must be an int in the range [1, inf)"""
    other = {"T1": "N1", "N1": "T1"}[empty]
    write_reads("reads.fastq", {other: (30, 12)}, changed=6)
    run(config(), tests=True)
    out = capsys.readouterr().out
    assert f"sample {empty} has no usable reads" in out and words in out
    assert "hierarchical_tests_M1.csv" not in files()
    assert "summary_M1_repeat_units.csv" in files()


def test_one_of_three_samples_without_reads_and_tests():
    """The two samples with reads are still tested."""
    run(config(group_map={"N1": "Normal", "X9": "Lost", "T1": "Tumor"}), tests=True)
    table = pd.read_csv(next(Path("output").glob("*/hierarchical_tests_M1.csv")))
    assert set(table["KO"]) == {"T1"} and set(table["WT"]) == {"N1"}


@pytest.fixture
def few_bootstraps(monkeypatch):
    from motif_pipeline.stats import hierarchical as h
    full = h._cluster_boot_diff
    monkeypatch.setattr(h, "_cluster_boot_diff",
                        lambda wt, ko, col, stat=None, n_boot=0, seed=1: full(wt, ko, col, n_boot=50, seed=seed))


@pytest.mark.parametrize("labels", [(1, 2), (1.5, 2), (True, False)])
def test_labels_that_are_numbers(labels, few_bootstraps):
    """Without tests they always worked. With tests: TypeError: repl must be a string or callable"""
    cfg = config(group_map=dict(zip(("N1", "T1"), labels)))
    run(cfg)
    before = files()
    table = pd.read_feather(next(Path("output").glob("*/reads_M1.feather")))
    assert list(dict.fromkeys(table["group_label"])) == list(labels)            # still numbers in the saved table
    run(cfg, tests=True)
    assert files() - before == {"hierarchical_tests_M1.csv", "M1_repeat_units_proportion_diff.svg"}


def test_batch_goes_on_after_a_marker_without_result(capsys):
    """The other markers are finished, and the ones without a result are named at the end."""
    Path("empty.fastq").touch()
    Path("c.json").write_text(json.dumps({"markers": {
        "A": config(fastq_files=["empty.fastq"]), "B": config(seq1=""), "C": config()}}))
    with pytest.raises(MarkerError, match="2 of 3 markers gave no result: A, B"):
        run_batch_pipeline(Path("c.json"), skip_tests=True)
    out = capsys.readouterr().out
    assert "A: no reads in empty.fastq" in out and 'B: "seq1"' in out
    assert "summary_C_repeat_units.csv" in files()


def test_batch_file_without_markers_block():
    """Entries beside the markers, such as "min_similarity": 0.85, do not stop the run."""
    Path("c.json").write_text(json.dumps({"M1": config(), "min_similarity": 0.85, "M2": config()}))
    run_batch_pipeline(Path("c.json"), skip_tests=True)
    assert {"summary_M1_repeat_units.csv", "summary_M2_repeat_units.csv"} <= files()


def test_too_few_reads_is_as_before(capsys):
    """This prints a line and returns nothing."""
    write_reads("reads.fastq", {"N1": (4, 12), "T1": (4, 9)})
    assert run(config()) is None
    assert "No outcomes detected – stopping early." in capsys.readouterr().out


def test_inputs_that_ran_before_and_still_run():
    """A very long "schema_version", a marker named like a file-level entry, and a --group-map file that holds only null."""
    Path("c.json").write_text('{"schema_version": ' + "2" * 400 + ', "summary": ' + json.dumps(config()) + ', "M2": '
                              + json.dumps(config()) + "}")
    run_batch_pipeline(Path("c.json"), skip_tests=True, skip_variant_summary=True)
    assert {"summary_summary_repeat_units.csv", "summary_M2_repeat_units.csv"} <= files()
    Path("null.json").write_text("null")
    Path("c.json").write_text(json.dumps({"markers": {"M3": config()}}))
    res = CliRunner().invoke(app, ["run-marker", "M3", "c.json", "--group-map", "null.json", "--skip-variant-summary"])
    assert res.exit_code == 0 and "summary_M3_repeat_units.csv" in files()
    res = CliRunner().invoke(app, ["run-marker", "M3", "null.json"])
    assert res.exit_code == 1 and "must hold one block" in res.output


def test_entries_beside_the_marker_that_are_not_used(capsys):
    """A "markers" entry that is no block, and notes with primers beside a marker without a name."""
    labels = config().pop("group_map")
    Path("map.json").write_text(json.dumps({**labels, "markers": "a sample ID like any other"}))
    for number, data in enumerate(({"markers": ["M9 later"], "M1": config()}, {**config(group_map=None), "markers": []},
                                   {**config(group_map=None), "old": {"2024": {"seq1": SEQ1}}})):
        Path("c.json").write_text(json.dumps(data))
        res = CliRunner().invoke(app, ["run-marker", "M1", "c.json", "--group-map", "map.json", "--skip-variant-summary"])
        assert res.exit_code == 0, res.output
        assert ('Not used: "markers"' in res.output) == (number < 2)


def test_number_of_threads():
    with pytest.raises(MarkerError, match="--threads.* must be 1 or more"):
        run(config(), num_workers=0)
