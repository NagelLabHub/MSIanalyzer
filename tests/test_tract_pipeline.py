"""Engine v2 from config to output folder: files, columns, numbers, settings, sample naming and messages."""
import gzip
import json
import math
import re
import types
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from motif_pipeline import run_marker_pipeline
from motif_pipeline.config import ConfigError, resolve_v2
from motif_pipeline.pipeline.cli import app
from motif_pipeline.tract import design_locus, pipeline, plots, report, simulate_reads, write_fastq
from motif_pipeline.tract.pipeline import check_v2_marker, run_v2_marker
from motif_pipeline.tract.plots import _range, _ticks
from motif_pipeline.tract.simulate import random_locus

# A marker with 12 units (48 bp) and clean flanks
L = random_locus("AAAG", 12, seed=4)
ENTRY = {"engine": "v2", "motif": "AAAG", "seq1": L.seq1, "seq2": L.seq2, "reference_seq": L.reference,
         "samples": {"Normal": "normal.fastq", "Tumor": "tumor.fastq"}}
TABLES = ("samples", "lengths", "comparison", "interruptions", "reads")
PLUS_ONE = "AAAG" * 6 + "A" + "AAAG" * 6                               # 49 bp

SAMPLE_COLUMNS = ["sample", "total_reads", "measured_reads", "percent_measured", "most_common_bp", "most_common_units",
                  "most_common_percent", "second_bp", "second_units", "second_percent", "median_bp", "mean_quality",
                  "percent_ambiguous", "structure", "notes", "dropped_empty", "dropped_low_quality", "dropped_no_anchors",
                  "dropped_no_left_anchor", "dropped_no_right_anchor", "dropped_wrong_order", "dropped_multiple_copies",
                  "dropped_too_long"]
LENGTH_COLUMNS = ["length_bp", "units", "diff_from_reference_bp", "reads_Normal", "percent_Normal", "forward_Normal",
                  "reverse_Normal", "reads_Tumor", "percent_Tumor", "forward_Tumor", "reverse_Tumor",
                  "diff_Tumor_vs_Normal", "low_support"]
COMPARISON_COLUMNS = ["sample", "compared_with", "most_common_bp", "most_common_bp_first_sample", "shift_bp", "shift_units",
                      "mean_bp", "mean_bp_first_sample", "mean_difference_bp", "clearest_gain_bp", "clearest_gain_units",
                      "clearest_gain_percent", "clearest_gain_percent_first_sample", "clearest_gain_points",
                      "chance_gain_points", "balance_bp", "balance_percent", "balance_percent_first_sample",
                      "balance_points", "chance_balance_points", "measured_reads", "measured_reads_first_sample", "notes"]
INTERRUPTION_COLUMNS = ["sample", "unit_position", "type", "sequence", "reads", "percent", "in_reference", "low_support"]
READ_COLUMNS = ["read_id", "sample", "result", "strand", "tract_bp", "units", "whole_units", "extra_bp", "perfect_units",
                "interrupted_units", "purity", "left_edits", "right_edits", "ambiguous", "mean_quality"]


def reads(units=12, n=20, quality=None, seed=1, name="read", **kw):
    """Reads of the marker with this many units, or with this repeat sequence; without errors unless a quality is given."""
    return simulate_reads(L.left, units if isinstance(units, str) else "AAAG" * units, L.right, n, quality=quality, seed=seed,
                          name_prefix=name, **kw)


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    """normal: 60 reads of 48 bp. tumor: 40 reads of 48 bp, 15 of 44 bp, 4 of 56 bp and 1 unrelated read."""
    monkeypatch.chdir(tmp_path)
    write_fastq(reads(n=60), "normal.fastq")
    other = random_locus("AAAG", 12, seed=99)
    write_fastq(reads(n=40, seed=2, name="a") + reads(11, n=15, seed=3, name="b") + reads(14, n=4, seed=4, name="c")
                + simulate_reads(other.left, other.tract, other.right, 1, quality=None, seed=5, name_prefix="d"),
                "tumor.fastq")
    return tmp_path


@pytest.fixture
def no_figure(monkeypatch):
    """For tests with many runs that do not look at the figure."""
    monkeypatch.setattr(pipeline, "plot_lengths", lambda *a: [])


def entry(**changes):
    return {k: v for k, v in {**ENTRY, **changes}.items() if v is not None}


def run(cfg=None, marker="E1", file_cfg=None, **kw):
    return run_v2_marker(resolve_v2(marker, cfg or entry(), file_cfg, kw.pop("overrides", None)), **kw)


def saved(result, name):
    return pd.read_csv(Path(result["out_dir"]) / f"{name}_E1.csv", keep_default_na=False)


def cli(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


def write(cfg, name="c.json", **file_level):
    markers = cfg if "motif" not in cfg else {"E1": cfg}
    Path(name).write_text(json.dumps({"schema_version": 2, **file_level, "markers": markers}))
    return name


# ---------------------------------------------------------------- files and columns
def test_output_files_and_columns():
    result = run()
    out = Path(result["out_dir"])
    assert out.parent == Path("output") and re.fullmatch(r"E1_v2_\d\d-\d\d-\d\d", out.name)
    expected = {f"{t}_E1.csv" for t in TABLES} | {"lengths_E1.png", "lengths_E1.svg", "run_parameters.json"}
    assert {p.name for p in out.iterdir()} == expected == {Path(f).name for f in result["files"]}
    assert set(result) == {"out_dir", "samples", "lengths", "comparison", "files"}
    for name, columns in zip(TABLES, (SAMPLE_COLUMNS, LENGTH_COLUMNS, COMPARISON_COLUMNS, INTERRUPTION_COLUMNS, READ_COLUMNS)):
        assert list(saved(result, name).columns) == columns, name
    assert (out / "lengths_E1.png").read_bytes().startswith(b"\x89PNG") and "<svg" in (out / "lengths_E1.svg").read_text()
    before = {p.name: p.read_bytes() for p in out.glob("*.csv")}
    assert run()["out_dir"] == result["out_dir"]                      # a second run on the same day replaces the first
    assert {p.name: p.read_bytes() for p in out.glob("*.csv")} == before


def test_numbers_in_the_tables():
    result = run()
    s = saved(result, "samples").set_index("sample")
    assert list(s.index) == ["Normal", "Tumor"]
    assert tuple(s.loc["Normal", ["total_reads", "measured_reads", "percent_measured", "most_common_bp", "most_common_units",
                                  "most_common_percent", "structure", "notes"]]) == (60, 60, 100, 48, 12, 100, "[AAAG]12", "")
    assert s.loc["Normal", "second_bp"] == ""
    t = s.loc["Tumor"]
    assert (t.total_reads, t.measured_reads, t.most_common_bp, float(t.second_bp), t.median_bp) == (60, 59, 48, 44, 48)
    assert t.dropped_no_anchors == 1 and sum(t[c] for c in SAMPLE_COLUMNS if c.startswith("dropped")) == 1
    assert float(t.most_common_percent) == round(4000 / 59, 2) and float(t.second_percent) == round(1500 / 59, 2)

    lengths = saved(result, "lengths").set_index("length_bp")
    assert list(lengths.index) == [44, 48, 56] and list(lengths["units"]) == [11, 12, 14]
    assert list(lengths["diff_from_reference_bp"]) == [-4, 0, 8]
    assert list(lengths["reads_Normal"]) == [0, 60, 0] and list(lengths["reads_Tumor"]) == [15, 40, 4]
    assert list(lengths["low_support"]) == ["no", "no", "yes"]          # 56 bp: 4 reads, kept and marked
    for name in ("Normal", "Tumor"):
        assert (lengths[f"forward_{name}"] + lengths[f"reverse_{name}"] == lengths[f"reads_{name}"]).all()
        assert abs(lengths[f"percent_{name}"].sum() - 100) < 0.05
    assert lengths.loc[48, "diff_Tumor_vs_Normal"] == round(4000 / 59 - 100, 2)

    c = saved(result, "comparison").iloc[0]
    mean = (40 * 48 + 15 * 44 + 4 * 56) / 59
    assert (c["sample"], c.compared_with, c.shift_bp, c.shift_units) == ("Tumor", "Normal", 0, 0)
    assert (c.mean_bp, c.mean_difference_bp) == (round(mean, 2), round(mean - 48, 2))
    assert (c.clearest_gain_bp, c.clearest_gain_units, c.clearest_gain_points) == (44, 11, round(1500 / 59, 2))
    assert (c.clearest_gain_percent, c.clearest_gain_percent_first_sample) == (round(1500 / 59, 2), 0)
    assert (c.balance_bp, c.balance_percent, c.balance_percent_first_sample, c.balance_points) == (
        44, round(1500 / 59, 2), 0, round(1500 / 59, 2))
    assert (c.measured_reads, c.measured_reads_first_sample) == (59, 60)

    r = saved(result, "reads")
    assert len(r) == 120 and list(r["result"].value_counts().items()) == [("used", 119), ("no_anchors", 1)]
    dropped = r[r["result"] != "used"].iloc[0]
    assert dropped.read_id == "d1" and dropped.tract_bp == "" and dropped.units == ""
    truth = {x.name: x.strand for x in reads(n=60)}
    normal = r[r["sample"] == "Normal"]
    assert dict(zip(normal["read_id"], normal["strand"])) == truth
    counted = pd.to_numeric(r.loc[r["result"] == "used", "tract_bp"]).groupby(r["sample"]).value_counts()
    assert counted["Tumor"].to_dict() == {48: 40, 44: 15, 56: 4}


def test_shift_of_a_whole_sample():
    write_fastq(reads(10, n=60), "tumor.fastq")
    c = run()["comparison"].iloc[0]
    assert (c.most_common_bp, c.shift_bp, c.shift_units, c.mean_difference_bp, c.clearest_gain_points) == (40, -8, -2, -8, 100)
    write_fastq(reads("AAAG" * 6 + "A" + "AAAG" * 6, n=60), "tumor.fastq")
    result = run()
    assert (result["comparison"].iloc[0].shift_bp, result["comparison"].iloc[0].shift_units) == (1, 0.25)
    assert result["samples"].iloc[1].most_common_units == "12+1bp"


def test_interruptions():
    write_fastq(reads("AAAG" * 5 + "AACG" + "AAAG" * 6, n=30) + reads(n=10), "tumor.fastq")
    result = run()
    table = saved(result, "interruptions")
    assert table.values.tolist() == [["Tumor", 6, "changed base", "AACG", 30, 75.0, "no", "no"]]
    assert result["samples"].iloc[1].structure == "[AAAG]5 AACG [AAAG]6" and result["samples"].iloc[1].most_common_bp == 48
    r = saved(result, "reads").query("sample == 'Tumor'")
    assert sorted(set(zip(r["perfect_units"], r["interrupted_units"], r["purity"]))) == [(11, 1, 0.917), (12, 0, 1.0)]


def test_interruption_of_the_reference_is_marked():
    tract = "AAAG" * 6 + "AA" + "AAAG" * 6
    cfg = entry(reference_seq=L.left + tract + L.right, samples={"A": "a.fastq"})
    write_fastq(reads(tract, n=10), "a.fastq")
    result = run(cfg)
    assert saved(result, "interruptions")[["unit_position", "sequence", "in_reference"]].values.tolist() == [[7, "AA", "yes"]]
    assert len(saved(result, "comparison")) == 0 and list(saved(result, "comparison").columns) == COMPARISON_COLUMNS


def test_run_parameters_and_command():
    res = cli("run-marker", "E1", write(entry(settings={"min_reads": 3}), settings={"min_depth": 20, "min_reads": 9}),
              "--set", "anchor_len=30", "--set", "max_edits=auto")
    assert res.exit_code == 0, res.output
    record = json.loads(next(Path("output").glob("E1_v2_*/run_parameters.json")).read_text())
    assert record["engine"] == "v2"
    assert record["command"] == "msianalyzer run-marker E1 c.json --set anchor_len=30 --set max_edits=auto"
    # command line > marker > file > default
    assert {k: (v["value"], v["source"]) for k, v in record["settings"].items()} == {
        "anchor_len": (30, "command line"), "max_edits": (4, "default"), "min_read_q": (0.0, "default"),
        "max_tract_bp": ("auto", "default"), "min_depth": (20, "file"), "min_reads": (3, "marker")}
    assert len(record["anchors"]["left"]) == 30 and record["max_tract_bp_used"] == 248
    assert "only made by engine v1" not in res.output                  # nobody asked for the tests of engine v1


def test_no_genotype_and_no_call(capsys):
    result = run()
    printed = capsys.readouterr().out
    assert "no genotype and no stable/unstable call" in printed and "synthetic reads" in printed
    columns = [c for t in TABLES for c in saved(result, t).columns]
    assert not [c for c in columns if re.search("genotype|allele|unstable|status|p_?value", c)]


def test_from_python_the_config_dictionary_stays_as_it_is():
    cfg = entry()
    copy = json.loads(json.dumps(cfg))
    result = run_marker_pipeline("E1", cfg, do_hierarchical_tests=False, do_variant_summary=False)
    assert cfg == copy and list(result["samples"]["measured_reads"]) == [60, 59]


# ---------------------------------------------------------------- limits and shares
@pytest.mark.usefixtures("no_figure")
def test_counts_exactly_at_the_limits():
    """min_depth and min_reads are the smallest numbers that are enough."""
    interrupted = "AAAG" * 5 + "AACG" + "AAAG" * 6
    write_fastq(reads(n=45) + reads(interrupted, n=5, name="i"), "tumor.fastq")          # 50 reads, 5 with an interruption
    result = run()
    assert list(result["samples"]["notes"]) == ["", ""] and result["comparison"].iloc[0].notes == ""
    assert list(saved(result, "interruptions")[["reads", "low_support"]].iloc[0]) == [5, "no"]
    write_fastq(reads(n=45) + reads(interrupted, n=4, name="i"), "tumor.fastq")
    result = run()
    assert result["samples"].iloc[1].notes == "low depth (fewer than 50 measured reads)"
    assert result["comparison"].iloc[0].notes == "low depth: Tumor"
    assert list(saved(result, "interruptions")[["reads", "low_support"]].iloc[0]) == [4, "yes"]


@pytest.mark.usefixtures("no_figure")
def test_shares_with_unequal_samples_and_dropped_reads():
    other = random_locus("AAAG", 12, seed=99)
    dropped = simulate_reads(other.left, other.tract, other.right, 10, quality=None, seed=5, name_prefix="d")
    write_fastq(reads(12, n=60) + reads(11, n=20, name="b"), "normal.fastq")
    write_fastq(reads(12, n=20, seed=2) + reads("AAAG" * 5 + "AACG" + "AAAG" * 5, n=20, seed=3, name="b") + dropped, "tumor.fastq")
    result = run()
    c = result["comparison"].iloc[0]
    # 44 bp: 20 of 80 reads in the first sample, 20 of 40 measured reads in the second
    assert (c.clearest_gain_bp, c.clearest_gain_points, c.measured_reads, c.measured_reads_first_sample) == (44, 25, 40, 80)
    assert (result["samples"].iloc[1].total_reads, result["samples"].iloc[1].percent_measured) == (50, 80)
    assert list(saved(result, "interruptions")[["sequence", "reads", "percent"]].iloc[0]) == ["AACG", 20, 50.0]


def with_quality(found, q):
    for x in found:
        x.qual = [q] * len(x.seq)
    return found


@pytest.mark.usefixtures("no_figure")
def test_average_quality_comes_from_error_rates():
    write_fastq(with_quality(reads(n=30), 10) + with_quality(reads(n=30, name="b"), 30), "tumor.fastq")
    # error rates of 0.1 and 0.001: 0.0505 on average, which is Q13.0. The average of the Q values would be 20.
    assert run()["samples"].iloc[1].mean_quality == 13.0


# ---------------------------------------------------------------- is the most common length reliable?
@pytest.mark.usefixtures("no_figure")
def test_note_on_low_quality():
    write_fastq(with_quality(reads(n=60, seed=2), 17), "tumor.fastq")
    result = run()
    assert result["samples"].iloc[1].notes == "low read quality (Q17.0): the most common length may be off by 1 bp or more"
    assert result["comparison"].iloc[0].notes == (
        "low read quality (Q17.0): Tumor; different read quality (Q60.0 and Q17.0): this alone can change the shares of the lengths")
    write_fastq(with_quality(reads(n=60, seed=2), 18), "tumor.fastq")
    assert run()["samples"].iloc[1].notes == ""


@pytest.mark.usefixtures("no_figure")
@pytest.mark.parametrize("units, n, note, short", [
    ("PLUS_ONE", (40, 35), "48 and 49 bp are almost equally common: the reads do not show which is right", "48 or 49"),
    (11, (40, 35), "44 and 48 bp are almost equally common", "44 or 48"),
    (11, (35, 40), "44 and 48 bp are almost equally common", "44 or 48"),
    (11, (40, 25), "too few reads to tell whether 44 or 48 bp is the most common length", "44 or 48"),
    (11, (59, 40), "too few reads to tell whether 44 or 48 bp is the most common length", "44 or 48"),
    (11, (60, 40), "", ""),                                             # 20 reads apart = 2 * sqrt(100): clearly ahead
])
def test_note_on_almost_equal_lengths(units, n, note, short, capsys):
    write_fastq(reads(12, n=n[0], seed=2) + reads(PLUS_ONE if units == "PLUS_ONE" else units, n=n[1], name="b"), "tumor.fastq")
    result = run()
    assert result["samples"].iloc[1].notes == note
    assert result["comparison"].iloc[0].notes.startswith(f"most common length uncertain ({short} bp): Tumor" if note else "")
    assert (f"Note: {note}." in capsys.readouterr().out) == bool(note)


@pytest.mark.usefixtures("no_figure")
def test_wrong_lengths_carry_a_note_and_right_ones_rarely_do():
    """12 samples of 60 reads each, from a repeat of 96 bp."""
    long = random_locus("AAAG", 24, seed=4)
    names = [f"s{i}" for i in range(12)]

    def samples(quality):
        for i, name in enumerate(names):
            write_fastq(simulate_reads(long.left, long.tract, long.right, 60, quality=quality, seed=i, name_prefix=name), f"{name}.fastq")
        return run(entry(seq1=long.seq1, seq2=long.seq2, reference_seq=long.reference,
                         samples={name: f"{name}.fastq" for name in names}))["samples"]

    poor, good = samples(15), samples(25)
    wrong = poor[poor["most_common_bp"] != 96]
    assert len(wrong) >= 2 and (wrong["notes"] != "").all()
    assert (good["most_common_bp"] == 96).all() and (good["notes"] == "").all()


@pytest.mark.usefixtures("no_figure")
def test_note_on_many_ambiguous_reads():
    """One base less in a run of 10 A right before AAAG: the length may be off by 1 bp."""
    run_left = random_locus("AAAG", 14, seed=3, flank="run_left")
    cfg = entry(seq1=run_left.seq1, seq2=run_left.seq2, reference_seq=run_left.reference)
    write_fastq(simulate_reads(run_left.left, run_left.tract, run_left.right, 100, quality=20, seed=1), "normal.fastq")
    write_fastq(simulate_reads(run_left.left[:-1], run_left.tract, run_left.right, 100, quality=20, seed=2), "tumor.fastq")
    normal, tumor = run(cfg)["samples"].itertuples(index=False)
    note = ("most reads are ambiguous: there may be a 1 bp change right beside the repeat, so the length may be off by 1 to 3 bp")
    assert normal.percent_ambiguous < 50 and note not in normal.notes
    assert tumor.percent_ambiguous > 80 and note in tumor.notes
    assert report._reliability_notes([(48, 90)], 20.0, 70.0, 4) == [note]
    assert report._reliability_notes([(48, 90)], 20.0, 69.99, 4) == []
    assert len(report._reliability_notes([(48, 90)], 15.0, 75.0, 4)) == 1          # poor reads reach 70% without a change


# ---------------------------------------------------------------- the gain that chance can give
def g_statistic(x, k, n1, n2):
    """Likelihood ratio statistic of a 2 x 2 table: x of n2 reads and k - x of n1 reads have a length."""
    found = [x, n2 - x, k - x, n1 - k + x]
    expected = [n2 * k / (n1 + n2), n2 * (1 - k / (n1 + n2)), n1 * k / (n1 + n2), n1 * (1 - k / (n1 + n2))]
    return 2 * sum(f * math.log(f / e) for f, e in zip(found, expected) if f)


def beyond(d):
    """Whether a comparison goes beyond what chance can give, as in the comparison table."""
    return d is not None and (d.gain > d.chance_gain + 1e-9 or abs(d.balance) > d.chance_balance + 1e-9)


def test_chance_limits_hold_in_95_percent_of_the_splits():
    """With two lengths the exact answer is known: the reads of one length are drawn as from an urn."""
    first, other = Counter({48: 150, 44: 50}), Counter({48: 40, 44: 20})
    n1, n2, k = 200, 60, 70
    d = report.compare_lengths(first, other)
    assert (d.gain_bp, round(d.gain, 9)) == (44, round(100 * (20 / 60 - 50 / 200), 9)) and d == report.compare_lengths(first, other)
    assert (d.balance_bp, round(d.balance, 9)) == (44, round(d.gain, 9))
    # the number of reads at which the gain is as large as the limit, and the statistic there
    at_limit = (d.chance_gain / 100 + k / n1) / (1 / n1 + 1 / n2)
    limit = g_statistic(at_limit, k, n1, n2)
    above = sum(math.comb(k, x) * math.comb(n1 + n2 - k, n2 - x) / math.comb(n1 + n2, n2) for x in range(max(0, k - n1), min(k, n2) + 1)
                if g_statistic(x, k, n1, n2) > limit + 1e-6 or 100 * abs(x / n2 - (k - x) / n1) > d.chance_balance + 1e-9)
    # 1,000 random splits find the 5% point with an uncertainty of about 0.7%; one step of x is up to 3%
    assert 0.015 < above < 0.07


def test_no_difference_without_a_gain():
    assert report.compare_lengths(Counter({48: 10}), Counter({48: 90})) is None
    assert report.compare_lengths(Counter({48: 10, 44: 20}), Counter({48: 20, 44: 40})) is None
    d = report.compare_lengths(Counter({48: 30}), Counter({44: 10, 52: 10, 48: 10}))                 # a tie: the shorter one
    assert (d.gain_bp, d.balance_bp) == (44, 44)


def test_clearest_gain_is_measured_against_the_noise_of_its_own_length():
    """A new, otherwise empty length stands out more than a somewhat larger change of a common length."""
    first = Counter({95: 40, 96: 100, 97: 60})
    other = Counter({95: 58, 96: 80, 97: 48, 104: 14})
    d = report.compare_lengths(first, other)
    assert (d.gain_bp, round(d.gain, 9)) == (104, 7) and d.chance_gain < 6           # 95 bp gained 9 points
    # a sample with few reads has the larger chance gains
    many, few = Counter({bp: 40 for bp in range(40, 50)}), Counter({**{bp: 4 for bp in range(40, 49)}, 49: 12})
    more = Counter({bp: 10 * n for bp, n in few.items()})
    assert report.compare_lengths(many, few).chance_gain > 1.5 * report.compare_lengths(many, more).chance_gain


def test_a_large_first_sample_with_stray_lengths_does_not_hide_a_gain():
    """4,000 reads hold many lengths seen once. By chance, one of them lands in the small sample; this must not raise the limit
    for the other lengths."""
    first = Counter({92: 100, 95: 700, 96: 2300, 97: 700, **{bp: 1 for bp in range(20, 60)}})
    other = Counter({91: 6, 92: 25, 95: 13, 96: 43, 97: 13})                                         # 30% are one unit shorter
    d = report.compare_lengths(first, other)
    assert d.gain_bp == 92 and d.gain > 20 and d.chance_gain < 12
    pool = 100 + 25                                                                                  # the limit is below any
    assert d.chance_gain < 100 * (min(pool, 100) / 100 - 25 / 3840)                                  # possible gain


def test_balance_shows_a_change_that_is_spread_over_several_lengths():
    """Two alleles, 88 and 96 bp. The shorter one falls from 50% to 30% of the reads; no length gains much."""
    def sample(n, short):
        return Counter({bp + allele: round(n * share * part) for allele, share in ((88, short), (96, 1 - short))
                        for bp, part in ((-2, .1), (-1, .2), (0, .4), (1, .2), (2, .1))})
    d = report.compare_lengths(sample(200, .5), sample(200, .3))
    assert d.gain <= d.chance_gain and d.balance_bp == 90 and round(d.balance, 9) == -20 and d.chance_balance < 16
    back = report.compare_lengths(sample(200, .3), sample(200, .5))
    assert round(back.balance, 9) == 20 and back.chance_balance == pytest.approx(d.chance_balance, abs=1.5)
    # a few stray lengths far away do not change this
    stray = Counter({30: 1, 41: 1, 187: 1})
    e = report.compare_lengths(sample(200, .5) + stray, sample(200, .3) + Counter({25: 1, 160: 1}))
    assert abs(e.balance) > e.chance_balance and e.balance_bp == 90


@pytest.mark.parametrize("n1, n2", [(150, 90), (60, 400), (4000, 60)])
def test_identical_samples_rarely_exceed_chance(n1, n2):
    rng = np.random.default_rng(1)
    lengths, share = [90, 94, 95, 96, 97, 98, 100], [.005, .075, .2, .5, .14, .07, .01]
    above = 0
    for _ in range(400):
        a, b = (Counter(dict(zip(lengths, map(int, rng.multinomial(n, share))))) for n in (n1, n2))
        above += beyond(report.compare_lengths(+a, +b))
    assert 0.02 <= above / 400 <= 0.08


@pytest.mark.usefixtures("no_figure")
def test_gain_within_and_above_chance(capsys):
    write_fastq(reads(n=56, seed=2) + reads(11, n=4, name="b"), "tumor.fastq")
    c = run()["comparison"].iloc[0]
    printed = capsys.readouterr().out
    assert 0 < c.clearest_gain_points == 6.67 <= c.chance_gain_points < 12
    assert c.notes == "clearest gain is within the range expected by chance"
    assert (f"Clearest gain: 44 bp, 0.0% of the reads of Normal, 6.7% of Tumor (+6.7 points, within the range expected by "
            f"chance: up to {c.chance_gain_points:.1f})") in printed
    assert (f"Balance: 44 bp or shorter, 0.0% of the reads of Normal, 6.7% of Tumor (+6.7 points, within the range expected by "
            f"chance: up to {c.chance_balance_points:.1f})") in printed
    assert "do not show that the samples are the same" in printed
    write_fastq(reads(n=30, seed=2) + reads(11, n=30, name="b"), "tumor.fastq")
    c = run()["comparison"].iloc[0]
    printed = capsys.readouterr().out
    assert c.clearest_gain_points == 50 > c.chance_gain_points and "by chance" not in c.notes
    assert (f"Clearest gain: 44 bp, 0.0% of the reads of Normal, 50.0% of Tumor (+50.0 points; expected by chance: up to "
            f"{c.chance_gain_points:.1f})") in printed
    assert "do not show that the samples are the same" not in printed
    write_fastq(reads(n=60, seed=2), "tumor.fastq")                                # no length has gained
    c = run()["comparison"].iloc[0]
    assert c["clearest_gain_bp":"chance_balance_points"].isna().all() and c.notes == ""
    printed = capsys.readouterr().out
    assert "Clearest gain" not in printed and "Balance" not in printed


@pytest.mark.usefixtures("no_figure")
def test_note_when_only_the_balance_changed(capsys):
    def sample(n10, n11, n12, n13, seed):
        return [r for i, (units, n) in enumerate(((10, n10), (11, n11), (12, n12), (13, n13)))
                for r in reads(units, n=n, seed=seed + i, name=f"{seed}_{units}_")]
    write_fastq(sample(50, 50, 50, 50, 1), "normal.fastq")
    write_fastq(sample(32, 32, 68, 68, 11), "tumor.fastq")
    c = run()["comparison"].iloc[0]
    assert c.clearest_gain_points == 9 <= c.chance_gain_points and (c.balance_bp, c.balance_points) == (44, -18)
    assert c.balance_points < -c.chance_balance_points
    assert c.notes.endswith("clearest gain is within the range expected by chance, but the balance of shorter and longer reads is not")
    printed = capsys.readouterr().out
    assert "Balance: 44 bp or shorter, 50.0% of the reads of Normal, 32.0% of Tumor (-18.0 points; expected by chance" in printed
    assert "do not show that the samples are the same" not in printed


@pytest.mark.usefixtures("no_figure")
def test_note_on_different_read_quality():
    note = "different read quality (Q{} and Q{}): this alone can change the shares of the lengths"
    # the difference that matters is 15 / sqrt(reads): 2 for 56 reads, 1 for 225, 0.5 for 900
    for q, other, n1, n2, noted in ((25, 20, 60, 60, True), (20, 22, 57, 57, True), (22, 20, 55, 55, False), (21, 20, 226, 226, True),
                                    (21, 20, 224, 224, False), (20, 20.5, 901, 901, True), (20, 20.5, 890, 890, False),
                                    (21, 20, 2000, 100, False), (21, 20, 2000, 125, True),
                                    (20.04, 19.96, 30000, 30000, False), (20.05, 19.95, 30000, 30000, True)):
        table = pd.DataFrame([{"sample": s, "result": "used", "tract_bp": 48, "mean_quality": float(v)}
                              for s, v, n in (("Normal", q, n1), ("Tumor", other, n2)) for _ in range(n)])
        design, settings = check_v2_marker(resolve_v2("M1", entry())), resolve_v2("M1", entry()).settings
        notes = report.comparison_table(table, ["Normal", "Tumor"], design, settings).iloc[0].notes
        assert notes == (note.format(*(f"{v:.{2 if n1 == 30000 else 1}f}" for v in (q, other))) if noted else "")


CLOSE = L.right[:5] + L.right[-20:]                                    # the seq2 primer is 5 bases from the repeat


def cut_reads(n, lost, seed, bases=5):
    """Reads without errors that end with the primers; the first ``lost`` of them have lost bases at the seq2 end."""
    out = simulate_reads(L.left, L.tract, CLOSE, n, quality=None, seed=seed, extra=(0, 0), name_prefix=f"{seed}_")
    for r in out[:lost]:
        r.seq, r.qual = (r.seq[:-bases], r.qual[:-bases]) if r.strand == "Forward" else (r.seq[bases:], r.qual[bases:])
    return out


@pytest.mark.usefixtures("no_figure")
def test_note_on_reads_that_a_smaller_anchor_would_measure():
    cfg = entry(reference_seq=L.left + L.tract + CLOSE)
    write_fastq(cut_reads(100, 9, 1), "normal.fastq")
    write_fastq(cut_reads(100, 20, 2), "tumor.fastq")
    for settings, text in (({}, "anchor_len 18"), ({"max_edits": 4}, "anchor_len 18 (without your max_edits)")):
        normal, tumor = run({**cfg, "settings": settings})["samples"].itertuples(index=False)
        assert (normal.dropped_no_right_anchor, tumor.dropped_no_right_anchor) == (9, 20) and normal.notes == ""
        assert tumor.notes == f"20 more reads (20%) could be measured with {text}"
    normal, tumor = run({**cfg, "settings": {"anchor_len": 18}})["samples"].itertuples(index=False)
    assert (normal.measured_reads, tumor.measured_reads) == (100, 100) and tumor.notes == ""


@pytest.mark.usefixtures("no_figure")
def test_no_such_note_when_the_smaller_anchor_would_not_help():
    cfg = entry(reference_seq=L.left + L.tract + CLOSE)
    # primers trimmed off, reads that stop in the repeat, reads of another marker with the same left side
    write_fastq(cut_reads(60, 60, 1, bases=20) + cut_reads(40, 0, 3), "normal.fastq")
    other = random_locus("AAAG", 9, seed=77)
    write_fastq(cut_reads(100, 0, 2) + cut_reads(50, 50, 4, bases=50)
                + simulate_reads(L.left, other.tract, other.right, 100, quality=None, seed=5, name_prefix="other"), "tumor.fastq")
    normal, tumor = run(cfg)["samples"].itertuples(index=False)
    assert (normal.dropped_no_right_anchor, tumor.dropped_no_right_anchor) == (60, 150)
    assert "anchor_len" not in normal.notes + tumor.notes
    # fewer reads than min_reads are no reason for a note
    write_fastq(cut_reads(10, 4, 1), "normal.fastq")
    assert "anchor_len" not in run(cfg)["samples"].iloc[0].notes


@pytest.mark.usefixtures("no_figure")
def test_reads_that_lost_bases_at_both_ends(capsys):
    """Neither anchor is found in them, but the smaller anchor_len measures them."""
    left = L.left[:20] + L.left[-5:]
    cfg = entry(reference_seq=left + L.tract + CLOSE)
    def sample(n, lost, seed):
        out = simulate_reads(left, L.tract, CLOSE, n, quality=None, seed=seed, extra=(0, 0), name_prefix=f"{seed}_")
        for r in out[:lost]:
            r.seq, r.qual = r.seq[5:-5], r.qual[5:-5]
        return out
    write_fastq(sample(100, 0, 1), "normal.fastq")
    write_fastq(sample(100, 40, 2), "tumor.fastq")
    normal, tumor = run(cfg)["samples"].itertuples(index=False)
    assert tumor.dropped_no_anchors == 40 and tumor.notes == "40 more reads (40%) could be measured with anchor_len 18"
    write_fastq(sample(60, 60, 2), "tumor.fastq")                         # one sample without any measured read
    capsys.readouterr()
    assert "60 more reads (100%)" in run(cfg)["samples"].iloc[1].notes
    printed = capsys.readouterr().out
    assert "60 of the reads could be measured with anchor_len 18, because a primer is close" in printed
    assert "another marker" not in printed
    write_fastq(sample(60, 60, 1), "normal.fastq")                        # and no measured read at all
    with pytest.raises(ConfigError, match="120 of the reads could be measured with anchor_len 18"):
        run(cfg)


@pytest.mark.usefixtures("no_figure")
def test_no_note_without_any_reads_to_gain():
    """min_reads can be 0, and a sample can have no measured read at all."""
    write_fastq(cut_reads(30, 0, 1), "normal.fastq")
    write_fastq(cut_reads(30, 30, 2, bases=60), "tumor.fastq")
    normal, tumor = run(entry(reference_seq=L.left + L.tract + CLOSE, settings={"min_reads": 0}))["samples"].itertuples(index=False)
    assert tumor.measured_reads == 0 and "anchor_len" not in normal.notes + tumor.notes


@pytest.mark.usefixtures("no_figure")
def test_the_note_counts_reads_that_the_smaller_anchor_would_lose():
    """18 bases allow 2 differences, 25 bases 3. Reads with 3 changed bases in the inner 18 are measured only with 25."""
    right = CLOSE[:-20] + "GCA" + CLOSE[-20:]                              # 28 bases: room for 25
    cfg = entry(reference_seq=L.left + L.tract + right)
    swap = {"A": "C", "C": "A", "G": "T", "T": "G"}
    def sample(cut, changed, whole, seed):
        out = simulate_reads(L.left, L.tract, right, cut + changed + whole, quality=None, seed=seed, extra=(0, 0),
                             reverse_fraction=0, name_prefix=f"{seed}_")
        for r in out[:cut]:
            r.seq, r.qual = r.seq[:-8], r.qual[:-8]
        for r in out[cut:cut + changed]:
            inner = len(r.seq) - len(right)
            for i in (4, 9, 14):
                r.seq = r.seq[:inner + i] + swap[r.seq[inner + i]] + r.seq[inner + i + 1:]
        return out
    write_fastq(sample(30, 0, 70, 1), "normal.fastq")
    write_fastq(sample(30, 25, 45, 2), "tumor.fastq")
    first = run(cfg)["samples"]
    then = run({**cfg, "settings": {"anchor_len": design_locus("E1", "AAAG", L.seq1, L.seq2, cfg["reference_seq"]).shorter_anchor}})["samples"]
    gained = (then["measured_reads"] - first["measured_reads"]).tolist()
    assert gained[0] == 30 and gained[1] < 10
    assert first["notes"][0].startswith("30 more reads (30%)") and "more reads" not in first["notes"][1]


def test_reads_are_rescued_in_several_processes_too(monkeypatch):
    monkeypatch.setattr(pipeline, "MIN_READS_FOR_PROCESSES", 20)
    monkeypatch.setattr(pipeline, "BATCH", 30)
    m = resolve_v2("E1", entry(reference_seq=L.left + L.tract + CLOSE))
    write_fastq(cut_reads(50, 10, 1), "normal.fastq")
    write_fastq(cut_reads(50, 20, 2), "tumor.fastq")
    one, two = (pipeline._measure_all(m, pipeline._design(m), threads)[1] for threads in (1, 2))
    assert one == two and sum(r.change for r in one) == 30


@pytest.mark.usefixtures("no_figure")
def test_a_gain_exactly_at_its_limit_is_within_chance(capsys):
    """3 of 160 reads: gain and limit are both 1.875 points, and tiny errors of computing must not make them differ."""
    write_fastq(reads(n=160), "normal.fastq")
    write_fastq(reads(n=157, seed=2) + reads(11, n=3, name="b"), "tumor.fastq")
    c = run()["comparison"].iloc[0]
    assert c.clearest_gain_points == c.chance_gain_points and c.notes == "clearest gain is within the range expected by chance"
    assert "points; expected" not in capsys.readouterr().out
    assert report._points(1.87499999996) == report._points(1.875) == report._points(1.87500000004)


def test_printed_numbers_show_why_a_gain_is_above_chance():
    row = types.SimpleNamespace(sample="T", compared_with="N", clearest_gain_bp=92, clearest_gain_percent_first_sample=2.7,
                                clearest_gain_percent=4.9, clearest_gain_points=2.2, chance_gain_points=2.16, balance_bp=93,
                                balance_percent_first_sample=2.7, balance_percent=4.9, balance_points=2.2, chance_balance_points=2.24)
    gain, balance = pipeline._difference_lines(row)
    assert "(+2.20 points; expected by chance: up to 2.16)" in gain
    assert "(+2.2 points, within the range expected by chance: up to 2.2)" in balance


@pytest.mark.usefixtures("no_figure")
def test_low_support_needs_fewer_reads_than_min_reads():
    for n, noted in ((5, False), (4, True)):
        write_fastq(reads(n=n, seed=2), "tumor.fastq")
        assert ("low support" in run()["samples"].iloc[1].notes) == noted


# ---------------------------------------------------------------- the same reads given twice
def test_the_same_reads_in_two_samples():
    Path("copy.fastq").write_bytes(Path("normal.fastq").read_bytes())
    res = cli("run-marker", "E1", write(entry(samples={"Normal": "normal.fastq", "Tumor": "copy.fastq"})))
    assert res.exit_code == 1 and "Traceback" not in res.output and not Path("output").exists()
    for words in ('the samples "Normal" and "Tumor" hold the same reads', '60 of the 60 reads of "Tumor"',
                  'Files of "Normal": normal.fastq.', 'Files of "Tumor": copy.fastq.', "List the right files"):
        assert words in res.output


@pytest.mark.usefixtures("no_figure")
def test_half_of_the_reads_of_one_sample_are_enough_to_stop(capsys):
    normal = reads(n=300)
    write_fastq(normal, "normal.fastq")
    write_fastq(normal[:30] + reads(n=30, seed=8, name="x"), "tumor.fastq")         # half of one sample, a tenth of the other
    with pytest.raises(ConfigError, match='30 of the 300 reads of "Normal" and 30 of the 60 reads of "Tumor"'):
        run()
    write_fastq(normal[:30] + reads(n=31, seed=8, name="x"), "tumor.fastq")
    capsys.readouterr()
    result = run()
    assert '"Normal" and "Tumor" share some reads (same read names and sequences): 30 of the 300 reads' in capsys.readouterr().out
    assert list(result["samples"]["notes"]) == ["reads that are also in Tumor: 30", "reads that are also in Normal: 30"]
    write_fastq(normal[:1] + reads(n=100, seed=8, name="x"), "tumor.fastq")         # less than 1% of either sample
    assert list(run()["samples"]["notes"]) == ["", ""] and "share some reads" not in capsys.readouterr().out
    same_names = reads(n=300, seed=9)                                               # same names, other sequences
    write_fastq(same_names, "tumor.fastq")
    assert [r.name for r in same_names] == [r.name for r in normal] and list(run()["samples"]["notes"]) == ["", ""]


@pytest.mark.usefixtures("no_figure")
def test_reads_that_occur_twice_in_one_sample(capsys):
    twice = reads(n=100, seed=2, name="t")
    write_fastq(twice[:1], "extra.fastq")
    cfg = entry(samples={"Normal": "normal.fastq", "Tumor": ["tumor.fastq", "extra.fastq"]})
    write_fastq(twice[:98], "tumor.fastq")
    result = run(cfg)
    printed = capsys.readouterr().out
    assert 'Repeated reads in "Tumor": 1 of 99.' in printed and 'Files of "Tumor": tumor.fastq, extra.fastq.' in printed
    assert result["samples"].iloc[1].notes == "repeated reads: 1"
    write_fastq(twice, "tumor.fastq")                                               # 1 of 101 reads
    assert run(cfg)["samples"].iloc[1].notes == "" and "Repeated reads" not in capsys.readouterr().out


@pytest.mark.usefixtures("no_figure")
def test_the_same_reads_under_two_ids():
    cfg = grouped({"x.fastq": [("BC1", 12)]}, {"BC1": "Normal", "BC2": "Tumor"})
    Path("y.fastq").write_text(Path("x.fastq").read_text().replace("_BC1", "_BC2"))
    with pytest.raises(ConfigError, match='20 of the 20 reads of "Tumor". Files of "Normal": x.fastq. Files of "Tumor": y.fastq'):
        run({**cfg, "fastq_files": ["x.fastq", "y.fastq"]})
@pytest.mark.usefixtures("no_figure")
def test_every_setting_changes_the_result():
    write_fastq(reads(n=80, quality=14, seed=6), "normal.fastq")
    write_fastq(reads(n=80, quality=22, seed=7, name="t"), "tumor.fastq")
    base = run()["samples"]
    assert base["measured_reads"].min() > 70

    def with_setting(**settings):
        result = run(entry(settings=settings))
        return result["samples"].set_index("sample"), saved(result, "reads"), result

    s, r, _ = with_setting(max_edits=0)
    assert s["measured_reads"].sum() < base["measured_reads"].sum() - 60
    assert set(pd.to_numeric(r.loc[r["result"] == "used", "left_edits"])) == {0}
    s, r, _ = with_setting(min_read_q=18)
    assert s.loc["Normal", "dropped_low_quality"] == 80 and s.loc["Tumor", "dropped_low_quality"] == 0
    s, r, _ = with_setting(max_tract_bp=47)
    assert s["dropped_too_long"].sum() > 80 and pd.to_numeric(r.loc[r["result"] == "used", "tract_bp"]).max() <= 47
    s, *_ = with_setting(min_depth=81)
    assert s["notes"].str.contains("low depth").all() and not base["notes"].str.contains("low depth").any()
    *_, result = with_setting(min_reads=1)
    assert set(result["lengths"]["low_support"]) == {"no"}
    *_, result = with_setting(min_reads=1000)
    assert set(result["lengths"]["low_support"]) == {"yes"} and result["samples"]["notes"].str.contains("low support").all()

    # anchor_len: a read that is cut 20 bases before the repeat still holds a 15-base anchor, but not a 40-base one
    cut = [x for x in reads(n=30) if x.strand == "Forward"]
    for x in cut:
        x.seq = x.seq[x.seq.index("AAAG" * 12) - 20:]
        x.qual = [30] * len(x.seq)
    write_fastq(cut, "tumor.fastq")
    assert with_setting(anchor_len=15)[0].loc["Tumor", "measured_reads"] == len(cut)
    assert with_setting(anchor_len=40)[0].loc["Tumor", "dropped_no_left_anchor"] == len(cut)


# ---------------------------------------------------------------- files and sample names
def test_gz_files_and_several_files_per_sample():
    expected = run()
    lines = Path("tumor.fastq").read_text().splitlines(keepends=True)
    Path("t1.fastq").write_text("".join(lines[:100]))
    with gzip.open("t2.fastq.gz", "wt") as f:
        f.write("".join(lines[100:]))
    Path("zipped_but_not_named_so.fastq").write_bytes(gzip.compress(Path("normal.fastq").read_bytes()))
    result = run(entry(samples={"Normal": "zipped_but_not_named_so.fastq", "Tumor": ["t1.fastq", "t2.fastq.gz"]}))
    for name in ("samples", "lengths", "comparison"):
        pd.testing.assert_frame_equal(result[name], expected[name])


def test_several_processes_give_the_same_tables(monkeypatch):
    write_fastq(reads(n=1100, quality=20), "normal.fastq")
    one = {name: saved(run(), name) for name in TABLES}
    monkeypatch.setattr(pipeline, "MIN_READS_FOR_PROCESSES", 1000)
    two = run(threads=2)
    for name in TABLES:
        pd.testing.assert_frame_equal(saved(two, name), one[name])


@pytest.mark.usefixtures("no_figure")
def test_few_reads_are_measured_in_one_process(monkeypatch):
    def started(*a, **kw):
        raise AssertionError("processes were started")
    monkeypatch.setattr("joblib.Parallel", started)
    assert list(run(threads=4)["samples"]["total_reads"]) == [60, 60]       # 120 reads
    monkeypatch.setattr(pipeline, "MIN_READS_FOR_PROCESSES", 121)
    run(threads=4)
    monkeypatch.setattr(pipeline, "MIN_READS_FOR_PROCESSES", 120)
    with pytest.raises(AssertionError, match="processes were started"):
        run(threads=4)


def grouped(names, group_map, **kw):
    for file, ids in names.items():
        write_fastq([x for i, (sample_id, units) in enumerate(ids) for x in reads(units, n=20, seed=i, name=f"r{i}")
                     if not setattr(x, "name", f"{x.name}_{sample_id}")], file)
    return entry(samples=None, fastq_files=list(names), group_map=group_map, **kw)


def test_group_map(capsys):
    cfg = grouped({"x.fastq": [("BC_2", 12), ("BC_1", 11)], "y.fastq": [("BC_1", 11), ("BC_7", 10)]},
                  {"BC_1": "Tumor", "BC_2": "Normal"})
    result = run(cfg)
    s = result["samples"]
    # the first entry of group_map is the first sample; an ID that is not in group_map keeps its own name
    assert list(zip(s["sample"], s["total_reads"], s["most_common_bp"])) == [("Tumor", 40, 44), ("Normal", 20, 48), ("BC_7", 20, 40)]
    assert list(result["comparison"]["compared_with"]) == ["Tumor", "Tumor"]
    assert 'not in "group_map", kept under their own ID: BC_7' in capsys.readouterr().out


def test_group_map_that_does_not_fit_the_reads():
    cfg = grouped({"x.fastq": [("BC1", 12), ("BC2", 11)]}, {"BC1": "Normal", "bc2": "Tumor"})
    with pytest.raises(ConfigError) as e:
        run(cfg)
    assert "no read has the ID bc2" in str(e.value) and "IDs found in the reads: BC1, BC2" in str(e.value)
    write_fastq(reads(n=110, name="r_BC"), "x.fastq")     # every read has another ID
    with pytest.raises(ConfigError, match='read names do not seem to name the samples.*"samples" instead'):
        run(entry(samples=None, fastq_files=["x.fastq"], group_map={"BC1": "Normal"}))
    assert not Path("output").exists()


def test_group_map_from_a_file():
    grouped({"x.fastq": [("BC1", 12), ("BC2", 11)]}, {})
    Path("map.json").write_text(json.dumps({"BC1": "N", "BC2": "T"}))
    res = cli("run-marker", "E1", write(entry(samples=None, fastq_files=["x.fastq"])), "--group-map", "map.json")
    assert res.exit_code == 0 and "T compared with N: most common length -4 bp" in res.output


# ---------------------------------------------------------------- problems are explained
def test_empty_file_and_low_depth():
    Path("normal.fastq").write_text("")
    write_fastq(reads(n=6), "tumor.fastq")
    result = run()
    assert list(result["samples"]["notes"]) == ["no reads in the files", "low depth (fewer than 50 measured reads)"]
    c = result["comparison"].iloc[0]
    assert pd.isna(c.shift_bp) and c.notes == "no measured reads: Normal; low depth: Tumor"
    assert result["lengths"]["percent_Normal"].isna().all()


@pytest.mark.usefixtures("no_figure")
def test_ties_are_named():
    write_fastq(reads(12, n=30) + reads(11, n=30), "tumor.fastq")
    result = run()
    assert result["samples"].iloc[1].notes == "tie: 44, 48 bp are equally common"
    assert result["comparison"].iloc[0].notes == "tie for the most common length: Tumor"
    write_fastq(reads(12, n=30) + reads(PLUS_ONE, n=30), "tumor.fastq")
    assert run()["samples"].iloc[1].notes == "tie: 48, 49 bp are equally common: the reads do not show which is right"


def test_one_sample_without_measured_reads(capsys):
    other = random_locus("AAAG", 12, seed=98)
    wrong = simulate_reads(other.left, other.tract, other.right, 30, quality=20, seed=1, name_prefix="w")
    write_fastq(wrong, "tumor.fastq")
    Path("empty.fastq").write_text("")
    result = run(entry(samples={"Normal": "normal.fastq", "Tumor": "tumor.fastq", "Third": "empty.fastq"}))
    printed = capsys.readouterr().out
    assert "Tumor: none of its 30 reads could be measured. Main reason (30 reads): the reference sequence was not found" in printed
    assert "belong to this marker" in printed and "No comparison with Normal possible." in printed
    assert "Third: its files hold no reads. Check that they were copied completely" in printed and len(result["files"]) == 8
    run(entry(samples={"Tumor": "tumor.fastq", "Normal": "normal.fastq"}))
    assert "No comparison possible, because the other samples are compared with this one." in capsys.readouterr().out
    run()
    assert "No comparison" in capsys.readouterr().out
    write_fastq(reads(n=50, seed=2), "tumor.fastq")
    run()
    assert "No comparison" not in capsys.readouterr().out


@pytest.mark.usefixtures("no_figure")
def test_earlier_results_of_the_same_day(capsys):
    run()
    assert "are replaced" not in capsys.readouterr().out
    run()
    assert re.search(r"output/E1_v2_\d\d-\d\d-\d\d already holds results of an earlier run from today\. They are replaced",
                     capsys.readouterr().out.replace("\\", "/"))


def test_no_reads_at_all():
    for name in ("normal.fastq", "tumor.fastq"):
        Path(name).write_text("")
    with pytest.raises(ConfigError, match="there are no reads in normal.fastq, tumor.fastq"):
        run()
    assert not Path("output").exists()


def test_reads_of_another_marker():
    other = random_locus("AAAG", 12, seed=98)
    for seed, name in enumerate(("normal.fastq", "tumor.fastq")):
        write_fastq(simulate_reads(other.left, other.tract, other.right, 30, quality=20, seed=seed), name)
    res = cli("run-marker", "E1", write(entry()))
    assert res.exit_code == 1 and "Traceback" not in res.output
    for words in ("none of the 60 reads could be measured", "often reads of another marker", "belong to this marker"):
        assert words in res.output
    out = next(Path("output").glob("E1_v2_*"))                          # the tables still show why
    assert (pd.read_csv(out / "samples_E1.csv")["dropped_no_anchors"] == 30).all() and (out / "lengths_E1.png").exists()


@pytest.mark.parametrize("content", [b"@r1\nACGT\n+\nII", b">r1\nACGT\n", b"\x1f\x8b\x08\x00broken", b"BAM\x01\xff\xfe\x00" * 9])
def test_damaged_files(content):
    good = Path("tumor.fastq").read_bytes()
    Path("tumor.fastq").write_bytes(good + content if content.startswith(b"@") else content)
    res = cli("run-marker", "E1", write(entry()))
    assert res.exit_code == 1 and "Traceback" not in res.output
    assert "tumor.fastq could not be read after" in res.output and not Path("output").exists()


@pytest.mark.parametrize("change, words", [
    ({"seq1": ""}, '"seq1" is blank'),
    ({"motif": "A"}, "engine v1"),
    ({"motif": "ACTG"}, "No repeat of ACTG"),
    ({"seq1": "ACGTTGCAACGGATTACCGT"}, "seq1 primer ACGTTGCAACGGATTACCGT was not found"),
    ({"seq2": random_locus(seed=4, units=12).right[-20:]}, "Both primers point the same way"),
    ({"reference_seq": random_locus(seed=97).reference}, "was not found in the reference"),
    ({"samples": {"Normal": "gone.fastq"}}, "file not found: gone.fastq"),
    ({"settings": {"anchor_length": 30}}, 'Did you mean "anchor_len"?'),
    ({"settings": {"max_edits": 11}}, '"max_edits" is 11. With "anchor_len" 25 it can be at most 8'),
    ({"enabled": False}, "switched off"),
])
def test_wrong_entries_give_one_message(change, words):
    for command in (("run-marker", "E1"), ("run-batch",)):
        res = cli(*command, write({"E1": entry(**change), "E2": entry()}))
        if change == {"enabled": False} and command == ("run-batch",):
            assert res.exit_code == 0 and "E1: skipped" in res.output and list(Path("output").glob("E2_v2_*"))
            continue
        assert res.exit_code == 1 and words in res.output and "Traceback" not in res.output, res.output
        assert not Path("output").exists()


def test_the_same_name_twice():
    text = Path(write(entry())).read_text().replace('"markers": {', '"markers": {"E1": {"engine": "v2"}, ')
    Path("c.json").write_text(text)
    for command in (("run-marker", "E1"), ("run-batch",), ("check",)):
        res = cli(*command, "c.json")
        assert res.exit_code == 1 and 'marker name "E1" appears more than once' in res.output


# ---------------------------------------------------------------- check
def test_check_prints_what_was_found(capsys):
    m = resolve_v2("E1", entry(motif="CTTT", settings={"anchor_len": 17}))
    design = check_v2_marker(m)
    printed = capsys.readouterr().out
    assert design == design_locus("E1", "CTTT", L.seq1, L.seq2, L.reference, anchor_len=17)
    for words in ("CTTT (written AAAG from seq1 to seq2)", "seq1 at bases 1-20", "48 bp (12 units)", "[AAAG]12",
                  design.left_anchor, design.right_anchor, "up to 2 differences", "anchor_len = 17 (marker)", "⚠️"):
        assert words in printed, words
    assert "max_edits" not in printed                                   # it follows from anchor_len
    res = cli("check", write(entry()))
    assert res.exit_code == 0 and "Sample Tumor: tumor.fastq (found)" in res.output and not Path("output").exists()


@pytest.mark.parametrize("turned", [False, True])
def test_check_prints_a_repeat_region_that_can_be_used(turned, capsys):
    reference = "ACGTTGCA" * 3 + L.reference + "TTGACCAT" * 5            # longer than the PCR product
    if turned:
        reference = reference[::-1].translate(str.maketrans("ACGT", "TGCA"))
    design = check_v2_marker(resolve_v2("E1", entry(reference_seq=reference)))
    printed = capsys.readouterr().out
    first, last = (int(x) for x in re.search(r'"repeat_region": \[(\d+), (\d+)\]', printed).groups())
    assert reference[first - 1:last] in (L.tract, "CTTT" * 12) and f"bases {first}-{last} of your reference" in printed
    assert f"bases {design.tract_start + 1}-{design.tract_end} of the PCR product" in printed
    again = check_v2_marker(resolve_v2("E1", entry(reference_seq=reference, repeat_region=[first, last])))
    assert (again.tract_start, again.tract_end) == (design.tract_start, design.tract_end)


def test_check_lists_only_settings_that_differ_from_the_default(capsys):
    default = {"anchor_len": 25, "max_edits": 3, "min_read_q": 0, "min_depth": 50, "min_reads": 5, "max_tract_bp": "auto"}
    check_v2_marker(resolve_v2("E1", entry(settings=default)))
    assert "Settings that differ" not in capsys.readouterr().out
    check_v2_marker(resolve_v2("E1", entry(settings={**default, "max_edits": 4}), {"settings": {"min_depth": 80, "min_reads": 5}}))
    assert "Settings that differ from the default: max_edits = 4 (marker)\n" in capsys.readouterr().out
    check_v2_marker(resolve_v2("E1", entry(), {"settings": {"min_depth": 80, "min_reads": 5}}))
    assert "Settings that differ from the default: min_depth = 80 (file)\n" in capsys.readouterr().out


@pytest.mark.usefixtures("no_figure")
def test_warnings_about_the_reference_can_be_left_out(capsys):
    cfg = entry(settings={"anchor_len": 17})
    run(cfg)
    assert "⚠️" in capsys.readouterr().out
    run(cfg, show_warnings=False)
    assert "⚠️" not in capsys.readouterr().out


# ---------------------------------------------------------------- figure
def test_figure_axis():
    table = pd.DataFrame({"length_bp": [20, 48, 52, 300], "percent_A": [0.5, 99.0, 0.0, 0.5], "percent_B": [0.0, 60, 40, np.nan]})
    lo, hi = _range(table, ["A", "B"], 48, 4)
    assert lo <= 44 and 56 <= hi < 100 and hi - lo >= 40                # rare lengths do not stretch the axis
    assert _range(table.iloc[:0], ["A", "B"], 8, 4)[0] == 0
    assert _ticks(30, 62, 50, 4) == [30, 34, 38, 42, 46, 50, 54, 58, 62]
    ticks = _ticks(0, 400, 50, 4)
    assert len(ticks) <= 12 and 50 in ticks and all((t - 50) % 4 == 0 for t in ticks)


def test_lengths_outside_the_figure_are_counted():
    write_fastq(reads(n=200) + reads(40, n=1, name="long"), "normal.fastq")
    result = run()
    svg = Path(next(f for f in result["files"] if f.endswith(".svg"))).read_text()
    assert "201 of 201 reads measured, 1 of them outside this range" in svg and "low depth" not in svg


def test_unusual_sample_names():
    result = run(entry(samples={"Normal $x_1$ {a}, 100%": "normal.fastq", "T" * 90: "tumor.fastq"}))
    assert list(saved(result, "samples")["sample"]) == ["Normal $x_1$ {a}, 100%", "T" * 90]
    assert f"diff_{'T' * 90}_vs_Normal $x_1$ {{a}}, 100%" in saved(result, "lengths").columns


CHINESE = {"正常": "normal.fastq", "肿瘤": "tumor.fastq"}


def test_names_that_no_font_can_show(monkeypatch, capsys):
    monkeypatch.setattr(plots, "OTHER_FONTS", ())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = run(entry(samples={**CHINESE, "Plain": "third.fastq"})) if write_fastq(reads(n=9, seed=5), "third.fastq") else None
    printed = capsys.readouterr().out
    assert printed.count("The figure cannot show 正常, 肿瘤: no font with these characters was found") == 1
    svg = Path(next(f for f in result["files"] if f.endswith(".svg"))).read_text(encoding="utf-8")
    assert "Sample 1" in svg and "Sample 2" in svg and "Plain" in svg and "Sample 3" not in svg and "正常" not in svg
    assert list(saved(result, "samples")["sample"]) == ["正常", "肿瘤", "Plain"]


def test_names_that_need_another_font(capsys):
    assert plots._font_for("Normal (1), 50% é ß µ") == {}
    font = plots._font_for("正常肿瘤")
    if font is None:
        pytest.skip("no font with Chinese characters on this computer")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = run(entry(samples=CHINESE))
    assert "cannot show" not in capsys.readouterr().out
    assert "正常" in Path(next(f for f in result["files"] if f.endswith(".svg"))).read_text(encoding="utf-8")


def test_long_names_are_cut():
    assert plots._short("x" * 45) == "x" * 45 and plots._short("x" * 46) == "x" * 42 + "..."
    assert plots._short("正" * 22) == "正" * 22 and plots._short("正" * 23) == "正" * 21 + "..."


# ---------------------------------------------------------------- words
def test_every_drop_reason_is_explained():
    assert set(report.REASON_TEXT) == set(report.DROP_REASONS)
    assert [f"dropped_{r}" for r in report.DROP_REASONS] == SAMPLE_COLUMNS[-8:]
    assert report.units_text(96, 4) == "24 units" and report.units_text(70, 4) == "17 units + 2 bp"
    assert report.units_text(5, 4) == "1 unit + 1 bp" and report.units_text(0, 4) == "0 units"
