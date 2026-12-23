"""
Engine v1 must keep giving the results of the original code (commit 7038161).

The expected tables are in tests/data/v1_reference; make_reference.py in that folder says how they were made.
"""
import ast
import csv
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(__file__).resolve().parent / "data" / "v1_reference"
sys.path.insert(0, str(REFERENCE))
import make_reference as mr  # noqa: E402

MANIFEST = json.loads((REFERENCE / "manifest.json").read_text(encoding="utf-8"))
RUNS = MANIFEST["runs"]
CACHE: dict = {}                       # bootstraps with identical input are computed once for all tests

FROZEN = {
    "motif_pipeline/core/analysis.py": "2ee7350dfc66edb0dde7d9796b82a0dcf27d1748a8ccdfded7d33478ffef2467",
    "motif_pipeline/io/fastq.py": "19a53c57b908ee398bc5b5c70741d88a4a94c37806d5871f219ab2d697ca126c",
    "motif_pipeline/stats/signatures.py": "0af846d75b5638dba66a88e52f93de61436a68d8dddd6fd89526a2decab1b064",
    "motif_pipeline/viz/plots.py": "791b7f0c3cab9885870bce723a4b077b811ea51a17a6392d7ca37a79a043a57f",
}


# ---------------------------------------------------------------- comparing tables
def same_cell(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        x, y = ast.literal_eval(a), ast.literal_eval(b)          # numbers, or pairs such as "(0.048, 0.133)"
        x, y = (x if isinstance(x, tuple) else (x,)), (y if isinstance(y, tuple) else (y,))
        return len(x) == len(y) and all(math.isclose(p, q, rel_tol=1e-6, abs_tol=1e-9) for p, q in zip(x, y))
    except (ValueError, SyntaxError, TypeError):
        return False


# pandas 3 stores text in a new way, and the reads of a sample then come in another order. The simulated 95% interval of
# the bootstrap depends on this order (the original code gives the same shifted numbers). Nothing else does.
PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3 or bool(pd.options.future.infer_string)


def same_interval(a: str, b: str) -> bool:
    """Both ends of two simulated intervals agree within 5% of the width of the interval."""
    x, y = ast.literal_eval(a), ast.literal_eval(b)
    return all(abs(p - q) <= 0.05 * (y[1] - y[0]) for p, q in zip(x, y))


def assert_same_table(made: Path, expected: Path):
    sep = "\t" if made.suffix == ".tsv" else ","
    with open(made, newline="", encoding="utf-8") as f, open(expected, newline="", encoding="utf-8") as g:
        a, b = list(csv.reader(f, delimiter=sep)), list(csv.reader(g, delimiter=sep))
    assert a[0] == b[0], f"{made.name}: the columns changed"
    assert len(a) == len(b), f"{made.name}: {len(a)} lines, expected {len(b)}"
    simulated = a[0].index("CI95") if PANDAS_3 and "CI95" in a[0] else None
    for i, (x, y) in enumerate(zip(a, b)):
        same = [same_cell(p, q) or (j == simulated and same_interval(p, q)) for j, (p, q) in enumerate(zip(x, y))]
        assert len(x) == len(y) and all(same), f"{made.name}, line {i + 1}: {x} expected {y}"


def assert_marker_tables(folder: Path, marker: str, mode: str, signatures=True):
    made = mr.output_folder(folder, marker)
    for name, ref in mr.table_names(marker, mode).items():
        if signatures or not name.startswith("variant_signatures"):
            assert_same_table(made / name, REFERENCE / ref)


def assert_reads_table(folder: Path, marker: str, config: dict):
    """The saved per-read table: same reads, same values, same columns."""
    made = pd.read_feather(mr.output_folder(folder, marker) / f"reads_{marker}.feather")
    assert list(made.columns) == RUNS[f"run-marker {marker} plain"]["read_table_columns"]
    ref = pd.read_csv(REFERENCE / f"reads_{marker}.csv.gz", keep_default_na=False)
    ref = ref[ref["used"]].set_index("id")
    assert len(made) == len(ref) and set(made["id"]) == set(ref.index)
    labels = config["group_map"]
    assert list(dict.fromkeys(made["group_id"])) == list(labels)          # samples in the order of group_map
    assert list(made["group_label"]) == [labels[g] for g in made["group_id"]]
    ref = ref.loc[made["id"]]
    for col in ("group_id", "strand", "read_class"):
        assert list(made[col]) == list(ref[col])
    for col in ("repeat_units", "repeat_len", "flank1_len", "flank2_len", "amplicon_len"):
        assert list(made[col].astype(float)) == list(ref[col].astype(float))
    assert [[dict(x) for x in row] for row in made["interruptions"]] == [json.loads(x) for x in ref["interruptions"]]
    assert made[["flank_len_valid", "repeat_valid", "amplicon_len_valid"]].all(axis=None)


# ---------------------------------------------------------------- running
@pytest.fixture
def work(tmp_path):
    """An empty folder with a copy of the example data, so nothing is written into the repository."""
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    yield tmp_path
    plt.close("all")


@pytest.fixture
def quick_figures(monkeypatch):
    """Save empty figure files. Only tables are compared, and test_run_marker[plain] draws every figure in full."""
    monkeypatch.setattr(Figure, "savefig", lambda self, path, **kw: Path(path).touch())
    monkeypatch.setattr(Figure, "tight_layout", lambda self, **kw: None)
    monkeypatch.setattr("motif_pipeline.viz.plots.adjust_text", lambda *a, **kw: None)


@pytest.fixture(scope="module")
def config():
    return json.loads((ROOT / mr.CONFIG).read_text(encoding="utf-8"))["markers"]


def assert_same_end(res, run: dict):
    """The run ended like the saved one: complete, or with the same kind of error."""
    assert res.exit_code == run["exit_code"], res.output
    if run["stopped_by"]:
        assert type(res.exception).__name__ == run["stopped_by"].split(":")[0]


@pytest.mark.parametrize("marker", mr.MARKERS)
def test_every_read_gives_the_same_values(work, config, marker):
    with mr.working_in(work):
        made = mr.read_table(config[marker])
    ref = pd.read_csv(REFERENCE / f"reads_{marker}.csv.gz", keep_default_na=False)
    assert len(made) == len(ref) == 1000
    assert list(made.columns) == mr.READ_COLUMNS
    made = pd.read_csv(pd.io.common.StringIO(made.to_csv(index=False)), keep_default_na=False)
    pd.testing.assert_frame_equal(made, ref[mr.READ_COLUMNS])


@pytest.mark.parametrize("mode", mr.MODES)
@pytest.mark.parametrize("marker", mr.MARKERS)
def test_run_marker(work, config, marker, mode, request):
    if mode == "tests":
        request.getfixturevalue("quick_figures")
    res = mr.run_command(["run-marker", marker, mr.CONFIG, *mr.MODES[mode]], work, CACHE)
    run = RUNS[f"run-marker {marker} {mode}"]
    assert_same_end(res, run)
    assert sorted(p.name for p in mr.output_folder(work, marker).iterdir()) == sorted(run["files"])
    assert mr.printed_lines(res.output) == run["printed"]
    assert_marker_tables(work, marker, mode, signatures=not run["stopped_by"])
    assert_reads_table(work, marker, config[marker])


@pytest.mark.parametrize("mode", mr.MODES)
def test_run_batch(work, config, mode, quick_figures):
    """The example file with the default options, up to the same place as the saved run."""
    res = mr.run_command(["run-batch", mr.CONFIG, *mr.MODES[mode]], work, CACHE)
    run = RUNS[f"run-batch full {mode}"]
    assert_same_end(res, run)
    assert mr.printed_lines(res.output) == run["printed"]
    assert sorted(p.name for p in (work / "output").iterdir()) == sorted(mr.output_folder(work, m).name for m in run["files"])
    for marker, files in run["files"].items():
        assert sorted(p.name for p in mr.output_folder(work, marker).iterdir()) == sorted(files)
        assert_marker_tables(work, marker, mode, signatures=f"variant_signatures_{marker}.csv" in files)
        assert_reads_table(work, marker, config[marker])


def test_run_batch_without_signatures(work, quick_figures, mode="plain"):
    """All markers of the example file."""
    res = mr.run_command(["run-batch", mr.CONFIG, *mr.MODES[mode], "--skip-variant-summary"], work, CACHE)
    run = RUNS[f"run-batch no signatures {mode}"]
    assert res.exit_code == run["exit_code"] == 0
    assert mr.printed_lines(res.output) == run["printed"]
    for marker in mr.MARKERS:
        assert sorted(p.name for p in mr.output_folder(work, marker).iterdir()) == run["files"][marker]
        assert_marker_tables(work, marker, mode, signatures=False)


# ---------------------------------------------------------------- frozen files and unused entries
@pytest.mark.parametrize("name", FROZEN)
def test_frozen_files(name):
    text = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == FROZEN[name], (
        f"{name} was edited. Engine v1 must stay as published; put new code somewhere else.")
    assert MANIFEST["original_sha256"][name] == FROZEN[name]


def test_example_config_is_unchanged():
    data = json.loads((ROOT / mr.CONFIG).read_text(encoding="utf-8"))
    assert list(data["markers"]) == list(mr.MARKERS)
    assert not any("engine" in cfg for cfg in data["markers"].values())
    assert {k: v for k, v in data.items() if k != "markers"} == {"min_similarity": 0.85, "anchor_units": 3}


def test_unused_entries_still_change_nothing(work, quick_figures):
    """"min_similarity", "anchor_units" and "max_subs" in the config are not read by engine v1."""
    data = json.loads((ROOT / mr.CONFIG).read_text(encoding="utf-8"))
    odd = {"min_similarity": 0.1, "anchor_units": 9, "max_subs": 3}
    data["markers"] = {m: {**data["markers"][m], **odd} for m in ("BAT26", "D5S346")}
    data.update(odd, settings={"anchor_len": 40})
    (work / "odd.json").write_text(json.dumps(data))
    res = mr.run_command(["run-batch", "odd.json", "--skip-variant-summary"], work, CACHE)
    assert res.exit_code == 0, res.output
    for marker in data["markers"]:
        assert_marker_tables(work, marker, "plain", signatures=False)
