"""
Make the reference results that protect engine v1.

The files next to this script were made with the original MSIanalyzer code, commit 7038161, before any
work on version 2.0. The tests in tests/test_v1_reference.py run today's code on the same example data and
compare the tables with these files. Do not remake them with newer code: that would remove the protection.

How they were made (ORIGINAL = a folder that holds commit 7038161, for example from
"git worktree add ORIGINAL 7038161"):

    PYTHONPATH=ORIGINAL python tests/data/v1_reference/make_reference.py ORIGINAL OUTPUT_FOLDER

What is stored
  reads_<marker>.csv.gz        one row per read of the example FASTQ files: what engine v1 found in the read,
                               and whether the read was used for the tables. "seq_check" is a short checksum of
                               the two flanks and the repeat.
  <table>_<marker>.csv / .tsv  the output tables exactly as engine v1 wrote them. "summary_tests_..." is the
                               summary table of a run with --run-tests.
  AAAG_reads.fastq.gz          made-up reads of an AAAG repeat (two samples, see aaag_reads()), with the genotype and
                               summary tables that engine v1 gives for them.
  manifest.json                commit, checksums of the original source files, seed, package versions, and for
                               each run the files made, the exit code and the printed lines.

The simulated p-values use an unseeded random generator in the software. Here, and in the tests, the generator
is given a fixed seed so that the numbers can be compared.

BAT26 has no interruptions to draw in the example data, and the run of the original code ends there without variant-
signature tables. For BAT26 those two tables were made by calling the original functions
compute_variant_signatures() and summarize_variant_signatures() directly.

The tests also use the helper functions in this file, so the reference and the comparison are made the same way.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COMMIT = "7038161"
SEED = 7038161
MARKERS = ("BAT25", "BAT26", "D2S123", "D5S346", "D17S250")
CONFIG = "examples/example_marker.json"
MODES = {"plain": [], "tests": ["--run-tests"]}
READ_COLUMNS = ["id", "group_id", "valid", "strand", "repeat_units", "repeat_len", "flank1_len", "flank2_len",
                "amplicon_len", "read_class", "interruptions", "seq_check"]


# ---------------------------------------------------------------- helpers shared with the tests
def table_names(marker: str, mode: str) -> dict:
    """Output file name -> name of the reference file it is compared with."""
    summary = "summary_tests" if mode == "tests" else "summary"
    names = {
        f"genotype_{marker}.tsv": f"genotype_{marker}.tsv",
        f"summary_{marker}_repeat_units.csv": f"{summary}_{marker}.csv",
        f"variant_signatures_{marker}.csv": f"variant_signatures_{marker}.csv",
        f"variant_signatures_dm_stats_{marker}.csv": f"variant_signatures_dm_stats_{marker}.csv",
    }
    if mode == "tests":
        names[f"hierarchical_tests_{marker}.csv"] = f"hierarchical_tests_{marker}.csv"
    return names


@contextlib.contextmanager
def fixed_seed(cache=None):
    """Seed the unseeded generator behind the simulated p-values. `cache` keeps finished bootstraps of equal input."""
    from motif_pipeline.stats import hierarchical as h
    old_rng, old_boot = h.default_rng, h._cluster_boot_diff

    def seeded(seed=None):
        return np.random.default_rng(SEED if seed is None else seed)

    def boot(wt_df, ko_df, col, stat=np.mean, n_boot=10_000, seed=42):
        key = (tuple(wt_df[col]), tuple(ko_df[col]), stat.__name__, n_boot, seed)
        if key not in cache:
            cache[key] = old_boot(wt_df, ko_df, col, stat, n_boot, seed)
        return dict(cache[key])

    h.default_rng = seeded
    if cache is not None:
        h._cluster_boot_diff = boot
    try:
        yield
    finally:
        h.default_rng, h._cluster_boot_diff = old_rng, old_boot


@contextlib.contextmanager
def working_in(folder):
    old = os.getcwd()
    os.chdir(folder)
    try:
        yield Path(folder)
    finally:
        os.chdir(old)


def run_command(args, folder, cache=None):
    """Run one msianalyzer command inside `folder` with a fixed seed. Returns the result object of the test runner."""
    from typer.testing import CliRunner
    from motif_pipeline.pipeline.cli import app
    with working_in(folder), fixed_seed(cache):
        return CliRunner().invoke(app, [str(a) for a in args])


def output_folder(folder, marker: str) -> Path:
    found = sorted(Path(folder, "output").glob(f"{marker}_[0-9][0-9]-[0-9][0-9]-[0-9][0-9]"))
    assert len(found) == 1, f"expected one output folder for {marker}, found {found}"
    return found[0]


def printed_lines(text: str) -> list:
    """Printed lines without the run date, the pandas tables and the progress lines of the plot-label package."""
    keep = []
    for line in text.splitlines():
        line = re.sub(r"_\d\d-\d\d-\d\d(?=/|$)", "_<DATE>", line.rstrip())
        if line and not re.match(r"\d+ \[", line) and (line[0] == "[" or not line.isascii()):
            keep.append(line)
    return keep


def _as_text(value) -> str:
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def read_table(marker_cfg: dict) -> pd.DataFrame:
    """What engine v1 finds in every read of one marker."""
    from motif_pipeline.io import process_fastq_parallel
    df = pd.DataFrame(process_fastq_parallel(marker_cfg["fastq_files"], marker_cfg["seq1"], marker_cfg["seq2"],
                                             marker_cfg["motif"], 0.85, num_workers=1))
    df["seq_check"] = [
        hashlib.sha256("|".join(map(_as_text, s)).encode()).hexdigest()[:10] if v else ""
        for v, *s in df[["valid", "seq_flank1", "seq_repeat", "seq_flank2"]].itertuples(index=False)]
    df["interruptions"] = [json.dumps(x) if isinstance(x, list) else "" for x in df["interruptions"]]
    return df[READ_COLUMNS]


AAAG_CONFIG = {"seq1": "GACCTTGCAGTCATCGTAGC", "seq2": "CTGAGCATTCGGACTAACGT", "motif": "AAAG",
               "group_map": {"N1": "Normal", "T1": "Tumor"}, "fastq_files": ["AAAG_reads.fastq"]}


def aaag_reads() -> str:
    """FASTQ text: 80 reads each of a sample with 12 units and a sample with 12 or 9 units, 1.5% errors, both strands."""
    rng = random.Random(SEED)
    turn = str.maketrans("ACGT", "TGCA")
    out = []
    for i in range(160):
        sample = "N1" if i < 80 else "T1"
        units = 9 if sample == "T1" and i % 2 else 12
        clean = ("GACCTTGCAGTCATCGTAGC" + "TTGACCATGC" + "AAAG" * units + "CTGTCCAATG"
                 + "CTGAGCATTCGGACTAACGT"[::-1].translate(turn))
        read = ""
        for base in clean:
            x = rng.random()
            read += "" if x < 0.005 else base + rng.choice("ACGT") if x < 0.01 else rng.choice("ACGT") if x < 0.015 else base
        if rng.random() < 0.5:
            read = read[::-1].translate(turn)
        out.append(f"@{i}_{sample}\n{read}\n+\n{'5' * len(read)}\n")
    return "".join(out)


# ---------------------------------------------------------------- making the reference
def main(original: str, out: str) -> None:
    import motif_pipeline
    from motif_pipeline.stats import compute_variant_signatures, summarize_variant_signatures

    original, out = Path(original).resolve(), Path(out).resolve()
    package = Path(motif_pipeline.__file__).resolve().parent
    if package.parent != original:
        sys.exit(f"Python uses {package}, not the original code in {original}. Set PYTHONPATH.")
    out.mkdir(parents=True, exist_ok=True)

    work = out / "_work"
    if work.exists():
        sys.exit(f"{work} already exists; move it away first.")
    config = json.loads((original / CONFIG).read_text())["markers"]
    manifest = {
        "commit": COMMIT, "seed": SEED,
        "made_with": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
        "original_sha256": {str(p.relative_to(original)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(package.rglob("*.py")) if p.name != "_version.py"},
        "runs": {},
    }

    for mode, extra in MODES.items():
        cache: dict = {}
        for marker in MARKERS:
            folder = work / mode / marker
            shutil.copytree(original / "examples", folder / "examples")
            res = run_command(["run-marker", marker, CONFIG, *extra], folder, cache)
            made = output_folder(folder, marker)
            manifest["runs"][f"run-marker {marker} {mode}"] = {
                "exit_code": res.exit_code,
                "stopped_by": "" if res.exit_code == 0 else f"{type(res.exception).__name__}: {res.exception}",
                "files": sorted(p.name for p in made.iterdir()),
                "printed": printed_lines(res.output),
            }
            for name, ref in table_names(marker, mode).items():
                if (made / name).exists():
                    text = (made / name).read_text()
                    if (out / ref).exists():
                        assert (out / ref).read_text() == text, f"{ref} differs between runs"
                    (out / ref).write_text(text)

            if mode == "plain":
                with working_in(folder):
                    reads = read_table(config[marker])
                used = pd.read_feather(made / f"reads_{marker}.feather")
                assert reads["id"].is_unique
                reads["used"] = reads["id"].isin(set(used["id"]))
                assert reads["used"].sum() == len(used)
                manifest["runs"][f"run-marker {marker} {mode}"]["read_table_columns"] = list(used.columns)
                data = reads.to_csv(index=False).encode()
                (out / f"reads_{marker}.csv.gz").write_bytes(gzip.compress(data, 9, mtime=0))
                if not (made / f"variant_signatures_{marker}.csv").exists():
                    used["interruptions"] = [list(x) for x in used["interruptions"]]
                    sig, dm = summarize_variant_signatures(compute_variant_signatures(used), "group_id", strict=False)
                    sig.to_csv(out / f"variant_signatures_{marker}.csv")
                    dm.to_csv(out / f"variant_signatures_dm_stats_{marker}.csv")

        # run-batch stops at BAT26 when signatures are on, so the full batch is run without them
        for name, args in {"full": extra, "no signatures": [*extra, "--skip-variant-summary"]}.items():
            folder = work / mode / f"batch_{name.replace(' ', '_')}"
            shutil.copytree(original / "examples", folder / "examples")
            res = run_command(["run-batch", CONFIG, *args], folder, cache)
            made = {m: sorted(p.name for p in output_folder(folder, m).iterdir())
                    for m in MARKERS if list((folder / "output").glob(f"{m}_*"))}
            manifest["runs"][f"run-batch {name} {mode}"] = {
                "exit_code": res.exit_code,
                "stopped_by": "" if res.exit_code == 0 else f"{type(res.exception).__name__}: {res.exception}",
                "files": made, "printed": printed_lines(res.output),
            }
            for marker in made:
                for file, ref in table_names(marker, mode).items():
                    path = output_folder(folder, marker) / file
                    if path.exists():
                        assert path.read_text() == (out / ref).read_text(), f"run-batch and run-marker differ: {ref}"

    # an AAAG repeat: the original code runs it like any other marker
    folder = work / "AAAG"
    folder.mkdir()
    (folder / "AAAG_reads.fastq").write_text(aaag_reads())
    (out / "AAAG_reads.fastq.gz").write_bytes(gzip.compress(aaag_reads().encode(), 9, mtime=0))
    (folder / "config.json").write_text(json.dumps({"markers": {"AAAG": AAAG_CONFIG}}))
    res = run_command(["run-marker", "AAAG", "config.json", "--skip-variant-summary"], folder)
    assert res.exit_code == 0, res.exception
    manifest["runs"]["run-marker AAAG plain"] = {"exit_code": 0, "printed": printed_lines(res.output)}
    for name, ref in list(table_names("AAAG", "plain").items())[:2]:
        shutil.copy(output_folder(folder, "AAAG") / name, out / ref)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.rmtree(work)
    print(f"Reference written to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
