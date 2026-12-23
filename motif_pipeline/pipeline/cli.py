"""
Typer CLI wrappers for Motif-Pipeline.
"""
from __future__ import annotations
import contextlib
import pathlib
import shlex
import sys
from typing import List, Optional

import typer

from .driver import run_marker_pipeline, run_batch_pipeline, check_config, user_errors, OUTCOMES
from ..config import check_file_entries, load_config, parse_overrides, select_marker
from ..viz.pileup import pileup_run_pipeline, plot_indel_profile

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def _clean_errors():
    """Print problems that the user can correct as one message, without Python details, and exit with code 1."""
    try:
        yield
    except Exception as e:
        if not isinstance(e, user_errors()):
            raise
        sys.stdout.flush()                      # keep the message below the lines it refers to
        typer.secho(f"❌ {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)


def _command_line(*parts) -> str:
    """The command as text, for run_parameters.json. Options that engine v2 does not use are not listed."""
    return "msianalyzer " + shlex.join(str(p) for p in parts)


def _set_options(items) -> list:
    return [part for item in items or [] for part in ("--set", item)]


SET_OPTION = typer.Option(
    None, "--set", metavar="NAME=VALUE",
    help="Change an engine v2 setting for this run, for example --set anchor_len=30. Can be given several times.",
)


# ──────────────────────────────────────────────────────────────────────────────
# Typer app
# ──────────────────────────────────────────────────────────────────────────────
class _App(typer.Typer):
    """The command line app. A sign that the terminal or the output file cannot hold is printed as "?"."""

    def __call__(self, *args, **kwargs):
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="replace")
        return super().__call__(*args, **kwargs)


app = _App(add_completion=False, help="Motif-Pipeline CLI")

# ------------------------------------------------------------------ run-marker
@app.command("run-marker")
def run_marker(
    marker: str,
    config: pathlib.Path,
    group_map: Optional[pathlib.Path] = typer.Option(
        None,
        help="JSON mapping sample-prefix → group label "
        "(overrides any mapping inside CONFIG).",
    ),
    outcomes: str = typer.Option(
        "repeat_units",
        "--outcomes",
        help=f"Comma-separated outcomes. Possible names: {', '.join(OUTCOMES)}",
    ),
    skip_tests: bool = typer.Option(
        True, "--skip-tests/--run-tests", help="Skip hierarchical tests"
    ),
    skip_variant_summary: bool = typer.Option(
        False, "--skip-variant-summary", help="Skip variant-signature summary/plots"
    ),
    threads: int = typer.Option(1, "--threads", help="CPU cores (default 1)"),
    set_: Optional[List[str]] = SET_OPTION,
):
    """Process one marker."""
    with _clean_errors():
        data = load_config(config)
        cfg, file_cfg = select_marker(data, marker)
        check_file_entries(data)
        cfg = {**cfg, "outcome_cols": [c.strip() for c in outcomes.split(",") if c.strip()]}
        gmap = load_config(group_map, labels=True) if group_map else None

        run_marker_pipeline(
            marker, cfg, gmap,
            do_hierarchical_tests=not skip_tests,
            do_variant_summary=not skip_variant_summary,
            num_workers=threads,
            overrides=parse_overrides(set_),
            file_cfg=file_cfg,
            config_dir=config.parent,
            command=_command_line("run-marker", marker, config, *(("--group-map", group_map) if group_map else ()),
                                  *_set_options(set_), *(("--threads", threads) if threads != 1 else ())),
        )

# ------------------------------------------------------------------ run-batch
@app.command("run-batch")
def run_batch(
    manifest: pathlib.Path,
    skip_tests: bool = typer.Option(
        True, "--skip-tests/--run-tests", help="Skip hierarchical tests"
    ),
    skip_variant_summary: bool = typer.Option(
        False, "--skip-variant-summary", help="Skip variant-signature summary/plots"
    ),
    threads: int = typer.Option(1, "--threads", help="CPU cores per marker"),
    set_: Optional[List[str]] = SET_OPTION,
):
    """Run every marker in a manifest JSON (see README for schema)."""
    with _clean_errors():
        run_batch_pipeline(
            manifest, skip_tests=skip_tests, skip_variant_summary=skip_variant_summary, global_threads=threads,
            overrides=parse_overrides(set_),
            command=_command_line("run-batch", manifest, *_set_options(set_),
                                  *(("--threads", threads) if threads != 1 else ())),
        )

# ------------------------------------------------------------------ check
@app.command("check")
def check(config: pathlib.Path):
    """Check a config file without running it: engine, primers, repeat, anchors and FASTQ files of every marker."""
    with _clean_errors():
        if check_config(config):
            raise typer.Exit(1)

# ------------------------------------------------------------------ pile-up
@app.command("pileup")
def pileup(
    fastq_dir: pathlib.Path,
    reference: pathlib.Path,
    region: Optional[str] = typer.Option(
        None, help="chr:start-end. If omitted, the whole contig is plotted."),
    threads: int = typer.Option(1, "--threads"),
):
    """Align FASTQs → BAM and plot indel spectrum."""
    bam = pileup_run_pipeline(fastq_dir, reference, threads=threads)
    out_png = bam.with_suffix(".png")           # e.g. pileup_tmp/aln.sorted.png

    if region:
        chrom, coords = region.split(":")
        start, end = map(int, coords.split("-"))
        plot_indel_profile(
            bam, reference, chrom, start, end,
            save_path=out_png)
    else:
        plot_indel_profile(
            bam, reference,
            save_path=out_png)

    typer.echo("Done – figure saved → {}".format(out_png))


if __name__ == "__main__":
    app()
