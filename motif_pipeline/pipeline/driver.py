"""
High-level drivers used by CLI & notebooks.

Each marker runs on one of two engines. Engine v1 is the original MSIanalyzer engine and is unchanged; it runs
unless the marker says "engine": "v2". Engine v2 (motif_pipeline.tract) measures EMAST and other repeats.
"""
from __future__ import annotations
import glob, gzip, os, sys, zlib
from pathlib import Path
from typing import List, Optional

import pandas as pd
from Bio.SeqIO.QualityIO import FastqGeneralIterator

from ..config import (
    ConfigError, load_config, split_config, select_marker, is_single_marker, is_note, uses_engine_v2, check_file_entries,
    marker_engine, is_enabled, missing_engine, resolve_v2, unused_entries, shown_path, path_hint, V1_FILE_KEYS,
)
from ..io import process_fastq_parallel, get_output_dir
from ..qc import apply_read_support_filter, filter_valid_reads, map_group_labels
from ..utils.summary import compute_motif_summary, compute_summary_statistics
from ..stats import (
    run_hierarchical_tests, compute_variant_signatures, summarize_variant_signatures, call_genotypes, append_strand_counts_to_summary
)
from ..viz import (
    plot_motif_density, plot_proportion_differences,
    plot_confident_interruptions, plot_variant_signature_summary,
)

DEFAULT_OUTCOME_COLS = ["repeat_units"]
OUTCOMES = ("repeat_units", "repeat_len", "flank1_len", "flank2_len", "amplicon_len")   # what --outcomes can name


class MarkerError(ValueError):
    """A marker gave no result. The message says why and what to do."""


class FastqNotFoundError(FileNotFoundError, MarkerError):
    """A FASTQ file of a marker does not exist."""


# ──────────────────────────────────────────────────────────────────────────────
# FASTQ resolver
# ──────────────────────────────────────────────────────────────────────────────
def _resolve_fastqs(marker: str, cfg: dict) -> list[str]:
    if "fastq_files" in cfg:
        files = cfg["fastq_files"]
        return [files] if isinstance(files, str) else files

    pattern = cfg.get("fastq_glob", f"./fastq/{marker}")
    if os.path.isdir(pattern):
        pattern = os.path.join(pattern, "*.fastq*")
    if "*" not in pattern:
        pattern = os.path.join(pattern, "*.fastq*")

    return sorted(glob.glob(pattern))

# ──────────────────────────────────────────────────────────────────────────────
# Engine v1 guards: a clear message where the run would otherwise stop with a Python error
# ──────────────────────────────────────────────────────────────────────────────
V1_REQUIRED = {
    "seq1": "the first primer", "seq2": "the second primer", "motif": "the repeat unit",
}


def _v1_blank_entries(cfg: dict) -> list[str]:
    return [f'"{key}" ({what}) is blank. Fill it in.'
            for key, what in V1_REQUIRED.items() if not str(cfg.get(key) or "").strip()]


def _missing_files(files) -> list[str]:
    return [str(f) for f in files if isinstance(f, (str, os.PathLike)) and not os.path.exists(f)]


def _check_v1_input(marker: str, cfg: dict, fastq_files, group_mapping: dict) -> None:
    blank = _v1_blank_entries(cfg)
    if blank:
        raise MarkerError(f"{marker}: " + " ".join(blank))
    missing = _missing_files(fastq_files)
    if missing:
        raise FastqNotFoundError(f"{marker}: FASTQ file not found: {', '.join(map(shown_path, missing))} "
                                 f"(looked in {os.getcwd()})." + path_hint("".join(missing)))
    labels = list(group_mapping.values())
    if any(v is None or isinstance(v, (list, dict)) for v in labels):
        raise _label_problem(marker)
    twice = sorted({str(v) for v in labels if labels.count(v) > 1})
    if twice:
        raise MarkerError(f'{marker}: "group_map" gives the label "{twice[0]}" to more than one sample. '
                          "Give every sample its own label.")


def _label_problem(marker: str) -> MarkerError:
    return MarkerError(f'{marker}: every label in "group_map" must be text in quotes, for example "Sample1".')


def _check_labels_and_outcomes(marker: str, reads_df: pd.DataFrame, group_mapping: dict, outcome_cols) -> None:
    """
    Called when there are usable reads: labels and outcome names that would stop the run further on. The label of a
    sample without usable reads does not matter.
    """
    found = set(reads_df["group_id"].dropna())
    text = [isinstance(label, str) for group, label in group_mapping.items() if group in found]
    if any(text) and not all(text):
        raise _label_problem(marker)
    exists = [c for c in outcome_cols if c in reads_df.columns]
    wrong = [c for c in exists if c not in OUTCOMES] or ([] if exists else list(outcome_cols))
    if wrong:
        raise MarkerError(f"{marker}: not a possible outcome (--outcomes): {', '.join(map(str, wrong))}. "
                          f"The possible names are: {', '.join(OUTCOMES)}.")


def _reading_problem(marker: str, error: ValueError) -> MarkerError:
    if isinstance(error, UnicodeDecodeError):
        reason = "a FASTQ file is not plain text. Engine v1 reads unzipped files; unzip .gz files first."
    elif "zero length" in str(error):
        reason = "a FASTQ file has a read without any bases. Remove empty reads from the file and try again."
    else:
        reason = f"a FASTQ file could not be read; it may be cut short or damaged ({error})."
    return MarkerError(f"{marker}: {reason}")


def _no_match_problem(marker: str, reads_df: pd.DataFrame, cfg: dict) -> MarkerError:
    total, matched = len(reads_df), int((reads_df["strand"] != "Unmatched").sum())
    if matched:
        return MarkerError(
            f"{marker}: {matched} of {total} reads contain both primers, but none of them has 3 or more "
            f"{cfg['motif']} units in a row between the primers. Check \"motif\"; write it as it reads from seq1 to seq2.")
    small = any(cfg[k] != str(cfg[k]).upper() for k in ("seq1", "seq2"))
    return MarkerError(
        f"{marker}: none of the {total} reads contains both primers. Check \"seq1\" and \"seq2\" (both written "
        "5' to 3'), and check that the FASTQ files belong to this marker."
        + (" Write the primers in capital letters." if small else ""))


def _whole_numbers_as_float(reads_df: pd.DataFrame, outcome_cols) -> pd.DataFrame:
    """When every read matches, the counts are whole-number columns, which the summary step cannot take."""
    whole = [c for c in outcome_cols if c in reads_df.columns and pd.api.types.is_integer_dtype(reads_df[c])]
    return reads_df.astype({c: float for c in whole}) if whole else reads_df


def _groups_for_tests(marker: str, reads_df: pd.DataFrame, group_mapping: dict) -> dict:
    """Leave out samples without usable reads; the tests cannot run on them."""
    found = set(reads_df["group_id"].dropna())
    present = {g: label for g, label in group_mapping.items() if g in found}
    for g in group_mapping:
        if g not in present:
            print(f"⚠️  {marker}: sample {g} has no usable reads and is left out of the statistical tests.")
    if len(present) < len(group_mapping) and (len(present) < 2 or next(iter(group_mapping)) not in present):
        print(f"⚠️  {marker}: statistical tests skipped; they need reads from the first sample and one other sample.")
        return {}
    return present


def _looks_like_v2(marker: str, cfg: dict) -> str:
    """
    For a marker that names no engine but has entries that only engine v2 reads. Without FASTQ files for engine v1 the
    "engine" entry was probably forgotten: stop. Otherwise engine v1 runs as before, and the text returned says so.
    """
    entries = [f'"{k}"' for k in missing_engine(cfg)]
    if not entries:
        return ""
    if any(str(f or "").strip() for f in _resolve_fastqs(marker, cfg) or []):
        return (f"ℹ️  {marker}: engine v1 runs, because no engine is named. It does not use {', '.join(entries)}. "
                'For engine v2, add "engine": "v2".')
    raise ConfigError(f'Marker "{marker}" looks like an engine v2 marker, because it has {", ".join(entries)}. '
                      'Add "engine": "v2" to it.')


# ──────────────────────────────────────────────────────────────────────────────
# Engine v2
# ──────────────────────────────────────────────────────────────────────────────
def _check_enabled(marker: str, cfg: dict, file_cfg: dict) -> str:
    """Return the engine of the marker, and add the marker name to any problem with "engine" or "enabled"."""
    try:
        if not is_enabled(cfg, file_cfg):
            raise ConfigError('it is switched off ("enabled": false). Change this to true to run it.')
        return marker_engine(cfg)
    except ConfigError as e:
        raise ConfigError(f'Marker "{marker}": {e}') from None


def _check_block(marker: str, cfg) -> None:
    if not isinstance(cfg, dict):
        raise ConfigError(f'Marker "{marker}" must be a block of the form {{"seq1": "...", ...}}. If it is a remark, start '
                          'its name with "_".')


def _prepare_v2(marker, cfg, group_mapping, overrides, file_cfg, config_dir, require_samples=True):
    """Check one engine v2 marker and turn it into a V2Marker."""
    cfg = {k: v for k, v in cfg.items() if k != "_global_defaults_"}
    if group_mapping:
        cfg = {k: v for k, v in cfg.items() if k != "group_mapping"}
        cfg["group_map"] = group_mapping
    outcomes = cfg.pop("outcome_cols", None)
    m = resolve_v2(marker, cfg, file_cfg, overrides, config_dir, require_samples)
    unused = unused_entries(cfg) + (["--outcomes"] if outcomes and list(outcomes) != DEFAULT_OUTCOME_COLS else [])
    if unused:
        print(f"ℹ️  {marker}: not used by engine v2: {', '.join(unused)}.")
    return m


def _run_v2(m, *, tests: bool, threads: int, command: Optional[str], show_warnings: bool = True):
    from ..tract.pipeline import run_v2_marker
    if tests:
        print(f"ℹ️  {m.marker}: statistical tests (--run-tests) and variant signatures are only made by engine v1 and are "
              "skipped.")
    return run_v2_marker(m, out_root="./output", threads=threads, command=command, show_warnings=show_warnings)


def user_errors() -> tuple:
    """Errors whose message is meant for the user. Engine v1 runs do not load the engine v2 code for this."""
    reference = sys.modules.get(__name__.replace("pipeline.driver", "tract.reference"))
    return (ConfigError, MarkerError) + ((reference.DesignError,) if reference else ())


def _with_name(marker: str, error: Exception) -> str:
    text = str(error)
    return text if text.startswith((f'Marker "{marker}"', f"{marker}:")) else f'Marker "{marker}": {text}'


# ──────────────────────────────────────────────────────────────────────────────
# Single marker
# ──────────────────────────────────────────────────────────────────────────────
def run_marker_pipeline(
    marker: str,
    cfg: dict,
    group_mapping: Optional[dict] = None,
    *,
    do_hierarchical_tests: bool = True,
    do_variant_summary: bool = True,
    match_threshold: float = 0.85,
    outcome_cols: Optional[list[str]] = None,
    num_workers: int = 1,
    batch_size: int = 500,
    overrides: Optional[dict] = None,
    file_cfg: Optional[dict] = None,
    config_dir=None,
    command: Optional[str] = None,
):
    """
    Run one marker on the engine named in cfg["engine"] ("v1" when there is no such entry).

    Engine v1 returns the summary table. Engine v2 returns a dictionary with its tables and the output folder.

    The last four arguments are for engine v2 only:
      overrides   settings that win over those in the config, for example {"anchor_len": 30}
      file_cfg    file-level entries of the config (its "settings" are used)
      config_dir  folder of the config file; the reference and FASTQ files are looked for there first
      command     command line to write into run_parameters.json
    """
    cfg = dict(cfg)                     # the caller's dictionary stays as it is
    engine = _check_enabled(marker, cfg, file_cfg or cfg.get("_global_defaults_") or {})
    if engine == "v2":
        m = _prepare_v2(marker, cfg, group_mapping, overrides, file_cfg or cfg.get("_global_defaults_"), config_dir)
        return _run_v2(m, tests=do_hierarchical_tests, threads=num_workers, command=command)
    notice = _looks_like_v2(marker, cfg)
    if overrides:
        raise ConfigError(f"{marker} runs on engine v1, which has no settings to change with --set.")

    # --- inherit global defaults (if a batch runner injected them) ---
    # Anything under cfg["_global_defaults_"] acts as global and is overridden by per-marker keys.
    global_defaults = cfg.pop("_global_defaults_", {}) or {}
    outcome_cols = cfg.pop("outcome_cols", outcome_cols) or DEFAULT_OUTCOME_COLS

    if group_mapping is None:
        group_mapping = cfg.pop("group_map", None) or cfg.pop("group_mapping", None) or {}

    # --- input resolution ---
    fastq_files = _resolve_fastqs(marker, cfg)
    if not fastq_files:
        raise FastqNotFoundError(f"No FASTQs found for marker '{marker}'. List them under \"fastq_files\".")
    _check_v1_input(marker, cfg, fastq_files, group_mapping)
    if num_workers == 0:
        raise MarkerError("The number of threads (--threads) must be 1 or more, or -1 for all cores.")

    seq1, seq2, motif = cfg["seq1"], cfg["seq2"], cfg["motif"]
    if notice:
        print(notice)
    elif "engine" not in cfg and len(motif) >= 4:
        print(f"ℹ️  {marker}: no engine is named, so engine v1 runs as before. Engine v2 was made for repeat units of "
              f"{len(motif)} bases (EMAST); see the README.")
    print(f"🔬 {marker}: {len(fastq_files)} FASTQ(s)")

    try:
        rows = process_fastq_parallel(
            fastq_files, seq1, seq2, motif,
            match_threshold, num_workers=num_workers, batch_size=batch_size
        )
    except ValueError as e:             # includes UnicodeDecodeError
        raise _reading_problem(marker, e) from e
    reads_df = pd.DataFrame(rows)
    if reads_df.empty:
        raise MarkerError(f"{marker}: no reads in {', '.join(map(str, fastq_files))}. The file is empty; check that "
                          "it was copied completely and that the right file is listed.")

    # QC readouts
    print(*compute_summary_statistics(reads_df), sep="\n")
    if "flank1_len" not in reads_df.columns:
        raise _no_match_problem(marker, reads_df, cfg)

    # --- filtering (merge global → marker) ---
    global_filters = (global_defaults.get("filters") or {})
    marker_filters = (cfg.get("filters") or {})
    filt_cfg = {**global_filters, **marker_filters}

    # If you have module defaults in the filter function, we can just pass what exists.
    # If you prefer explicit fallbacks, change 3/5 to your true defaults.
    if filt_cfg:
        reads_df = apply_read_support_filter(
            reads_df,
            min_sup_repeat=int(filt_cfg.get("min_sup_repeat", 3)),
            min_sup_flank=int(filt_cfg.get("min_sup_flank", 5)),
        )
    else:
        reads_df = apply_read_support_filter(reads_df)

    # --- ensure valid reads + group labels BEFORE genotyping ---
    reads_df = filter_valid_reads(reads_df)
    if not group_mapping and not reads_df.empty:
        ids = sorted(reads_df["group_id"].unique())
        raise MarkerError(f'{marker}: there is no "group_map". Add one that gives every sample a label, for example '
                          f'"group_map": {{"{ids[0]}": "Sample1"}}. IDs found in the reads: {", ".join(ids[:10])}'
                          + (f" and {len(ids) - 10} more." if len(ids) > 10 else "."))
    reads_df = _whole_numbers_as_float(reads_df, outcome_cols)
    # map_group_labels typically returns (df, mapping or something); use [0] if that's your API
    reads_df = map_group_labels(reads_df, group_mapping)[0]

    out_dir = get_output_dir(marker)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # --- GENOTYPING (default ON) ---
    # Merge global → marker configs; default enabled unless explicitly disabled.
    global_geno = (global_defaults.get("genotype") or {})
    marker_geno = (cfg.get("genotype") or {})
    geno_cfg = {**global_geno, **marker_geno}
    geno_enabled = bool(geno_cfg.get("enabled", True))

    geno_df = pd.DataFrame()
    if geno_enabled:
        try:
            geno_df = call_genotypes(
                reads_df,
                group_col="group_id",
                repeat_units_col="repeat_units",
                min_support    = int(geno_cfg.get("min_support", 5)),
                sep_min_units  = int(geno_cfg.get("sep_min_units", 1)),
                min_major_frac = float(geno_cfg.get("min_major_frac", 0.60)),
                min_minor_frac = float(geno_cfg.get("min_minor_frac", 0.20)),
            )

            if not geno_df.empty:
                # Add bp columns if motif is present
                if motif:
                    motif_len = len(motif)
                    for col in ("allele1_units", "allele2_units"):
                        bpcol = col.replace("_units", "_bp")
                        geno_df[bpcol] = (geno_df[col] * motif_len).where(geno_df[col].notna())

                # Straglr-like one-liners
                for r in geno_df.itertuples(index=False):
                    print(
                        f"🧬 {marker} :: {r.group_id}\t{r.genotype_str}  "
                        f"[n={r.n_reads}, alleles={r.num_alleles}, conf={r.confidence:.2f}, {r.status}]"
                    )

                # Write compact TSV
                geno_out = f"{out_dir}/genotype_{marker}.tsv"
                keep = [
                    "group_id","n_reads","n_support","num_alleles",
                    "allele1_units","allele1_bp","allele1_support","allele1_fraction",
                    "allele2_units","allele2_bp","allele2_support","allele2_fraction",
                    "genotype_str","model","confidence","status","reason",
                ]
                for k in keep:
                    if k not in geno_df.columns:
                        geno_df[k] = pd.NA
                geno_df[keep].to_csv(geno_out, sep="\t", index=False)
                print(f"💾 Genotypes written → {geno_out}")
        except Exception as e:
            print(f"⚠️  Genotyping skipped for {marker}: {e}")

    if reads_df["group_id"].notna().any():
        _check_labels_and_outcomes(marker, reads_df, group_mapping, outcome_cols)

    # --- summaries & plots ---
    # NOTE: pass the real group_mapping, not None
    summ_df = compute_motif_summary(reads_df, outcome_cols, group_mapping=group_mapping)
    if summ_df.empty or "outcome" not in summ_df.columns:
        print("⚠️  No outcomes detected – stopping early.")
        return

    # -- OPTIONAL: per-strand counts appended to summary tables --
    # Default ON unless explicitly disabled in config.
    summary_cfg = {**(global_defaults.get("summary") or {}), **(cfg.get("summary") or {})}
    strand_counts_enabled = bool(summary_cfg.get("strand_counts", True))

    if strand_counts_enabled:
        try:
            summ_df = append_strand_counts_to_summary(
                summ_df,
                reads_df,
                outcome_cols,
                group_col="group_id",  
                strand_col="strand",
                strand_alias=summary_cfg.get(
                    "strand_alias",
                    {"Forward": "Forward", "Reverted": "Reverted", "Reverse": "Reverse"}
                ),
            )
            print("ℹ️  Strand counts appended to summaries.")
        except Exception as e:
            print(f"⚠️  Skipped strand-count augmentation: {e}")

    for outcome in outcome_cols:
        sub = summ_df[summ_df["outcome"] == outcome]
        if sub.empty:
            continue
        plot_motif_density(sub, group_mapping, outcome, marker, out_dir)

    # hierarchical tests
    test_groups = {}
    if do_hierarchical_tests and len(group_mapping) > 1:
        test_groups = _groups_for_tests(marker, reads_df, group_mapping)
    if test_groups:
        summ_df, other = run_hierarchical_tests(reads_df, test_groups, outcome_cols)
        for outcome in outcome_cols:
            sub = summ_df[summ_df["outcome"] == outcome]
            if not sub.empty:
                plot_proportion_differences(sub, {g: str(label) for g, label in test_groups.items()}, outcome, marker,
                                            out_dir)
        other.to_csv(f"{out_dir}/hierarchical_tests_{marker}.csv", index=False)

    # save csv per outcome (+ attach genotype strings to repeat_units summary)
    for outcome in outcome_cols:
        sub = summ_df[summ_df["outcome"] == outcome].copy()
        if sub.empty:
            continue
        if outcome == "repeat_units" and not geno_df.empty:
            for gid, gstr in geno_df[["group_id", "genotype_str"]].itertuples(index=False):
                sub[f"genotype_{gid}"] = gstr
        sub.to_csv(f"{out_dir}/summary_{marker}_{outcome}.csv", index=False)

    # save reads table (Feather → Parquet fallback)
    feather = f"{out_dir}/reads_{marker}.feather"
    try:
        reads_df.drop(columns=["sequence", "quality"], errors="ignore").to_feather(feather)
    except ImportError:
        pq = feather.replace(".feather", ".parquet")
        reads_df.drop(columns=["sequence", "quality"], errors="ignore").to_parquet(pq)
        print("⚠️  pyarrow missing – wrote Parquet:", pq)

    # variant-signature plots
    if do_variant_summary:
        reads_df = compute_variant_signatures(reads_df)
        plot_confident_interruptions(reads_df, group_mapping, output_dir=out_dir)
        sig_sum, dm = summarize_variant_signatures(reads_df, "group_id", strict=False)
        plot_variant_signature_summary(sig_sum, group_mapping, output_dir=out_dir)
        sig_sum.to_csv(f"{out_dir}/variant_signatures_{marker}.csv")
        dm.to_csv(f"{out_dir}/variant_signatures_dm_stats_{marker}.csv")
    else:
        print("ℹ️  Skipping variant signature summary.")
    print(f"✅ Finished {marker} → {out_dir}")
    return summ_df


# ──────────────────────────────────────────────────────────────────────────────
# Batch runner
# ──────────────────────────────────────────────────────────────────────────────
def run_batch_pipeline(
    manifest: Path,
    *,
    skip_tests: bool = False,
    skip_variant_summary: bool = False,
    global_threads: int = 1,
    overrides: Optional[dict] = None,
    command: Optional[str] = None,
):
    """
    Run every marker of a config file, each on its own engine.

    When the file has engine v2 markers, all entries are checked before anything runs. A marker that gives no result
    does not stop the others; it is named again at the end.
    """
    data = load_config(manifest)
    if is_single_marker(data) and "markers" not in data:
        raise ConfigError(f'{manifest} holds one marker without a name. Write it as {{"markers": {{"NAME": {{...}}}}}}, '
                          "or use: msianalyzer run-marker NAME CONFIG")
    markers, file_cfg = split_config(data)      # file-level entries act as defaults for every marker
    ignored = [] if "markers" in data else [k for k in V1_FILE_KEYS if k in data]
    if ignored:
        print(f'⚠️  Not used: {", ".join(ignored)}. File-level entries need the layout {{"markers": {{...}}, ...}}.')

    jobs, problems, off = [], [], 0
    check_first = uses_engine_v2(data)
    try:
        check_file_entries(data)
    except ConfigError as e:
        problems.append(str(e))
    for marker, cfg in markers.items():
        if is_note(marker, cfg, data):
            print(f'ℹ️  {marker}: skipped, because its name starts with "_".')
            continue
        v2 = error = None
        try:
            _check_block(marker, cfg)
            if not is_enabled(cfg, file_cfg):
                print(f'ℹ️  {marker}: skipped, because it is switched off ("enabled": false).')
                off += 1
                continue
            if _check_enabled(marker, cfg, file_cfg) == "v2":
                v2 = _prepare_v2(marker, cfg, None, overrides, file_cfg, Path(manifest).parent)
                from ..tract.pipeline import check_v2_marker
                print(f"Checking {marker}")
                check_v2_marker(v2)
            else:
                _looks_like_v2(marker, cfg)
        except user_errors() as e:
            error = e
            problems.append(_with_name(marker, e))
        jobs.append((marker, cfg, v2, error))
    if check_first and problems:
        raise ConfigError("Nothing was run. Correct this first:\n" + "\n".join(problems))
    if not jobs:
        print("Nothing was run: " + ('all markers are switched off. Change "enabled" to true.' if off
                                     else "the file has no markers."))
        return
    if overrides and not check_first:
        raise ConfigError("--set changes engine v2 settings, but this run has no engine v2 marker.")

    failed = {}
    for marker, cfg, v2, error in jobs:
        try:
            if error is not None:               # an entry that cannot run, in a file with engine v1 markers only
                raise error
            if v2 is not None:
                _run_v2(v2, tests=not skip_tests, threads=global_threads, command=command, show_warnings=False)
                continue
            cfg = {"_global_defaults_": file_cfg, **cfg}
            gmap = cfg.pop("group_mapping", None) or cfg.pop("group_map", None)
            run_marker_pipeline(
                marker,
                cfg,
                gmap,
                do_hierarchical_tests=not skip_tests,
                do_variant_summary=not skip_variant_summary,
                match_threshold=file_cfg.get("match_threshold", 0.85),
                num_workers=global_threads,
            )
        except Exception as e:
            # Any other error of an engine v1 marker ends the run, as it always did. Only in a file that also has engine v2
            # markers, the other markers still run.
            if not (isinstance(e, user_errors()) or (check_first and v2 is None and len(jobs) > 1)):
                raise
            failed[marker] = e
            if len(jobs) > 1:
                print(f"❌ {_with_name(marker, e)}")
    if failed and len(jobs) == 1:
        raise next(iter(failed.values()))
    if failed:
        raise MarkerError(f"{len(failed)} of {len(jobs)} markers gave no result: {', '.join(failed)}. The reasons are "
                          "printed above. The other markers are finished.")


# ──────────────────────────────────────────────────────────────────────────────
# Check a config without running it
# ──────────────────────────────────────────────────────────────────────────────
def _file_problem(path: str, engine: str) -> str:
    """Read the first read of a FASTQ file. Returns what is wrong with the file, or ""."""
    if not os.path.exists(path):
        return f"FASTQ file not found: {shown_path(path)}." + path_hint(path)
    try:
        with open(path, "rb") as raw:
            zipped = raw.read(2) == b"\x1f\x8b"
        if zipped and engine == "v1":
            return f"The file {path} is zipped. Engine v1 reads unzipped files; unzip it first."
        with (gzip.open if zipped else open)(path, "rt", encoding="utf-8-sig" if engine == "v2" else None) as handle:
            if next(FastqGeneralIterator(handle), None) is None:
                return f"The file {path} is empty. Check that it was copied completely."
    except PermissionError:
        return f"The file {path} cannot be opened. Check that you are allowed to read it."
    except (ValueError, OSError, EOFError, zlib.error):     # ValueError includes text that cannot be decoded
        return (f"The file {path} is not a FASTQ file, or it is damaged. A FASTQ file starts with \"@\" and has a line with "
                "the quality of every read.")
    return ""


def _print_files(samples, engine: str) -> list[str]:
    """Print each sample with its files; return what is wrong with them."""
    problems = []
    for label, files in samples:
        wrong = {f: text for f in files if (text := _file_problem(f, engine))}
        problems += wrong.values()
        if len(files) > 5 and not wrong:
            print(f"  {label}: {len(files)} files, all found")
            continue
        print(f"  {label}: " + ", ".join(
            f"{shown_path(f)} ({'found' if f not in wrong else 'CANNOT BE USED' if os.path.exists(f) else 'NOT FOUND'})"
            for f in files))
    return problems


def _check_v1(marker: str, cfg: dict) -> list[str]:
    notice = _looks_like_v2(marker, cfg)
    print("  Engine: v1 (the original MSI engine; it uses no reference)")
    if notice:
        print(f"  {notice}")
    problems = _v1_blank_entries(cfg)
    for key, what in V1_REQUIRED.items():
        print(f"  {key} ({what}): {cfg.get(key) or '-'}")
    files = [str(f) for f in _resolve_fastqs(marker, cfg)]
    if not files:
        problems.append("No FASTQ files found.")
    problems += _print_files([("FASTQ files", files)] if files else [], "v1")
    if not (cfg.get("group_map") or cfg.get("group_mapping")):
        problems.append('There is no "group_map".')
    return problems


def _check_v2(marker: str, cfg: dict, file_cfg: dict, config_dir) -> tuple[list[str], bool]:
    """Returns (problems, whether samples are listed)."""
    print("  Engine: v2")
    m = _prepare_v2(marker, cfg, None, None, file_cfg, config_dir, require_samples=False)
    from ..tract.pipeline import check_v2_marker
    check_v2_marker(m)
    listed = [(f"Sample {label}", files) for label, files in m.samples.items()]
    if m.fastq_files:
        listed.append(("FASTQ files", m.fastq_files))
    return _print_files(listed, "v2"), bool(listed)


def check_config(config) -> List[str]:
    """
    Check every marker of a config file without running anything, and print what was found.
    Returns the names of the markers with a problem, and "top of the file" when the entries outside the markers have one.
    """
    data = load_config(config)
    unnamed = is_single_marker(data) and "markers" not in data
    if unnamed:
        cfg, file_cfg = select_marker(data, Path(config).stem)
        markers = {Path(config).stem: cfg}
    else:
        markers, file_cfg = split_config(data)

    top, bad, unfinished, checked, off = [], [], [], 0, 0
    if not markers:
        print("\n❌ The file has no markers.")
        top.append("top of the file")
    try:
        check_file_entries(data)
    except ConfigError as e:
        print(f"\n❌ {e}")
        top.append("top of the file")
    for marker, cfg in markers.items():
        print(f"\n{marker}")
        if not unnamed and is_note(marker, cfg, data):
            print('  Skipped, because its name starts with "_".')
            continue
        listed = True
        try:
            _check_block(marker, cfg)
            if not is_enabled(cfg, file_cfg):
                print('  Switched off ("enabled": false), so it is not checked.')
                off += 1
                continue
            if marker_engine(cfg) == "v1":
                problems = _check_v1(marker, cfg)
            else:
                problems, listed = _check_v2(marker, cfg, file_cfg, Path(config).parent)
        except user_errors() as e:
            problems = [str(e).replace("\n", "\n  ")]
        checked += 1
        for text in problems:
            print(f"  ❌ {text}")
        if problems:
            bad.append(marker)
        elif not listed:
            unfinished.append(marker)
            print("  ℹ️  The marker is fine, but no samples are listed yet.")
        else:
            print("  ✅ Ready")
    print(f"\n{checked} marker(s) checked, {off} switched off, {len(bad)} with a problem"
          + (f": {', '.join(bad)}." if bad else ".")
          + (f" Without samples: {', '.join(unfinished)}." if unfinished else "")
          + (" The top of the file needs a correction." if top else ""))
    return top + bad
