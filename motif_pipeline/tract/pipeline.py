"""Run or check one engine v2 marker: reads in, tables, figure and run record out."""
from __future__ import annotations

import gzip
import os
import zlib
from collections import Counter
from datetime import datetime
from hashlib import blake2b
from itertools import chain, combinations, islice
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple

from Bio.SeqIO.QualityIO import FastqGeneralIterator

from ..config import ConfigError, V2Marker, V2Settings, default_max_edits
from ..run_info import write_run_parameters
from . import report
from .measure import ReadResult, measure_read
from .plots import plot_lengths
from .reference import LocusDesign, design_locus
from .units import describe_tract

__all__ = ["run_v2_marker", "check_v2_marker"]

BATCH = 500                           # reads handed to a process at a time
MAX_UNNAMED = 100                     # more read IDs than this without a label means the IDs do not name samples
MIN_READS_FOR_PROCESSES = 10000       # with fewer reads, starting more processes takes longer than it saves
MANY_MORE = 0.10                      # share of reads that a smaller anchor_len would add, from which a note is written
SAME_READS_STOP, SAME_READS_WARN = 0.5, 0.01       # share of the reads of a sample that are also in another sample


# ----------------------------------------------------------------------------------------------------------- design
def _design(m: V2Marker) -> LocusDesign:
    # With the default max_edits, a shortened anchor gets its own, smaller number.
    max_edits = None if m.setting_sources.get("max_edits") == "default" else m.settings.max_edits
    return design_locus(m.marker, m.motif, m.seq1, m.seq2, m.reference_seq, m.repeat_region,
                        anchor_len=m.settings.anchor_len, max_edits=max_edits, max_tract_bp=m.settings.max_tract_bp)


def _shorter_design(m: V2Marker, design: LocusDesign) -> Optional[LocusDesign]:
    """The marker with the smaller anchor_len that its warnings suggest, or None if there is no such suggestion."""
    if design.shorter_anchor is None:
        return None
    return design_locus(m.marker, m.motif, m.seq1, m.seq2, m.reference_seq, m.repeat_region, anchor_len=design.shorter_anchor,
                        max_edits=design.shorter_max_edits, max_tract_bp=m.settings.max_tract_bp)


def check_v2_marker(m: V2Marker) -> LocusDesign:
    """Check primers, repeat and anchors of a marker against its reference, and print what was found."""
    design = _design(m)
    k = len(design.motif_used)
    turned = "" if design.motif_used == m.motif else f" (written {design.motif_used} from seq1 to seq2)"
    print(f"  Repeat unit: {m.motif}{turned}")
    print(f"  Primers: seq1 at bases {design.seq1_site[0] + 1}-{design.seq1_site[1]} and seq2 at bases "
          f"{design.seq2_site[0] + 1}-{design.seq2_site[1]} of a PCR product of {len(design.amplicon)} bp")
    first, last = design.ref_region
    print(f"  Repeat in the reference: {design.ref_tract_bp} bp ({report.units_text(design.ref_tract_bp, k)}): "
          f"{design.ref_structure}")
    print(f"  Place of the repeat: bases {first}-{last} of your reference (as an entry: \"repeat_region\": [{first}, {last}]), "
          f"bases {design.tract_start + 1}-{design.tract_end} of the PCR product")
    for side, anchor, edits in (("left ", design.left_anchor, design.max_edits_left),
                                ("right", design.right_anchor, design.max_edits_right)):
        print(f"  Anchor {side}: {anchor} ({len(anchor)} bases, up to {edits} differences allowed)")
    changed = _changed_settings(m)
    if changed:
        print(f"  Settings that differ from the default: {', '.join(changed)}")
    _print_warnings(design)
    return design


def _changed_settings(m: V2Marker) -> List[str]:
    """The settings whose value differs from the default, with the place where they were set."""
    default = V2Settings(max_edits=default_max_edits(m.settings.anchor_len))
    return [f"{name} = {getattr(m.settings, name)} ({source})" for name, source in m.setting_sources.items()
            if getattr(m.settings, name) != getattr(default, name)]


def _print_warnings(design: LocusDesign) -> None:
    for text in design.warnings:
        print(f"  ⚠️  {text}")


# ------------------------------------------------------------------------------------------------------------ reads
def _fastq_reads(path: str) -> Iterator[Tuple[str, str, str]]:
    """(read ID, sequence, quality) of every read. Zipped files are recognised by their content, not their name."""
    done = 0
    try:
        with open(path, "rb") as raw:
            zipped = raw.read(2) == b"\x1f\x8b"
        opener = gzip.open if zipped else open
        with opener(path, "rt", encoding="utf-8-sig") as handle:
            for title, seq, qual in FastqGeneralIterator(handle):
                yield (title.split() or [""])[0], seq, qual
                done += 1
    except FileNotFoundError:
        raise ConfigError(f"FASTQ file not found: {path}") from None
    except (ValueError, OSError, EOFError, zlib.error) as e:           # ValueError includes text that cannot be decoded
        raise ConfigError(f"The FASTQ file {path} could not be read after {done} reads. It may be cut short, damaged or "
                          f"not a FASTQ file; copy it again and retry. ({e})") from e


class _Read(NamedTuple):
    sample: str                       # sample label; in group_map mode the ID in the read name, until the labels are known
    file: str
    read_id: str
    key: bytes                        # the same for two reads with the same name and the same sequence
    result: ReadResult
    units: Optional[dict]             # output of describe_tract; None for a dropped read
    change: int                       # with the smaller anchor_len suggested for this marker: 1 = the read would be measured
                                      # instead of dropped, -1 = dropped instead of measured, 0 = no change


def _all_reads(m: V2Marker) -> Iterator[Tuple[tuple, tuple]]:
    """((sample, file, read ID, key), (sequence, quality)) of every read, in the order of the files."""
    sources = [(label, f) for label, files in m.samples.items() for f in files] or [(None, f) for f in m.fastq_files]
    for label, path in sources:
        for read_id, seq, qual in _fastq_reads(path):
            # The part of the name that stands for the sample is left out: the same read may be there under two sample IDs.
            sample, name = (label, read_id) if label is not None else (_sample_id(read_id), read_id.split("_", 1)[0])
            yield (sample, path, read_id, blake2b(f"{name} {seq}".encode(), digest_size=8).digest()), (seq, qual)


def _measure_batch(batch, design: LocusDesign, shorter: Optional[LocusDesign], settings) -> list:
    out = []
    for seq, qual in batch:
        result = measure_read(seq, qual, design, settings)
        change = 0 if shorter is None else _change(seq, qual, result, shorter, settings)
        out.append((result, describe_tract(result.tract_seq, design.motif_used) if result.ok else None, change))
    return out


def _change(seq: str, qual: str, result: ReadResult, shorter: LocusDesign, settings) -> int:
    """What the smaller anchor_len would change for one read, see _Read. A measured read can only be lost if it has more
    differences than the smaller anchors allow, so that most reads need not be measured twice."""
    if result.ok and result.left_edits <= shorter.max_edits_left and result.right_edits <= shorter.max_edits_right:
        return 0
    return int(measure_read(seq, qual, shorter, settings).ok) - int(result.ok)


def _measure_reads(reads: Iterator[Tuple[tuple, tuple]], design: LocusDesign, shorter: Optional[LocusDesign], settings,
                   threads: int) -> List[_Read]:
    """Measure all reads and keep their order. More than one process is only started when there are enough reads."""
    first = list(islice(reads, MIN_READS_FOR_PROCESSES)) if threads not in (None, 0, 1) else []
    reads = chain(first, reads)
    batches = iter(lambda: list(islice(reads, BATCH)), [])

    def results(batch, measured):
        return [_Read(*about, *found) for (about, _), found in zip(batch, measured)]

    if len(first) < MIN_READS_FOR_PROCESSES:
        return [read for batch in batches for read in
                results(batch, _measure_batch([data for _, data in batch], design, shorter, settings))]

    from joblib import Parallel, delayed
    out: List[_Read] = []
    with Parallel(n_jobs=threads) as pool:
        while True:                   # the files are read here, not inside the pool, so that a damaged file is reported
            group = list(islice(batches, 32))
            if not group:
                return out
            measured = pool(delayed(_measure_batch)([data for _, data in batch], design, shorter, settings)
                            for batch in group)
            for batch, found in zip(group, measured):
                out += results(batch, found)


def _sample_id(read_id: str) -> str:
    """The part of the read ID after the first "_", as in engine v1."""
    return read_id.split("_", 1)[1] if "_" in read_id else read_id


def _labels_from_ids(m: V2Marker, ids: List[str]) -> Dict[str, str]:
    """group_map mode: ID -> sample label for every ID found in the reads. The order of group_map comes first."""
    found = list(dict.fromkeys(ids))
    listed = ", ".join(found[:10]) + (f" and {len(found) - 10} more" if len(found) > 10 else "")
    missing = [i for i in m.group_map if i not in set(found)]
    if missing:
        raise ConfigError(f'{m.marker}: no read has the ID {", ".join(missing)} that is listed in "group_map". The ID is the '
                          f'part of the read name after the first "_". IDs found in the reads: {listed}. '
                          'You can also list the files of each sample under "samples"; then read names do not matter.')
    unnamed = [i for i in found if i not in m.group_map]
    if len(unnamed) > MAX_UNNAMED:
        raise ConfigError(f'{m.marker}: the reads have {len(unnamed)} IDs that are not in "group_map", so the read names do '
                          f"not seem to name the samples. IDs found: {listed}. List the files of each sample under "
                          '"samples" instead: {"Normal": "normal.fastq", "Tumor": "tumor.fastq"}.')
    labels = dict(m.group_map)
    for i in unnamed:
        labels[i] = i if i not in labels.values() else f"{i} (read ID)"
    if unnamed:
        print(f'ℹ️  {m.marker}: not in "group_map", kept under their own ID: {", ".join(unnamed)}.')
    return labels


def _measure_all(m: V2Marker, design: LocusDesign, threads: int) -> Tuple[List[str], List[_Read]]:
    """Measure every read. Returns the sample labels in order, and the reads."""
    found = _measure_reads(_all_reads(m), design, _shorter_design(m, design), m.settings, threads)
    if not found:
        files = [f for group in m.samples.values() for f in group] or m.fastq_files
        raise ConfigError(f"{m.marker}: there are no reads in {', '.join(files)}. Check that the files were copied "
                          "completely and that the right files are listed.")
    if m.samples:
        return list(m.samples), found
    labels = _labels_from_ids(m, [read.sample for read in found])
    return list(labels.values()), [read._replace(sample=labels[read.sample]) for read in found]


def _same_reads(m: V2Marker, labels: List[str], reads: List[_Read]) -> Dict[str, List[str]]:
    """
    Look for reads that were given more than once: same read name and same sequence.

    Stops if half or more of the reads of a sample are also in another sample. Prints a warning for a smaller share, and
    for reads that occur more than once within a sample. Returns notes for the samples table.
    """
    keys: Dict[str, Counter] = {s: Counter() for s in labels}
    files: Dict[str, dict] = {s: {} for s in labels}
    for read in reads:
        keys[read.sample][read.key] += 1
        files[read.sample][read.file] = True
    total = {s: sum(c.values()) for s, c in keys.items()}
    notes: Dict[str, List[str]] = {s: [] for s in labels}
    warnings, same = [], []

    def files_of(*samples):
        return " ".join(f'Files of "{s}": {", ".join(files[s])}.' for s in samples)

    for a, b in combinations(labels, 2):
        # reads of each of the two samples that are also in the other one
        shared = {s: sum(n for key, n in keys[s].items() if key in keys[other]) for s, other in ((a, b), (b, a))}
        share = max((shared[s] / total[s] for s in (a, b) if total[s]), default=0)
        text = " and ".join(f'{shared[s]} of the {total[s]} reads of "{s}"' for s in (a, b))
        if share >= SAME_READS_STOP:
            same.append(f'the samples "{a}" and "{b}" hold the same reads (same read names and sequences): {text}. {files_of(a, b)}')
        elif share >= SAME_READS_WARN:
            warnings.append(f'"{a}" and "{b}" share some reads (same read names and sequences): {text}. Check that no file was '
                            f"copied into the wrong sample. {files_of(a, b)}")
            for s, other in ((a, b), (b, a)):
                notes[s].append(f"reads that are also in {other}: {shared[s]}")
    if same:
        raise ConfigError(f"{m.marker}: " + f"\n{m.marker}: ".join(same) + "\nList the right files for each sample and run again.")
    for s in labels:
        repeated = total[s] - len(keys[s])
        if repeated and repeated >= SAME_READS_WARN * total[s]:
            warnings.append(f'Repeated reads in "{s}": {repeated} of {total[s]}. They have the same name and sequence as another '
                            "read of this sample and are counted again. Check that no file was listed or joined twice. "
                            + files_of(s))
            notes[s].append(f"repeated reads: {repeated}")
    for text in warnings:
        print(f"  ⚠️  {text}")
    return notes


def _more_reads_note(more: int, share: float, shorter_text: str) -> str:
    return f"{more} more reads ({share:.0f}%) could be measured with {shorter_text}"


def _more_reads(labels: List[str], reads: List[_Read], settings) -> Dict[str, Tuple[int, float]]:
    """Samples in which the suggested smaller anchor_len would measure clearly more reads: how many more, and their share of
    all reads that would then be measured, in percent."""
    measured, more = Counter(), Counter()
    for read in reads:
        measured[read.sample] += read.result.ok
        more[read.sample] += read.change
    return {s: (more[s], 100 * more[s] / (measured[s] + more[s])) for s in labels
            if more[s] >= max(1, settings.min_reads) and more[s] >= MANY_MORE * (measured[s] + more[s])}


# -------------------------------------------------------------------------------------------------------------- run
def _output_folder(m: V2Marker, out_root) -> Path:
    folder = Path(out_root) / f"{m.marker}_v2_{datetime.today():%m-%d-%y}"
    if folder.is_dir() and any(folder.iterdir()):
        print(f"ℹ️  {m.marker}: {os.path.normpath(folder)} already holds results of an earlier run from today. They are replaced. "
              "To keep both, use one folder or one marker name per patient.")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _print_results(samples, comparison, k: int) -> None:
    for row in samples.itertuples(index=False):
        text = f"  {row.sample}: {row.measured_reads} of {row.total_reads} reads measured"
        if row.measured_reads:
            text += (f". Most common length {row.most_common_bp} bp ({report.units_text(row.most_common_bp, k)}), "
                     f"{row.most_common_percent:.0f}% of the measured reads")
        print(text + (f". Note: {row.notes}." if row.notes else "."))
    for row in comparison.itertuples(index=False):
        if row.measured_reads and row.measured_reads_first_sample:
            text = (f"  {row.sample} compared with {row.compared_with}: most common length {row.shift_bp:+d} bp, mean length "
                    f"{row.mean_difference_bp:+.1f} bp")
            print(text + ".")
            if row.clearest_gain_points > 0:
                for line in _difference_lines(row):
                    print(f"    {line}")
    within = ((comparison["clearest_gain_points"] <= comparison["chance_gain_points"])
              & (comparison["balance_points"].abs() <= comparison["chance_balance_points"]))
    if within.any():
        print("ℹ️  Differences within the range expected by chance do not show that the samples are the same. With few reads, a "
              "change in a small part of the reads stays below this level. Look at the figure, or sequence more reads.")


def _difference_lines(row) -> List[str]:
    """The clearest gain and the balance of shorter and longer reads of one comparison, in words."""
    def shares(before, now, points, chance):
        within = abs(points) <= chance
        digits = 1 if within or f"{abs(points):.1f}" != f"{chance:.1f}" else 2       # never "+2.2 points; up to 2.2"
        return (f"{before:.1f}% of the reads of {row.compared_with}, {now:.1f}% of {row.sample} ({points:+.{digits}f} points"
                f"{', within the range' if within else ';'} expected by chance: up to {chance:.{digits}f})")

    return [f"Clearest gain: {row.clearest_gain_bp} bp, "
            + shares(row.clearest_gain_percent_first_sample, row.clearest_gain_percent, row.clearest_gain_points,
                     row.chance_gain_points),
            f"Balance: {row.balance_bp} bp or shorter, "
            + shares(row.balance_percent_first_sample, row.balance_percent, row.balance_points, row.chance_balance_points)]


def _why_dropped(dropped: Dict[str, int], more: int, shorter_text: str) -> Tuple[str, str]:
    """The main reason why reads were dropped, with its number of reads, and what to check. ``more`` is the number of them
    that the suggested smaller anchor_len would measure."""
    reason = max(dropped, key=dropped.get)
    if more:
        return (f"Main reason ({dropped[reason]} reads): {report.REASON_TEXT[reason].split(' (')[0]}.",
                f"{more} of the reads could be measured with {shorter_text}, because a primer is close to the repeat and reads "
                "lost a few bases at their ends. Set it for this marker and run again.")
    help_text = {
        "low_quality": "Lower min_read_q, or set it to 0 to keep all reads.",
        "too_long": "Check the reference, or raise max_tract_bp.",
        "multiple_copies": "Check the library: PCR products may have been joined end to end.",
        "no_left_anchor": "Check that the reads were not cut near seq1 (keep the primers in the reads), and check the reference.",
        "no_right_anchor": "Check that the reads were not cut near seq2 (keep the primers in the reads), and check the reference.",
    }.get(reason, "Check that the FASTQ files belong to this marker, and that primers and reference are those of this marker.")
    return f"Main reason ({dropped[reason]} reads): {report.REASON_TEXT[reason]}.", help_text


def _nothing_measured(m: V2Marker, samples, folder: Path, more_reads, shorter_text: str) -> ConfigError:
    reason, help_text = _why_dropped({r: int(samples[f"dropped_{r}"].sum()) for r in report.DROP_REASONS},
                                     sum(more for more, _ in more_reads.values()), shorter_text)
    return ConfigError(f"{m.marker}: none of the {int(samples['total_reads'].sum())} reads could be measured. {reason} "
                       f"{help_text} Every read is listed in {folder}.")


def _warn_unmeasured(samples, more_reads, shorter_text: str) -> None:
    """One warning for every sample without measured reads, while others have some."""
    first = samples["sample"].iloc[0]
    for _, row in samples[samples["measured_reads"] == 0].iterrows():
        if row["total_reads"]:
            reason, help_text = _why_dropped({r: row[f"dropped_{r}"] for r in report.DROP_REASONS},
                                             more_reads.get(row["sample"], (0, 0))[0], shorter_text)
            text = f"none of its {row['total_reads']} reads could be measured. {reason} {help_text}"
        else:
            text = "its files hold no reads. Check that they were copied completely and that the right files are listed."
        result = ("No comparison possible, because the other samples are compared with this one."
                  if row["sample"] == first else f"No comparison with {first} possible.")
        print(f"  ⚠️  {row['sample']}: {text} {result}")


def run_v2_marker(m: V2Marker, *, out_root="./output", threads: int = 1, command: Optional[str] = None,
                  show_warnings: bool = True) -> dict:
    """
    Measure one marker and write its output folder. ``show_warnings=False`` leaves out the warnings about the reference
    and the primers, for callers that have just printed them with check_v2_marker.

    Returns {"out_dir": folder, "samples", "lengths", "comparison": tables, "files": list of the files made}.
    """
    design = _design(m)
    k = len(design.motif_used)
    print(f"🔬 {m.marker} (engine v2): repeat of {design.ref_tract_bp} bp in the reference "
          f"({report.units_text(design.ref_tract_bp, k)}; repeat unit {design.motif_used})")
    if show_warnings:
        _print_warnings(design)

    labels, found = _measure_all(m, design, threads)
    more_notes = _same_reads(m, labels, found)
    more_reads = _more_reads(labels, found, m.settings)
    for label, (more, share) in more_reads.items():
        more_notes[label].append(_more_reads_note(more, share, design.shorter_text))
    reads = report.reads_table([report.read_row(r.read_id, r.sample, r.result, r.units, k) for r in found])
    interruptions = [r.units["interruptions"] if r.units else None for r in found]
    reference = describe_tract(design.ref_tract, design.motif_used)["interruptions"]
    tables = {
        "samples": report.samples_table(reads, [r.result.tract_seq for r in found], labels, design, m.settings, more_notes),
        "lengths": report.lengths_table(reads, labels, design, m.settings),
        "comparison": report.comparison_table(reads, labels, design, m.settings),
        "interruptions": report.interruptions_table(reads, interruptions, labels, design, m.settings, reference),
        "reads": reads,
    }

    files: List[str] = []
    try:
        folder = _output_folder(m, out_root)
        for name, table in tables.items():
            path = folder / f"{name}_{m.marker}.csv"
            table.to_csv(path, index=False, encoding="utf-8")
            files.append(str(path))
        files += plot_lengths(tables["lengths"], tables["samples"], design, m.settings, folder / f"lengths_{m.marker}")
        files.append(write_run_parameters(folder, m, design, command=command))
    except PermissionError as e:
        raise ConfigError(f"{m.marker}: cannot write {e.filename or out_root}. If the file is open in another program such as "
                          "Excel, close it and run again.") from e

    _print_results(tables["samples"], tables["comparison"], k)
    if not tables["samples"]["measured_reads"].sum():
        raise _nothing_measured(m, tables["samples"], folder, more_reads, design.shorter_text)
    _warn_unmeasured(tables["samples"], more_reads, design.shorter_text)
    print("ℹ️  Engine v2 reports lengths only: no genotype and no stable/unstable call. It has only been tested on "
          "synthetic reads.")
    print(f"✅ Finished {m.marker} → {os.path.normpath(folder)}")
    return {"out_dir": str(folder), "samples": tables["samples"], "lengths": tables["lengths"],
            "comparison": tables["comparison"], "files": files}
