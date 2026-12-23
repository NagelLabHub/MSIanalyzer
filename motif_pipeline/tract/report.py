"""Tables of an engine v2 run.

All percentages are percentages of the measured reads of a sample. The tables describe lengths; they hold no genotype and
no stable/unstable call.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .measure import REASONS
from .units import consensus_structure, unit_label

__all__ = ["REASON_TEXT", "DROP_REASONS", "units_text", "read_row", "reads_table", "samples_table", "lengths_table",
           "Differences", "compare_lengths", "comparison_table", "interruptions_table"]

DROP_REASONS = tuple(r for r in REASONS if r != "ok")

# What each drop reason means, in words for the user
REASON_TEXT = {
    "empty": "the read has no bases",
    "low_quality": "the average quality is below min_read_q",
    "no_anchors": "the reference sequence was not found on either side of a repeat (often reads of another marker)",
    "no_left_anchor": "the reference sequence on the seq1 side of the repeat was not found",
    "no_right_anchor": "the reference sequence on the seq2 side of the repeat was not found",
    "wrong_order": "both sides were found, but in an order that does not fit this marker",
    "multiple_copies": "the read holds two or more PCR products joined together",
    "too_long": "the measured length is above max_tract_bp",
}

READ_COLUMNS = ["read_id", "sample", "result", "strand", "tract_bp", "units", "whole_units", "extra_bp", "perfect_units",
                "interrupted_units", "purity", "left_edits", "right_edits", "ambiguous", "mean_quality"]
SAMPLE_COLUMNS = ["sample", "total_reads", "measured_reads", "percent_measured", "most_common_bp", "most_common_units",
                  "most_common_percent", "second_bp", "second_units", "second_percent", "median_bp", "mean_quality",
                  "percent_ambiguous", "structure", "notes"] + [f"dropped_{r}" for r in DROP_REASONS]
COMPARISON_COLUMNS = ["sample", "compared_with", "most_common_bp", "most_common_bp_first_sample", "shift_bp", "shift_units",
                      "mean_bp", "mean_bp_first_sample", "mean_difference_bp", "clearest_gain_bp", "clearest_gain_units",
                      "clearest_gain_percent", "clearest_gain_percent_first_sample", "clearest_gain_points",
                      "chance_gain_points", "balance_bp", "balance_percent", "balance_percent_first_sample",
                      "balance_points", "chance_balance_points", "measured_reads", "measured_reads_first_sample", "notes"]
INTERRUPTION_COLUMNS = ["sample", "unit_position", "type", "sequence", "reads", "percent", "in_reference", "low_support"]

TYPE_TEXT = {"sub": "changed base", "ins": "extra bases", "del": "missing bases"}
CONSENSUS_READS = 2000                # reads used for the consensus of the most common length

# Limits of the notes, set with synthetic reads of the five markers in examples/emast_marker.json
LOW_QUALITY = 18                      # average read quality below which the most common length is often 1 bp off
CLOSE = 2.0                           # two lengths with n1 and n2 reads are close if n1 - n2 < CLOSE * sqrt(n1 + n2)
ALMOST_EQUAL = 0.75                   # close lengths are called "almost equally common" if n2 is at least this share of n1
QUALITY_GAP = 15.0                    # quality differences matter from QUALITY_GAP / sqrt(reads): 2.1 (50 reads), 0.5 (1,000 reads)
MANY_AMBIGUOUS = 70                   # % of ambiguous reads that reads of Q18 or more only reach with a change beside the repeat
SPLITS, CHANCE = 1000, 0.95           # random splits behind the chance_..._points, and the share that stays at or below both

_INTEGERS = {"tract_bp", "whole_units", "extra_bp", "perfect_units", "interrupted_units", "left_edits", "right_edits",
             "most_common_bp", "second_bp", "most_common_bp_first_sample", "shift_bp", "clearest_gain_bp",
             "balance_bp"}


def units_text(bp: int, k: int) -> str:
    """Length in units for a sentence: (96, 4) -> "24 units", (70, 4) -> "17 units + 2 bp"."""
    whole, extra = divmod(int(bp), k)
    return f"{whole} unit{'' if whole == 1 else 's'}" + (f" + {extra} bp" if extra else "")


def _yes(value: bool) -> str:
    return "yes" if value else "no"


def _frame(rows: Sequence[dict], columns: List[str]) -> pd.DataFrame:
    """A table with fixed columns. Whole numbers stay whole numbers, also where some cells are blank."""
    df = pd.DataFrame(list(rows), columns=columns)
    return df.astype({c: "Int64" for c in columns if c in _INTEGERS})


def _percent(part: float, whole: float) -> Optional[float]:
    return round(100 * part / whole, 2) if whole else None


# ------------------------------------------------------------------------------------------------------------- reads
def read_row(read_id: str, sample: str, result, units: Optional[dict], k: int) -> dict:
    """One row of the read table, from a ReadResult and the output of describe_tract (None for a dropped read)."""
    row = {"read_id": read_id, "sample": sample, "result": "used" if result.ok else result.reason, "strand": result.strand,
           "left_edits": result.left_edits, "right_edits": result.right_edits, "ambiguous": None,
           "mean_quality": None if result.mean_q is None else round(result.mean_q, 1)}
    if result.ok:
        row.update(tract_bp=result.tract_bp, units=unit_label(result.tract_bp, k), ambiguous=_yes(result.ambiguous),
                   purity=round(units["purity"], 3),
                   **{c: units[c] for c in ("whole_units", "extra_bp", "perfect_units", "interrupted_units")})
    return row


def reads_table(rows: Sequence[dict]) -> pd.DataFrame:
    return _frame(rows, READ_COLUMNS)


def _measured(reads: pd.DataFrame, sample: str) -> pd.DataFrame:
    return reads[(reads["sample"] == sample) & (reads["result"] == "used")]


def _counts(reads: pd.DataFrame, samples: Sequence[str]) -> Dict[str, Counter]:
    """sample -> how many reads have each length"""
    return {s: Counter(int(v) for v in _measured(reads, s)["tract_bp"]) for s in samples}


def _ranked(counts: Counter) -> List[Tuple[int, int]]:
    """(length, reads), most frequent first; the shorter length comes first on a tie."""
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


# ----------------------------------------------------------------------------------------------------------- samples
def _average_quality(values: pd.Series, digits: int = 1) -> Optional[float]:
    """Average quality of several reads, computed from their error rates."""
    q = values.dropna()
    if q.empty:
        return None
    error = sum(10 ** (-v / 10) for v in q) / len(q)
    return round(-10 * math.log10(error), digits) if error > 0 else None


def _tied(ranked: List[Tuple[int, int]]) -> List[int]:
    """The lengths that share first place, if there is more than one."""
    top = [bp for bp, n in ranked if n == ranked[0][1]]
    return top if len(top) > 1 else []


def _close_lengths(ranked: List[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    """The two most common lengths, the shorter one first, if there are too few reads between them to tell which is the
    most common one. None if the first is clearly ahead."""
    if len(ranked) < 2:
        return None
    (bp1, n1), (bp2, n2) = ranked[:2]
    return (min(bp1, bp2), max(bp1, bp2)) if n1 - n2 < CLOSE * math.sqrt(n1 + n2) else None


def _reliability_notes(ranked: List[Tuple[int, int]], quality: Optional[float], ambiguous: float, k: int) -> List[str]:
    """Reasons why the most common length may not be the right one."""
    notes = []
    low_quality = quality is not None and quality < LOW_QUALITY
    if low_quality:
        notes.append(f"low read quality (Q{quality:.1f}): the most common length may be off by 1 bp or more")
    which = ": the reads do not show which is right"           # for lengths less than one unit apart
    tied, close = _tied(ranked), _close_lengths(ranked)
    if tied:
        notes.append(f"tie: {', '.join(map(str, tied[:5]))}{', ...' if len(tied) > 5 else ''} bp are equally common"
                     + (which if any(b - a < k for a, b in zip(tied, tied[1:])) else ""))
    elif close:
        short, long = close
        if ranked[1][1] < ALMOST_EQUAL * ranked[0][1]:
            notes.append(f"too few reads to tell whether {short} or {long} bp is the most common length")
        else:
            notes.append(f"{short} and {long} bp are almost equally common" + (which if long - short < k else ""))
    if ambiguous >= MANY_AMBIGUOUS and not low_quality:      # poor reads next to a long base run reach this share by themselves
        notes.append("most reads are ambiguous: there may be a 1 bp change right beside the repeat, so the length may be off "
                     "by 1 to 3 bp")
    return notes


def _sample_notes(total: int, counts: Counter, dropped: Counter, quality: Optional[float], ambiguous: Optional[float],
                  k: int, settings) -> List[str]:
    measured = sum(counts.values())
    if not total:
        return ["no reads in the files"]
    if not measured:
        return ["no measured reads"]
    notes = []
    if measured < settings.min_depth:
        notes.append(f"low depth (fewer than {settings.min_depth} measured reads)")
    if 2 * measured < total:
        reason = max(DROP_REASONS, key=lambda r: dropped[r])
        notes.append(f"most reads were dropped, mainly {reason}")
    ranked = _ranked(counts)
    notes += _reliability_notes(ranked, quality, ambiguous, k)
    if ranked[0][1] < settings.min_reads:
        notes.append(f"low support (most common length seen in fewer than {settings.min_reads} reads)")
    return notes


def samples_table(reads: pd.DataFrame, tracts: Sequence[Optional[str]], samples: Sequence[str], design, settings,
                  more_notes: Optional[Dict[str, List[str]]] = None) -> pd.DataFrame:
    """One row per sample. ``tracts`` holds the measured sequence of every row of ``reads`` (None for dropped reads);
    ``more_notes`` holds notes per sample that do not come from the measured lengths."""
    k = len(design.motif_used)
    all_counts = _counts(reads, samples)
    sequences = pd.Series(list(tracts), index=reads.index, dtype=object)
    rows = []
    for sample in samples:
        mine = reads[reads["sample"] == sample]
        used = _measured(reads, sample)
        counts = all_counts[sample]
        dropped = Counter(mine["result"])
        quality = _average_quality(used["mean_quality"])
        ambiguous = _percent((used["ambiguous"] == "yes").sum(), len(used))
        notes = _sample_notes(len(mine), counts, dropped, quality, ambiguous, k, settings) + (more_notes or {}).get(sample, [])
        row = {"sample": sample, "total_reads": len(mine), "measured_reads": len(used),
               "percent_measured": _percent(len(used), len(mine)), "mean_quality": quality, "percent_ambiguous": ambiguous,
               "notes": "; ".join(notes)}
        row.update({f"dropped_{r}": dropped[r] for r in DROP_REASONS})
        ranked = _ranked(counts)
        for name, (bp, n) in zip(("most_common", "second"), ranked):
            row.update({f"{name}_bp": bp, f"{name}_units": unit_label(bp, k), f"{name}_percent": _percent(n, len(used))})
        if ranked:
            same_length = sequences[used.index[used["tract_bp"] == ranked[0][0]]]
            row.update(median_bp=float(used["tract_bp"].median()),
                       structure=consensus_structure(same_length.iloc[:CONSENSUS_READS], design.motif_used)[1])
        rows.append(row)
    return _frame(rows, SAMPLE_COLUMNS)


# ----------------------------------------------------------------------------------------------------------- lengths
def lengths_table(reads: pd.DataFrame, samples: Sequence[str], design, settings) -> pd.DataFrame:
    """One row per measured length, with the reads of every sample next to each other."""
    k = len(design.motif_used)
    counts = _counts(reads, samples)
    forward = {s: Counter(int(v) for v in _measured(reads, s).query("strand == 'Forward'")["tract_bp"]) for s in samples}
    total = {s: sum(counts[s].values()) for s in samples}
    first = samples[0]
    columns = ["length_bp", "units", "diff_from_reference_bp"]
    for s in samples:
        columns += [f"reads_{s}", f"percent_{s}", f"forward_{s}", f"reverse_{s}"]
        columns += [] if s == first else [f"diff_{s}_vs_{first}"]
    rows = []
    for bp in sorted(set().union(*counts.values())):
        row = {"length_bp": bp, "units": unit_label(bp, k), "diff_from_reference_bp": bp - design.ref_tract_bp,
               "low_support": _yes(max(counts[s][bp] for s in samples) < settings.min_reads)}
        share = {s: 100 * counts[s][bp] / total[s] if total[s] else None for s in samples}
        for s in samples:
            row.update({f"reads_{s}": counts[s][bp], f"percent_{s}": None if share[s] is None else round(share[s], 2),
                        f"forward_{s}": forward[s][bp], f"reverse_{s}": counts[s][bp] - forward[s][bp]})
            if s != first and share[s] is not None and share[first] is not None:
                row[f"diff_{s}_vs_{first}"] = round(share[s] - share[first], 2)
        rows.append(row)
    return pd.DataFrame(rows, columns=columns + ["low_support"])


# -------------------------------------------------------------------------------------------------------- comparison
class Differences(NamedTuple):
    """How the lengths of a sample differ from those of the first one. Shares are compared in percentage points."""
    gain_bp: int                      # the length whose share grew most clearly
    gain: float
    chance_gain: float                # gain of this length that chance can give
    balance_bp: int                   # the samples differ most in the share of reads up to this length
    balance: float                    # negative if fewer reads are this short than in the first sample
    chance_balance: float             # difference, in either direction, that chance can give


def _surprise(reads: np.ndarray, pool: np.ndarray, n1: int, n2: int) -> np.ndarray:
    """
    How hard the share of a length in the second sample is to explain by chance: above 0 if it is larger than in the
    first sample, below 0 if it is smaller. ``pool`` is the number of reads with this length in both samples together,
    ``reads`` the number of them in the second sample, which has ``n2`` reads.

    This is the signed root of the likelihood ratio (G test). Unlike a difference divided by its standard error, it also
    holds for rare lengths when one sample has many more reads than the other.
    """
    def part(found, expected):
        return np.where(found > 0, found * np.log(np.where(found > 0, found, 1) / expected), 0.0)

    share, others = pool / (n1 + n2), pool - reads
    g = (part(reads, n2 * share) + part(n2 - reads, n2 * (1 - share))
         + part(others, n1 * share) + part(n1 - others, n1 * (1 - share)))
    return np.sign(reads / n2 - others / n1) * np.sqrt(2 * np.maximum(g, 0))


def _gain_at(limit: float, pool: int, n1: int, n2: int) -> float:
    """The gain of a length, as a share, at which its surprise reaches ``limit``; the largest possible gain if it never does."""
    low, high = pool * n2 / (n1 + n2), float(min(pool, n2))
    if _surprise(np.array(high), pool, n1, n2) > limit:
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (low, middle) if _surprise(np.array(middle), pool, n1, n2) > limit else (middle, high)
    return high / n2 - (pool - high) / n1


def compare_lengths(first: Counter, other: Counter) -> Optional[Differences]:
    """
    Compare the lengths of two samples in two ways. None if every length has the same share in both.

    1. The clearest gain: the length whose share grew most clearly. This finds a new or growing length.
    2. The balance of shorter and longer reads: the length up to which the share of the reads differs most (the
       Kolmogorov-Smirnov distance). This finds a change that is spread over several lengths, for example when one of
       two alleles becomes rarer, and a few stray lengths do not disturb it.

    To see what chance can do, the reads of both samples are mixed and split again at random into two samples of the same
    sizes, 1,000 times. Both limits are set together: in 95 of 100 splits, neither the clearest gain nor the balance goes
    beyond its limit. The same input always gives the same result.
    """
    lengths = sorted(set(first) | set(other))
    pool = np.array([first[bp] + other[bp] for bp in lengths])
    n1, n2 = sum(first.values()), sum(other.values())
    if len(lengths) < 2:
        return None

    def differences(reads: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Surprise of every length, and difference in the share of the reads up to every length."""
        return _surprise(reads, pool, n1, n2), np.cumsum(reads / n2 - (pool - reads) / n1, axis=-1)

    surprise, up_to = differences(np.array([other[bp] for bp in lengths]))
    gained, split = int(np.argmax(surprise.round(9))), int(np.argmax(np.abs(up_to).round(9)))    # the shorter length on a tie
    if round(float(surprise[gained]), 9) <= 0:
        return None
    drawn = np.random.default_rng(1).multivariate_hypergeometric(pool, n2, size=SPLITS)
    by_chance = [d.round(9) for d in differences(drawn)]
    highest = np.array([by_chance[0].max(-1), np.abs(by_chance[1]).max(-1)])
    ordered = np.sort(highest, axis=-1)
    # The same rank for both limits, and the lowest one at which enough splits stay at or below both
    limits = next(ordered[:, i] for i in range(math.ceil(CHANCE * SPLITS) - 1, SPLITS)
                  if (highest <= ordered[:, [i]]).all(axis=0).sum() >= CHANCE * SPLITS)
    n = int(pool[gained])
    gain = other[lengths[gained]] / n2 - first[lengths[gained]] / n1
    return Differences(lengths[gained], 100 * gain, 100 * _gain_at(float(limits[0]), n, n1, n2),
                       lengths[split], 100 * float(up_to[split]), 100 * float(limits[1]))


def _doubts(ranked: List[Tuple[int, int]], quality: Optional[float]) -> List[str]:
    """Short form of the notes on the most common length, for the comparison table."""
    doubts, close = [], _close_lengths(ranked)
    if quality is not None and quality < LOW_QUALITY:
        doubts.append(f"low read quality (Q{quality:.1f})")
    if _tied(ranked):
        doubts.append("tie for the most common length")
    elif close:
        doubts.append(f"most common length uncertain ({close[0]} or {close[1]} bp)")
    return doubts


def _points(value: float) -> float:
    """Percentage points for the table. Computing leaves tiny errors (1.87499999996); without the first rounding, a gain that is
    exactly as large as its limit could be shown as larger."""
    return round(round(value, 6), 2)


def _difference_columns(found: Differences, first: Counter, other: Counter, k: int) -> dict:
    """The columns of the comparison table that come from compare_lengths."""
    def share(counts: Counter, chosen) -> float:
        return _percent(sum(n for bp, n in counts.items() if chosen(bp)), sum(counts.values()))

    def gained(bp):
        return bp == found.gain_bp

    def short(bp):
        return bp <= found.balance_bp

    return {"clearest_gain_bp": found.gain_bp, "clearest_gain_units": unit_label(found.gain_bp, k),
            "clearest_gain_percent": share(other, gained), "clearest_gain_percent_first_sample": share(first, gained),
            "clearest_gain_points": _points(found.gain), "chance_gain_points": _points(found.chance_gain),
            "balance_bp": found.balance_bp, "balance_percent": share(other, short),
            "balance_percent_first_sample": share(first, short),
            "balance_points": _points(found.balance), "chance_balance_points": _points(found.chance_balance)}


def comparison_table(reads: pd.DataFrame, samples: Sequence[str], design, settings) -> pd.DataFrame:
    """Every other sample against the first one. Descriptive only: no test and no call."""
    k = len(design.motif_used)
    counts = _counts(reads, samples)
    values = {s: _measured(reads, s)["mean_quality"] for s in samples}
    quality = {s: _average_quality(values[s], 4) for s in samples}              # with many reads, small differences count
    doubts = {s: _doubts(_ranked(counts[s]), _average_quality(values[s])) for s in samples}
    first, rows = samples[0], []
    n1 = sum(counts[first].values())
    for sample in samples[1:]:
        n2 = sum(counts[sample].values())
        row = {"sample": sample, "compared_with": first, "measured_reads": n2, "measured_reads_first_sample": n1}
        notes = [f"low depth: {s}" if n else f"no measured reads: {s}"
                 for s, n in ((first, n1), (sample, n2)) if n < max(1, settings.min_depth)]
        notes += [f"{doubt}: {s}" for s in (first, sample) for doubt in doubts[s]]
        if n1 and n2:
            top1, top2 = _ranked(counts[first])[0][0], _ranked(counts[sample])[0][0]
            mean1, mean2 = (sum(bp * n for bp, n in counts[s].items()) / total for s, total in ((first, n1), (sample, n2)))
            row.update(most_common_bp=top2, most_common_bp_first_sample=top1, shift_bp=top2 - top1,
                       shift_units=round((top2 - top1) / k, 2), mean_bp=round(mean2, 2), mean_bp_first_sample=round(mean1, 2),
                       mean_difference_bp=round(mean2 - mean1, 2))
            found = compare_lengths(counts[first], counts[sample])
            if found:
                row.update(_difference_columns(found, counts[first], counts[sample], k))
                if row["clearest_gain_points"] <= row["chance_gain_points"]:
                    notes.append("clearest gain is within the range expected by chance"
                                 + (", but the balance of shorter and longer reads is not"
                                    if abs(row["balance_points"]) > row["chance_balance_points"] else ""))
            # The more reads, the smaller the gain by chance, and the smaller the quality difference that exceeds it.
            limit = QUALITY_GAP * math.sqrt((1 / n1 + 1 / n2) / 2)
            if None not in (quality[first], quality[sample]) and abs(quality[first] - quality[sample]) >= limit:
                q1, q2 = (f"Q{quality[s]:.{1 if limit > 0.2 else 2}f}" for s in (first, sample))
                notes.append(f"different read quality ({q1} and {q2}): this alone can change the shares of the lengths")
        rows.append({**row, "notes": "; ".join(notes)})
    return _frame(rows, COMPARISON_COLUMNS)


# ----------------------------------------------------------------------------------------------------- interruptions
def interruptions_table(reads: pd.DataFrame, interruptions: Sequence[Optional[list]], samples: Sequence[str], design,
                        settings, reference: Sequence[dict]) -> pd.DataFrame:
    """Units that differ from the motif, per sample. ``interruptions`` holds the list of every row of ``reads``;
    ``reference`` is the same list for the reference repeat."""
    in_reference = {(x["unit"], x["type"], x["seq"]) for x in reference}
    found: Dict[str, Counter] = {s: Counter() for s in samples}
    for sample, items in zip(reads["sample"], interruptions):
        found[sample].update((x["unit"], x["type"], x["seq"]) for x in items or ())
    rows = []
    for sample in samples:
        n = len(_measured(reads, sample))
        for key, count in sorted(found[sample].items(), key=lambda item: (-item[1], item[0])):
            unit, kind, seq = key
            rows.append({"sample": sample, "unit_position": unit, "type": TYPE_TEXT[kind], "sequence": seq, "reads": count,
                         "percent": _percent(count, n), "in_reference": _yes(key in in_reference),
                         "low_support": _yes(count < settings.min_reads)})
    return _frame(rows, INTERRUPTION_COLUMNS)
