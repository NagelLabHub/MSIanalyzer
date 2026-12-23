"""Check a marker against its reference sequence and work out what engine v2 needs to measure it."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, FrozenSet, List, NamedTuple, Optional, Tuple

import numpy as np

from ..config import MAX_ANCHOR, MAX_MOTIF, MIN_ANCHOR, MIN_MOTIF, default_max_edits, highest_max_edits
from .measure import _set_first, make_aligner, reverse_complement
from .units import describe_tract, tract_structure, unit_label

__all__ = ["DesignError", "LocusDesign", "design_locus"]

MIN_UNITS = 3                         # shortest repeat that is looked for
MIN_NEARBY_UNITS = 2                  # shortest further run that is measured together with it ...
MIN_NEARBY_BP = 6                     # ... (3 units for 2-base motifs: ACAC turns up by chance next to 1 repeat in 12)
MAX_GAP_UNITS = 3                     # ... if it lies this close
SHORT_ANCHOR = 18                     # with fewer bases, clearly more broken reads were measured in simulations
MIN_PRIMER = 10
MIN_PRIMER_PART = 15                  # shortest 3' part of a primer that is recognised when the whole primer is not found
MAX_PRIMER_MISMATCHES = 2
OTHER_UNIT_SHARE = 0.5                # another unit is named if it explains at least half of a repeat_region ...
OTHER_UNIT_GAIN = 0.25                # ... and this much more of it than the motif
LONG_RUN = 6                          # a run of identical bases next to the repeat that deserves a warning
SPARE_ENDS = 8                        # bases that a read may lose at an end of the PCR product without losing the anchor
FEW_SPARE = 5                         # with so few bases or fewer to spare, an anchor lies at the very end
OUTSIDE_RUN = 12                      # bases an anchor should have outside a long run beside the repeat


class DesignError(ValueError):
    """The marker cannot be measured as described. The message says what to change."""


@dataclass(frozen=True)
class LocusDesign:
    """A checked marker. Everything reads from the seq1 primer to the seq2 primer."""
    marker: str
    motif: str                        # as the user wrote it
    motif_used: str                   # unit as it reads from seq1 to seq2 (strand and phase resolved)
    amplicon: str                     # reference from the seq1 primer to the seq2 primer, seq1 first
    seq1_site: Tuple[int, int]        # 0-based half-open in amplicon
    seq2_site: Tuple[int, int]
    tract_start: int                  # 0-based half-open in amplicon
    tract_end: int
    ref_region: Tuple[int, int]       # the same repeat as 1-based inclusive positions in the reference as the user gave it
    ref_tract: str
    ref_tract_bp: int
    ref_structure: str                # e.g. "[AAAG]8 CTGT [AAAG]6"
    left_anchor: str                  # reference bases touching the repeat
    right_anchor: str
    left_unit: str                    # first / last len(motif) bases of the reference repeat
    right_unit: str
    max_tract_bp: int
    max_edits_left: int
    max_edits_right: int
    warnings: Tuple[str, ...] = ()
    shorter_anchor: Optional[int] = None      # an anchor_len that keeps more reads, if an anchor lies at the very end of the
                                              # PCR product and a smaller one is safe
    shorter_text: str = ""                    # the same as advice for the user
    shorter_max_edits: Optional[int] = None   # the max_edits that goes with it (None: the default)


# ------------------------------------------------------------------------------------------------------------ inputs
def _clean_motif(motif) -> str:
    text = "".join(str(motif or "").split()).upper().replace("U", "T")
    if not text:
        raise DesignError("The motif is empty. Write the repeat unit, for example AAAG.")
    if set(text) - set("ACGT"):
        raise DesignError(f"The motif {text} contains letters other than A, C, G and T.")
    if len(set(text)) == 1:
        raise DesignError(f"The motif {text} is a run of a single base. Engine v2 measures repeat units of {MIN_MOTIF} to "
                          f"{MAX_MOTIF} bases. Use engine v1 for this marker (remove its \"engine\" entry or set it to "
                          "\"v1\").")
    if len(text) > MAX_MOTIF:
        raise DesignError(f"The motif {text} has {len(text)} bases. Engine v2 measures repeat units of {MIN_MOTIF} to "
                          f"{MAX_MOTIF} bases.")
    for size in range(1, len(text)):
        if len(text) % size == 0 and text == text[:size] * (len(text) // size):
            raise DesignError(f"The motif {text} is {text[:size]} written {len(text) // size} times. "
                              f"Use {text[:size]} as the motif.")
    return text


def _clean_primer(primer, name: str) -> str:
    text = "".join(str(primer or "").split()).upper().replace("U", "T")
    if not text:
        raise DesignError(f"The {name} primer is empty. Write its sequence 5'-3'.")
    if set(text) - set("ACGT"):
        raise DesignError(f"The {name} primer {text} contains letters other than A, C, G and T.")
    if len(text) < MIN_PRIMER:
        raise DesignError(f"The {name} primer {text} has only {len(text)} bases. Check that it is complete "
                          f"(at least {MIN_PRIMER} bases are needed to find it in the reference).")
    return text


def _clean_reference(reference_seq) -> str:
    text = "".join(str(reference_seq or "").split()).upper().replace("U", "T")
    if not text:
        raise DesignError("The reference sequence is empty.")
    if text.startswith(">"):
        raise DesignError("The reference sequence still has its FASTA title line. Give only the bases, or use "
                          "\"reference\" with the path of the FASTA file.")
    odd = sorted(set(text) - set("ACGTRYSWKMBDHVN"))
    if odd:
        raise DesignError(f"The reference sequence contains characters that are not bases: {' '.join(odd)}")
    return "".join(b if b in "ACGT" else "N" for b in text)


# ----------------------------------------------------------------------------------------------------------- primers
class _Site(NamedTuple):
    start: int                        # 0-based in the reference as given
    forward: bool                     # the primer reads along the reference as given
    mismatches: int


def _primer_sites(reference: str, primer: str) -> List[_Site]:
    """Best places of a primer, on both strands, with at most MAX_PRIMER_MISMATCHES changed bases."""
    size = len(primer)
    if len(reference) < size:
        return []
    ref = np.frombuffer(reference.encode(), dtype=np.uint8)
    windows = np.lib.stride_tricks.sliding_window_view(ref, size)
    sites = []
    for forward, text in ((True, primer), (False, reverse_complement(primer))):
        mismatches = (windows != np.frombuffer(text.encode(), dtype=np.uint8)).sum(axis=1)
        sites += [_Site(int(i), forward, int(mismatches[i]))
                  for i in np.flatnonzero(mismatches <= MAX_PRIMER_MISMATCHES)]
    fewest = min((s.mismatches for s in sites), default=0)
    return [s for s in sites if s.mismatches == fewest]


def _primer_not_found(reference: str, primer: str, name: str) -> str:
    """What to tell the user. A primer ordered with a tail or barcode still has its 3' part in the reference."""
    for size in range(len(primer) - 1, MIN_PRIMER_PART - 1, -1):
        part = primer[-size:]
        if part in reference or reverse_complement(part) in reference:
            return (f"The {name} primer {primer} was not found in the reference, but its last {size} bases were. The primer "
                    f"seems to carry a tail or barcode at its 5' end. Write only the part that binds the DNA: {part}")
    return (f"The {name} primer {primer} was not found in the reference (up to {MAX_PRIMER_MISMATCHES} changed bases are "
            "allowed). Check the primer, and that the reference covers the whole PCR product including both primers. If the "
            "primer was ordered with a tail or barcode at its 5' end, leave that part out.")


def _orient(reference: str, seq1: str, seq2: str, warnings: List[str]) -> Tuple[str, int, int, bool]:
    """Find both primers. Returns (reference read from seq1 to seq2, start of the seq1 site, end of the seq2 site,
    whether the reference had to be turned around)."""
    problems, picked = [], []
    for name, primer in (("seq1", seq1), ("seq2", seq2)):
        sites = _primer_sites(reference, primer)
        if not sites:
            problems.append(_primer_not_found(reference, primer, name))
        elif len(sites) > 1:
            where = ", ".join(str(s.start + 1) for s in sites[:5]) + (", ..." if len(sites) > 5 else "")
            problems.append(f"The {name} primer {primer} occurs {len(sites)} times in the reference (positions {where}). "
                            "Each primer must occur once. Use a shorter reference around the marker, or another primer.")
        else:
            picked.append(sites[0])
            if sites[0].mismatches:
                warnings.append(f"The {name} primer differs from the reference in {sites[0].mismatches} "
                                f"base{'s' if sites[0].mismatches > 1 else ''}. Check that primer and reference belong to "
                                "the same marker. The primer's own bases are used where an anchor reaches into it.")
    if problems:
        raise DesignError("\n".join(problems))
    one, two = picked
    if one.forward == two.forward:
        raise DesignError("Both primers point the same way in the reference, so they cannot make a PCR product. Write both "
                          "primers 5'-3' as ordered. If seq2 was copied from the same strand as seq1, use its reverse "
                          f"complement: {reverse_complement(seq2)}")
    turned = not one.forward
    size = len(reference)
    start1 = size - one.start - len(seq1) if turned else one.start
    start2 = size - two.start - len(seq2) if turned else two.start
    if start1 > start2:
        raise DesignError("The primers point away from each other in the reference, so they cannot make a PCR product. "
                          "Check that seq1 and seq2 belong to the same marker and are written 5'-3'.")
    if start1 + len(seq1) > start2:
        raise DesignError("The two primers overlap in the reference, so there is nothing to measure between them.")
    return (reverse_complement(reference) if turned else reference), start1, start2 + len(seq2), turned


# ------------------------------------------------------------------------------------------------------------ repeat
class _Run(NamedTuple):
    start: int
    end: int                          # the run repeats with the motif's period from start to end (partial units included)
    units: int                        # whole units


def _rotations(motif: str) -> set:
    return {motif[i:] + motif[:i] for i in range(len(motif))}


def _repeat_runs(text: str, motif: str, min_units: int) -> List[_Run]:
    """Uninterrupted runs of any rotation of ``motif``, left to right."""
    k, names, runs, i = len(motif), _rotations(motif), [], 0
    while i + k <= len(text):
        if text[i:i + k] not in names:
            i += 1
            continue
        end = i + k
        while end < len(text) and text[end] == text[end - k]:
            end += 1
        if (end - i) // k >= min_units:
            runs.append(_Run(i, end, (end - i) // k))
        i = end - k + 1
    return runs


def _fixed_unit(motif: str) -> str:
    """One spelling for all ways to write a repeat unit: the alphabetically first one, over all starting bases and both
    strands. AAAG for AAAG, AAGA, AGAA, GAAA, CTTT, TTTC, TTCT and TCTT."""
    return min(_rotations(motif) | _rotations(reverse_complement(motif)))


def _region_edges(text: str, runs: List[_Run], unit: str) -> Tuple[int, int]:
    """Start and end of the region from the first to the last of ``runs``.

    The region starts and ends with a whole unit; leftover bases go to the flank. Which starting base the units are cut at
    must not depend on how the user wrote the motif. The starting base with the most whole units is used, counted in the
    longest run and in the whole region (it has to win in both). With equal numbers, an end between two different bases is
    better than one inside a run of identical bases, where a boundary is hard to see; then the fixed spelling comes first,
    then the fewest leftover bases and the first start.
    """
    fixed = _fixed_unit(unit)
    region = text[runs[0].start:runs[-1].end]
    mirrored = reverse_complement(region)
    if fixed not in _rotations(unit) or (fixed in _rotations(reverse_complement(unit)) and mirrored < region):
        # "First" is meant on the strand that carries the fixed spelling, so that turning the reference or swapping the
        # primers gives the same region.
        def turn(run: _Run) -> _Run:
            return _Run(len(text) - run.end, len(text) - run.start, run.units)

        start, end = _region_edges(reverse_complement(text), [turn(r) for r in reversed(runs)], fixed)
        return len(text) - end, len(text) - start

    main = max(runs, key=lambda r: (r.units, r.end - r.start))

    def edges(spelling: str) -> Tuple[int, int]:
        return text.index(spelling, runs[0].start), text.rindex(spelling, 0, runs[-1].end) + len(unit)

    def units(spelling: str) -> Tuple[int, int]:
        start, end = edges(spelling)
        return text[main.start:main.end].count(spelling), text[start:end].count(spelling)

    main_units, all_units = units(fixed)

    def rank(spelling: str) -> tuple:
        (start, end), (in_main, in_all) = edges(spelling), units(spelling)
        inside_a_run = (text[start - 1:start] == text[start]) + (text[end:end + 1] == text[end - 1])
        return (min(in_main - main_units, in_all - all_units), -inside_a_run, spelling == fixed, in_all,
                in_all * len(unit) - (end - start), -start)

    return edges(max(_rotations(fixed), key=rank))


def _find_repeat(text: str, lo: int, hi: int, motif: str, warnings: List[str],
                 positions: Callable[[int, int], Tuple[int, int]]) -> Tuple[int, int]:
    """Find the repeat of ``motif`` in text[lo:hi]. Returns (start, end) in ``text``. ``positions`` turns such a pair into
    first and last base in the reference as the user gave it."""
    inside = text[lo:hi]
    best = None
    strands = list(dict.fromkeys((motif, reverse_complement(motif))))
    for unit in strands:                                       # with equal numbers of units, the strand the user wrote wins
        for run in _repeat_runs(inside, unit, 1):
            if best is None or run.units > best[0].units or (
                    unit == best[1] and (run.units, run.end - run.start) > (best[0].units, best[0].end - best[0].start)):
                best = (run, unit)
    if best is None or best[0].units < MIN_UNITS:
        seen = f"The longest run has {best[0].units}." if best else "It does not occur at all."
        raise DesignError(f"No repeat of {motif} with at least {MIN_UNITS} units in a row was found between the primers "
                          f"(either strand, any starting base). {seen} Check the motif and the reference, or give the "
                          "position of the repeat with \"repeat_region\": [start, end].")
    main, unit = best
    k = len(unit)
    runs = _repeat_runs(inside, unit, max(MIN_NEARBY_UNITS, -(-MIN_NEARBY_BP // k)))
    first = last = runs.index(main)
    while first > 0 and runs[first].start - runs[first - 1].end <= MAX_GAP_UNITS * k:
        first -= 1
    while last < len(runs) - 1 and runs[last + 1].start - runs[last].end <= MAX_GAP_UNITS * k:
        last += 1
    start, end = _region_edges(inside, runs[first:last + 1], unit)
    if first != last:
        structure = tract_structure(inside[start:end], _region_unit(inside[start:end], motif))
        warnings.append(f"The repeat has interruptions: {structure}. The whole region of {end - start} bp, from the first "
                        "to the last run, is measured as one length.")

    same = [r for i, r in enumerate(runs) if r.units >= MIN_UNITS and not first <= i <= last]
    turned = reverse_complement(unit)
    opposite = [] if turned in _rotations(unit) else [r for r in _repeat_runs(inside, turned, MIN_UNITS)
                                                      if r.start < start or r.end > end]
    for others, spelling, what in ((same, unit, "same motif ("),
                                   (opposite, turned, f"same motif on the opposite strand ({turned}, ")):
        if others:
            other = max(others, key=lambda r: r.units)
            a, b = _region_edges(inside, [other], spelling)
            from_base, to_base = positions(lo + a, lo + b)
            warnings.append(f"Another run of the {what}{other.units} units, bases {from_base}-{to_base} of the reference) "
                            f"lies {max(0, start - b, a - end)} bases away. It is not measured. To measure that run "
                            "instead, or both together, give the position with \"repeat_region\".")
    return lo + start, lo + end


def _region_unit(region: str, motif: str) -> str:
    """Rotation and strand of the motif that describes a region with the most perfect units. On a tie the user's own way of
    writing the motif comes first. This is only for display: it never changes where the region starts or ends."""
    k = len(motif)
    options = [m[i:] + m[:i] for m in dict.fromkeys((motif, reverse_complement(motif))) for i in range(k)]
    best, most = options[0], -1
    for unit in options:
        if region.count(unit) > most:                          # cannot win otherwise; saves most of the time
            perfect = describe_tract(region, unit)["perfect_units"]
            if perfect > most:
                best, most = unit, perfect
    return best


def _share(region: str, unit: str) -> float:
    """Share of the bases of a region that lie in perfect units."""
    return describe_tract(region, unit)["perfect_units"] * len(unit) / len(region)


def _better_unit(region: str, motif: str) -> Optional[str]:
    """Another repeat unit that clearly explains a region better than ``motif``, or None."""
    in_runs = {}                                               # unit -> bases in runs of two or more units
    for k in range(MIN_MOTIF, MAX_MOTIF + 1):
        seen = Counter(region[i:i + k] for i in range(len(region) - k + 1))
        for piece, _ in seen.most_common(3):
            if not any(k % n == 0 and piece == piece[:n] * (k // n) for n in range(1, k)):
                in_runs[piece] = sum(map(len, re.findall(f"(?:{piece}){{2,}}", region)))
    best = min(in_runs, key=lambda u: (-in_runs[u], len(u), u), default=None)
    if best is None or in_runs[best] < OTHER_UNIT_SHARE * len(region) / 2:
        return None
    share = _share(region, _region_unit(region, best))
    enough = max(OTHER_UNIT_SHARE, _share(region, _region_unit(region, motif)) + OTHER_UNIT_GAIN)
    return _fixed_unit(best) if share >= enough else None


# ----------------------------------------------------------------------------------------------------------- anchors
def _edit_aligner():
    """Aligner whose score is minus the number of single-base differences of a whole short sequence inside a text."""
    aligner = make_aligner()
    aligner.match_score, aligner.mismatch_score = 0, -1
    aligner.open_gap_score, aligner.extend_gap_score = -1, -1
    _set_first(aligner, ("end_deletion_score", "query_end_gap_score"), 0.0)
    return aligner


_EDITS = _edit_aligner()


def _fewest_edits(text: str, anchor: str) -> int:
    """Fewest single-base differences between the anchor and any place in the text."""
    return len(anchor) if not text else int(-_EDITS.score(text, anchor))


def _run_at_end(flank: str, base: Optional[str] = None) -> int:
    """Length of the run of identical bases at the end of a flank (of ``base``, if given)."""
    if not flank:
        return 0
    base = base or flank[-1]
    return len(flank) - len(flank.rstrip(base))


class _Beside:
    """The sequence on both sides of the repeat. Tries anchors of different sizes, so that advice names sizes that work."""

    def __init__(self, product: str, tract_start: int, tract_end: int, repeats: Tuple[str, ...]):
        self.product, self.tract_start, self.tract_end, self.repeats = product, tract_start, tract_end, repeats
        self.flanks = (product[:tract_start], product[tract_end:])
        self.turned = reverse_complement(product)
        # the largest anchor_len with which neither anchor lies at the very end of the PCR product
        self.room = min(MAX_ANCHOR, *(len(flank) - SPARE_ENDS for flank in self.flanks))
        self._tried = {}

    def weak_points(self, anchor_len: int, max_edits: Optional[int]) -> Optional[FrozenSet[Tuple[str, str]]]:
        """
        What is weak about anchors of this size, as pairs of side and kind: "repeat" (looks like the repeat), "second" (fits
        a second place) and "run" (mostly a run of one base). None if a marker with such anchors is refused.
        """
        key = anchor_len, max_edits
        if key not in self._tried:
            self._tried[key] = self._try(anchor_len, max_edits)
        return self._tried[key]

    def _try(self, anchor_len, max_edits):
        if max_edits is not None and max_edits > highest_max_edits(anchor_len):
            return None
        left, right = self.flanks[0][-anchor_len:], self.flanks[1][:anchor_len]
        if "N" in left + right:
            return None
        elsewhere = {"left": (self.product[:self.tract_start - len(left)], self.product[self.tract_start:], self.turned),
                     "right": (self.product[:self.tract_end], self.product[self.tract_end + len(right):], self.turned)}
        weak = set()
        for side, anchor, run in (("left", left, _run_at_end(self.flanks[0])), ("right", right, _run_at_end(self.flanks[1][::-1]))):
            allowed = _edits_allowed(max_edits, len(anchor), anchor_len)
            in_repeat = min(_fewest_edits(text, anchor) for text in self.repeats)
            if in_repeat <= allowed:
                return None
            if in_repeat <= allowed + 2:
                weak.add((side, "repeat"))
            elif min(_fewest_edits(text, anchor) for text in elsewhere[side]) <= allowed + 2:
                weak.add((side, "second"))
            if run >= LONG_RUN and len(anchor) - run < OUTSIDE_RUN:
                weak.add((side, "run"))
        return frozenset(weak)

    def larger(self, point: Tuple[str, str], anchor_len: int, max_edits: Optional[int]) -> str:
        """
        Larger values of anchor_len that remove a weak point and add no other one: "26" or "26 to 29", or "". Values without
        any weak point come first, so that the advice for both anchors is the same where one value solves both.
        """
        others = self.weak_points(anchor_len, max_edits) - {point}
        tried = [(size, self.weak_points(size, max_edits)) for size in range(anchor_len + 1, self.room + 1)]
        return (_first_range([size for size, weak in tried if weak is not None and not weak])
                or _first_range([size for size, weak in tried if weak is not None and weak <= others]))

    def why_no_larger(self, anchor_len: int) -> str:
        if anchor_len >= MAX_ANCHOR:
            return "anchor_len already has its largest value."
        if self.room <= anchor_len:
            return ("A larger anchor_len is no solution for this marker: a primer is close to the repeat, and more reads would "
                    "be dropped.")
        return "A larger anchor_len does not help here."

    def spare(self, side: int, anchor_len: int) -> int:
        """Bases between the outer end of an anchor and the end of the PCR product."""
        return max(0, len(self.flanks[side]) - anchor_len)

    def reach(self, side: int, anchor_len: int, max_edits: Optional[int]) -> int:
        """How many bases a read may lose at this end and still hold the anchor, if it has no other error there."""
        size = min(anchor_len, len(self.flanks[side]))
        return self.spare(side, anchor_len) + _edits_allowed(max_edits, size, anchor_len)

    def shorter(self, anchor_len: int, max_edits: Optional[int]) -> Optional[Tuple[int, bool]]:
        """
        A smaller anchor_len for a marker with an anchor at the very end of the PCR product, because a primer is close to
        the repeat: reads that lost a few bases there would be dropped. Returns (anchor_len, whether max_edits has to be
        removed as well), or None if there are bases to spare or if no smaller anchor is safe and keeps more reads.
        """
        at_end = [side for side in (0, 1) if self.spare(side, anchor_len) <= FEW_SPARE]
        if not at_end:
            return None
        best = min(max(SHORT_ANCHOR, len(self.flanks[side]) - SPARE_ENDS) for side in at_end)
        for size in range(best, anchor_len):
            remove = max_edits is not None and max_edits > default_max_edits(size)
            edits = None if remove else max_edits
            more = [self.reach(side, size, edits) - self.reach(side, anchor_len, max_edits) for side in at_end]
            if max(more) > 0 and min(more) >= 0 and self.weak_points(size, edits) is not None:
                return size, remove
        return None


def _first_range(sizes: List[int]) -> str:
    """The first run of consecutive numbers of a sorted list: "26", "26 to 29", or "" for an empty list."""
    run = [size for i, size in enumerate(sizes) if size == sizes[0] + i]
    return "" if not run else str(run[0]) if len(run) == 1 else f"{run[0]} to {run[-1]}"


def _shorter_text(anchor_len: int, remove_max_edits: bool) -> str:
    return f"anchor_len {anchor_len}" + (" (without your max_edits)" if remove_max_edits else "")


def _end_warnings(beside: _Beside, anchor_len: int, max_edits: Optional[int], shorter: Optional[Tuple[int, bool]]) -> List[str]:
    """Warnings about anchors that lie at the very end of the PCR product."""
    out = []
    size, edits = (None, None) if shorter is None else (shorter[0], None if shorter[1] else max_edits)
    for i, (side, primer) in enumerate((("left", "seq1"), ("right", "seq2"))):
        spare = beside.spare(i, anchor_len)
        helps = shorter is not None and beside.reach(i, size, edits) > beside.reach(i, anchor_len, max_edits)
        too_small = len(beside.flanks[i]) < min(SHORT_ANCHOR, anchor_len)          # this has a warning of its own
        if spare > FEW_SPARE or not helps and (spare >= FEW_SPARE / 2 or too_small):
            continue
        place = f"ends {spare} base{'' if spare == 1 else 's'} before" if spare else "reaches"
        text = (f"The {side} anchor {place} the end of the PCR product, because the {primer} primer is close to the repeat. "
                "Reads that lost a few bases at this end are dropped. ")
        if helps:
            text += f"{_shorter_text(*shorter)} keeps more of them."
            if not beside.weak_points(size, edits) <= beside.weak_points(anchor_len, max_edits):
                text += " Check the marker again with this value: the smaller anchors have a weak point of their own."
        else:
            text += f"A smaller anchor_len does not help at this end. {_move(primer)}"
        out.append(text)
    return out


def _move(primer: str) -> str:
    return f"If you can, move the {primer} primer further away from the repeat."


def _anchor_warnings(side: str, anchor: str, flank: str, unit: str, beside: _Beside, anchor_len: int,
                     max_edits: Optional[int]) -> List[str]:
    """Checks of one anchor. For the right side, anchor, flank and unit come in reversed, so that the repeat follows."""
    out = []
    weak = beside.weak_points(anchor_len, max_edits)

    def larger(kind: str) -> str:
        return beside.larger((side, kind), anchor_len, max_edits)

    size = len(anchor)
    if size < min(SHORT_ANCHOR, anchor_len):                   # a short anchor_len has its own warning
        primer = "seq1" if side == "left" else "seq2"
        out.append(f"The {side} anchor has only {size} bases, because the {primer} primer is close to the repeat. More reads "
                   f"will be lost or misplaced than with {SHORT_ANCHOR} or more. {_move(primer)}")
    own = _run_at_end(flank)
    lead = len(unit) - len(unit.lstrip(unit[0]))
    shared = _run_at_end(flank, unit[0])
    touch = "right before" if side == "left" else "right after"
    if shared and shared + lead >= LONG_RUN:
        out.append(f"The bases {touch} the repeat are a run of {shared} x {unit[0]}, the base the repeat itself "
                   f"{'starts' if side == 'left' else 'ends'} with. A base lost or gained in this run cannot be told from "
                   "a change in the nearest repeat unit. Such changes are counted outside the repeat, and the reads are "
                   "marked ambiguous.")
    elif own >= LONG_RUN:
        out.append(f"The bases {touch} the repeat are a run of {own} x {flank[-1]}. Sequencers often miscount such runs, so "
                   "more reads will be dropped or measured 1 bp off.")
    if (side, "run") in weak:
        sizes = larger("run")
        out.append(f"Only {max(0, size - own)} bases of the {side} anchor lie outside this run. "
                   + (f"An anchor_len of {sizes} makes the anchor safer." if sizes else beside.why_no_larger(anchor_len)))
    if (side, "repeat") in weak:
        sizes = larger("repeat")
        out.append(f"The {side} anchor looks like the repeat itself, so some reads may be dropped or measured at the wrong "
                   "place. If many reads are dropped or the lengths look wrong, "
                   + (f"try an anchor_len of {sizes}, or " if sizes else "")
                   + "take in the repeat-like bases beside the repeat with \"repeat_region\"."
                   + ("" if sizes else " " + beside.why_no_larger(anchor_len)))
    elif (side, "second") in weak:
        sizes = larger("second")
        out.append(f"The {side} anchor fits a second place in the PCR product nearly as well. Some reads may be measured "
                   "at the wrong place. "
                   + (f"An anchor_len of {sizes} may help." if sizes else beside.why_no_larger(anchor_len)))
    return out


def _edits_allowed(max_edits: Optional[int], size: int, anchor_len: int) -> int:
    """Differences allowed in an anchor of ``size`` bases. A shortened anchor gets proportionally fewer."""
    if max_edits is None:
        return default_max_edits(size)
    return max_edits if size >= anchor_len else min(max_edits, round(max_edits * size / anchor_len))


def _check_repeat_like(flanks: Tuple[str, str], repeats: Tuple[str, ...], anchor_len: int, max_edits: Optional[int],
                       hint: str = "") -> Tuple[int, int]:
    """Fewest differences with which each anchor fits the repeat. They must be more than the differences allowed in a read:
    otherwise a read that starts or ends inside the repeat seems to hold the anchor there, and gets a wrong length.
    ``hint`` is a more likely cause, if one is known."""
    def fits(length: int) -> Tuple[int, ...]:
        return tuple(min(_fewest_edits(text, anchor) for text in repeats)
                     for anchor in (flanks[0][-length:], flanks[1][:length]))

    def too_many(length: int, allowed: Optional[int]) -> List[int]:
        sizes = [min(length, len(flank)) for flank in flanks]
        return [i for i, fewest in enumerate(fits(length)) if _edits_allowed(allowed, sizes[i], length) >= fewest]

    found = fits(anchor_len)
    bad = too_many(anchor_len, max_edits)
    if not bad:
        return found
    if max_edits is not None:
        usable = next((n for n in range(max_edits - 1, -1, -1) if not too_many(anchor_len, n)), None)
        if usable is not None:
            side = ("left", "right")[bad[0]]
            raise DesignError(f"max_edits is {max_edits}. With that many differences the {side} anchor also fits inside the "
                              "repeat itself, and reads that start or end in the repeat would get a wrong length. For this "
                              f"marker, max_edits can be at most {usable}.")
    longer = _first_range([n for n in range(anchor_len + 1, MAX_ANCHOR + 1)
                           if not too_many(n, max_edits) and "N" not in flanks[0][-n:] + flanks[1][:n]])
    fix = f"Set anchor_len to {longer}, or give" if longer else "A larger anchor_len does not help here. Give"
    messages = [hint] if hint else []
    for i in bad:
        side, anchor = ("left", flanks[0][-anchor_len:]) if i == 0 else ("right", flanks[1][:anchor_len])
        messages.append(f"The {side} anchor {anchor} cannot be told from the repeat: it fits inside the repeat with "
                        f"{found[i]} difference{'' if found[i] == 1 else 's'}, and up to "
                        f"{_edits_allowed(max_edits, len(anchor), anchor_len)} are allowed in a read. {fix} a larger "
                        "\"repeat_region\" that takes in the repeat-like bases beside the repeat.")
    raise DesignError("\n".join(messages))


# ------------------------------------------------------------------------------------------------------- entry point
def design_locus(marker, motif, seq1, seq2, reference_seq, repeat_region=None, *, anchor_len=25, max_edits=None,
                 max_tract_bp=None) -> LocusDesign:
    """Check primers, motif and reference of one marker and return what is needed to measure reads.

    Primers are written 5'-3' as ordered; the reference may be given on either strand. ``repeat_region`` is a pair of
    1-based inclusive positions in the reference as given. ``max_edits`` and ``max_tract_bp`` of None use the defaults.
    Raises DesignError with a message for the user if the marker cannot be measured.
    """
    warnings: List[str] = []
    problems, values = [], []
    for clean, args in ((_clean_motif, (motif,)), (_clean_primer, (seq1, "seq1")), (_clean_primer, (seq2, "seq2")),
                        (_clean_reference, (reference_seq,))):
        try:
            values.append(clean(*args))
        except DesignError as error:
            problems.append(str(error))
    anchor_len = 25 if anchor_len is None else int(anchor_len)
    if not MIN_ANCHOR <= anchor_len <= MAX_ANCHOR:
        problems.append(f"anchor_len is {anchor_len}. It must be between {MIN_ANCHOR} and {MAX_ANCHOR}.")
    elif max_edits is not None and not 0 <= int(max_edits) <= highest_max_edits(anchor_len):
        problems.append(f"max_edits is {max_edits}. For an anchor of {anchor_len} bases it must be between 0 and "
                        f"{highest_max_edits(anchor_len)}.")
    if max_tract_bp is not None and int(max_tract_bp) < 1:
        problems.append(f"max_tract_bp is {max_tract_bp}. It must be at least 1.")
    if problems:
        raise DesignError("\n".join(problems))
    motif_clean, seq1, seq2, reference = values
    max_edits = None if max_edits is None else int(max_edits)
    k = len(motif_clean)

    oriented, start, stop, turned = _orient(reference, seq1, seq2, warnings)
    amplicon = oriented[start:stop]
    seq1_site, seq2_site = (0, len(seq1)), (len(amplicon) - len(seq2), len(amplicon))

    def positions(a: int, b: int) -> Tuple[int, int]:
        """1-based first and last base, in the reference as given, of amplicon[a:b]."""
        a, b = start + a, start + b
        return (len(reference) - b + 1, len(reference) - a) if turned else (a + 1, b)

    outside = ""
    if repeat_region is None:
        tract_start, tract_end = _find_repeat(amplicon, seq1_site[1], seq2_site[0], motif_clean, warnings, positions)
        unit = _region_unit(amplicon[tract_start:tract_end], motif_clean)
    else:
        try:
            first, last = (int(x) for x in repeat_region)
        except (TypeError, ValueError):
            raise DesignError("repeat_region must be two positions, for example [120, 179].") from None
        if not 1 <= first <= last <= len(reference):
            raise DesignError(f"repeat_region [{first}, {last}] does not fit the reference, which has {len(reference)} "
                              "bases. Positions start at 1 and the smaller one comes first.")
        a, b = (len(reference) - last, len(reference) - first + 1) if turned else (first - 1, last)
        tract_start, tract_end = a - start, b - start
        if tract_start < seq1_site[1] or tract_end > seq2_site[0]:
            raise DesignError(f"repeat_region [{first}, {last}] is not between the primers.")
        if tract_end - tract_start < 2 * k:
            raise DesignError(f"repeat_region [{first}, {last}] is shorter than two units of {motif_clean}.")
        unit = _region_unit(amplicon[tract_start:tract_end], motif_clean)
        region = amplicon[tract_start:tract_end]
        share, better = _share(region, unit), _better_unit(region, motif_clean)
        if share < 0.5 or better:
            text = f"Only {share:.0%} of the bases of the given repeat_region lie in whole {motif_clean} units. "
            if better:
                fits = _share(region, _region_unit(region, better))
                warnings.append(f"{text}The unit {better} fits better ({fits:.0%}): check the motif.")
            else:
                warnings.append(f"{text}Check the positions and the motif.")
        if amplicon[tract_start - k:tract_start] == region[:k] or amplicon[tract_end:tract_end + k] == region[-k:]:
            outside = ("The repeat continues outside the given repeat_region. Check the positions: 1-based, first and last "
                       "base included, counted in the reference as given.")
            warnings.append(outside)
    ref_tract = amplicon[tract_start:tract_end]

    # Reads carry the primer's own bases, so the anchors do too where they reach into a primer.
    product = seq1 + amplicon[seq1_site[1]:seq2_site[0]] + reverse_complement(seq2)
    left_flank, right_flank = product[:tract_start], product[tract_end:]
    for side, flank, primer in (("left", left_flank, "seq1"), ("right", right_flank, "seq2")):
        if len(flank) < MIN_ANCHOR:
            between = len(flank) - len(seq1 if side == "left" else seq2)
            problems.append(f"There is too little sequence between the {primer} primer and the repeat: {between} bases, "
                            f"{len(flank)} with the primer itself, and at least {MIN_ANCHOR} are needed. Move the {primer} "
                            "primer further away from the repeat.")
    if problems:
        raise DesignError("\n".join(problems))
    left_anchor, right_anchor = left_flank[-anchor_len:], right_flank[:anchor_len]
    if "N" in left_anchor + ref_tract + right_anchor:
        raise DesignError("The reference has unknown bases (N) in the repeat or right next to it. Use a reference without N "
                          "in this region.")

    pure = unit * (MAX_ANCHOR // k + 2)
    _check_repeat_like((left_flank, right_flank), (ref_tract, pure), anchor_len, max_edits, outside)
    edits_left = _edits_allowed(max_edits, len(left_anchor), anchor_len)
    edits_right = _edits_allowed(max_edits, len(right_anchor), anchor_len)
    left_unit, right_unit = ref_tract[:k], ref_tract[-k:]
    if anchor_len < SHORT_ANCHOR:
        warnings.append(f"anchor_len is {anchor_len}. Anchors shorter than {SHORT_ANCHOR} bases fit other sequences more "
                        "easily.")
    beside = _Beside(product, tract_start, tract_end, (ref_tract, pure))
    shorter = beside.shorter(anchor_len, max_edits)
    warnings += _end_warnings(beside, anchor_len, max_edits, shorter)
    warnings += _anchor_warnings("left", left_anchor, left_flank, left_unit, beside, anchor_len, max_edits)
    warnings += _anchor_warnings("right", right_anchor[::-1], right_flank[::-1], right_unit[::-1], beside, anchor_len, max_edits)
    longest = max(edits_left / len(left_anchor), edits_right / len(right_anchor))
    if longest > 0.2:
        warnings.append(f"max_edits allows {longest:.0%} of an anchor to differ. Above 20%, unrelated sequence starts to be "
                        "accepted.")
    size = len(ref_tract)
    if max_tract_bp is None:
        max_tract_bp = max(4 * size, size + 200)
    elif int(max_tract_bp) < size:
        warnings.append(f"max_tract_bp is {max_tract_bp}, shorter than the reference repeat ({size} bp, "
                        f"{unit_label(size, k)} units). Reads with the reference length will be dropped.")
    return LocusDesign(
        marker=str(marker), motif=str(motif), motif_used=unit, amplicon=amplicon, seq1_site=seq1_site, seq2_site=seq2_site,
        tract_start=tract_start, tract_end=tract_end, ref_region=positions(tract_start, tract_end), ref_tract=ref_tract,
        ref_tract_bp=size, ref_structure=tract_structure(ref_tract, unit), left_anchor=left_anchor,
        right_anchor=right_anchor, left_unit=left_unit, right_unit=right_unit, max_tract_bp=int(max_tract_bp),
        max_edits_left=edits_left, max_edits_right=edits_right, warnings=tuple(warnings),
        **({} if shorter is None else {"shorter_anchor": shorter[0], "shorter_text": _shorter_text(*shorter),
                                       "shorter_max_edits": None if shorter[1] else max_edits}))
