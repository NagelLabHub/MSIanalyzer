"""Measure the repeat length of one read (engine v2).

How a read is measured
----------------------
1. The reference bases on each side of the repeat (the anchors) are looked up in the read, on both strands. Each anchor
   is aligned together with the repeat unit that touches it, and may differ from the read by a few bases.
2. The boundary is the point where the anchor ends and the repeat starts. The repeat length is the distance between the
   two boundaries, so changes inside the repeat never move them.
3. If the anchor ends in the same base the repeat starts with (a poly-A right before AAAG), a base lost or gained in that
   shared run cannot be placed for sure. It is counted where it most likely happened: in the part that holds more of the
   run, and in the anchor when both hold the same. For runs that lie mostly in the anchor, the run may be longer or
   shorter than in the reference at a small cost, because sequencers often miscount such runs. Reads in which this choice
   decided the length are marked ``ambiguous``.

4. An anchor that is found twice means two copies of the PCR product in one read; such reads are not measured. If the
   anchor also fits a second place inside the product (MYCL1), a longer piece of the flank decides which places are real.

The right side is measured by the same code on the reversed read, so both sides and both strands follow the same rule.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from Bio.Align import PairwiseAligner

if TYPE_CHECKING:                                     # only for type hints; avoids a circular import
    from ..config import V2Settings
    from .reference import LocusDesign

__all__ = ["REASONS", "ReadResult", "measure_read", "mean_quality", "make_aligner", "reverse_complement"]

REASONS = ("ok", "empty", "low_quality", "no_anchors", "no_left_anchor", "no_right_anchor", "wrong_order",
           "multiple_copies", "too_long")

FORWARD, REVERTED, UNMATCHED = "Forward", "Reverted", "Unmatched"        # same words as engine v1

MATCH, MISMATCH, GAP_OPEN, GAP_EXTEND = 2, -4, -6, -2
WIDE_ANCHOR = 60                                      # bases of flank that confirm an anchor with a second place
RUN_CHANGE_COST = 2                                   # score lost per base a shared run is longer or shorter
_MARKER = "Z" * 8                                     # never occurs in a read

_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
_CLEAN = {code: "N" for code in range(33, 127)}
_CLEAN.update({ord(b): b for b in "ACGTN"})
_CLEAN.update({ord(b.lower()): b for b in "ACGTN"})
_CLEAN.update({ord("U"): "T", ord("u"): "T"})

_ERROR_PROBABILITY = 10.0 ** (-np.arange(256) / 10.0)


@dataclass
class ReadResult:
    """What was measured in one read. All lengths are in bases (bp)."""
    ok: bool
    reason: str                       # one of REASONS
    strand: str                       # "Forward" (reads seq1 -> seq2), "Reverted", or "Unmatched" if no anchor was found
    tract_bp: Optional[int]           # repeat length; None unless ok
    tract_seq: Optional[str]          # repeat sequence, always written seq1 -> seq2; None unless ok
    left_edits: Optional[int]         # differences between read and anchor; None if that anchor was not found
    right_edits: Optional[int]
    ambiguous: bool                   # the length depends on where a change next to the repeat was counted
    mean_q: Optional[float]           # average read quality, from the error probabilities


# ---------------------------------------------------------------------------------------------------- small helpers
def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _set_first(aligner, names: Sequence[str], value: float) -> None:
    """Set the first attribute that this Biopython release knows."""
    for name in names:
        if hasattr(type(aligner), name):
            setattr(aligner, name, value)
            return
    raise RuntimeError(f"This Biopython release has none of the aligner settings {', '.join(names)}. "
                       "Install a Biopython release that MSIanalyzer supports (1.83 or later).")


def make_aligner(match: float = MATCH, mismatch: float = MISMATCH, gap_open: float = GAP_OPEN,
                 gap_extend: float = GAP_EXTEND, _factory=PairwiseAligner):
    """Aligner that fits a whole short sequence (second argument) into a read (first argument).

    Read bases before and after the short sequence cost nothing. Biopython has used two sets of names for this setting,
    so both are tried and the behaviour is checked once.
    """
    aligner = _factory(mode="global")
    aligner.match_score, aligner.mismatch_score = match, mismatch
    aligner.open_gap_score, aligner.extend_gap_score = gap_open, gap_extend
    _set_first(aligner, ("end_deletion_score", "query_end_gap_score"), 0.0)
    if aligner.score("TTTTTACGTTTTT", "ACG") != 3 * match or aligner.score("CG", "ACG") != 2 * match + gap_open:
        raise RuntimeError("This Biopython release handles free alignment ends in an unexpected way. "
                           "Install a Biopython release that MSIanalyzer supports (1.83 or later).")
    return aligner


_ALIGNER = make_aligner()
# Used to choose between boundaries. Under the scores above a missing base costs 8, because its match is lost too, but an
# extra or changed base only 6. Here one missing, extra or changed base costs the same (6).
_EVEN_ALIGNER = make_aligner(match=0, mismatch=MISMATCH - MATCH)


def mean_quality(qual) -> Optional[float]:
    """Average quality of a read, from the average error probability (so a few bad bases count as they should).

    ``qual`` is a list or array of Phred values, or a FASTQ quality string (Phred+33). None or empty gives None.
    """
    if qual is None or len(qual) == 0:
        return None
    if isinstance(qual, str):
        qual = qual.encode("latin-1")
    if isinstance(qual, (bytes, bytearray)):
        values = np.frombuffer(qual, dtype=np.uint8).astype(np.int64) - 33
    else:
        values = np.asarray(qual, dtype=np.int64)
    p = float(_ERROR_PROBABILITY[np.clip(values, 0, 255)].mean())
    return max(0.0, -10.0 * math.log10(p))


# ------------------------------------------------------------------------------------------- one anchor, ready to use
class _Hit(NamedTuple):
    start: int                        # first read base of the anchor
    inner: int                        # boundary between anchor and repeat
    edits: int
    ambiguous: bool


class _Probe:
    """An anchor written so that the repeat follows it (the right anchor is stored reversed)."""

    __slots__ = ("anchor", "unit", "query", "size", "k", "max_edits", "seeds", "run", "lead", "tail", "variants",
                 "damaged", "repeated", "wide")

    def __init__(self, anchor: str, unit: str, max_edits: int):
        self.anchor, self.unit, self.query = anchor, unit, anchor + unit
        self.size, self.k, self.max_edits = len(anchor), len(unit), max_edits
        # With at most n differences, at least one of n + 1 separate pieces of the anchor is intact in the read.
        # Looking for the pieces first is much faster than aligning, and cannot miss an acceptable anchor.
        cuts = [round(i * self.size / (max_edits + 1)) for i in range(max_edits + 2)]
        self.seeds = [(a, anchor[a:b]) for a, b in zip(cuts, cuts[1:]) if b > a]
        first = unit[0]
        self.run = self.size - len(anchor.rstrip(first))             # bases of the shared run in the anchor ...
        self.lead = self.k - len(unit.lstrip(first))                 # ... and in the repeat unit
        self.tail = anchor[-(self.run + 1):]                         # the shared run and the base before it
        self.variants: List[Tuple[int, str]] = []
        if self.run >= max(1, self.lead):
            reach = max_edits + 2
            self.variants = [(d, (anchor[:d] if d < 0 else anchor + first * d) + unit)
                             for d in range(-min(reach, self.run), reach + 1) if d]
        # A unit that lost its first base can look like a longer run at the end of the anchor: AG after GGGGGG, for example.
        # This is the run that such a read shows ("" if the unit and the anchor do not fit together in this way).
        last = anchor[-1]
        own = self.size - len(anchor.rstrip(last))
        self.damaged = last * (own + self.k - 1) if unit[1:] == last * (self.k - 1) else ""
        self.repeated = False                                        # True if the locus has a second place like it; then ...
        self.wide: Optional[_Probe] = None                           # ... this longer piece of the flank tells them apart

    def find(self, read: str) -> List[_Hit]:
        """All places in ``read`` that match the anchor closely enough, best first."""
        hits: List[_Hit] = []
        parts = [(0, len(read))]
        shortest = self.size - self.max_edits
        while parts:
            lo, hi = parts.pop()
            if hi - lo < shortest:
                continue
            exact = read.find(self.query, lo, hi)
            if exact >= 0:
                hit = _Hit(exact, exact + self.size, 0, False)
            else:
                hit = None
                for a, b in self._windows(read, lo, hi):
                    found = self._align(read, a, b)
                    if found is not None and (hit is None or found.edits < hit.edits):
                        hit = found
                if hit is None:
                    continue
            hits.append(hit)
            parts.append((lo, hit.start))
            parts.append((max(hit.inner, hit.start + 1), hi))
        hits.sort(key=lambda h: h.edits)
        return hits

    def _windows(self, read: str, lo: int, hi: int) -> List[Tuple[int, int]]:
        """Parts of the read that hold an intact piece of the anchor, with room for shifts on both sides."""
        room = self.max_edits + 2
        length = len(self.query) + 2 * room + self.k
        starts = []
        for offset, seed in self.seeds:
            at = read.find(seed, lo, hi)
            while at >= 0:
                starts.append(at - offset - room)
                at = read.find(seed, at + 1, hi)
        windows: List[Tuple[int, int]] = []
        for start in sorted(starts):
            a, b = max(lo, start), min(hi, start + length)
            if windows and a <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(b, windows[-1][1]))
            else:
                windows.append((a, b))
        return windows

    def _align(self, read: str, lo: int, hi: int) -> Optional[_Hit]:
        """Best place of the anchor in read[lo:hi], or None if it differs too much."""
        text = read[lo:hi]
        path = _trace(text, self.query, self.size)
        change = 0
        k, unit = self.k, self.unit
        if self.variants and (path.last_change >= self.size - self.run or text[path.unit_end - k:path.unit_end] != unit):
            # The shared run may be longer or shorter than in the reference. A longer anchor scores more just because it
            # has more bases, so that part (MATCH per base) is taken off again.
            best = path.score
            for d, query in self.variants:
                score = _ALIGNER.score(text, query) - MATCH * d - RUN_CHANGE_COST * abs(d)
                if score > best or (score == best and (not change or abs(d) < abs(change))):
                    best, change, chosen = score, d, query
            if change:
                other = _trace(text, chosen, self.size + change)
                if other.edits + abs(change) > self.max_edits >= path.edits:
                    # The longer or shorter run scores better only because the first unit is changed. The anchor as it
                    # is in the reference fits, so the read is kept.
                    return _Hit(lo + path.start, lo + path.anchor_end, path.edits, True)
                path = other
        edits = path.edits + abs(change)
        if edits > self.max_edits:
            return None
        if change:                                             # unit intact by construction, or as aligned
            before_unit = path.unit_end - k
            intact = before_unit >= 0 and text[before_unit:path.unit_end] == unit
            inner, ambiguous = (before_unit if intact else path.anchor_end), True
        elif path.last_indel >= self.size - self.run - k - 2 and path.last_indel >= 0:
            inner, ambiguous = self._settle(text, path)
        else:
            inner = path.anchor_end
            ambiguous = bool(self.damaged) and text[:inner].endswith(self.damaged)
        return _Hit(lo + path.start, lo + inner, edits, ambiguous)

    def _settle(self, text: str, path: "_Path") -> Tuple[int, bool]:
        """Choose between boundaries that fit equally well after a base was lost or gained next to the repeat."""
        k, unit = self.k, self.unit
        # Score every possible boundary: a marker that only fits itself is put there in the read and in the anchor.
        options = {b: _EVEN_ALIGNER.score(text[:b] + _MARKER + text[b:], self.anchor + _MARKER + unit)
                   for b in range(max(0, path.anchor_end - k - 1), min(len(text), path.anchor_end + k + 1) + 1)}
        top = max(options.values())
        equal = [b for b, score in options.items() if score == top]
        if len(equal) == 1:
            return equal[0], False
        before_unit = path.unit_end - k                        # the first unit stays intact
        if text[max(0, before_unit):path.unit_end] != unit or before_unit not in equal:
            before_unit = None
        after_anchor = [b for b in equal if text[:b].endswith(self.tail)]          # the anchor stays intact
        if self.run >= max(1, self.lead):                      # most of the shared run lies in the anchor
            chosen = before_unit
        elif self.run:                                         # most of the shared run lies in the repeat
            chosen = min(after_anchor, default=before_unit)
        else:
            chosen = before_unit
            if before_unit is not None and equal[0] < before_unit:
                extra = text[equal[0]:before_unit]
                if extra == unit[0] * len(extra) or extra == unit[1:] or len(extra) >= max(2, k - 1):
                    chosen = equal[0]                          # a first unit that is longer or damaged
        if chosen is None:
            chosen = path.anchor_end if path.anchor_end in equal else equal[0]
        # Extra copies of the last anchor base clearly belong to the anchor, so they do not make the read ambiguous,
        # unless they are also what is left of a unit without its first base (AG after GGGGG).
        last = self.anchor[-1]
        others = [b for b in equal if b != chosen
                  and not (b < chosen and not self.run and text[b:chosen] == last * (chosen - b) and text[b:chosen] != unit[1:])]
        return chosen, bool(others)


class _Path(NamedTuple):
    start: int                        # first aligned read base
    anchor_end: int                   # read position right after the anchor
    unit_end: int                     # read position right after the unit
    edits: int                        # differences in the anchor part
    last_change: int                  # last place in the query with a changed, missing or extra base (-1: none) ...
    last_indel: int                   # ... and with a missing or extra base
    score: float


def _trace(text: str, query: str, size: int) -> _Path:
    """Fit ``query`` (anchor of length ``size`` + unit) into ``text`` and read off the positions that matter."""
    alignment = _ALIGNER.align(text, query)[0]
    ts, qs = alignment.coordinates.tolist()
    total = len(query)
    start = anchor_end = unit_end = None
    edits, last_change, last_indel = 0, -1, -1
    for i in range(len(ts) - 1):
        t0, t1, q0, q1 = ts[i], ts[i + 1], qs[i], qs[i + 1]
        if q0 == q1:                                           # extra read bases
            if 0 < q0 < total:
                last_indel = q0
                if q0 < size:
                    edits += t1 - t0
            continue
        if start is None:
            start = t0
        if t0 == t1:                                           # bases missing from the read
            last_indel = q1
            edits += max(0, min(q1, size) - q0)
            if anchor_end is None and q1 >= size:
                anchor_end = t0
        else:
            if text[t0:t1] != query[q0:q1]:
                changed = [q0 + i for i, (a, b) in enumerate(zip(text[t0:t1], query[q0:q1])) if a != b]
                last_change = changed[-1]
                edits += sum(q < size for q in changed)
            if anchor_end is None and q1 >= size:
                anchor_end = t0 + size - q0
        unit_end = t1
    return _Path(start, anchor_end, unit_end, edits, max(last_change, last_indel), last_indel, alignment.score)


# ------------------------------------------------------------------------------------------------------ whole locus
class _Compiled(NamedTuple):
    left: _Probe
    right: _Probe


@lru_cache(maxsize=64)
def _compile(design: "LocusDesign") -> _Compiled:
    left = _Probe(design.left_anchor, design.left_unit, design.max_edits_left)
    right = _Probe(design.right_anchor[::-1], design.right_unit[::-1], design.max_edits_right)
    pure = design.motif_used * 20

    def second_place(probe: _Probe, mirror: bool) -> bool:
        """Whether the anchor (nearly) fits a second place in the locus, or the repeat itself."""
        loose = _Probe(probe.anchor, probe.unit, min(probe.max_edits + 2, probe.size // 3))
        return any(sum(len(loose.find(t[::-1] if mirror else t)) for t in (text, reverse_complement(text))) > expected
                   for text, expected in ((design.amplicon, 1), (pure, 0)))

    # Finding such an anchor twice does not mean that the read holds two copies. A longer piece of the flank can tell.
    for probe, mirror, flank in ((left, False, design.amplicon[:design.tract_start]),
                                 (right, True, design.amplicon[design.tract_end:][::-1])):
        probe.repeated = second_place(probe, mirror)
        if probe.repeated and len(flank) > probe.size:
            anchor = flank[-WIDE_ANCHOR:]
            wide = _Probe(anchor, probe.unit, round(len(anchor) * probe.max_edits / probe.size))
            probe.wide = None if second_place(wide, mirror) else wide
    return _Compiled(left, right)


def _confirm(probe: _Probe, texts: Sequence[str], hits: Sequence[List[_Hit]]) -> Tuple[List[List[_Hit]], bool]:
    """Sort out several places of one anchor. Returns (the places to use, for each strand; whether they are copies)."""
    if not probe.repeated:
        return list(hits), True
    if probe.wide is None:
        return list(hits), False
    wide = [probe.wide.find(text) for text in texts]
    kept = [[h for h in found if any(abs(h.inner - w.inner) <= probe.k for w in sure)] for found, sure in zip(hits, wide)]
    return (kept if any(kept) else list(hits)), sum(map(len, wide)) > 1


class _Short(NamedTuple):
    begin: int
    end: int
    ambiguous: bool
    left_edits: int
    right_edits: int


def _short_repeat(read: str, design: "LocusDesign", probes: _Compiled, lo: int, hi: int) -> _Short:
    """Measure read[lo:hi] when little or nothing is left of the repeat, so that both anchors compete for the same bases.

    Both anchors are aligned as one piece, with no, one or two units between them, and the best fit is used.
    """
    lo, hi = max(0, lo), min(len(read), hi)
    text = read[lo:hi]
    size = len(design.left_anchor)
    middles = {"", design.left_unit, design.right_unit, design.left_unit + design.right_unit}
    options = [(_ALIGNER.score(text, design.left_anchor + m + design.right_anchor), m) for m in middles]
    middle = min(options, key=lambda option: (-option[0], len(option[1]), option[1]))[1]
    query = design.left_anchor + middle + design.right_anchor
    ts, qs = _ALIGNER.align(text, query)[0].coordinates.tolist()
    after = size + len(middle)                                 # where the right anchor starts in the query

    begin, end = [], []                                        # read positions at both ends of the middle part
    edits = [0, 0]
    for t0, t1, q0, q1 in zip(ts, ts[1:], qs, qs[1:]):
        for at, places in ((size, begin), (after, end)):
            if q0 <= at <= q1:
                places += [t0, t1] if q0 == q1 else [t0 + at - q0 if t1 > t0 else t0]
        if q0 == q1:
            if 0 < q0 < size or after < q0 < len(query):
                edits[q0 > size] += t1 - t0
            continue
        for q in range(q0, q1):
            if (q < size or q >= after) and (t0 == t1 or text[t0 + q - q0] != query[q]):
                edits[q >= size] += 1

    if not middle:
        a, b = min(begin), max(begin)
        return _Short(lo + a, lo + b, a != b, *edits)
    # Same rule as for longer repeats: extra copies of the repeat's own outer base count as repeat, unless the anchor
    # ends in that base too.
    a, b = max(begin), min(end)
    left, right = probes
    if not left.run and text[min(begin):a] == middle[0] * (a - min(begin)):
        a = min(begin)
    elif left.run >= max(1, left.lead) and text[b - len(middle):b] == middle:
        a = b - len(middle)
    if not right.run and text[b:max(end)] == middle[-1] * (max(end) - b):
        b = max(end)
    elif right.run >= max(1, right.lead) and text[a:a + len(middle)] == middle:
        b = a + len(middle)
    b = max(a, b)
    return _Short(lo + a, lo + b, text[a:b] != middle, *edits)


def measure_read(seq: str, qual, design: "LocusDesign", settings: "V2Settings") -> ReadResult:
    """Measure one read.

    seq        read sequence, any case; letters other than A, C, G, T count as unknown (N)
    qual       Phred values (list, array or FASTQ quality string), or None
    design     the checked marker from ``design_locus``; it holds the anchors and the differences allowed in them
    settings   ``min_read_q`` and ``max_tract_bp`` are used here; a ``max_tract_bp`` of None takes the design's value
    """
    mean_q = mean_quality(qual)

    def dropped(reason: str, strand: str = UNMATCHED, left=None, right=None) -> ReadResult:
        return ReadResult(False, reason, strand, None, None, left, right, False, mean_q)

    if not seq:
        return dropped("empty")
    if settings.min_read_q and mean_q is not None and mean_q < settings.min_read_q:
        return dropped("low_quality")

    probes = _compile(design)
    forward = str(seq).translate(_CLEAN)
    reads = (forward, reverse_complement(forward))
    mirrored = [read[::-1] for read in reads]
    all_lefts, all_rights = [probes.left.find(read) for read in reads], [probes.right.find(read) for read in mirrored]
    copies = False
    if len(all_lefts[0]) + len(all_lefts[1]) > 1:
        all_lefts, copies = _confirm(probes.left, reads, all_lefts)
    if len(all_rights[0]) + len(all_rights[1]) > 1:
        all_rights, more = _confirm(probes.right, mirrored, all_rights)
        copies = copies or more
    found = list(zip((FORWARD, REVERTED), reads, all_lefts, all_rights))     # per strand: left and right hits, best first
    n = len(forward)
    slack = 2 * len(design.motif_used)

    best = None                                                # (edits, distance, strand, read, left, right)
    for strand, read, lefts, rights in found:
        for left in lefts:
            for right in rights:
                start, inner = n - right.start, n - right.inner
                if left.start < inner and left.inner < start and left.inner <= inner + slack:
                    option = (left.edits + right.edits, inner - left.inner, strand, read, left, right)
                    if best is None or option[:2] < best[:2]:
                        best = option

    n_left = sum(len(f[2]) for f in found)
    n_right = sum(len(f[3]) for f in found)
    if best is None and n_left + n_right == 1:
        # Where the repeat is lost, the unit has nothing to fit to and may pull one anchor apart. Look for both anchors
        # side by side next to the one that was found.
        strand, read, lefts, rights = next(f for f in found if f[2] or f[3])
        reach = len(design.left_anchor) + len(design.right_anchor) + slack + 8
        lo = lefts[0].start - 8 if lefts else n - rights[0].start - reach
        short = _short_repeat(read, design, probes, lo, lo + reach + 8)
        if short.left_edits <= probes.left.max_edits and short.right_edits <= probes.right.max_edits:
            return ReadResult(True, "ok", strand, short.end - short.begin, read[short.begin:short.end], short.left_edits,
                              short.right_edits, short.ambiguous, mean_q)
    if best is None:
        if not n_left and not n_right:
            return dropped("no_anchors")
        strand = max(found, key=lambda f: len(f[2]) + len(f[3]))[0]
        left_edits = min((h.edits for f in found for h in f[2]), default=None)
        right_edits = min((h.edits for f in found for h in f[3]), default=None)
        reason = "no_right_anchor" if not n_right else "no_left_anchor" if not n_left else "wrong_order"
        return dropped(reason, strand, left_edits, right_edits)

    _, distance, strand, read, left, right = best
    if copies:
        return dropped("multiple_copies", strand, left.edits, right.edits)

    begin, end, ambiguous = left.inner, n - right.inner, left.ambiguous or right.ambiguous
    if distance < slack:
        short = _short_repeat(read, design, probes, left.start - 8, n - right.start + 8)
        begin, end, ambiguous = short.begin, short.end, ambiguous or short.ambiguous
    limit = settings.max_tract_bp if settings.max_tract_bp is not None else design.max_tract_bp
    if end - begin > limit:
        return dropped("too_long", strand, left.edits, right.edits)
    return ReadResult(True, "ok", strand, end - begin, read[begin:end], left.edits, right.edits,
                      ambiguous, mean_q)
