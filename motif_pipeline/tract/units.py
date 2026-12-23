"""Describe a measured repeat in units: whole, extra, perfect and interrupted.

Nothing here changes the measured length. The boundaries come from :mod:`measure`; this module only labels what lies
between them.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Tuple

__all__ = ["unit_label", "describe_tract", "consensus_structure", "tract_structure"]

# One piece of the repeat: (type, sequence); type is "perfect", "sub", "ins" or "del".
_Unit = Tuple[str, str]


def unit_label(tract_bp: int, k: int) -> str:
    """Length in units: (60, 4) -> "15", (61, 4) -> "15+1bp"."""
    if k < 1:
        raise ValueError("The motif length must be at least 1.")
    if tract_bp < 0:
        raise ValueError("The repeat length cannot be negative.")
    whole, extra = divmod(int(tract_bp), int(k))
    return f"{whole}+{extra}bp" if extra else str(whole)


def _cut_into_units(piece: str, motif: str, n_units: int) -> Tuple[int, List[str]]:
    """Best way to read ``piece`` as ``n_units`` damaged units: (number of single-base differences, unit sequences)."""
    k = len(motif)
    target = motif * n_units
    rows, cols = len(target) + 1, len(piece) + 1
    cost = [list(range(cols))]
    for i in range(1, rows):
        above, row = cost[-1], [i]
        want = target[i - 1]
        for j in range(1, cols):
            row.append(min(above[j - 1] + (want != piece[j - 1]), above[j] + 1, row[j - 1] + 1))
        cost.append(row)
    # Walk back and note where each unit starts. On a tie, a changed base comes before a missing or an extra one.
    i, j = rows - 1, cols - 1
    starts = [0] * (n_units + 1)
    starts[n_units] = j
    while i > 0:
        if j > 0 and cost[i][j] == cost[i - 1][j - 1] + (target[i - 1] != piece[j - 1]):
            i, j = i - 1, j - 1
        elif cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
            continue
        if i % k == 0:
            starts[i // k] = j
    starts[0] = 0
    return cost[-1][-1], [piece[starts[u]:starts[u + 1]] for u in range(n_units)]


def _damaged_units(piece: str, motif: str) -> List[_Unit]:
    """Label a stretch that holds no perfect unit."""
    k = len(motif)
    if len(piece) > 12 * k:                      # a long foreign stretch: cut it into motif-sized pieces
        parts = [piece[i:i + k] for i in range(0, len(piece), k)]
    else:
        low = max(1, len(piece) // k)
        options = [_cut_into_units(piece, motif, n) for n in sorted({low, max(1, -(-len(piece) // k))})]
        parts = min(options, key=lambda option: option[0])[1]
    label = lambda part: "sub" if len(part) == k else ("ins" if len(part) > k else "del")
    return [(label(part), part) for part in parts]


def _split_units(tract: str, motif: str) -> List[_Unit]:
    """Cut a repeat into perfect units and interrupted units, from left to right."""
    k, n = len(motif), len(tract)
    if tract == motif * (n // k):
        return [("perfect", motif)] * (n // k)
    units: List[_Unit] = []
    pos = 0
    while pos < n:
        if tract.startswith(motif, pos):
            units.append(("perfect", motif))
            pos += k
            continue
        nxt = tract.find(motif, pos)
        piece = tract[pos:nxt] if nxt >= 0 else tract[pos:]
        if 2 * len(piece) < k and nxt >= 0:      # one or two extra bases in front of a unit
            units.append(("ins", piece + motif))
            pos = nxt + k
        elif 2 * len(piece) < k and units and units[-1][0] == "perfect":     # extra bases after the last unit
            units[-1] = ("ins", motif + piece)
            pos = n
        else:
            units.extend(_damaged_units(piece, motif))
            pos += len(piece)
    return units


def describe_tract(tract_seq: str, motif_used: str) -> Dict[str, object]:
    """Describe one measured repeat.

    whole_units, extra_bp     length divided by the motif length, and the bases left over
    perfect_units             units identical to the motif
    interrupted_units         units with a changed, extra or missing base
    purity                    perfect units / all units (0 for an empty repeat)
    interruptions             list of {"unit": position counted from 1, "type": "sub" | "ins" | "del", "seq": bases}
    """
    tract, motif = tract_seq.upper(), motif_used.upper()
    if not motif:
        raise ValueError("The motif is empty.")
    units = _split_units(tract, motif)
    perfect = sum(1 for kind, _ in units if kind == "perfect")
    return {
        "whole_units": len(tract) // len(motif),
        "extra_bp": len(tract) % len(motif),
        "perfect_units": perfect,
        "interrupted_units": len(units) - perfect,
        "purity": perfect / len(units) if units else 0.0,
        "interruptions": [{"unit": i, "type": kind, "seq": seq}
                          for i, (kind, seq) in enumerate(units, 1) if kind != "perfect"],
    }


def tract_structure(tract_seq: str, motif_used: str) -> str:
    """Short notation of a repeat, e.g. "[AAAG]7 AACG [AAAG]7"."""
    out: List[str] = []
    run = 0
    motif = motif_used.upper()
    for kind, seq in _split_units(tract_seq.upper(), motif) + [("end", "")]:
        if kind == "perfect":
            run += 1
            continue
        if run:
            out.append(f"[{motif}]{run}")
            run = 0
        if seq:
            out.append(seq)
    return " ".join(out)


def consensus_structure(seqs: Iterable[str], motif_used: str) -> Tuple[str, str]:
    """Majority sequence of repeats that have the same length, and its short notation.

    Each position takes the base seen in most reads; a tie goes to the base of the most frequent whole sequence.
    An empty input, or repeats of length 0, give ("", "").
    """
    reads = [s.upper() for s in seqs]
    if not reads:
        return "", ""
    if len({len(s) for s in reads}) > 1:
        raise ValueError("consensus_structure needs repeats of the same length.")
    favourite = min(Counter(reads).items(), key=lambda item: (-item[1], item[0]))[0]
    consensus = []
    for column, preferred in zip(zip(*reads), favourite):
        counts = Counter(column)
        counts.pop("N", None)
        top = max(counts.values(), default=0)
        best = sorted(base for base, count in counts.items() if count == top)
        consensus.append(preferred if preferred in best or not best else best[0])
    sequence = "".join(consensus)
    return sequence, tract_structure(sequence, motif_used)
