"""Synthetic nanopore-like reads for tests and for the example data.

The error model is simple on purpose. For a read quality Q the error rate per base is ``10 ** (-Q / 10)``, split into
40% substitutions, 35% deletions and 25% insertions (half of the insertions copy the base before them, half add a
random base). Inside a run of three or more identical bases, deletions and copied bases are more frequent, as in real
nanopore reads: the rate is multiplied by ``1 + homopolymer_bias * (run length - 2)``.

Synthetic reads show how the software behaves. They do not replace a test on real samples.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple, Union

import numpy as np

__all__ = ["SimRead", "SimLocus", "simulate_reads", "random_locus", "reverse_complement", "write_fastq"]

_BASES = np.frombuffer(b"ACGT", dtype=np.uint8)
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")

SUBSTITUTION_SHARE, DELETION_SHARE, INSERTION_SHARE = 0.40, 0.35, 0.25

Alleles = Union[str, Sequence[Tuple[str, float]]]


@dataclass
class SimRead:
    """One synthetic read and the truth behind it."""
    name: str
    seq: str
    qual: List[int]
    strand: str            # "Forward" (reads seq1 -> seq2) or "Reverted"
    allele: int            # index of the allele the read was drawn from
    tract_bp: int          # repeat length of the molecule, before read errors
    read_tract_bp: int     # number of bases the read has inside the repeat, after read errors


@dataclass(frozen=True)
class SimLocus:
    """A made-up marker: primers, reference and the three parts of the reference."""
    motif: str
    seq1: str
    seq2: str
    left: str              # from the outer end of seq1 to the repeat
    tract: str
    right: str             # from the repeat to the outer end of seq2

    @property
    def reference(self) -> str:
        return self.left + self.tract + self.right


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _random_bases(rng: np.random.Generator, n: int, weights=None) -> str:
    return _BASES[rng.choice(4, size=n, p=weights)].tobytes().decode()


def _run_lengths(codes: np.ndarray) -> np.ndarray:
    """Length of the run of identical bases that each base belongs to."""
    n = len(codes)
    if n == 0:
        return np.zeros(0, dtype=int)
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    lengths = np.diff(np.r_[starts, n])
    return np.repeat(lengths, lengths)


def _add_errors(template: str, in_tract: np.ndarray, error_rate: float, bias: float, rng: np.random.Generator):
    """Return (read sequence, number of read bases that come from the repeat)."""
    codes = np.searchsorted(_BASES, np.frombuffer(template.encode(), dtype=np.uint8))
    n = len(codes)
    more = 1.0 + bias * np.clip(_run_lengths(codes) - 2, 0, None)
    draw = rng.random((n, 4))
    kept = draw[:, 0] >= error_rate * DELETION_SHARE * more
    changed = draw[:, 1] < error_rate * SUBSTITUTION_SHARE
    copied = kept & (draw[:, 2] < error_rate * INSERTION_SHARE * 0.5 * more)
    added = kept & (draw[:, 3] < error_rate * INSERTION_SHARE * 0.5)
    out = np.empty((n, 3), dtype=np.int64)
    out[:, 0] = np.where(changed, (codes + rng.integers(1, 4, n)) % 4, codes)
    out[:, 1] = codes
    out[:, 2] = rng.integers(0, 4, n)
    use = np.column_stack([kept, copied, added])
    return _BASES[out[use]].tobytes().decode(), int(use[in_tract].sum())


def _qualities(n: int, error_rate: float, rng: np.random.Generator) -> List[int]:
    """Quality values that vary along the read and whose mean error probability is ``error_rate``."""
    if n == 0:
        return []
    spread = rng.lognormal(0.0, 0.5, n)
    p = np.clip(error_rate * spread / spread.mean(), 1e-6, 0.75)
    return np.clip(np.rint(-10.0 * np.log10(p)), 1, 60).astype(int).tolist()


def _allele_list(alleles: Alleles) -> Tuple[List[str], np.ndarray]:
    if isinstance(alleles, str):
        return [alleles.upper()], np.array([1.0])
    tracts = [str(t).upper() for t, _ in alleles]
    weights = np.array([float(w) for _, w in alleles])
    if not tracts or weights.min() < 0 or weights.sum() <= 0:
        raise ValueError("Give at least one allele, with weights that are not negative and add up to more than 0.")
    return tracts, weights / weights.sum()


def simulate_reads(left: str, alleles: Alleles, right: str, n_reads: int, *, quality: float = 20.0, seed: int = 0,
                   reverse_fraction: float = 0.5, extra: Tuple[int, int] = (20, 50), homopolymer_bias: float = 0.5,
                   name_prefix: str = "read") -> List[SimRead]:
    """Simulate reads of one amplicon.

    left, right        sequence before and after the repeat, both on the seq1 -> seq2 strand
    alleles            one repeat sequence, or a list of (repeat sequence, weight) for a mixture
    quality            read quality Q; ``None`` or infinity gives reads without errors
    reverse_fraction   share of reads on the opposite strand
    extra              smallest and largest number of random bases added at each end of the molecule
    seed               the same seed always gives the same reads
    """
    rng = np.random.default_rng([seed, 1])          # a different stream than random_locus with the same seed
    tracts, weights = _allele_list(alleles)
    left, right = left.upper(), right.upper()
    if quality is not None and quality < 0:
        raise ValueError("quality must be 0 or higher.")
    error_rate = 0.0 if quality is None else float(10 ** (-quality / 10))
    picks = rng.choice(len(tracts), size=n_reads, p=weights)
    flips = rng.random(n_reads) < reverse_fraction
    reads = []
    for i in range(n_reads):
        tract = tracts[picks[i]]
        before = _random_bases(rng, int(rng.integers(extra[0], extra[1] + 1))) + left
        after = right + _random_bases(rng, int(rng.integers(extra[0], extra[1] + 1)))
        template = before + tract + after
        if error_rate > 0:
            in_tract = np.zeros(len(template), dtype=bool)
            in_tract[len(before):len(before) + len(tract)] = True
            seq, observed = _add_errors(template, in_tract, error_rate, homopolymer_bias, rng)
        else:
            seq, observed = template, len(tract)
        if flips[i]:
            seq = reverse_complement(seq)
        reads.append(SimRead(name=f"{name_prefix}{i + 1}", seq=seq, qual=_qualities(len(seq), error_rate, rng),
                             strand="Reverted" if flips[i] else "Forward", allele=int(picks[i]), tract_bp=len(tract),
                             read_tract_bp=observed))
    return reads


FLANKS = ("clean", "rich", "run_left", "run_right")


def random_locus(motif: str = "AAAG", units: int = 15, *, flank: str = "clean", seed: int = 0, flank_len: int = 40,
                 primer_len: int = 20, run_len: int = 10) -> SimLocus:
    """Make a random marker for tests.

    flank="clean"       random bases without a short stretch of the motif (2 or more units and at least 6 bases); the
                        base next to the repeat does not continue it
    flank="rich"        80% of the bases next to the repeat are letters of the motif (A/G-rich for AAAG)
    flank="run_left"    the first base of the motif is repeated ``run_len`` times right before the repeat
    flank="run_right"   the last base of the motif is repeated ``run_len`` times right after the repeat
    """
    if flank not in FLANKS:
        raise ValueError(f"flank must be one of {', '.join(FLANKS)}")
    rng = np.random.default_rng([seed, 2])
    motif = motif.upper()
    letters = sorted(set(motif))
    others = [b for b in "ACGT" if b not in letters]

    def not_like(avoid: str) -> str:
        return str(rng.choice([b for b in "ACGT" if b not in avoid]))

    if flank == "rich":
        weights = [(0.8 / len(letters) if b in letters else 0.2 / len(others)) if others else 0.25 for b in "ACGT"]
        left, right = _random_bases(rng, flank_len, weights), _random_bases(rng, flank_len, weights)
    else:
        ends, k = motif[0] + motif[-1], len(motif)
        stretches = [(motif * 8)[i:i + max(2 * k, 6)] for i in range(k)]
        while True:
            left = _random_bases(rng, flank_len - 1) + not_like(ends)
            right = not_like(ends) + _random_bases(rng, flank_len - 1)
            beside = left + motif[:-1] + "-" + motif[1:] + right
            if flank != "clean" or not any(stretch in beside for stretch in stretches):
                break
        if flank == "run_left":
            left = left[run_len:] + motif[0] * run_len
        elif flank == "run_right":
            right = motif[-1] * run_len + right[:-run_len]
    seq1, seq2_site = _random_bases(rng, primer_len), _random_bases(rng, primer_len)
    return SimLocus(motif=motif, seq1=seq1, seq2=reverse_complement(seq2_site), left=seq1 + left,
                    tract=motif * units, right=right + seq2_site)


def write_fastq(reads: Iterable, path) -> int:
    """Write reads (SimRead, or anything with ``name``, ``seq`` and ``qual``) to a FASTQ file; .gz is compressed.

    Returns the number of reads written.
    """
    path = str(path)
    n = 0

    def text(read) -> str:
        qual = "".join(chr(33 + max(0, min(93, int(q)))) for q in read.qual)
        return f"@{read.name}\n{read.seq}\n+\n{qual}\n"

    if path.endswith(".gz"):
        # mtime=0 and an empty file name keep the bytes identical from run to run
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as handle:
            for read in reads:
                handle.write(text(read).encode())
                n += 1
    else:
        with open(path, "w", newline="\n") as handle:
            for read in reads:
                handle.write(text(read))
                n += 1
    return n
