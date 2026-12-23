"""Accuracy of engine v2 on synthetic nanopore-like reads (fixed seeds). These numbers describe the software on simulated
reads; they are not a validation on real samples."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from motif_pipeline.config import V2Settings
from motif_pipeline.tract.measure import measure_read
from motif_pipeline.tract.reference import design_locus
from motif_pipeline.tract.simulate import random_locus, simulate_reads, write_fastq

SETTINGS = V2Settings()
LOCI = 5
DRAWS = 200                                                    # samples of 50 reads per condition


def make(motif, units, flank="clean", seed=0):
    locus = random_locus(motif, units, flank=flank, seed=seed)
    return design_locus("TEST", motif, locus.seq1, locus.seq2, locus.reference)


def real(name, region=True, motif=None, **settings):
    """One of the five markers of the template, with or without its repeat_region."""
    examples = Path(__file__).resolve().parents[1] / "examples"
    m = json.loads((examples / "emast_marker.json").read_text(encoding="utf-8"))["markers"][name]
    lines = (examples / m["reference"]).read_text().splitlines()
    ref = "".join(line.strip() for line in lines if not line.startswith(">"))
    return design_locus(name, motif or m["motif"], m["seq1"], m["seq2"], ref, m["repeat_region"] if region else None,
                        **settings)


def lengths(design, alleles, n, quality, seed):
    reads = simulate_reads(design.amplicon[:design.tract_start], alleles, design.amplicon[design.tract_end:], n,
                           quality=quality, seed=seed)
    return [measure_read(r.seq, r.qual, design, SETTINGS) for r in reads]


def most_common(values):
    top = Counter(values).most_common(2)
    return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None


def draws(pool, rng, n=50):
    pool = np.array(pool)
    return [pool[rng.choice(len(pool), n, replace=False)].tolist() for _ in range(DRAWS // LOCI)]


def condition(motif, units, flank, quality, reads=300):
    """(share of measured reads, share of reads with the exact length, share of 50-read samples with the right mode)"""
    rng = np.random.default_rng(1)
    kept = exact = right = 0
    for i in range(LOCI):
        d = make(motif, units, flank, seed=100 + i)
        ok = [r.tract_bp - d.ref_tract_bp for r in lengths(d, d.ref_tract, reads, quality, seed=i) if r.ok]
        kept += len(ok)
        exact += ok.count(0)
        right += sum(most_common(sample) == 0 for sample in draws(ok, rng))
    return kept / (LOCI * reads), exact / kept, right / DRAWS


# Repeats of about 60 bp. The last number is the lowest accepted share of reads with the exact length at Q20.
@pytest.mark.parametrize("motif, units, exact20", [("AC", 30, 0.66), ("AAG", 20, 0.66), ("AAAG", 15, 0.60),
                                                   ("AGAT", 15, 0.66), ("AAAAG", 12, 0.53), ("AAAAAG", 10, 0.48)])
@pytest.mark.parametrize("quality", [20, 25])
def test_most_common_length_of_50_reads(motif, units, exact20, quality):
    kept, exact, right = condition(motif, units, "clean", quality)
    assert kept >= 0.99
    assert exact >= exact20 + (0.15 if quality == 25 else 0)
    assert right >= 0.99


@pytest.mark.parametrize("motif, flank", [("AAAG", "run_left"), ("GAAA", "run_right"), ("AAAG", "rich")])
def test_difficult_flanks(motif, flank):
    """10 identical bases right next to the repeat, and flanks that are rich in the letters of the motif."""
    kept, exact, right = condition(motif, 15, flank, 20)
    assert kept >= 0.99 and exact >= 0.60 and right >= 0.99


def test_low_quality_reads_are_still_mostly_kept():
    kept, exact, _ = condition("AAAG", 15, "clean", 15)
    assert kept >= 0.97 and exact >= 0.30


@pytest.mark.parametrize("quality", [20, 25])
def test_alleles_one_base_or_one_unit_apart(quality):
    rng = np.random.default_rng(2)
    middle = 28
    seen, mixed, gained = Counter(), Counter(), Counter()
    for i in range(LOCI):
        d = make("AAAG", 15, seed=200 + i)
        ref, bp = d.ref_tract, d.ref_tract_bp
        alleles = {-4: ref[:middle] + ref[middle + 4:], -1: ref[:middle] + ref[middle + 1:], 0: ref,
                   1: ref[:middle] + "A" + ref[middle:], 4: ref + "AAAG"}
        pools = {shift: [r.tract_bp for r in lengths(d, tract, 300, quality, seed=10 * i + shift + 4) if r.ok]
                 for shift, tract in alleles.items()}
        for shift in (-4, -1, 1, 4):
            seen[shift] += sum(most_common(sample) == bp + shift for sample in draws(pools[shift], rng))
            for _ in range(DRAWS // LOCI):                     # 35 reads of one allele and 15 of the other
                normal = Counter(rng.choice(pools[0], 50, replace=False).tolist())
                tumour = Counter(rng.choice(pools[0], 35, replace=False).tolist()
                                 + rng.choice(pools[shift], 15, replace=False).tolist())
                mixed[shift] += most_common(tumour.elements()) == bp
                gained[shift] += max(set(tumour) | set(normal), key=lambda x: tumour[x] - normal[x]) == bp + shift
    for shift in (-4, -1, 1, 4):
        assert seen[shift] / DRAWS >= 0.99                     # one allele alone
        if abs(shift) == 4 or quality == 25:
            assert mixed[shift] / DRAWS >= 0.95
            assert gained[shift] / DRAWS >= 0.95
        else:                                                  # 1 bp apart at Q20: read errors hide part of the signal
            assert mixed[shift] / DRAWS >= 0.80
            assert gained[shift] / DRAWS >= 0.70


def test_every_way_to_write_the_motif_gives_the_same_reads_the_same_length():
    locus = random_locus("AAAG", 15, seed=5)
    reads = simulate_reads(locus.left, "AAAG" * 13, locus.right, 150, quality=20, seed=6)
    results = set()
    for motif in ("AAAG", "AAGA", "AGAA", "GAAA", "CTTT", "TTTC", "TTCT", "TCTT"):
        d = design_locus("X", motif, locus.seq1, locus.seq2, locus.reference)
        results.add(tuple(measure_read(r.seq, r.qual, d, SETTINGS).tract_bp for r in reads))
    assert len(results) == 1
    assert most_common(results.pop()) == 52


@pytest.mark.parametrize("name, bp", [("D20S82", 96), ("D20S85", 70), ("D9S242", 75)])
def test_real_markers_without_repeat_region(name, bp):
    """However the motif is written, the same reads give the same length as with the repeat_region of the template."""
    given = [r.tract_bp for r in lengths(real(name), real(name).ref_tract, 200, 20, 3)]
    assert most_common(x for x in given if x) == bp
    for motif in ("AAAG", "AGAA", "TTTC"):
        d = real(name, False, motif)
        assert [r.tract_bp for r in lengths(d, d.ref_tract, 200, 20, 3)] == given


@pytest.mark.parametrize("name", ["D20S85", "D9S242", "MYCL1"])
def test_shorter_anchor_keeps_reads_that_end_inside_a_primer(name):
    """The right anchor of these markers reaches into the seq2 primer. Reads that lost the last 5 bases of the product are
    dropped with 25 bases of anchor and measured correctly with 18."""
    d = real(name)
    left, right = d.amplicon[:d.tract_start], d.amplicon[d.tract_end:-5]
    reads = simulate_reads(left, d.ref_tract, right, 150, quality=20, seed=5, extra=(0, 0))
    kept = {}
    for size in (25, 18):
        shorter = real(name, anchor_len=size)
        kept[size] = [r.tract_bp for r in (measure_read(x.seq, x.qual, shorter, SETTINGS) for x in reads) if r.ok]
    assert len(kept[25]) <= 5
    assert len(kept[18]) >= 0.75 * 150 and most_common(kept[18]) == d.ref_tract_bp


def test_compound_repeat_at_q20():
    locus = random_locus("AAAG", 8, seed=7)
    tract = "AAAG" * 8 + "CTGT" + "AAAG" * 6
    d = design_locus("X", "AAAG", locus.seq1, locus.seq2, locus.left + tract + locus.right)
    assert most_common(r.tract_bp for r in lengths(d, tract, 200, 20, 1)) == 60
    assert most_common(r.tract_bp for r in lengths(d, tract[4:], 200, 20, 2)) == 56


@pytest.mark.parametrize("flank", ["clean", "rich", "run_left", "run_right"])
def test_lost_repeats_are_still_measured(flank):
    """Without a repeat the two anchors touch, and an error there must not make the read look like it lacks an anchor."""
    kept = right = 0
    for i in range(20):
        d = make("AAAG", 12, flank, seed=300 + i)
        results = lengths(d, "", 20, 20, seed=i)
        kept += sum(r.ok for r in results)
        right += sum(r.tract_bp == 0 for r in results)
    assert kept / 400 >= 0.99
    assert right / kept >= 0.90


# ------------------------------------------------------------------------------------------------------- the simulator
@pytest.mark.parametrize("motif", ["AG", "AAG", "AAAG", "AGAT", "AAAAAG"])
def test_clean_flanks_hold_no_second_stretch_of_the_motif(motif):
    for seed in range(150):
        locus = random_locus(motif, 12, seed=seed)
        d = design_locus("X", motif, locus.seq1, locus.seq2, locus.reference)
        assert d.ref_tract == locus.tract and d.amplicon == locus.reference


def test_simulated_reads_are_reproducible_and_have_the_asked_quality():
    locus = random_locus(seed=1)
    alleles = [(locus.tract, 0.7), (locus.tract[8:], 0.3)]
    one = simulate_reads(locus.left, alleles, locus.right, 600, quality=20, seed=3)
    assert one == simulate_reads(locus.left, alleles, locus.right, 600, quality=20, seed=3)
    assert one != simulate_reads(locus.left, alleles, locus.right, 600, quality=20, seed=4)
    assert 0.63 < sum(r.allele == 0 for r in one) / 600 < 0.77
    assert 0.43 < sum(r.strand == "Forward" for r in one) / 600 < 0.57
    assert {r.tract_bp for r in one} == {60, 52}
    results = [measure_read(r.seq, r.qual, make("AAAG", 15, seed=1), SETTINGS) for r in one]
    assert 19.5 < np.mean([r.mean_q for r in results]) < 20.5


def test_error_free_reads():
    locus = random_locus("AGAT", 9, seed=2)
    d = design_locus("X", "AGAT", locus.seq1, locus.seq2, locus.reference)
    for read in simulate_reads(locus.left, locus.tract, locus.right, 40, quality=None, seed=1):
        r = measure_read(read.seq, read.qual, d, SETTINGS)
        assert (r.tract_seq, r.strand, r.left_edits, r.right_edits) == (locus.tract, read.strand, 0, 0)


@pytest.mark.parametrize("name", ["reads.fastq", "reads.fastq.gz"])
def test_write_fastq(tmp_path, name):
    import gzip
    locus = random_locus(seed=1)
    reads = simulate_reads(locus.left, locus.tract, locus.right, 5, seed=1, name_prefix="s_")
    path = tmp_path / name
    assert write_fastq(reads, path) == 5
    first = path.read_bytes()
    write_fastq(reads, path)
    assert path.read_bytes() == first
    text = (gzip.decompress(first) if name.endswith("gz") else first).decode()
    lines = text.splitlines()
    assert len(lines) == 20 and lines[0] == "@s_1" and lines[1] == reads[0].seq
    assert [ord(c) - 33 for c in lines[3]] == reads[0].qual
