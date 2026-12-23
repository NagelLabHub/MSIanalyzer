"""Measuring single reads: boundaries, strands, drop reasons and difficult reads."""
import json
import random
from pathlib import Path

import numpy as np
import pytest
from Bio.Align import PairwiseAligner

from motif_pipeline.config import V2Settings
from motif_pipeline.tract import measure as M
from motif_pipeline.tract.measure import REASONS, make_aligner, mean_quality, measure_read
from motif_pipeline.tract.measure import reverse_complement as rc
from motif_pipeline.tract.reference import design_locus
from motif_pipeline.tract.simulate import random_locus, simulate_reads

SETTINGS = V2Settings()
JUNK5, JUNK3 = "GATTACCAGCTTGGCATACCGT", "CCATGTTAGGCACTTGACGTAA"


def make(motif="AAAG", units=15, flank="clean", seed=1, **kwargs):
    locus = random_locus(motif, units, flank=flank, seed=seed)
    return design_locus("TEST", motif, locus.seq1, locus.seq2, locus.reference, **kwargs)


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TEMPLATE = json.loads((EXAMPLES / "emast_marker.json").read_text(encoding="utf-8"))["markers"]


def real(name, **settings):
    """One of the five markers of the template."""
    m = TEMPLATE[name]
    lines = (EXAMPLES / m["reference"]).read_text().splitlines()
    ref = "".join(line.strip() for line in lines if not line.startswith(">"))
    return design_locus(name, m["motif"], m["seq1"], m["seq2"], ref, m["repeat_region"], **settings)


def parts(d):
    return d.amplicon[:d.tract_start], d.amplicon[d.tract_end:]


def read_of(d, tract, left=None, right=None):
    a, b = parts(d)
    return JUNK5 + (a if left is None else left) + tract + (b if right is None else right) + JUNK3


def length(d, seq, qual=None, settings=SETTINGS):
    r = measure_read(seq, qual, d, settings)
    assert r.ok, r.reason
    assert r.reason == "ok" and len(r.tract_seq) == r.tract_bp
    return r.tract_bp


# ------------------------------------------------------------------------------------------------------- plain reads
def test_result_fields_and_strands():
    d = make()
    seq = read_of(d, "AAAG" * 12)
    for text, strand in ((seq, "Forward"), (rc(seq), "Reverted")):
        r = measure_read(text, [20] * len(text), d, SETTINGS)
        assert (r.ok, r.reason, r.strand, r.tract_bp, r.tract_seq) == (True, "ok", strand, 48, "AAAG" * 12)
        assert (r.left_edits, r.right_edits, r.ambiguous) == (0, 0, False)
        assert r.mean_q == pytest.approx(20.0)


def test_lower_case_u_and_unknown_letters():
    d = make()
    seq = read_of(d, "AAAG" * 12)
    assert length(d, seq.lower()) == 48
    assert length(d, seq.replace("T", "U")) == 48
    i = seq.index("AAAG" * 12)
    r = measure_read(seq[:i + 9] + "N" + seq[i + 10:], None, d, SETTINGS)
    assert r.tract_bp == 48 and r.tract_seq[9] == "N"
    # an unknown base in the anchor counts as one difference
    r = measure_read(seq[:i - 5] + "R" + seq[i - 4:], None, d, SETTINGS)
    assert (r.tract_bp, r.left_edits, r.right_edits) == (48, 1, 0)
    assert not measure_read("N" * 300, None, d, SETTINGS).ok


@pytest.mark.parametrize("units", [0, 1, 2, 3, 5, 15, 30, 60, 65])
@pytest.mark.parametrize("flank", ["clean", "rich", "run_left", "run_right"])
def test_lost_short_and_long_repeats(units, flank):
    for seed in range(4):
        d = make(flank=flank, seed=seed)
        seq = read_of(d, d.motif_used * units)
        assert length(d, seq) == 4 * units
        assert length(d, rc(seq)) == 4 * units


@pytest.mark.parametrize("bp", [1, 2, 3, 5, 6, 7, 9])
def test_very_short_repeats_that_are_not_whole_units(bp):
    d = make(seed=2)
    assert abs(length(d, read_of(d, ("AAAG" * 3)[:bp])) - bp) <= 1


def test_length_limit():
    d = make(units=10)                                         # limit: the larger of 4 x 40 and 40 + 200
    assert d.max_tract_bp == 240
    assert length(d, read_of(d, "AAAG" * 60)) == 240
    r = measure_read(read_of(d, "AAAG" * 61), None, d, SETTINGS)
    assert (r.ok, r.reason, r.tract_bp, r.tract_seq) == (False, "too_long", None, None)
    assert length(d, read_of(d, "AAAG" * 61), settings=V2Settings(max_tract_bp=244)) == 244
    assert measure_read(read_of(d, "AAAG" * 20), None, d, V2Settings(max_tract_bp=79)).reason == "too_long"


def test_long_reads_with_extra_sequence_on_both_ends():
    d = make()
    rng = random.Random(1)
    extra = ["".join(rng.choices("ACGT", k=20000)) for _ in range(2)]
    seq = extra[0] + read_of(d, "AAAG" * 18) + extra[1]
    assert length(d, seq) == 72 and length(d, rc(seq)) == 72


# ------------------------------------------------------------------------------------------------------- dropped reads
def test_drop_reasons():
    d = make()
    a, b = parts(d)
    tract = "AAAG" * 15
    amplicon = a + tract + b
    cases = {
        "empty": "",
        "no_anchors": "ACGTTGCA" * 40,
        "no_left_anchor": tract + b + JUNK3,
        "no_right_anchor": JUNK5 + a + tract,
        "wrong_order": JUNK5 + b + JUNK3 + a + JUNK5,
        "multiple_copies": amplicon + JUNK5 + amplicon,
        "too_long": a + "AAAG" * 100 + b,
    }
    for reason, seq in cases.items():
        for text in (seq, rc(seq)):
            r = measure_read(text, None, d, SETTINGS)
            assert (r.ok, r.reason, r.tract_bp, r.tract_seq) == (False, reason, None, None)
    assert set(cases) | {"ok", "low_quality"} == set(REASONS)


@pytest.mark.parametrize("seq", ["A", "ACGT", "AAAG" * 5, "N", "ACGTACGTACGTACGTACGTACG"])
def test_very_short_reads(seq):
    r = measure_read(seq, [30] * len(seq), make(), SETTINGS)
    assert not r.ok and r.reason == "no_anchors" and r.strand == "Unmatched"


def test_read_that_starts_or_ends_inside_an_anchor():
    d = make()
    a, b = parts(d)
    tract = "AAAG" * 15
    for missing in range(26):                                  # outer bases of the left anchor that are cut off
        r = measure_read(a[-(25 - missing):] * (missing < 25) + tract + b, None, d, SETTINGS)
        if missing <= 3:
            assert r.tract_bp == 60 and r.left_edits == missing
        else:
            assert r.reason == "no_left_anchor"
        r = measure_read(a + tract + b[:25 - missing], None, d, SETTINGS)
        if missing <= 3:
            assert r.tract_bp == 60 and r.right_edits == missing
        else:
            assert r.reason == "no_right_anchor"


def test_two_copies_in_one_read():
    d = make()
    a, b = parts(d)
    one, two = a + "AAAG" * 15 + b, a + "AAAG" * 11 + b
    for seq in (one + two, one + rc(two), rc(one) + JUNK5 + one, one + JUNK3 + a + "AAAG" * 6, b + JUNK5 + one):
        assert measure_read(seq, None, d, SETTINGS).reason == "multiple_copies"


def test_broken_copy_before_a_full_copy_of_a_marker_with_a_repeat_like_anchor():
    """The left anchor of MYCL1 looks like its own repeat, so finding it twice is not enough to call two copies."""
    d = real("MYCL1")
    a, b = parts(d)
    full = a + d.ref_tract + b
    for cut in range(len(a) + 5, len(a) + d.ref_tract_bp - 5):
        for text in (full[:cut] + full, JUNK5 + rc(full[:cut] + full)):
            assert measure_read(text, None, d, SETTINGS).reason == "multiple_copies"
        # the broken copy has also lost its start: two copies, or the length of the full copy, but never a mixture
        r = measure_read(full[25:cut] + full, None, d, SETTINGS)
        assert r.reason == "multiple_copies" or r.tract_bp == d.ref_tract_bp


def test_broken_copy_before_a_full_copy_with_sequencing_errors():
    """The broken copy has lost both ends. Most of these reads can be measured, and then with the length of the full copy."""
    for anchor_len in (18, 25):
        d = real("MYCL1", anchor_len=anchor_len)
        a, b = parts(d)
        full, results = a + d.ref_tract + b, []
        for cut in range(len(a) + 5, len(a) + d.ref_tract_bp - 5, 6):
            joined = simulate_reads("", full[25:cut] + full, "", 12, quality=20, seed=cut)
            results += [measure_read(r.seq, r.qual, d, SETTINGS) for r in joined]
        ok = [r.tract_bp for r in results if r.ok]
        assert len(ok) > 0.7 * len(results)
        assert sum(abs(bp - d.ref_tract_bp) > 5 for bp in ok) <= 0.02 * len(results)


def test_normal_reads_of_a_marker_with_a_repeat_like_anchor_are_kept():
    d = real("MYCL1")
    a, b = parts(d)
    for quality in (13, 20):
        reads = simulate_reads(a, d.ref_tract, b, 300, quality=quality, seed=4)
        results = [measure_read(r.seq, r.qual, d, SETTINGS) for r in reads]
        assert sum(r.reason == "multiple_copies" for r in results) == 0
        assert sum(r.ok for r in results) >= (0.90 if quality == 13 else 0.98) * 300


def test_reads_that_lost_one_side_get_no_length():
    """MYCL1 with the largest max_edits that is accepted: a read that starts inside the repeat must not be measured."""
    d = real("MYCL1", max_edits=4)
    a, b = parts(d)
    full = a + d.ref_tract + b
    for start in range(len(a) + 1, len(a) + d.ref_tract_bp):
        for text in (full[start:], JUNK5 + full[start:], rc(full[start:])):
            assert not measure_read(text, None, d, SETTINGS).ok
        assert not measure_read(full[:start], None, d, SETTINGS).ok
    noisy = [r for start in range(len(a) + 1, len(a) + d.ref_tract_bp, 5)
             for r in simulate_reads("", full[start:], "", 15, quality=20, seed=start, extra=(0, 5))]
    for name, settings, most in (("MYCL1", {}, 0), ("MYCL1", {"max_edits": 4}, len(noisy) // 100)):
        d = real(name, **settings)
        assert sum(measure_read(r.seq, r.qual, d, SETTINGS).ok for r in noisy) <= most


def test_anchor_with_a_second_place_in_the_locus_is_not_taken_for_a_second_copy():
    locus = random_locus("AAAG", 15, seed=6)
    right = locus.right[:30] + locus.left[-25:-10] + "T" + locus.left[-9:] + locus.right[30:]
    d = design_locus("X", "AAAG", locus.seq1, locus.seq2, locus.left + locus.tract + right)
    assert any("second place" in w for w in d.warnings)
    assert length(d, JUNK5 + locus.left + "AAAG" * 13 + right + JUNK3) == 52


def test_quality_filter():
    d = make()
    seq = read_of(d, "AAAG" * 15)
    bad = [10] * len(seq)
    assert measure_read(seq, bad, d, SETTINGS).ok
    r = measure_read(seq, bad, d, V2Settings(min_read_q=12))
    assert r.reason == "low_quality" and r.mean_q == pytest.approx(10)
    assert measure_read(seq, None, d, V2Settings(min_read_q=12)).ok          # no quality given: nothing to judge
    assert measure_read(seq, [13] * len(seq), d, V2Settings(min_read_q=12)).ok


def test_mean_quality_uses_error_probabilities():
    assert mean_quality([10, 30]) == pytest.approx(-10 * np.log10((0.1 + 0.001) / 2))
    assert mean_quality("+?") == pytest.approx(mean_quality([10, 30]))
    assert mean_quality(np.array([10, 30])) == pytest.approx(mean_quality([10, 30]))
    assert mean_quality([]) is None and mean_quality(None) is None
    assert mean_quality([0, 0]) == 0.0


def test_number_of_differences_allowed():
    locus = random_locus("AAAG", 15, seed=3)
    flip = {"A": "C", "C": "A", "G": "T", "T": "G"}
    left = list(locus.left)
    for n, i in enumerate((-22, -17, -12, -7), 1):
        left[i] = flip[left[i]]
        seq = JUNK5 + "".join(left) + locus.tract + locus.right
        for allowed in (0, 1, 2, 3, 4, 5):
            d = design_locus("X", "AAAG", locus.seq1, locus.seq2, locus.reference, max_edits=allowed)
            r = measure_read(seq, None, d, SETTINGS)
            assert (r.ok, r.left_edits) == ((True, n) if n <= allowed else (False, None))


# ------------------------------------------------------------------------------------------------------- the boundary
@pytest.mark.parametrize("motif", ["AC", "AAG", "AAAG", "GAAA", "AGAT", "AAAAG", "AAAAAG"])
def test_changes_inside_the_repeat_do_not_change_the_length(motif):
    k = len(motif)
    d = make(motif, 14)
    for unit in (0, 1, 7, 12, 13):
        for i in range(k):
            for base in "ACGT":
                tract = list(motif * 14)
                tract[unit * k + i] = base
                seq = read_of(d, "".join(tract))
                assert length(d, seq) == length(d, rc(seq)) == 14 * k


@pytest.mark.parametrize("name", list(TEMPLATE))
def test_error_free_reads_of_the_real_markers_are_exact_and_not_ambiguous(name):
    """MYCL1 ends in another unit (AAAA) than it starts with (AAAG): each side needs its own unit."""
    d = real(name)
    k = len(d.motif_used)
    assert d.ref_tract.startswith(d.left_unit) and d.ref_tract.endswith(d.right_unit)
    longest = max(range(1, 40), key=lambda n: n if d.motif_used * n in d.ref_tract else 0)
    start = d.ref_tract.index(d.motif_used * longest) + k
    for units in (-3, -1, 0, 1, 5):                            # units lost or gained inside the longest run
        tract = d.ref_tract[:start] + d.motif_used * max(0, units) + d.ref_tract[start + k * max(0, -units):]
        seq = read_of(d, tract)
        for text, strand in ((seq, "Forward"), (rc(seq), "Reverted")):
            r = measure_read(text, None, d, SETTINGS)
            assert (r.reason, r.strand, r.tract_seq) == ("ok", strand, tract)
            assert (r.left_edits, r.right_edits, r.ambiguous) == (0, 0, False)


@pytest.mark.parametrize("motif", ["AC", "AAG", "AAAG", "AGAT", "AAAAAG"])
def test_changes_in_the_repeat_are_not_counted_as_anchor_differences(motif):
    k = len(motif)
    d = make(motif, 14, seed=2)
    for i in list(range(k)) + list(range(13 * k, 14 * k)):     # every base of the first and of the last unit
        for base in "ACGT":
            tract = d.ref_tract[:i] + base + d.ref_tract[i + 1:]
            for text in (read_of(d, tract), rc(read_of(d, tract))):
                r = measure_read(text, None, d, SETTINGS)
                assert (r.tract_seq, r.left_edits, r.right_edits) == (tract, 0, 0)


@pytest.mark.parametrize("decoy_left, decoy_right", [("AAAGC", "TAAAG"), ("AAAGAAAGC", "TAAAGAAAG"), ("AAAGAAAGCC", "")])
def test_motif_like_sequence_next_to_the_repeat_is_not_measured(decoy_left, decoy_right):
    locus = random_locus("AAAG", 15, seed=9)
    left, right = locus.left + decoy_left, decoy_right + locus.right
    start = len(left) + 1
    d = design_locus("X", "AAAG", locus.seq1, locus.seq2, left + locus.tract + right, repeat_region=(start, start + 59))
    for tract in ("AAAG" * 15, "AAAG" * 9, "AAAG" * 22):
        assert length(d, read_of(d, tract)) == len(tract)
        # the base between decoy and repeat is lost in the read
        assert length(d, read_of(d, tract, left=left[:-1])) == len(tract)
        if decoy_right:
            assert length(d, read_of(d, tract, right=right[1:])) == len(tract)


@pytest.mark.parametrize("motif", ["AC", "AAG", "AAAG", "GAAA", "AGAT", "AAAAG", "AAAAAG"])
@pytest.mark.parametrize("flank", ["clean", "rich", "run_left", "run_right"])
def test_change_at_the_inner_end_of_an_anchor(motif, flank):
    """A changed, missing or extra base right next to the repeat: right length, or marked ambiguous."""
    for seed in range(4):
        d = make(motif, 12, flank=flank, seed=seed)
        a, b = parts(d)
        variants = []
        for base in "ACGT":
            variants += [(a[:-1] + base, b), (a, base + b[1:]), (a + base, b), (a, base + b)]
        variants += [(a[:-1], b), (a, b[1:])]
        for left, right in variants:
            seq = read_of(d, d.ref_tract, left, right)
            for text in (seq, rc(seq)):
                r = measure_read(text, None, d, SETTINGS)
                assert r.ok
                assert r.tract_bp == d.ref_tract_bp or r.ambiguous


def test_real_one_base_change_in_the_first_or_last_unit_is_seen_next_to_a_clean_flank():
    d = make(seed=4)
    for tract in ("A" + "AAAG" * 15, "AAAG" * 14 + "AAAGG", "AAG" + "AAAG" * 14, "AAAG" * 14 + "AAG"):
        assert length(d, read_of(d, tract)) == len(tract)


@pytest.mark.parametrize("motif, flank", [("AAAG", "run_left"), ("GAAA", "run_right"), ("AG", "run_left"), ("AAAAAG", "run_left")])
@pytest.mark.parametrize("change", [-3, -2, -1, 1, 2, 3])
def test_run_shared_by_flank_and_repeat_belongs_to_the_flank(motif, flank, change):
    d = make(motif, 12, flank=flank, seed=3)
    a, b = parts(d)
    base = "A"
    if flank == "run_left":
        a = a + base * change if change > 0 else a[:change]
    else:
        b = base * change + b if change > 0 else b[-change:]
    for text in (read_of(d, d.ref_tract, a, b), rc(read_of(d, d.ref_tract, a, b))):
        r = measure_read(text, None, d, SETTINGS)
        assert r.ok and r.tract_bp == d.ref_tract_bp and r.ambiguous
        assert (r.left_edits if flank == "run_left" else r.right_edits) == abs(change)


@pytest.mark.parametrize("name", list(TEMPLATE))
def test_no_allele_is_lost_when_the_first_or_last_unit_is_changed(name):
    """A changed base at the end of the repeat can look like a longer or shorter run of the flank. The reads must be kept."""
    d = real(name, anchor_len=TEMPLATE[name]["settings"].get("anchor_len", 25))
    a, b = parts(d)
    tract = d.ref_tract
    for at in (0, 1, 2, 3, -4, -3, -2, -1):
        at %= len(tract)
        for base in set("ACGT") - {tract[at]}:
            r = measure_read(a + tract[:at] + base + tract[at + 1:] + b, None, d, SETTINGS)
            assert r.ok and (r.tract_bp == len(tract) or r.ambiguous), (at, base, r.reason, r.tract_bp)
    if name == "D20S85":
        r = measure_read(a + tract[:-1] + "C" + b, None, d, SETTINGS)
        assert (r.tract_bp, r.ambiguous) == (len(tract), True)
        changed = simulate_reads(a, tract[:-1] + "C", b, 300, quality=20, seed=3)
        results = [measure_read(r.seq, r.qual, d, SETTINGS) for r in changed]
        assert sum(r.ok for r in results) > 0.93 * 300
        assert max(set(x := [r.tract_bp for r in results if r.ok]), key=x.count) == len(tract)


def test_lost_first_base_of_a_two_base_unit_beside_a_run_is_marked():
    left, right = "ACGTTGCATCAGCTTGACCATCGATTACGCATC" + "GGGGGG", "CTTACGGATCCATTGCAGTCAGCTAACGTTCAG"
    d = design_locus("TEST", "AG", left[:20], rc(right[-20:]), left + "AG" * 14 + right, (len(left) + 1, len(left) + 28))
    r = measure_read(JUNK5 + left + ("AG" * 14)[1:] + right + JUNK3, None, d, SETTINGS)
    assert r.ok and (r.tract_bp == 27 or r.ambiguous)
    r = measure_read(JUNK5 + left + "G" + "AG" * 14 + right + JUNK3, None, d, SETTINGS)
    assert r.ok and (r.tract_bp == 28 or r.ambiguous)


def test_both_strands_and_both_primer_orders_give_the_same_length():
    """Noisy reads: turning the read, or swapping the primers, never changes the length."""
    for motif, flank in (("AAAG", "clean"), ("AAAG", "rich"), ("AAAG", "run_left"), ("AG", "rich"), ("AAG", "run_right")):
        locus = random_locus(motif, 10, flank=flank, seed=8)
        d = design_locus("X", motif, locus.seq1, locus.seq2, locus.reference)
        swapped = design_locus("X", motif, locus.seq2, locus.seq1, locus.reference)
        for read in simulate_reads(locus.left, locus.tract, locus.right, 120, quality=13, seed=2):
            one = measure_read(read.seq, read.qual, d, SETTINGS)
            two = measure_read(rc(read.seq), read.qual[::-1], d, SETTINGS)
            three = measure_read(read.seq, read.qual, swapped, SETTINGS)
            assert (one.ok, one.reason, one.tract_bp, one.tract_seq, one.ambiguous) == \
                (two.ok, two.reason, two.tract_bp, two.tract_seq, two.ambiguous)
            assert (one.ok, one.tract_bp, one.ambiguous) == (three.ok, three.tract_bp, three.ambiguous)
            if one.ok:
                assert {one.strand, two.strand} == {"Forward", "Reverted"} == {one.strand, three.strand}
                assert three.tract_seq == rc(one.tract_seq)


def test_compound_repeat_is_measured_as_a_whole():
    locus = random_locus("AAAG", 8, seed=12)
    tract = "AAAG" * 8 + "CTGT" + "AAAG" * 6
    d = design_locus("X", "AAAG", locus.seq1, locus.seq2, locus.left + tract + locus.right)
    for allele in (tract, "AAAG" * 5 + "CTGT" + "AAAG" * 6, "AAAG" * 8 + "CTGT" + "AAAG" * 9, "AAAG" * 14):
        assert length(d, read_of(d, allele)) == len(allele)


# ------------------------------------------------------------------------------------------------------- inner workings
def test_shortcuts_give_the_same_answer_as_the_full_alignment():
    """Exact matches and the search for intact anchor pieces only save time."""
    checked = 0
    for flank in ("clean", "rich", "run_left"):
        d = make(flank=flank, seed=5)
        probe = M._compile(d).left
        for read in simulate_reads(*[parts(d)[0], d.ref_tract, parts(d)[1]], 150, quality=17, seed=3, reverse_fraction=0):
            whole = probe._align(read.seq, 0, len(read.seq))
            hits = probe.find(read.seq)
            assert (hits[0] if hits else None) == whole
            checked += bool(hits)
    assert checked > 400


def test_unrelated_sequence_is_not_measured():
    rng = np.random.default_rng(5)
    d = make(flank="rich", seed=2)
    letters = np.frombuffer(b"ACGT", dtype=np.uint8)
    own = np.frombuffer(d.amplicon.encode(), dtype=np.uint8)
    one_anchor = 0
    for i in range(1500):
        for text in (letters[rng.integers(0, 4, 400)], letters[rng.choice(4, 400, p=[.45, .1, .35, .1])], rng.permutation(own)):
            r = measure_read(text.tobytes().decode(), None, d, SETTINGS)
            assert not r.ok
            one_anchor += r.reason != "no_anchors"
    assert one_anchor <= 3
    for seed in range(20, 60):                                 # other markers with the same repeat
        other = make(flank="rich", seed=seed)
        assert measure_read(other.amplicon, None, d, SETTINGS).reason == "no_anchors"


class _NewNames:
    """Aligner that only knows the setting names of later Biopython releases."""
    end_deletion_score = None

    def __init__(self, mode):
        object.__setattr__(self, "inner", PairwiseAligner(mode=mode))

    def __setattr__(self, name, value):
        assert name != "query_end_gap_score"
        old = {"end_deletion_score": "query_end_gap_score"}.get(name, name)
        if old == "query_end_gap_score" and not hasattr(type(self.inner), old):
            old = name
        setattr(self.inner, old, value)

    def score(self, *args):
        return self.inner.score(*args)


def test_aligner_settings_with_old_and_new_biopython_names():
    for aligner in (make_aligner(), make_aligner(_factory=_NewNames)):
        assert aligner.score("TTTTACGTTT", "ACG") == 6         # read ends are free
        assert aligner.score("TTTTACTTT", "ACG") == 0          # one changed base
        assert aligner.score("TTTTAACGGTTT", "ACG") == 6
    with pytest.raises(RuntimeError, match="none of the aligner settings"):
        M._set_first(object(), ("end_deletion_score",), 0)
