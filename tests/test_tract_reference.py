"""Checks of a marker against its reference: primers, repeat, anchors, warnings and error messages."""
import dataclasses
import json
import random
import re
from pathlib import Path

import pytest

from motif_pipeline.tract.measure import reverse_complement as rc
from motif_pipeline.tract.reference import DesignError, design_locus
from motif_pipeline.tract.simulate import random_locus

P1, P2 = "GTCATCGGATTACGCTTGCA", "TTGGCACTAGACCTGTATCC"        # seq1, seq2 (both 5'-3')
LEFT = "TGCCATAGCTTGACCGTATCGCATTGCAGTCTTCGATACC"
RIGHT = "TCCGATTGCACGTCAATGGCTTACGATCCATGCTGTACGT"
OUT5, OUT3 = "CCGTTAGCAT", "GGATCTACCG"
FORMS = ["AAAG", "AAGA", "AGAA", "GAAA", "CTTT", "TTTC", "TTCT", "TCTT"]      # one repeat unit, written in eight ways
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TEMPLATE = json.loads((EXAMPLES / "emast_marker.json").read_text(encoding="utf-8"))["markers"]


def reference(tract="AAAG" * 15, left=LEFT, right=RIGHT, p1=P1, p2=P2):
    return OUT5 + p1 + left + tract + right + rc(p2) + OUT3


def design(motif="AAAG", ref=None, seq1=P1, seq2=P2, region=None, **settings):
    return design_locus("TEST", motif, seq1, seq2, ref or reference(), region, **settings)


def real_reference(name):
    lines = (EXAMPLES / TEMPLATE[name]["reference"]).read_text().splitlines()
    return "".join(line.strip() for line in lines if not line.startswith(">")).upper()


def real(name, region="template", motif="AAAG", **settings):
    """One of the five markers of the template, with the repeat_region of the template unless another one is given."""
    m = TEMPLATE[name]
    region = m["repeat_region"] if region == "template" else region
    return design_locus(name, motif, m["seq1"], m["seq2"], real_reference(name), region, **settings)


def fails(match, call=design, *args, **kwargs):
    with pytest.raises(DesignError, match=match) as error:
        call(*args, **kwargs)
    return str(error.value)


# ------------------------------------------------------------------------------------------------------- basics
def test_plain_design():
    d = design()
    assert d.marker == "TEST" and d.motif == "AAAG" and d.motif_used == "AAAG"
    assert d.amplicon == P1 + LEFT + "AAAG" * 15 + RIGHT + rc(P2)
    assert d.amplicon[slice(*d.seq1_site)] == P1 and d.amplicon[slice(*d.seq2_site)] == rc(P2)
    assert d.amplicon[d.tract_start:d.tract_end] == d.ref_tract == "AAAG" * 15
    assert (d.ref_tract_bp, d.ref_structure) == (60, "[AAAG]15")
    assert d.left_anchor == LEFT[-25:] and d.right_anchor == RIGHT[:25]
    assert (d.left_unit, d.right_unit) == ("AAAG", "AAAG")
    assert (d.max_edits_left, d.max_edits_right, d.max_tract_bp) == (3, 3, 260)
    assert d.warnings == ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.motif = "A"
    hash(d)


def test_case_spaces_and_line_breaks_do_not_matter():
    ref = reference().lower()
    broken = "\n".join(ref[i:i + 60] for i in range(0, len(ref), 60))
    assert design("aaag", broken, P1.lower(), " ".join([P2[:10], P2[10:]])).amplicon == design().amplicon


def test_reference_on_the_other_strand():
    d, size = design(), len(reference())
    first, last = d.ref_region
    assert design(ref=rc(reference())) == dataclasses.replace(d, ref_region=(size - last + 1, size - first + 1))


def test_swapped_primers_give_the_mirror_image():
    d = design(seq1=P2, seq2=P1)
    assert d.amplicon == rc(design().amplicon)
    assert (d.motif_used, d.ref_tract_bp) == ("CTTT", 60)
    assert d.left_anchor == rc(design().right_anchor)


@pytest.mark.parametrize("motif", ["AAAG", "AAGA", "AGAA", "GAAA", "CTTT", "TTTC", "TTCT", "TCTT"])
@pytest.mark.parametrize("left_end, right_start", [("C", "T"), ("G", "A"), ("AG", "A")])
def test_every_way_to_write_the_motif_gives_the_same_length(motif, left_end, right_start):
    d = design(motif, reference(left=LEFT + left_end, right=right_start + RIGHT))
    assert d.ref_tract_bp == 60
    assert len(d.ref_structure.split()) == 1


def test_leftover_bases_on_both_sides_can_add_up_to_one_more_unit():
    ref = reference(left=LEFT + "AAG", right="AA" + RIGHT)     # 65 bases with a period of 4: 16 units starting with AAGA
    assert {design(m, ref).ref_tract_bp for m in ("AAAG", "AAGA", "AGAA", "GAAA", "CTTT")} == {64}


def test_leftover_bases_never_depend_on_the_way_the_motif_is_written():
    ref = reference(right="AAC" + RIGHT)                       # AAAG x 15 followed by AA: three ways to cut 15 units
    assert {(d.ref_tract, d.ref_region, d.motif_used) for d in (design(m, ref) for m in FORMS)} == \
        {("AAAG" * 15, (71, 130), "AAAG")}
    # Two ways to cut 15 units: A|AAAG...AAAG|AAAT or AAA|GAAA...GAAA|T. The ends do not go into the middle of a run.
    ref = reference(left=LEFT + "GA", right="AAA" + RIGHT)
    assert {(d.ref_tract, d.ref_region, d.motif_used) for d in (design(m, ref) for m in FORMS)} == \
        {("GAAA" * 15, (76, 135), "GAAA")}


@pytest.mark.parametrize("name, region, bp", [("D20S82", (81, 176), 96), ("D20S85", (51, 120), 70),
                                              ("D9S242", (81, 155), 75)])
def test_real_markers_need_no_repeat_region(name, region, bp):
    """The software finds the same region as the template, for all eight ways to write the motif."""
    given = real(name)
    for motif in FORMS:
        found = real(name, None, motif)
        assert (found.ref_region, found.ref_tract_bp) == (region, bp) == (given.ref_region, given.ref_tract_bp)
        assert (found.ref_structure, found.left_anchor, found.right_anchor) == \
            (given.ref_structure, given.left_anchor, given.right_anchor)


def test_two_real_markers_with_neighbouring_repeats():
    """MYCL1 and D8S321: without repeat_region only the longest AAAG run is found, always at the same place."""
    assert {real("MYCL1", None, m).ref_region for m in FORMS} == {(71, 126)}
    assert {real("D8S321", None, m, anchor_len=30).ref_region for m in FORMS} == {(134, 177)}


def test_region_does_not_depend_on_spelling_strand_or_primer_order():
    """Random markers with units of 2 to 6 bases, difficult flanks, interruptions and leftover bases."""
    rng = random.Random(3)
    joined = 0
    for i in range(40):
        k = 2 + i % 5
        motif = "".join(rng.choices("ACGT", k=k))
        while len(set(motif)) == 1 or any(k % n == 0 and motif == motif[:n] * (k // n) for n in range(1, k)):
            motif = "".join(rng.choices("ACGT", k=k))
        locus = random_locus(motif, 1, flank=("clean", "rich", "run_left", "run_right")[i % 4], seed=i)
        tract = ""
        for _ in range(1 + i % 3):
            start = rng.randrange(k)
            tract += (motif * 20)[start:start + rng.randint(3 * k, 8 * k)]
            tract += "".join(rng.choices("ACGT", k=rng.randint(1, 4)))
        ref = locus.left + tract + locus.right
        forms = [unit[j:] + unit[:j] for unit in (motif, rc(motif)) for j in range(k)]
        ways = [(form, ref, locus.seq1, locus.seq2) for form in forms]
        ways += [(form, text, one, two) for form in rng.sample(forms, 2)
                 for text, one, two in ((rc(ref), locus.seq1, locus.seq2), (ref, locus.seq2, locus.seq1))]
        found = set()
        for form, text, one, two in ways:
            d = design_locus("X", form, one, two, text)
            first, last = d.ref_region
            found.add((first, last) if text == ref else (len(ref) - last + 1, len(ref) - first + 1))
        assert len(found) == 1, (motif, ref, found)
        joined += any("interruptions" in w for w in d.warnings)
    assert joined >= 10


def test_ref_region_is_what_one_would_write_as_repeat_region():
    for name in TEMPLATE:
        assert list(real(name).ref_region) == TEMPLATE[name]["repeat_region"]
    for text in (reference(), rc(reference())):
        for one, two in ((P1, P2), (P2, P1)):
            d = design(ref=text, seq1=one, seq2=two)
            first, last = d.ref_region
            assert text[first - 1:last] in ("AAAG" * 15, "CTTT" * 15)
            assert design(ref=text, seq1=one, seq2=two, region=d.ref_region) == d


@pytest.mark.parametrize("motif", ["AC", "AAC", "AGAT", "AAAAG", "AAAAAG"])
def test_motif_lengths_two_to_six(motif):
    d = design(motif, reference(tract=motif * 12, left=LEFT + "G" * (motif[-1] != "G") + "T" * (motif[-1] == "G")))
    assert d.ref_tract == motif * 12 and d.motif_used == motif


# ------------------------------------------------------------------------------------------------------- primers
def test_primer_not_in_reference():
    text = fails("seq1 primer .* was not found", seq1="ACGTACGTTTGGCCAATCAG")
    assert "seq2" not in text
    both = fails("seq1 primer", seq1="ACGTACGTTTGGCCAATCAG", seq2="CATTGACCAGTTACCAGGTA")
    assert "seq2 primer" in both and len(both.splitlines()) == 2


def test_primer_with_a_tail_or_barcode():
    tail = "TTTCTGTTGGTGCTGATATTGC"
    text = fails("last 20 bases were", seq1=tail + P1)
    assert "tail or barcode" in text and text.endswith(P1) and "seq2" not in text
    text = fails("tail or barcode", seq1=tail + P1, seq2=tail[:7] + P2, ref=rc(reference()))
    assert [line.split()[-1] for line in text.splitlines()] == [P1, P2]
    assert "last 15 bases" in fails("tail", seq1=tail + P1[-15:])
    text = fails("up to 2 changed bases", seq1=tail + "T" + P1[-14:])        # too short to be sure, but tails are mentioned
    assert "If the primer was ordered with a tail" in text


def test_primer_twice_in_reference():
    fails("seq1 primer .* occurs 2 times", ref=reference() + P1)
    fails("seq2 primer .* occurs 2 times", ref=reference() + "ACCA" + P2)


def test_primers_pointing_the_same_way():
    text = fails("point the same way", seq2=rc(P2))
    assert P2 in text                                          # tells the user what seq2 should be


def test_primers_pointing_away_from_each_other():
    fails("point away from each other", seq1=rc(P1), seq2=rc(P2))


def test_primers_that_overlap():
    ref = OUT5 + P1 + "CATTGACC" + OUT3
    fails("overlap", ref=ref, seq2=rc((P1 + "CATTGACC")[8:]))


@pytest.mark.parametrize("changes, word", [((3,), "1 base"), ((3, 12), "2 bases")])
def test_primer_with_mismatches_is_accepted_with_a_warning(changes, word):
    p = list(P1)
    for i in changes:
        p[i] = {"A": "C", "C": "A", "G": "T", "T": "G"}[p[i]]
    d = design(seq1="".join(p))
    assert d.ref_tract_bp == 60 and any(word + "." in w for w in d.warnings)
    p[17] = {"A": "C", "C": "A", "G": "T", "T": "G"}[p[17]]
    if len(changes) == 2:
        fails("was not found", seq1="".join(p))


def test_anchor_takes_the_primers_own_bases():
    """Reads carry the primer sequence, not the reference base below a mismatch."""
    primer = P1[:-3] + "A" + P1[-2:]
    assert primer != P1
    d = design(ref=reference(left=LEFT[-10:]), seq1=primer)
    assert d.left_anchor == primer[-15:] + LEFT[-10:]


def test_blank_short_and_odd_primers():
    fails("seq1 primer is empty", seq1="  ")
    fails("only 6 bases", seq2="ACGTAC")
    fails("letters other than", seq1=P1[:-1] + "R")


# ------------------------------------------------------------------------------------------------------- motif
@pytest.mark.parametrize("motif", ["A", "T", "AAAA"])
def test_one_base_motif_is_sent_to_engine_v1(motif):
    fails("engine v1", motif=motif)


@pytest.mark.parametrize("motif, match", [("", "empty"), ("AAXG", "letters other than"), ("AAAAAAG", "7 bases"),
                                          ("ACAC", "Use AC as the motif"), ("AAGAAG", "Use AAG as the motif")])
def test_motif_problems(motif, match):
    fails(match, motif=motif)


def test_motif_not_in_reference_or_too_short():
    assert "does not occur" in fails("No repeat of GGGCCC", motif="GGGCCC")
    fails("longest run has 2", ref=reference(tract="AAAG" * 2))


def test_all_input_problems_come_in_one_message():
    text = fails("motif", motif="A", seq1="", seq2="ACGTAC", anchor_len=90)
    assert len(text.splitlines()) == 4


# ------------------------------------------------------------------------------------------------------- compound repeats
def test_compound_repeat_is_measured_as_a_whole():
    d = design(ref=reference(tract="AAAG" * 8 + "CTGT" + "AAAG" * 6))
    assert d.ref_tract_bp == 60 and d.ref_structure == "[AAAG]8 CTGT [AAAG]6"
    assert any("interruptions" in w and "60 bp" in w for w in d.warnings)
    assert d.left_anchor == LEFT[-25:] and d.right_anchor == RIGHT[:25]


def test_three_runs_and_a_last_run_in_another_phase():
    d = design(ref=reference(tract="AAAG" * 3 + "ACAG" + "AAAG" * 9 + "A" + "AAAG" * 2))
    assert d.ref_tract_bp == 12 + 4 + 36 + 1 + 8 and d.motif_used == "AAAG"
    assert d.ref_structure == "[AAAG]3 ACAG [AAAG]9 AAAAG [AAAG]1"


def test_a_nearby_run_with_another_starting_base_is_included():
    d = design(ref=reference(left=LEFT + "AAGAAAGA" + "ACGC"))     # two units if read as AAGA
    assert d.ref_structure == "[AAAG]1 AACGC [AAAG]15" and d.motif_used == "AAAG"


def test_a_distant_run_is_reported_but_not_measured():
    far = "CTGTCCTGTCAGCT" + "AAAG" * 6
    d = design(ref=reference(right=far + RIGHT))
    assert d.ref_tract_bp == 60
    text = next(w for w in d.warnings if "Another run" in w)
    assert "6 units, bases 145-168 of the reference" in text and "lies 14 bases away" in text


@pytest.mark.parametrize("forward, backward", [(12, 12), (12, 16), (16, 12)])
def test_run_on_the_opposite_strand_is_reported(forward, backward):
    ref = reference(tract="AAAG" * forward + "GATTACAGCATGCCTGATCCGTATGC" + "CTTT" * backward)
    places = {"AAAG": (71, 70 + 4 * forward), "CTTT": (97 + 4 * forward, 96 + 4 * forward + 4 * backward)}
    for motif in ("AAAG", "CTTT"):
        d = design(motif, ref)
        # the longer run is measured; with equal lengths, the strand the user wrote
        measured = motif if forward == backward else "AAAG" if forward > backward else "CTTT"
        other = "CTTT" if measured == "AAAG" else "AAAG"
        assert (d.ref_region, d.motif_used) == (places[measured], measured)
        text = next(w for w in d.warnings if "Another run" in w)
        assert f"opposite strand ({other}, " in text and "lies 26 bases away" in text
        assert "bases {}-{} of the reference".format(*places[other]) in text
        assert design(motif, ref, region=places[other]).motif_used == other          # the positions can be copied


def test_motif_that_is_its_own_reverse_complement_has_no_opposite_strand():
    ref = reference(tract="AT" * 12, left=LEFT + "G", right="C" + RIGHT)
    assert design("AT", ref).warnings == design("TA", ref).warnings == ()


def test_a_chance_acac_is_not_called_a_compound_repeat():
    d = design("AC", reference(tract="AC" * 15, right="TGACACTG" + RIGHT))
    assert d.ref_tract_bp == 30 and not d.warnings


# ------------------------------------------------------------------------------------------------------- repeat_region
def test_repeat_region_on_both_strands():
    ref = reference(tract="AAAG" * 5 + "CCTGACGTACTGATC" + "AAAG" * 5)
    first = ref.index("AAAG" * 5) + 1
    region = [first, first + 54]
    d = design(ref=ref, region=region)
    assert d.ref_tract_bp == 55 and d.motif_used == "AAAG"
    assert d.ref_region == tuple(region)
    turned = [len(ref) - region[1] + 1, len(ref) - region[0] + 1]
    assert design(ref=rc(ref), region=turned) == dataclasses.replace(d, ref_region=tuple(turned))


def test_repeat_region_problems():
    n = len(reference())
    fails("two positions", region=[5])
    fails("does not fit the reference", region=[0, 50])
    fails("does not fit the reference", region=[50, n + 1])
    fails("does not fit the reference", region=[90, 60])
    fails("not between the primers", region=[15, 60])
    fails("shorter than two units", region=[71, 75])


def test_repeat_region_warnings():
    first = reference().index("AAAG" * 15) + 1
    assert any("continues outside" in w for w in design(region=[first, first + 55]).warnings)
    text = fails("continues outside the given repeat_region", region=[first, first + 39])
    assert "right anchor" in text and "cannot be told from the repeat" in text
    assert any("Only 20% of the bases" in w and "Check the positions and the motif" in w
               for w in design(region=[first - 24, first - 5]).warnings)


def test_wrong_repeat_unit_with_repeat_region_is_noticed():
    text = next(w for w in real("D20S82", motif="AAG").warnings if "repeat_region" in w)
    assert "Only 9% of the bases" in text and "whole AAG units" in text and "The unit AAAG fits better (96%)" in text
    assert "The unit AAAG fits better" in " ".join(real("D9S242", motif="AAAAG").warnings)
    for name in TEMPLATE:                                      # the right unit: no such warning, also not for mixed repeats
        assert not any("fits better" in w or "of the bases" in w for w in real(name).warnings)
    for motif in ("AC", "AAG", "AGAT", "AAAAG", "AAAAAG"):
        locus = random_locus(motif, 12, seed=3)
        first = len(locus.left) + 1
        d = design_locus("X", motif, locus.seq1, locus.seq2, locus.reference, (first, first + len(locus.tract) - 1))
        assert not any("of the bases" in w for w in d.warnings)


# ------------------------------------------------------------------------------------------------------- anchors
def test_anchor_runs_into_the_primer_but_not_past_it():
    d = design(ref=reference(left=LEFT[-10:]))
    assert d.left_anchor == P1[-15:] + LEFT[-10:]
    d = design(ref=reference(left=LEFT[-2:]))
    assert d.left_anchor == P1 + LEFT[-2:] and d.left_anchor in d.amplicon


def test_short_anchor_warns_and_too_short_anchor_stops():
    short = P1[4:]
    d = design(ref=reference(left=LEFT[-1:], p1=short), seq1=short)
    assert len(d.left_anchor) == 17 and any("only 17 bases" in w for w in d.warnings)
    assert d.max_edits_left == 2 and d.max_edits_right == 3
    tiny = P1[8:]
    text = fails("too little sequence between the seq1 primer", ref=reference(left=LEFT[-1:], p1=tiny), seq1=tiny)
    assert "1 bases, 13 with the primer" in text and "Move the seq1 primer" in text


@pytest.mark.parametrize("anchor_len, edits", [(15, 2), (20, 2), (25, 3), (30, 4), (40, 5)])
def test_default_number_of_differences(anchor_len, edits):
    d = design(anchor_len=anchor_len)
    assert len(d.left_anchor) == len(d.right_anchor) == anchor_len
    assert d.max_edits_left == d.max_edits_right == edits
    assert any("shorter than 18" in w for w in d.warnings) == (anchor_len < 18)


def test_settings_reach_the_design():
    d = design(max_edits=1, max_tract_bp=100)
    assert (d.max_edits_left, d.max_edits_right, d.max_tract_bp) == (1, 1, 100)
    assert design(max_edits=0).max_edits_left == 0
    assert any("Above 20%" in w for w in design(max_edits=7).warnings)
    assert any("shorter than the reference repeat" in w for w in design(max_tract_bp=40).warnings)
    fails("anchor_len is 41", anchor_len=41)
    fails("max_edits is 12", max_edits=12)
    fails("max_tract_bp is 0", max_tract_bp=0)


def test_max_edits_must_stay_below_the_fit_of_an_anchor_inside_the_repeat():
    for allowed in (3, 4):
        assert real("MYCL1", max_edits=allowed).max_edits_left == allowed
    for allowed in (5, 6, 8):
        text = fails(f"max_edits is {allowed}", real, "MYCL1", max_edits=allowed)
        assert "left anchor also fits inside the repeat" in text and "at most 4" in text
    for name, most in (("D20S82", 6), ("D9S242", 5), ("D8S321", 5)):
        real(name, max_edits=most)
        assert f"at most {most}." in fails("max_edits", real, name, max_edits=most + 1)


def test_anchor_that_cannot_be_told_from_the_repeat():
    text = fails("right anchor .* cannot be told from the repeat", real, "D8S321", None)
    assert "with 3 differences" in text and "anchor_len to 26" in text and "repeat_region" in text
    assert real("D8S321", None, anchor_len=26).ref_region == (134, 177)
    beside = "AAAG" * 4 + "C" + "AAAG" * 6 + "ACG"             # nothing but repeat beside the given region
    text = fails("left anchor", ref=reference(left=LEFT + beside), region=[115, 174])
    assert "A larger anchor_len does not help here" in text


def close_primer(right, left=40, seed=6, turned=False, **settings):
    """A made-up marker with this many bases between the repeat and the primers."""
    loc = random_locus("AAAG", 15, seed=seed)
    ref = loc.left[:20] + loc.left[len(loc.left) - left:] + loc.tract + loc.right[:right] + loc.right[-20:]
    primers = (loc.seq2, loc.seq1) if turned else (loc.seq1, loc.seq2)
    return design_locus("M", "AAAG", *primers, ref, **settings)


def end_warnings(d):
    return [w for w in d.warnings if "end of the PCR product" in w]


@pytest.mark.parametrize("bases, anchor_len, suggested, place", [
    (1, 25, 18, "reaches the end"), (2, 25, 18, "reaches the end"), (5, 25, 18, "reaches the end"), (6, 25, 18, "ends 1 base before the end"),
    (10, 25, 22, "ends 5 bases before the end"), (11, 25, None, ""), (5, 18, None, ""), (5, 20, 18, "ends 5 bases before the end"), (20, 25, None, "")])
def test_anchor_at_the_end_of_the_pcr_product(bases, anchor_len, suggested, place):
    """A primer close to the repeat: a smaller anchor_len is suggested if it leaves reads more bases to lose."""
    d, turned = (close_primer(bases, anchor_len=anchor_len, turned=t) for t in (False, True))
    assert d.shorter_anchor == turned.shorter_anchor == suggested
    assert len(end_warnings(d)) == len(end_warnings(turned)) == (suggested is not None)
    if suggested:
        text = end_warnings(d)[0]
        assert f"The right anchor {place}" in text and "seq2 primer" in text and f"anchor_len {suggested} keeps more" in text
        assert f"The left anchor {place}" in end_warnings(turned)[0] and "seq1 primer" in end_warnings(turned)[0]
        assert close_primer(bases, anchor_len=suggested).shorter_anchor is None


def test_primer_right_beside_the_repeat():
    """Even 20 bases with the primer gain a little from 18. After that, only moving the primer helps."""
    d = close_primer(0)
    assert d.shorter_anchor == 18 and "anchor_len 18 keeps more" in end_warnings(d)[0]
    d = close_primer(0, anchor_len=18)
    assert d.shorter_anchor is None and len(end_warnings(d)) == 1
    assert "A smaller anchor_len does not help at this end. If you can, move the seq2 primer" in end_warnings(d)[0]
    # an anchor of fewer than 18 bases has one warning, which gives the same advice
    loc = random_locus("AAAG", 15, seed=6)
    d = design_locus("M", "AAAG", loc.seq1, loc.seq2[:17], loc.left + loc.tract + rc(loc.seq2[:17]))
    assert not end_warnings(d) and "only 17 bases" in d.warnings[0] and "move the seq2 primer" in d.warnings[0]


def test_both_primers_close_to_the_repeat_give_one_value():
    d = close_primer(5, left=10)
    assert d.shorter_anchor == 18 and len(end_warnings(d)) == 2
    assert all("anchor_len 18 keeps more" in w for w in end_warnings(d))
    assert not end_warnings(close_primer(5, left=10, anchor_len=18))
    for left in range(13):
        for right in range(13):
            d = close_primer(right, left=left)
            text = " ".join(end_warnings(d))
            assert "does not help" not in text or d.shorter_anchor is None, (left, right)
    # one end with 18 bases, which cannot gain, and one that can
    loc = random_locus("AAAG", 15, seed=6)
    d = design_locus("M", "AAAG", loc.seq1[2:], loc.seq2, loc.seq1[2:] + loc.tract + loc.right[:5] + loc.right[-20:])
    left, right = end_warnings(d)
    assert "does not help at this end. If you can, move the seq1 primer" in left and "anchor_len 18 keeps more" in right


def test_suggested_anchor_goes_with_the_max_edits_of_the_user():
    # 2 differences are the default of 18 bases; more would be too many for the smaller anchor
    for edits, text in ((None, "anchor_len 18"), (2, "anchor_len 18"), (3, "anchor_len 18 (without your max_edits)"),
                        (7, "anchor_len 18 (without your max_edits)")):
        for d in (close_primer(5, max_edits=edits), real("D20S85", anchor_len=25, max_edits=edits)):
            assert (d.shorter_anchor, d.shorter_text) == (18, text) and f"{text} keeps more" in end_warnings(d)[0]
            assert d.shorter_max_edits == (2 if edits == 2 else None)
    # so many differences keep more reads than the smaller anchor would, although they are not a good idea
    assert close_primer(1, max_edits=8).shorter_anchor is None and close_primer(1, max_edits=5).shorter_anchor == 18
    fails("max_edits is 7", close_primer, 5, anchor_len=18, max_edits=7)


def test_a_suggested_anchor_is_always_accepted():
    """Flanks that resemble the repeat: whatever a warning suggests must work, and must remove the warning."""
    rng, larger, smaller = random.Random(5), 0, 0
    for _ in range(150):
        def flank(n):
            return "".join(rng.choice("ACGT") if rng.random() < 0.45 else b for b in ("AAAG" * 20)[:n])
        left, right = flank(rng.choice((6, 12, 40, 60))) + "C", "C" + flank(rng.choice((6, 12, 40, 60)))
        ref, settings = P1 + left + "AAAG" * 14 + right + rc(P2), {"max_edits": rng.choice((None, None, 3, 5))}
        region = [len(P1 + left) + 1, len(P1 + left) + 56]
        try:
            d = design(ref=ref, region=region, **settings)
        except DesignError:
            continue
        if d.shorter_anchor:
            smaller += 1
            design(ref=ref, region=region, anchor_len=d.shorter_anchor, max_edits=d.shorter_max_edits)
        for w in d.warnings:
            sizes = re.search(r"an anchor_len of (\d+)(?: to (\d+))?", w, re.I)
            for size in sizes.groups() if sizes else ():
                if size:
                    larger += 1
                    assert w[:40] not in [x[:40] for x in design(ref=ref, region=region, anchor_len=int(size), **settings).warnings]
    assert smaller > 20 and larger > 10


def test_advice_does_not_reach_unknown_bases():
    """Base 201 of the reference lies 26 bases beside the repeat: anchors of 26 bases or more would hold it."""
    m, ref = TEMPLATE["D8S321"], real_reference("D8S321")
    d = design_locus("D8S321", "AAAG", m["seq1"], m["seq2"], ref[:203] + "R" + ref[204:], m["repeat_region"])
    beside = [w for w in d.warnings if "fits a second place" in w]
    named = [int(n) for w in beside for n in re.findall(r"anchor_len of (\d+)(?: to (\d+))?", w) for n in n if n]
    assert beside and named
    for size in named:
        design_locus("D8S321", "AAAG", m["seq1"], m["seq2"], ref[:203] + "R" + ref[204:], m["repeat_region"], anchor_len=size)


def test_a_larger_anchor_is_only_advised_where_it_helps():
    second = "The right anchor fits a second place"
    assert any(second in w and "An anchor_len of 26 to 29 may help." in w for w in real("D8S321").warnings)
    assert not real("D8S321", anchor_len=26).warnings and not real("D8S321", anchor_len=29).warnings
    # its primers are far away, so they are not blamed at the largest value
    text = next(w for w in real("D8S321", anchor_len=40).warnings if "looks like the repeat itself" in w)
    assert "already has its largest value" in text and "primer" not in text
    # D9S242 has only 4 bases between the repeat and seq2
    text = next(w for w in real("D9S242", anchor_len=18).warnings if "looks like the repeat itself" in w)
    assert "A larger anchor_len is no solution" in text and "a primer is close" in text and "repeat_region" in text
    for name in ("D20S85", "D9S242", "MYCL1"):
        assert real(name, anchor_len=25).shorter_anchor == 18 and real(name, anchor_len=18).shorter_anchor is None


def test_short_anchor_len_is_not_blamed_on_the_primer():
    assert not design(anchor_len=18).warnings
    d = design(anchor_len=17)
    assert [w for w in d.warnings if "17" in w] == ["anchor_len is 17. Anchors shorter than 18 bases fit other sequences "
                                                    "more easily."]


def test_default_length_limit():
    assert design(ref=reference(tract="AAAG" * 10)).max_tract_bp == 240
    assert design(ref=reference(tract="AAAG" * 100)).max_tract_bp == 1600


def test_run_next_to_the_repeat_warns():
    left = design(ref=reference(left=LEFT + "A" * 10))
    assert any("run of 10 x A" in w and "right before" in w for w in left.warnings)
    right = design("GAAA", reference(tract="GAAA" * 15, right="A" * 10 + RIGHT))
    assert any("run of 10 x A" in w and "right after" in w for w in right.warnings)
    # three A of the flank continue the three A of the unit: 6 in a row
    assert any("run of 3 x A" in w for w in design(ref=reference(left=LEFT + "AAA")).warnings)
    assert not design(ref=reference(left=LEFT + "AA")).warnings
    other = design(ref=reference(left=LEFT + "T" * 7))
    assert any("run of 7 x T" in w and "miscount" in w for w in other.warnings)


def test_anchor_that_is_mostly_a_run_warns():
    d = design(ref=reference(left=LEFT + "A" * 18))
    assert any("Only 7 bases of the left anchor" in w for w in d.warnings)
    assert not any("Only" in w for w in design(ref=reference(left=LEFT + "A" * 18), anchor_len=40).warnings)


def test_repeat_like_anchor_warns():
    d = design(ref=reference(left=LEFT + "AAAGACAGAAAGCAAGAAAGCACGC"))
    assert any("left anchor looks like the repeat itself" in w for w in d.warnings)


def test_anchor_with_a_second_place_warns():
    d = design(ref=reference(right=RIGHT + LEFT[-25:-12] + "A" + LEFT[-11:]))
    assert any("left anchor fits a second place" in w for w in d.warnings)
    assert not any("right anchor" in w for w in d.warnings)


def test_reference_problems():
    fails("reference sequence is empty", ref=" ")
    fails("title line", ref=">chr1\n" + reference())
    fails("not bases", ref=reference() + "J*")
    fails("unknown bases", ref=reference(left=LEFT[:-3] + "N" + LEFT[-2:]))
    assert design(ref="NNNNN" + reference()).ref_tract_bp == 60


def test_random_markers_with_clean_flanks_have_no_warnings():
    for motif in ("AC", "AAG", "AAAG", "AGAT", "AAAAG", "AAAAAG"):
        for seed in range(15):
            locus = random_locus(motif, 12, seed=seed)
            d = design_locus("X", motif, locus.seq1, locus.seq2, locus.reference)
            assert d.ref_tract == locus.tract and d.amplicon == locus.reference
