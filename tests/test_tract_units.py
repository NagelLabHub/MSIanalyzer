"""Labels for measured repeats: whole, perfect and interrupted units, short notation, consensus."""
import random

import pytest

from motif_pipeline.tract.units import consensus_structure, describe_tract, tract_structure, unit_label


@pytest.mark.parametrize("bp, k, label", [(60, 4, "15"), (61, 4, "15+1bp"), (59, 4, "14+3bp"), (3, 4, "0+3bp"),
                                          (0, 4, "0"), (30, 2, "15"), (25, 6, "4+1bp")])
def test_unit_label(bp, k, label):
    assert unit_label(bp, k) == label


def test_unit_label_rejects_nonsense():
    with pytest.raises(ValueError):
        unit_label(-1, 4)
    with pytest.raises(ValueError):
        unit_label(10, 0)


U = "AAAG"


@pytest.mark.parametrize("tract, perfect, interruptions, structure", [
    (U * 5, 5, [], "[AAAG]5"),
    (U * 3 + "AACG" + U * 2, 5, [(4, "sub", "AACG")], "[AAAG]3 AACG [AAAG]2"),
    (U * 3 + "AAG" + U * 2, 5, [(4, "del", "AAG")], "[AAAG]3 AAG [AAAG]2"),
    (U * 3 + "AAAAG" + U * 2, 5, [(4, "ins", "AAAAG")], "[AAAG]3 AAAAG [AAAG]2"),
    (U * 8 + "CTGT" + U * 6, 14, [(9, "sub", "CTGT")], "[AAAG]8 CTGT [AAAG]6"),
    ("CAAG" + U * 3 + "AAAC", 3, [(1, "sub", "CAAG"), (5, "sub", "AAAC")], "CAAG [AAAG]3 AAAC"),
    (U * 2 + "AAGAACG" + U, 3, [(3, "del", "AAG"), (4, "sub", "AACG")], "[AAAG]2 AAG AACG [AAAG]1"),
    (U * 3 + "A", 2, [(3, "ins", "AAAGA")], "[AAAG]2 AAAGA"),
    (U * 2 + "AAA", 2, [(3, "del", "AAA")], "[AAAG]2 AAA"),
    ("A", 0, [(1, "del", "A")], "A"),
    ("", 0, [], ""),
])
def test_describe_tract(tract, perfect, interruptions, structure):
    d = describe_tract(tract, U)
    assert d["whole_units"] == len(tract) // 4 and d["extra_bp"] == len(tract) % 4
    assert d["perfect_units"] == perfect
    assert d["interrupted_units"] == len(interruptions)
    assert [(i["unit"], i["type"], i["seq"]) for i in d["interruptions"]] == interruptions
    assert tract_structure(tract, U) == structure
    total = perfect + len(interruptions)
    assert d["purity"] == pytest.approx(perfect / total if total else 0.0)


def test_lower_case_is_accepted():
    assert describe_tract("aaagaaag", "aaag")["perfect_units"] == 2


def test_no_base_is_lost_or_invented():
    rng = random.Random(4)
    for _ in range(400):
        motif = rng.choice(["AG", "AAG", "AAAG", "AGAT", "AAAAG", "AAAAAG"])
        tract = list(motif * rng.randint(1, 12))
        for _ in range(rng.randint(0, 5)):
            i = rng.randrange(len(tract)) if tract else 0
            action = rng.choice("sid")
            if action == "s" and tract:
                tract[i] = rng.choice("ACGT")
            elif action == "i":
                tract.insert(i, rng.choice("ACGT"))
            elif tract:
                del tract[i]
        tract = "".join(tract)
        parts = tract_structure(tract, motif).split()
        rebuilt = "".join(motif * int(p[len(motif) + 2:]) if p.startswith("[") else p for p in parts)
        assert rebuilt == tract
        d = describe_tract(tract, motif)
        assert 0.0 <= d["purity"] <= 1.0
        assert len(d["interruptions"]) == d["interrupted_units"]


def test_long_foreign_stretch_is_quick():
    d = describe_tract(U * 5 + "C" * 400 + U * 5, U)
    assert d["perfect_units"] == 10 and d["interrupted_units"] == 100


def test_consensus_structure():
    allele = U * 7 + "AACG" + U * 7
    damaged = ["C" + allele[1:], allele[:20] + "T" + allele[21:], allele[:59] + "A"]
    assert consensus_structure([allele, *damaged, allele], U) == (allele, "[AAAG]7 AACG [AAAG]7")
    # the true sequence does not have to occur in any single read
    assert consensus_structure(damaged, U)[0] == allele


def test_consensus_ignores_unknown_bases_and_breaks_ties_the_same_way():
    assert consensus_structure(["NAAG", "AAAG", "NAAG"], U)[0] == "AAAG"
    assert consensus_structure(["AAAG", "CAAG"], U) == consensus_structure(["CAAG", "AAAG"], U)


def test_consensus_of_nothing_and_of_mixed_lengths():
    assert consensus_structure([], U) == ("", "")
    assert consensus_structure(["", ""], U) == ("", "")
    with pytest.raises(ValueError, match="same length"):
        consensus_structure(["AAAG", "AAAGA"], U)
