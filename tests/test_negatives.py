"""Donor ranking, round robin and within-target uniqueness."""
from collections import Counter, defaultdict

import pandas as pd
import pytest

from tcrkit import negatives
from tcrkit.negatives import (
    UNKNOWN,
    Donor,
    Pmhc,
    TargetRow,
    tier_of,
)

A2 = "HLA-A*02:01"
B7 = "HLA-B*07:02"


def donor(cdr3="CASSDDDDDDDDF", classes=("I",), alleles=(A2,), complete=True):
    return Donor(cdr3=cdr3, class_set=frozenset(classes), allele_set=frozenset(alleles),
                 allele_complete=complete)


def pmhc(epitope="GILGFVFTL", hla=A2):
    return Pmhc(epitope=epitope, hla=hla)


def test_tier_1_is_the_donor_whose_evidence_is_class_ii_only():
    assert tier_of(pmhc(), donor(classes=("II",), alleles=(), complete=True)) == 1


def test_tier_2_is_a_class_i_donor_without_the_target_allele():
    assert tier_of(pmhc(), donor(classes=("I",), alleles=(B7,))) == 2


def test_matching_hla_uses_fallback_tier():
    assert tier_of(pmhc(), donor()) == 4


def test_hla_alone_distinguishes_targets_with_the_same_epitope():
    a, b = pmhc(hla=A2), pmhc(hla=B7)
    pool = (donor("A", alleles=(A2,)), donor("B", alleles=(B7,)))
    matches = negatives.pair_split([*targets(a, 1), *targets(b, 1, "b")], pool,
                                   {a.epitope: frozenset()}, SEED)
    assert [(m.target.pmhc.hla, m.donor.cdr3, m.tier) for m in matches] == [
        (A2, "B", 2), (B7, "A", 2),
    ]


def test_a_donor_with_evidence_of_both_classes_is_not_cross_class():
    assert tier_of(pmhc(), donor(classes=("I", "II"), alleles=(B7,))) == 4


def test_undecidable_class_evidence_never_buys_a_higher_tier():
    """A donor with an unresolvable MHC class is neither purely class II nor purely I."""
    assert tier_of(pmhc(), donor(classes=("II", UNKNOWN))) == 4
    assert tier_of(pmhc(), donor(classes=("I", UNKNOWN), alleles=(B7,))) == 4


def test_an_incomplete_allele_set_never_buys_tier_2():
    assert tier_of(pmhc(), donor(alleles=(B7,), complete=False)) == 4
    assert tier_of(pmhc(), donor(alleles=(A2,), complete=False)) == 4


def test_tier_depends_on_all_positive_evidence_for_eligible_receptors():
    evidence = pd.DataFrame([
        ("a", "I", B7, True), ("a", "I", A2, True),
        ("b", "I", B7, True), ("b", "I", A2, False),
        ("c", "I", B7, True), ("c", "I", "", True),
        ("d", "II", "", True), ("d", "", "", True),
        ("e", "II", "", True), ("outside", "II", "", True),
    ], columns=["cdr3_canon", "mhc_class", "hla_two_field", "reliable_positive"])
    ctx = negatives.donor_contexts(evidence, set("abcde"))
    assert {c: tier_of(pmhc(), d) for c, d in ctx.items()} == {
        "a": 4, "b": 2, "c": 4, "d": 4, "e": 1,
    }


def test_shared_hla_ranking_still_excludes_binders_per_epitope():
    a, b = pmhc("AAAAAAAAA"), pmhc("CCCCCCCCC")
    pool = (donor("X", classes=("II",), alleles=()), donor("Y"))
    excluded = {a.epitope: frozenset({"X"}), b.epitope: frozenset({"Y"})}
    matches = negatives.pair_split([*targets(a, 1), *targets(b, 1, "b")], pool, excluded, SEED)
    assert [(m.donor.cdr3, m.tier) for m in matches] == [("Y", 4), ("X", 1)]


def pair_split(targets, legal, seed):
    pool = {d.cdr3: d for donors in legal.values() for d in donors}
    excluded = {p.epitope: frozenset(pool.keys() - {d.cdr3 for d in donors})
                for p, donors in legal.items()}
    return negatives.pair_split(targets, tuple(pool.values()), excluded, seed)


def targets(pmhc_value, n, prefix="t"):
    return [TargetRow(entity_id=f"{prefix}{i}", cdr3=f"CASST{i}EQYF", pmhc=pmhc_value)
            for i in range(n)]


SEED = "seed"


def replay(pairings, legal):
    """Recompute reuse counts, tier priority and per-target uniqueness."""
    used, used_in_pmhc = Counter(), defaultdict(set)
    for x in pairings:
        p = x.target.pmhc
        unused = [d for d in legal[p] if not used[d.cdr3]]
        assert x.donor.cdr3 not in used_in_pmhc[p]
        assert x.donor_used_count == used[x.donor.cdr3]
        if unused:
            assert x.phase == 1 and used[x.donor.cdr3] == 0
            assert x.tier == min(tier_of(p, d) for d in unused)
        else:
            rest = [d for d in legal[p] if d.cdr3 not in used_in_pmhc[p]]
            assert x.phase == 2
            assert (used[x.donor.cdr3], x.tier) == min((used[d.cdr3], tier_of(p, d))
                                                       for d in rest)
        used[x.donor.cdr3] += 1
        used_in_pmhc[p].add(x.donor.cdr3)


def test_every_target_gets_one_donor_and_no_donor_twice_in_one_pmhc():
    p = pmhc()
    pool = tuple(donor(cdr3=f"CASSD{i}EQYF") for i in range(3))
    pairings = pair_split(targets(p, 3), {p: pool}, SEED)
    assert [x.target.entity_id for x in pairings] == ["t0", "t1", "t2"]
    assert len({x.donor.cdr3 for x in pairings}) == 3


def test_an_unused_donor_of_a_lower_tier_beats_a_used_donor_of_a_higher_tier():
    """An unused fallback donor takes precedence over a used tier 1 donor."""
    first, second = (pmhc(epitope=e)
                     for e in ("AAAAAAAAA", "BBBBBBBBB"))
    best = donor(cdr3="CASSAAAAAAAAF", classes=("II",), alleles=())
    worst = donor(cdr3="CASSBBBBBBBBF", alleles=(A2,))
    pool = (best, worst)
    pairings = pair_split([*targets(first, 1, "a"), *targets(second, 1, "b")],
                          {first: pool, second: pool}, SEED)
    assert [(x.tier, x.phase) for x in pairings] == [(1, 1), (4, 1)]
    assert [x.donor.cdr3 for x in pairings] == [best.cdr3, worst.cdr3]


def test_phase_2_reuses_the_least_used_donor_first_and_only_then_the_lower_tier():
    """Donors may be reused across targets, starting with the least used."""
    best = donor(cdr3="CASSAAAAAAAAF", classes=("II",), alleles=())      # Tier 1 everywhere
    rest = [donor(cdr3=f"CASSB{i}EQYF", alleles=(A2,)) for i in range(2)]
    pool = (best, *rest)
    pmhcs = [pmhc(epitope=e)
             for e in ("AAAAAAAAA", "BBBBBBBBB", "CCCCCCCCC")]
    legal = {p: pool for p in pmhcs}
    pairings = pair_split([t for i, p in enumerate(pmhcs) for t in targets(p, 2, f"p{i}")],
                          legal, SEED)
    assert [x.phase for x in pairings].count(2) == 3   # three of the six have to reuse
    assert max(Counter(x.donor.cdr3 for x in pairings).values()) > 1
    replay(pairings, legal)


def test_the_traversal_is_a_pmhc_round_robin():
    """Each target gets one donor per round in canonical order."""
    first, second = pmhc(epitope="AAAAAAAAA"), pmhc(epitope="BBBBBBBBB")
    pool = tuple(donor(cdr3=f"CASSD{i}EQYF") for i in range(4))
    pairings = pair_split([*targets(first, 2, "a"), *targets(second, 2, "b")],
                          {first: pool, second: pool}, SEED)
    assert [x.target.entity_id for x in pairings] == ["a0", "b0", "a1", "b1"]
    assert all(x.phase == 1 for x in pairings)


def test_the_same_seed_and_input_give_the_same_assignment():
    p = pmhc()
    pool = tuple(donor(cdr3=f"CASSD{i}EQYF") for i in range(4))
    twice = [pair_split(targets(p, 3), {p: pool}, SEED) for _ in range(2)]
    assert twice[0] == twice[1]


def test_a_different_seed_moves_only_the_tie_break():
    """The seed only breaks ties between equally ranked candidates."""
    p = pmhc()
    pool = tuple(donor(cdr3=f"CASSD{i}EQYF") for i in range(4))
    same = pair_split(targets(p, 3), {p: pool}, SEED)
    other = pair_split(targets(p, 3), {p: pool}, "another seed")
    assert [x.tier for x in other] == [x.tier for x in same]
    assert len({x.donor.cdr3 for x in other}) == 3
    replay(other, {p: pool})


def test_a_target_that_cannot_be_paired_is_an_implementation_defect():
    """The planner checks donor counts before pairing starts."""
    p = pmhc()
    with pytest.raises(RuntimeError, match="implementation defect"):
        pair_split(targets(p, 2), {p: (donor(),)}, SEED)


def test_pairing_matches_exhaustive_priority_with_different_exclusions():
    import random

    rng = random.Random(41)
    for _ in range(20):
        pool = [donor(cdr3=f"CAS{i}", alleles=(rng.choice([A2, B7]),)) for i in range(20)]
        legal, wanted = {}, []
        for i in range(6):
            p = pmhc(epitope=f"pep{i}", hla=rng.choice([A2, B7]))
            legal[p] = tuple(rng.sample(pool, rng.randint(6, 20)))
            wanted.extend(targets(p, rng.randint(3, 6), str(i)))
        matches = pair_split(wanted, legal, SEED)
        assert len(matches) == len(wanted)
        used, assigned = Counter(), defaultdict(set)
        for match in matches:
            p = match.target.pmhc
            expected = min((d for d in legal[p] if d.cdr3 not in assigned[p]),
                           key=lambda d: (used[d.cdr3], tier_of(p, d),
                                          negatives._tie_break(SEED, d.cdr3)))
            assert match.donor == expected
            used[expected.cdr3] += 1
            assigned[p].add(expected.cdr3)
