"""Spec §11 acceptance rows that Stage 3 answers (merge gate).

One test per §11 row: "Refined AS tier", "Assignment", "Failure" and "Feasibility (Stage 3
subproblem)". The clauses that only the independent audit can show - that a certification
rejects an injected wrong tier or a borrowed donor - assert what Stage 3 can show and name
the ticket that closes them.
"""
import dataclasses

import pytest

from conftest import A2, row
from test_negatives import donor, pmhc, replay, sampled, targets
from tcrkit.negatives import (
    AMBIGUOUS,
    PROVEN_INFEASIBLE,
    UNKNOWN,
    pair_split,
    sample_negatives,
    tier_of,
)
from tcrkit.split import SPLITS, Infeasible

pytestmark = pytest.mark.acceptance

B7 = "HLA-B*07:02"


def test_refined_as_tier(mini):
    """§11 Refined AS tier: the four predicates; the first eligible tier; Unknown and
    Ambiguous are not Different; donor attributes judged at set level; and one canonical
    epitope resolves to a single antigen type however its Evidence Records differ (§6.3).
    """
    target = pmhc(allele=A2, antigen="HHV")
    assert tier_of(target, donor(classes=("II",), alleles=())) == 1
    assert tier_of(target, donor(alleles=(B7,))) == 2
    assert tier_of(target, donor(alleles=(A2,), antigens=("Influenza",))) == 3
    assert tier_of(target, donor(alleles=(A2,), antigens=("HHV",))) == 4
    # first eligible tier: a class II donor is Tier 1 although its antigen type differs too
    assert tier_of(target, donor(classes=("II",), alleles=(), antigens=("Influenza",))) == 1
    # Unknown and Ambiguous never buy a tier, and a set holding the target's own attribute
    # does not qualify however many other values it holds
    assert tier_of(target, donor(classes=("II", UNKNOWN), alleles=())) == 4
    assert tier_of(target, donor(alleles=(A2, B7), complete=False)) == 4
    assert tier_of(target, donor(alleles=(A2,), antigens=("Influenza", AMBIGUOUS))) == 4
    assert tier_of(pmhc(allele=A2, antigen=UNKNOWN),
                   donor(alleles=(A2,), antigens=("Influenza",))) == 4

    # §6.3 at the canonical epitope level: two Evidence Records of one epitope declare two
    # categories, so every target of that pMHC sees `ambiguous` and none reaches Tier 3
    corpus = [
        row("CASSLAPGATNEKLFF", "GILGFVFTL", antigen="Influenza"),
        row("CASSWWWWWWWWF", "GILGFVFTL", antigen="Cancer"),
        row("CASSYYYYYYYYF", "NLVPMVATV", antigen="HHV"),
        # a class I donor on another allele-free epitope, declared a third category
        row("CASSMMMMMMMMF", "NLVPMVATVK", antigen="HIV"),
    ]
    _cfg, _cur, _sp, neg = sampled(mini, corpus=corpus)
    flu = neg.rows[neg.rows["epitope_canon"] == "GILGFVFTL"]
    assert len(flu) and set(flu["target_antigen"]) == {AMBIGUOUS}
    assert 3 not in set(flu["tier"])


def test_assignment(mini):
    """§11 Assignment: one negative per target (bijection); an unused donor beats a used one
    of a higher tier; Phase 2 takes `used_count` ascending; donors are distinct inside a
    pMHC; and the round-robin traversal is deterministic.

    All three splits run the same policy: `pair_split` is not told which split it is
    serving, so eligibility, tier policy and preference order cannot differ between them
    (§6.5.2 [H]).
    """
    best = donor(cdr3="CASSAAAAAAAAF", classes=("II",), alleles=())
    rest = [donor(cdr3=f"CASSB{i}EQYF", alleles=(A2,), antigens=("HHV",)) for i in range(2)]
    pool = (best, *rest)
    pmhcs = [pmhc(epitope=e, allele=A2, antigen="HHV")
             for e in ("AAAAAAAAA", "BBBBBBBBB", "CCCCCCCCC")]
    legal = {p: pool for p in pmhcs}
    rows = [t for i, p in enumerate(pmhcs) for t in targets(p, 2, f"p{i}")]
    pairings = pair_split(rows, legal, "seed")
    assert len(pairings) == len(rows)
    assert {x.target.entity_id for x in pairings} == {t.entity_id for t in rows}
    replay(pairings, legal)
    assert pair_split(rows, legal, "seed") == pairings
    # round robin: the first round serves each pMHC once before any pMHC gets a second turn
    assert [x.target.pmhc.epitope for x in pairings[:3]] == ["AAAAAAAAA", "BBBBBBBBB",
                                                             "CCCCCCCCC"]

    # and end to end: one negative per final positive, each donor from the target's split
    _cfg, _cur, sp, neg = sampled(mini)
    assert len(neg.rows) == len(sp.positives)
    assert set(neg.rows["target_id"]) == set(sp.positives["entity_id"])
    for split in SPLITS:
        pool_of_split = set(sp.donors.loc[sp.donors["split"] == split, "cdr3_canon"])
        assert set(neg.rows.loc[neg.rows["split"] == split, "cdr3_canon"]) <= pool_of_split


def test_failure(mini):
    """§11 Failure: a run that cannot reach 1:1 reports the failure instead of reaching it;
    no donor is borrowed across splits; no positive is dropped; and re-matching changes
    nothing of Stage 2 (§6.6).
    """
    cfg, cur, sp, neg = sampled(mini)
    before = (sp.positives.copy(), sp.donors.copy(), sp.feasibility)

    starved = sp.positives["split"].iloc[0]
    cut = dataclasses.replace(sp, donors=sp.donors[sp.donors["split"] != starved])
    with pytest.raises(Infeasible) as raised:
        sample_negatives(cfg, cur, cut)
    # the positives are untouched and no donor was taken from another split to fill the gap
    assert raised.value.code == PROVEN_INFEASIBLE
    assert cut.positives.equals(before[0])

    again = sample_negatives(cfg, cur, sp)
    assert sp.positives.equals(before[0]) and sp.donors.equals(before[1])
    assert sp.feasibility is before[2]
    assert again.rows.equals(neg.rows)


def test_feasibility_of_the_stage_3_subproblem(mini):
    """§11 Feasibility (Stage 3 subproblem): `|Legal(p)| < k_p` on a committed split is
    `negative_sampling_proven_infeasible` naming the split, the pMHC, `k` and `|Legal|`;
    a criterion that holds while the pairing does not complete is an implementation defect
    and must not be reported as any infeasibility (§5.4.2, §6.5.1).
    """
    cfg, cur, sp, _ = sampled(mini)
    starved = sp.positives["split"].iloc[0]
    cut = dataclasses.replace(sp, donors=sp.donors[sp.donors["split"] != starved])
    with pytest.raises(Infeasible) as raised:
        sample_negatives(cfg, cur, cut)
    evidence = raised.value.evidence
    assert raised.value.code == PROVEN_INFEASIBLE
    assert evidence["criterion"] == "|D_S \\ Binders(E_p)| >= k_{S,p}"
    for violation in evidence["violations"]:
        assert violation["split"] == starved
        assert violation["legal_donors"] < violation["k"]
        assert violation["epitope"] and violation["hla"]

    # the defect path: the criterion is not consulted here, so a short pool raises an
    # ordinary exception, which the run records as `failed` - never as infeasible
    p = pmhc()
    with pytest.raises(RuntimeError) as defect:
        pair_split(targets(p, 2), {p: (donor(),)}, "seed")
    assert not isinstance(defect.value, Infeasible)
    assert "implementation defect" in str(defect.value)
