"""Stage 3 - Lu-style Refined AS with TCRkit-specific constraints (spec §6).

The tier predicate and the two-phase pairing are tested on data written here, because that
is where the four rows of the §6.2 table and the two sorting keys of §6.5.2 are visible one
by one; the end-to-end behaviour is tested over the mini fixture, as Stage 2's tests are.
"""
import dataclasses
from collections import Counter, defaultdict

import pandas as pd
import pytest

from conftest import A2, row, write_reference
from test_split import DONOR_ROWS, NEUTRAL_REFERENCE, write_corpus
from tcrkit import negatives
from tcrkit.curation import curate
from tcrkit.negatives import (
    AMBIGUOUS,
    PROVEN_INFEASIBLE,
    UNKNOWN,
    Donor,
    Pmhc,
    TargetRow,
    antigen_types,
    one_to_one_counts,
    pair_split,
    sample_negatives,
    tier_of,
)
from tcrkit.run import validate
from tcrkit.split import SPLITS, Infeasible, plan_split

pytestmark = pytest.mark.stage

B7 = "HLA-B*07:02"


def donor(cdr3="CASSDDDDDDDDF", classes=("I",), alleles=(A2,), complete=True,
          antigens=("Influenza",)):
    return Donor(cdr3=cdr3, class_set=frozenset(classes), allele_set=frozenset(alleles),
                 allele_complete=complete, antigen_set=frozenset(antigens),
                 evidence_ids=("ev",))


def pmhc(epitope="GILGFVFTL", hla=A2, allele=A2, antigen="HHV"):
    return Pmhc(epitope=epitope, hla=hla, allele=allele, antigen=antigen)


# --- §6.2 the four-row tier table ------------------------------------------------------


def test_tier_1_is_the_donor_whose_evidence_is_class_ii_only():
    assert tier_of(pmhc(), donor(classes=("II",), alleles=(), complete=True)) == 1


def test_tier_2_is_a_class_i_donor_without_the_target_allele():
    assert tier_of(pmhc(allele=A2), donor(classes=("I",), alleles=(B7,))) == 2


def test_tier_3_is_a_class_i_donor_sharing_the_allele_but_no_antigen_type():
    target = pmhc(allele=A2, antigen="HHV")
    assert tier_of(target, donor(alleles=(A2,), antigens=("Influenza",))) == 3


def test_tier_4_is_everything_else_that_passes_the_common_rules():
    target = pmhc(allele=A2, antigen="HHV")
    assert tier_of(target, donor(alleles=(A2,), antigens=("HHV", "Influenza"))) == 4


def test_the_first_eligible_tier_wins():
    """A class II donor is Tier 1 even though its antigen types also differ (§6.2)."""
    assert tier_of(pmhc(antigen="HHV"), donor(classes=("II",), antigens=("Influenza",))) == 1


# --- §6.2 Unknown != Different, Ambiguous != Different ---------------------------------


def test_a_donor_with_evidence_of_both_classes_is_not_cross_class():
    assert tier_of(pmhc(), donor(classes=("I", "II"), alleles=(B7,))) == 4


def test_undecidable_class_evidence_never_buys_a_higher_tier():
    """A donor with an unresolvable MHC class is neither purely class II nor purely I."""
    assert tier_of(pmhc(), donor(classes=("II", UNKNOWN))) == 4
    assert tier_of(pmhc(allele=A2), donor(classes=("I", UNKNOWN), alleles=(B7,))) == 4


def test_an_incomplete_allele_set_never_buys_tier_2_or_tier_3():
    assert tier_of(pmhc(allele=A2), donor(alleles=(B7,), complete=False)) == 4
    assert tier_of(pmhc(allele=A2), donor(alleles=(A2,), complete=False)) == 4


def test_an_undecidable_antigen_type_never_buys_tier_3():
    target = pmhc(allele=A2, antigen="HHV")
    assert tier_of(target, donor(alleles=(A2,), antigens=("Influenza", UNKNOWN))) == 4
    assert tier_of(target, donor(alleles=(A2,), antigens=("Influenza", AMBIGUOUS))) == 4
    for unresolved in (UNKNOWN, AMBIGUOUS):
        assert tier_of(pmhc(allele=A2, antigen=unresolved),
                       donor(alleles=(A2,), antigens=("Influenza",))) == 4


def test_tier_judgement_is_decided_at_set_level():
    """Containing the target's attribute blocks the tier, however many others differ."""
    assert tier_of(pmhc(allele=A2), donor(alleles=(A2, B7), antigens=("Influenza",))) != 2
    assert tier_of(pmhc(allele=A2, antigen="HHV"),
                   donor(alleles=(A2,), antigens=("HHV", "Influenza"))) == 4


# --- §6.3 antigen type at the canonical epitope level ----------------------------------


def evidence(*rows):
    """A minimal Evidence table: the columns §6.3 resolution reads and nothing else."""
    return pd.DataFrame(
        [{"epitope_canon": e, "source_antigen_type": a, "reliable_positive": reliable}
         for e, a, reliable in rows],
        columns=["epitope_canon", "source_antigen_type", "reliable_positive"],
    )


def test_one_declared_category_resolves_the_epitope():
    assert antigen_types(evidence(("GILGFVFTL", "Influenza", True)))["GILGFVFTL"] == "Influenza"


def test_two_declared_categories_make_the_epitope_ambiguous():
    found = antigen_types(evidence(("GILGFVFTL", "Influenza", True),
                                   ("GILGFVFTL", "Cancer", True)))
    assert found["GILGFVFTL"] == AMBIGUOUS


def test_an_epitope_without_category_evidence_is_unknown_and_never_other():
    found = antigen_types(evidence(("GILGFVFTL", "", True)))
    assert found["GILGFVFTL"] == UNKNOWN


def test_a_source_value_outside_the_taxonomy_is_not_a_category():
    """An unrecognised declaration is no reliable category evidence; it is never guessed
    into one and never filled with `Other` (§6.3)."""
    found = antigen_types(evidence(("GILGFVFTL", "Dengue virus", True)))
    assert found["GILGFVFTL"] == UNKNOWN


def test_an_unrecognised_value_leaves_the_other_records_to_decide():
    """It contributes no category rather than making the epitope undecidable: one recognised
    declaration still resolves it, two still make it `ambiguous`."""
    one = antigen_types(evidence(("GILGFVFTL", "Dengue virus", True),
                                 ("GILGFVFTL", "Influenza", True)))
    assert one["GILGFVFTL"] == "Influenza"
    two = antigen_types(evidence(("GILGFVFTL", "Dengue virus", True),
                                 ("GILGFVFTL", "Influenza", True),
                                 ("GILGFVFTL", "Cancer", True)))
    assert two["GILGFVFTL"] == AMBIGUOUS


def test_a_record_without_a_canonical_epitope_is_no_epitope_of_its_own():
    """A reliable positive whose peptide has no canonical identity carries no antigen type
    to report; whatever reads it falls back on `unknown` (§4.5, §6.3)."""
    assert antigen_types(evidence(("", "Influenza", True))) == {}


def test_other_is_a_category_when_the_source_declares_it():
    assert antigen_types(evidence(("GILGFVFTL", "Other", True)))["GILGFVFTL"] == "Other"


def test_only_letter_case_and_the_separator_style_are_read_as_spelling():
    """§6.3: the category must be *named*. Case and which separator joins the parts of a
    hyphenated name are spelling; no character is ever dropped to reach a match, because
    that is how a near-miss becomes a false identification."""
    for spelling in ("SARS-CoV-2", "sars cov 2", "SARS_CoV_2", " SARS-CoV-2 "):
        assert antigen_types(evidence(("GILGFVFTL", spelling, True)))["GILGFVFTL"] \
            == "SARS-CoV-2", spelling
    for near_miss in ("sarscov2", "SARS-CoV-2019", "SARS-CoV", "Cancer?", "HIV-2",
                      "Influenza A", "not Influenza"):
        assert antigen_types(evidence(("GILGFVFTL", near_miss, True)))["GILGFVFTL"] \
            == UNKNOWN, near_miss


def test_only_reliable_positive_evidence_carries_a_category():
    found = antigen_types(evidence(("GILGFVFTL", "Influenza", False),
                                   ("GILGFVFTL", "", True)))
    assert found["GILGFVFTL"] == UNKNOWN


# --- §6.5.2 / §6.5.3 the two phases, their sorting keys and the round robin -------------


def targets(pmhc_value, n, prefix="t"):
    return [TargetRow(entity_id=f"{prefix}{i}", cdr3=f"CASST{i}EQYF", pmhc=pmhc_value)
            for i in range(n)]


SEED = "seed"


def replay(pairings, legal):
    """Check every pairing against the §6.5.2 keys, recomputed here from the pairings alone.

    Phase 1 while an unused legal donor exists, and its tier is the lowest among those;
    Phase 2 only otherwise, and then `used_count` ascending decides before the tier. L4 is
    checked on the way: no donor serves one pMHC twice.
    """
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
    """§6.5.2 [P]: preference 1 is decided across tiers. The second pMHC *could* reuse the
    Tier 1 donor - L4 only forbids a repeat inside one pMHC - and takes the unused Tier 4
    donor instead."""
    first, second = (pmhc(epitope=e, allele=A2, antigen="HHV")
                     for e in ("AAAAAAAAA", "BBBBBBBBB"))
    best = donor(cdr3="CASSAAAAAAAAF", classes=("II",), alleles=())
    worst = donor(cdr3="CASSBBBBBBBBF", alleles=(A2,), antigens=("HHV",))
    pool = (best, worst)
    pairings = pair_split([*targets(first, 1, "a"), *targets(second, 1, "b")],
                          {first: pool, second: pool}, SEED)
    assert [(x.tier, x.phase) for x in pairings] == [(1, 1), (4, 1)]
    assert [x.donor.cdr3 for x in pairings] == [best.cdr3, worst.cdr3]


def test_phase_2_reuses_the_least_used_donor_first_and_only_then_the_lower_tier():
    """A pool too small for every pMHC to have its own unused donors: reuse starts once the
    split's unused donors run out, and `used_count` ascending decides before the tier
    (§6.5.2). L4 still holds - the reuse is always for a different pMHC."""
    best = donor(cdr3="CASSAAAAAAAAF", classes=("II",), alleles=())      # Tier 1 everywhere
    rest = [donor(cdr3=f"CASSB{i}EQYF", alleles=(A2,), antigens=("HHV",)) for i in range(2)]
    pool = (best, *rest)
    pmhcs = [pmhc(epitope=e, allele=A2, antigen="HHV")
             for e in ("AAAAAAAAA", "BBBBBBBBB", "CCCCCCCCC")]
    legal = {p: pool for p in pmhcs}
    pairings = pair_split([t for i, p in enumerate(pmhcs) for t in targets(p, 2, f"p{i}")],
                          legal, SEED)
    assert [x.phase for x in pairings].count(2) == 3   # three of the six have to reuse
    assert max(Counter(x.donor.cdr3 for x in pairings).values()) > 1
    replay(pairings, legal)


def test_the_traversal_is_a_pmhc_round_robin():
    """§6.5.3 [E]: one target per pMHC per round, pMHC in canonical order - so a pMHC
    handled first does not take every unused donor before the next one is served."""
    first, second = pmhc(epitope="AAAAAAAAA"), pmhc(epitope="BBBBBBBBB")
    pool = tuple(donor(cdr3=f"CASSD{i}EQYF") for i in range(4))
    pairings = pair_split([*targets(first, 2, "a"), *targets(second, 2, "b")],
                          {first: pool, second: pool}, SEED)
    assert [x.target.entity_id for x in pairings] == ["a0", "b0", "a1", "b1"]
    assert all(x.phase == 1 for x in pairings)


def test_the_tier_is_judged_once_per_pmhc_and_signature(monkeypatch):
    """§6.5.3 [H]: no pMHC x donor combination is enumerated for its own sake. Donors that
    look alike to §6.2 share one judgement, so judging a pool of 20 look-alike donors over
    two pMHC costs two judgements, not forty."""
    calls = []
    real = negatives.tier_of
    monkeypatch.setattr(negatives, "tier_of",
                        lambda p, d: (calls.append((p, d.cdr3)), real(p, d))[1])
    pmhcs = [pmhc(epitope=e) for e in ("AAAAAAAAA", "BBBBBBBBB")]
    pool = tuple(donor(cdr3=f"CASSD{i:02d}EQYF") for i in range(20))
    pairings = pair_split([t for i, p in enumerate(pmhcs) for t in targets(p, 2, f"p{i}")],
                          {p: pool for p in pmhcs}, SEED)
    assert len(pairings) == 4
    assert len({d.signature for d in pool}) == 1
    assert len(calls) == len(pmhcs)


def test_the_same_seed_and_input_give_the_same_assignment():
    p = pmhc()
    pool = tuple(donor(cdr3=f"CASSD{i}EQYF") for i in range(4))
    twice = [pair_split(targets(p, 3), {p: pool}, SEED) for _ in range(2)]
    assert twice[0] == twice[1]


def test_a_different_seed_moves_only_the_tie_break():
    """§9 [H]: the seed is a [P] tie-break. Every pairing stays legal and the tier
    composition is unchanged; which of the equal candidates is taken may differ."""
    p = pmhc()
    pool = tuple(donor(cdr3=f"CASSD{i}EQYF") for i in range(4))
    same = pair_split(targets(p, 3), {p: pool}, SEED)
    other = pair_split(targets(p, 3), {p: pool}, "another seed")
    assert [x.tier for x in other] == [x.tier for x in same]
    assert len({x.donor.cdr3 for x in other}) == 3
    replay(other, {p: pool})


def test_a_target_that_cannot_be_paired_is_an_implementation_defect():
    """§6.5.1 [H]: the §5.4.2 criterion is checked before pairing, so a shortfall here is a
    defect in this module - never an infeasibility conclusion."""
    p = pmhc()
    with pytest.raises(RuntimeError, match="implementation defect"):
        pair_split(targets(p, 2), {p: (donor(),)}, SEED)


# --- the whole stage over the mini fixture ---------------------------------------------

# One epitope in two Atomic Groups so Internal can hold a seen epitope, a second for
# External, and a donor pool wide enough for all three splits (§5.4.2).
CORPUS = [
    row("CASSLAPGATNEKLFF", "GILGFVFTL", antigen="Influenza"),
    row("CASSWWWWWWWWF", "GILGFVFTL", antigen="Influenza"),
    row("CASSYYYYYYYYF", "NLVPMVATV", antigen="HHV"),
]


def sampled(mini, corpus=CORPUS, donors=DONOR_ROWS):
    write_corpus(mini, [*corpus, *donors], donors=False)
    write_reference(mini, test=[NEUTRAL_REFERENCE])
    val = validate(mini / "config.yaml", mini / "resources")
    cur = curate(val)
    sp = plan_split(val.config, cur)
    return val.config, cur, sp, sample_negatives(val.config, cur, sp)


def test_the_stage_is_one_to_one_and_keeps_every_target_pmhc(mini):
    cfg, cur, sp, neg = sampled(mini)
    rows = neg.rows
    assert len(rows) == len(sp.positives)
    assert set(rows["target_id"]) == set(sp.positives["entity_id"])
    assert (rows["label"] == 0).all()
    targets = sp.positives.set_index("entity_id")
    for r in rows.itertuples():
        target = targets.loc[r.target_id]
        assert (r.epitope_canon, r.hla_canon) == (target.epitope_canon, target.hla_canon)
        assert r.split == target.split
    # L4: the negative triplets are globally unique
    triplets = list(zip(rows["epitope_canon"], rows["hla_canon"], rows["cdr3_canon"]))
    assert len(set(triplets)) == len(triplets)


def test_every_donor_comes_from_the_targets_own_split_and_binds_no_target_epitope(mini):
    cfg, cur, sp, neg = sampled(mini)
    pool = {s: set(sp.donors.loc[sp.donors["split"] == s, "cdr3_canon"]) for s in SPLITS}
    for r in neg.rows.itertuples():
        assert r.cdr3_canon in pool[r.split]                       # L1
        assert r.cdr3_canon not in cur.pkb.binders_of(r.epitope_canon)   # L3
    # a target's own receptor is a known binder of its epitope, so it is never its negative
    assert not set(zip(neg.rows["target_id"], neg.rows["cdr3_canon"])) & set(
        zip(sp.positives["entity_id"], sp.positives["cdr3_canon"]))


def test_each_negative_carries_the_lineage_6_6_requires(mini):
    cfg, cur, sp, neg = sampled(mini)
    r = neg.rows.iloc[0]
    assert r["target_id"] and r["donor_evidence_ids"] and r["tier"] in (1, 2, 3, 4)
    assert r["phase"] in (1, 2) and r["donor_used_count"] >= 0
    assert r["sampling_seed"] == cfg.random.sampling_seed and r["config_digest"]
    # the donor's own context travels with the row, and the tier can be recomputed from it
    for x in neg.rows.itertuples():
        recomputed = tier_of(
            Pmhc(x.epitope_canon, x.hla_canon, x.target_allele, x.target_antigen),
            Donor(x.cdr3_canon, frozenset(x.donor_class_set), frozenset(x.donor_allele_set),
                  x.donor_allele_complete, frozenset(x.donor_antigen_set),
                  tuple(x.donor_evidence_ids)),
        )
        assert recomputed == x.tier


def test_a_partial_binder_of_the_target_epitope_is_excluded_and_counted_as_partial(mini):
    """§6.4 L3: a reliable positive for (CDR3beta, epitope) with no known restriction is a
    known binder of that epitope, so it is never that epitope's negative; the exclusion is
    reported apart from the full ones (§8.2)."""
    # one deletion away from the Training positive, so it shares that Atomic Group and is
    # allocated to the split whose targets carry the epitope it is a known binder of
    seq = "CASSLAPGATNEKLF"
    cfg, cur, sp, neg = sampled(mini, corpus=[*CORPUS, row(seq, "GILGFVFTL", hla="")])
    assert cur.pkb.reason[(seq, "GILGFVFTL")] == "partial"
    assert set(sp.donors.loc[sp.donors["cdr3_canon"] == seq, "split"]) == {"train"}
    assert seq not in set(neg.rows.loc[neg.rows["epitope_canon"] == "GILGFVFTL",
                                       "cdr3_canon"])
    counted = [r for r in neg.report["feasibility"]["per_pmhc"]
               if r["split"] == "train" and r["epitope"] == "GILGFVFTL"]
    assert [(r["excluded_partial"], r["excluded_full"]) for r in counted] == [(1, 1)]


def test_the_derived_antigen_type_replaces_no_evidence_level_context(mini):
    """§6.3 [H]: the resolution is a derived field for tier judgement; the source's own
    declaration stays in the Stage 1 table, unmerged and independently queryable - including
    a value the pinned taxonomy does not hold."""
    corpus = [*CORPUS, row("CASSMMMMMMMMF", "NLVPMVATVK", antigen="Dengue virus")]
    _cfg, cur, _sp, neg = sampled(mini, corpus=corpus)
    declared = cur.evidence.loc[cur.evidence["cdr3_canon"] == "CASSMMMMMMMMF",
                                "source_antigen_type"]
    assert set(declared) == {"Dengue virus"}
    assert neg.report["antigen_resolution"]["source_values_outside_the_taxonomy"] == \
        {"Dengue virus": 1}


def test_the_one_to_one_counts_come_from_four_independent_sources(mini):
    """§6.6: positives off the frozen split, negatives off the table, the matched targets and
    the unique triplets off the triplets themselves - and they must agree."""
    _cfg, _cur, sp, neg = sampled(mini)
    counts = one_to_one_counts(sp, neg.rows)
    for split, c in counts.items():
        assert len(set(c.values())) == 1, (split, c)
        assert c["positives"] == int((sp.positives["split"] == split).sum())


def test_a_broken_bijection_ends_the_run_as_a_defect(mini):
    """§6.5.1 [H]: the §5.4.2 criterion is checked first, so a 1:1 that does not hold after
    pairing is a defect of this module - an ordinary exception, never an infeasibility."""
    cfg, cur, sp, _ = sampled(mini)
    doubled = dataclasses.replace(
        sp, positives=pd.concat([sp.positives, sp.positives.iloc[[0]]], ignore_index=True))
    with pytest.raises(RuntimeError) as raised:
        sample_negatives(cfg, cur, doubled)
    assert not isinstance(raised.value, Infeasible)
    assert "§6.6 integrity conditions" in str(raised.value)


def test_the_report_holds_what_8_2_requires_of_negative_sampling(mini):
    cfg, cur, sp, neg = sampled(mini)
    report = neg.report
    assert report["strategy"] == "Lu-style Refined AS with TCRkit-specific constraints"
    assert "presumed negative" in report["label_semantics"].lower()
    for split, section in report["per_split"].items():
        assert section["negatives"] == section["positives"] == section["matched_targets"] \
            == section["unique_triplets"]
        assert sum(t["count"] for t in section["tiers"].values()) == section["negatives"]
        assert section["phases"]["phase_1"] + section["phases"]["phase_2"] \
            == section["negatives"]
        assert set(section["l3_exclusions"]) == {"full", "partial"}
        assert section["donor_mhc_class"] and section["donor_alleles"]
        assert sum(section["donor_reuse"]["uses_per_donor"].values()) \
            == section["donor_reuse"]["distinct_donors_used"]
    assert report["feasibility"]["satisfied"] is True
    assert report["antigen_resolution"]["taxonomy"] == "lu9_v1"


def test_the_run_is_reproducible_from_the_same_seed_and_inputs(mini):
    _, _, _, first = sampled(mini)
    _, _, _, again = sampled(mini)
    assert first.rows.equals(again.rows)


def test_a_committed_split_that_fails_5_4_2_is_proven_infeasible(mini):
    """§5.4.2 [H]: on an already committed split - here with the donor pool cut down the way
    an audit's forbidden edge would - the verdict names the split, pMHC, k and |Legal|."""
    cfg, cur, sp, _ = sampled(mini)
    starved = sp.positives["split"].iloc[0]
    kept = sp.donors[sp.donors["split"] != starved]
    with pytest.raises(Infeasible) as raised:
        sample_negatives(cfg, cur, dataclasses.replace(sp, donors=kept))
    assert raised.value.code == PROVEN_INFEASIBLE
    violated = raised.value.evidence["violations"]
    assert violated and all(
        {"split", "epitope", "hla", "k", "legal_donors"} <= set(v) for v in violated)
    assert all(v["legal_donors"] < v["k"] for v in violated)
    assert "proven" in raised.value.evidence["guarantee"]


def test_stage_3_changes_nothing_of_the_frozen_split(mini):
    """§6.6 [H]: no donor is borrowed across splits and the committed plan is not rewritten."""
    cfg, cur, sp, _ = sampled(mini)
    before = (sp.positives.copy(), sp.donors.copy())
    sample_negatives(cfg, cur, sp)
    assert sp.positives.equals(before[0]) and sp.donors.equals(before[1])
