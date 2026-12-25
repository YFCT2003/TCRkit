"""Isolation, donor allocation and bounded split search over user CSVs."""
from collections import Counter

import pytest

from tcrkit import readers
from tcrkit.cleaning import clean_user
from tcrkit.reference import build_reference
from tcrkit.split import (
    MAX_SPLIT_ATTEMPTS,
    PROVEN_INFEASIBLE,
    SEARCH_EXHAUSTED,
    SPLITS,
    Infeasible,
    plan_csv_split,
)

pytestmark = pytest.mark.stage


def row(cdr3, epitope, hla="HLA-A*02:01", label=1):
    return f"{cdr3},{epitope},{hla},{label}"


def write_reference(mini, train):
    (mini / "ref.csv").write_text("CDR3beta,Epitope,HLA,Label\n" + "\n".join(train),
                                  encoding="utf-8")


def write_corpus(mini, rows, donors=True):
    rows = [*rows, *DONOR_ROWS] if donors else list(rows)
    (mini / "user.csv").write_text("cdr3b,peptide,mhc,label\n" + "\n".join(rows),
                                   encoding="utf-8")
    return rows


@pytest.fixture
def mini(tmp_path, monkeypatch):
    monkeypatch.setattr(readers, "load_pinned_alleles",
                        lambda: frozenset({"A*02:01", "B*07:02"}))
    write_reference(tmp_path, [row("CASSIRSSYEQYF", "SLYNTVATL", label=0)])
    return tmp_path


def planned(mini):
    mine, refs = readers.read_inputs(
        readers.CsvInput(mini / "user.csv", dict(cdr3b="cdr3b", epitope="peptide",
                                                  hla="mhc", label="label")),
        [readers.CsvInput(mini / "ref.csv", dict(cdr3b="CDR3beta", epitope="Epitope",
                                                 hla="HLA", label="Label"))],
    )
    index = build_reference(mine, refs)
    return plan_csv_split(clean_user(mine, index.binders), index)


# These 10-mer positives can donate receptors but cannot be 9-mer targets.
DONOR_ROWS = [row(cdr3, "NLVPMVATVK") for cdr3 in
              ("CASSQQQQQQQQF", "CASSKKKKKKKKF", "CASSHHHHHHHHF",
               "CASSGGGGGGGGF", "CASSIIIIIIIIF", "CASSLLLLLLLLF")]

# A corpus that admits a legal split: one epitope in two Atomic Groups, so it can be seen in
# Training and appear in Internal, and a second epitope for External.
FEASIBLE_CORPUS = [
    row("CASSLAPGATNEKLFF", "GILGFVFTL"),
    row("CASSWWWWWWWWF", "GILGFVFTL"),
    row("CASSYYYYYYYYF", "NLVPMVATV"),
]


def infeasible(mini):
    with pytest.raises(Infeasible) as raised:
        planned(mini)
    return raised.value


def falsified(error):
    return {c["id"] for c in error.evidence["falsified_conditions"]}


@pytest.fixture
def feasible(mini):
    write_corpus(mini, FEASIBLE_CORPUS)
    return mini


@pytest.fixture
def sp(feasible):
    return planned(feasible)


# Atomic Groups


def test_the_same_canonical_cdr3_is_always_one_group(mini):
    """Duplicate observations of a normalized receptor share one group."""
    write_corpus(mini, [*FEASIBLE_CORPUS, row("CASSLAPGATNEKLFF", "GILGFVFTL")])
    sp = planned(mini)
    groups = sp.groups.set_index("cdr3_canon")["atomic_group_id"]
    assert groups.index.is_unique                     # one node per canonical sequence
    repeated = sp.positives[sp.positives["cdr3_canon"] == "CASSLAPGATNEKLFF"]
    assert repeated["atomic_group_id"].nunique() == 1


def test_sequences_closer_than_the_threshold_form_one_indivisible_group(mini):
    """Edges join CDR3beta closer than `k`, and the connected component is atomic -
    so a chain A-B-C holds together even though A and C are `k` apart themselves."""
    write_corpus(mini, [
        row("CASSLRGNEQFF", "GILGFVFTL"),     # distance 1 from the next
        row("CASSLRGNEQYF", "GILGFVFTL"),     # distance 1 from both neighbours
        row("CASSLRGNEQYYF", "GILGFVFTL"),    # distance 2 from the first
        row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"),
    ])
    sp = planned(mini)
    chain = sp.groups[sp.groups["cdr3_canon"].str.startswith("CASSLRGNEQ")]
    assert len(chain) == 3 and chain["atomic_group_id"].nunique() == 1
    assert (sp.positives.groupby("atomic_group_id")["split"].nunique() == 1).all()


def test_an_atomic_group_never_straddles_two_splits(sp):
    """The same CDR3beta, or a forbidden neighbour, must not land in two splits -
    donor-only receptors included."""
    for frame in (sp.positives, sp.donors):
        assert (frame.groupby("atomic_group_id")["split"].nunique() == 1).all()
    both = sp.positives[["atomic_group_id", "split"]].merge(
        sp.donors[["atomic_group_id", "split"]], on="atomic_group_id", suffixes=("_p", "_d"))
    assert len(both) > 0 and (both["split_p"] == both["split_d"]).all()


def test_donor_only_receptors_are_in_the_graph_and_allocated(sp):
    """Donor-only CDR3beta take part in the graph and the allocation, and each
    donor actually used belongs to exactly one split."""
    donor_only = sp.donors[sp.donors["donor_only"]]
    assert len(donor_only) == len(DONOR_ROWS)
    assert donor_only["atomic_group_id"].notna().all()
    assert donor_only["split"].isin(SPLITS).all()
    assert sp.donors.groupby("cdr3_canon")["split"].nunique().eq(1).all()


def test_epitope_conditions_are_not_global_hard_edges(sp):
    """A shared epitope can span training and internal receptor groups."""
    shared = sp.positives[sp.positives["epitope_canon"] == "GILGFVFTL"]
    assert shared["atomic_group_id"].nunique() > 1
    assert shared["split"].nunique() > 1


def test_every_record_carries_its_atomic_group_id(sp):
    """Keep group membership on the in-memory positive and donor plans."""
    assert sp.positives["atomic_group_id"].notna().all()
    assert sp.donors["atomic_group_id"].notna().all()
    assert set(sp.groups["cdr3_canon"]) == set(sp.positives["cdr3_canon"]) | set(
        sp.donors["cdr3_canon"])


def test_the_group_id_is_derived_from_its_members_not_from_an_ordering(mini):
    """A stable identifier, so permuting the input rows does not rename a group."""
    rows = write_corpus(mini, FEASIBLE_CORPUS)
    first = planned(mini).groups.set_index("cdr3_canon")["atomic_group_id"].to_dict()
    write_corpus(mini, list(reversed(rows)), donors=False)
    assert planned(mini).groups.set_index("cdr3_canon")["atomic_group_id"].to_dict() == first


# the three splits' conditions


def test_internal_epitopes_appear_exactly_in_training(sp):
    """Internal is the seen-epitope split."""
    internal = set(sp.positives.loc[sp.positives["split"] == "internal_test", "epitope_canon"])
    training = set(sp.positives.loc[sp.positives["split"] == "train", "epitope_canon"])
    assert internal and internal <= training


def test_exact_triplet_and_tcr_epitope_are_never_shared_with_training(sp):
    """Both are forbidden against Training in Internal and in External."""
    train = sp.positives[sp.positives["split"] == "train"]
    for split in ("internal_test", "external_test"):
        other = sp.positives[sp.positives["split"] == split]
        assert not set(other["entity_id"]) & set(train["entity_id"])
        assert not (set(zip(other["cdr3_canon"], other["epitope_canon"]))
                    & set(zip(train["cdr3_canon"], train["epitope_canon"])))


def test_an_oversized_unit_is_not_forced_in_to_reach_the_ratio(mini):
    """The placement units here hold 5, 3 and 3 positives, so External
    cannot land on its 10% target whatever is done. It must take the unit that comes closest
    rather than the first one offered, and never one whose size would starve the rest."""
    corpus = [row(cdr3, "GILGFVFTL") for cdr3 in
              ("CASSLAPGATNEKLFF", "CASSWWWWWWWWF", "CASSYYYYYYYYF", "CASSTTTTTTTTF",
               "CASSPPPPPPPPF")]
    corpus += [row(cdr3, "NLVPMVATV") for cdr3 in
               ("CASSFFFFFFFFF", "CASSDDDDDDDDF", "CASSNNNNNNNNF")]
    corpus += [row(cdr3, "LLWNGPMAV") for cdr3 in
               ("CASSEEEEEEEEF", "CASSVVVVVVVVF", "CASSRRRRRRRRF")]
    write_corpus(mini, corpus)
    sp = planned(mini)
    counts = sp.positives["split"].value_counts()
    assert counts["external_test"] == 3        # the closest a unit can get to 10% of 11
    assert counts["train"] >= counts["internal_test"] >= 1


def test_a_contested_unit_is_left_to_internal_when_all_else_is_equal(mini):
    """External's eligibility is the strictest, so its scarcity is
    settled first - but where two placements satisfy every hard constraint and are equally
    close to the ratio target, the contested unit (one whose epitope Internal could also use)
    is left to Internal. Here all three units hold two positives, so only the preference can
    separate them, and NLVPMVATV's single Atomic Group is the one Internal cannot use."""
    write_corpus(mini, [
        row("CASSWWWWWWWWF", "GILGFVFTL"), row("CASSYYYYYYYYF", "GILGFVFTL"),
        row("CASSTTTTTTTTF", "LLWNGPMAV"), row("CASSFFFFFFFFF", "LLWNGPMAV"),
        row("CASSLAPGATNEKLFF", "NLVPMVATV"),
        row("CASSLAPGATNEKLFF", "NLVPMVATV", hla="HLA-B*07:02"),
    ])
    sp = planned(mini)
    external = sp.positives[sp.positives["split"] == "external_test"]
    assert set(external["epitope_canon"]) == {"NLVPMVATV"}
    # and canonical order alone would have chosen otherwise, so the preference is what acted
    assert sorted({"GILGFVFTL", "LLWNGPMAV", "NLVPMVATV"})[0] == "GILGFVFTL"


def test_the_closed_form_criterion_is_recomputed_for_the_committed_split(sp):
    """Every target has at least as many distinct legal donors as positives."""
    precheck = sp.feasibility["negative_sampling_precheck"]
    assert precheck["satisfied"] and precheck["per_pmhc"]
    for entry in precheck["per_pmhc"]:
        assert entry["legal_donors"] >= entry["k"]
    # every committed positive is covered, by exactly one (split, pMHC) entry
    covered = Counter((e["split"], e["epitope"], e["hla"]) for e in precheck["per_pmhc"])
    assert all(n == 1 for n in covered.values())
    assert set(covered) == set(zip(sp.positives["split"], sp.positives["epitope_canon"],
                                   sp.positives["hla_canon"]))
    assert sum(e["k"] for e in precheck["per_pmhc"]) == len(sp.positives)


def test_a_candidate_failing_the_criterion_is_not_committed(mini):
    """The criterion is rechecked for every candidate before it is committed, so
    no committed split can fail it - even where donors are scarce."""
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"),
    ], donors=True)
    sp = planned(mini)
    for entry in sp.feasibility["negative_sampling_precheck"]["per_pmhc"]:
        assert entry["satisfied"] and entry["legal_donors"] >= entry["k"]


# Necessary conditions for the three splits


def test_n1_external_has_no_candidate_epitope(mini):
    """N1: every epitope is exposed in the reference training set, so no
    epitope can carry External at all."""
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"), row("CASSTTTTTTTTF", "NLVPMVATV"),
    ])
    write_reference(mini, train=[row("CASSEEEEEEEEF", "GILGFVFTL"),
                                 row("CASSVVVVVVVVF", "NLVPMVATV"),
                                 row("CASSDDDDDDDDF", "NLVPMVATVK")])
    error = infeasible(mini)
    assert error.code == PROVEN_INFEASIBLE and "N1" in falsified(error)
    evidence = next(c for c in error.evidence["falsified_conditions"] if c["id"] == "N1")
    assert evidence["evidence"]["candidate_epitopes"] == []
    assert evidence["evidence"]["units_blocked_from_external"]       # locatable


def test_n2_internal_has_no_candidate_epitope(mini):
    """N2: each epitope sits in a single Atomic Group, so none can be in Training and
    Internal at once - no epitope can satisfy the seen condition."""
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "NLVPMVATV"),
                        row("CASSYYYYYYYYF", "LLWNGPMAV")])
    error = infeasible(mini)
    assert error.code == PROVEN_INFEASIBLE and "N2" in falsified(error)
    evidence = next(c for c in error.evidence["falsified_conditions"] if c["id"] == "N2")
    assert evidence["evidence"]["candidate_epitopes"] == []
    assert set(evidence["evidence"]["groups_per_epitope"]) == {"GILGFVFTL", "NLVPMVATV",
                                                               "LLWNGPMAV"}


def test_n3_fewer_positives_than_the_minimums_require(mini):
    """N3: the eligible positives cannot fill three splits' `min_positives_per_split`."""
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "GILGFVFTL")])
    error = infeasible(mini)
    assert error.code == PROVEN_INFEASIBLE and "N3" in falsified(error)
    evidence = next(c for c in error.evidence["falsified_conditions"] if c["id"] == "N3")
    assert evidence["evidence"] == {"eligible_positive_samples": 2, "required": 3}


def test_n4_one_group_is_demanded_by_two_mutually_exclusive_conditions(mini):
    """N4: the only unit that can carry External is also the only source of an epitope seen
    in Training, so one Atomic Group would have to be unseen and seen at once."""
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"),
    ], donors=False)
    write_reference(mini, train=[row("CASSYYYYYYYYF", "NLVPMVATV")])
    error = infeasible(mini)
    assert error.code == PROVEN_INFEASIBLE and "N4" in falsified(error)
    evidence = next(c for c in error.evidence["falsified_conditions"] if c["id"] == "N4")
    assert evidence["evidence"]["shared_epitopes"] == ["GILGFVFTL"]


def test_a_group_confined_to_training_is_still_its_epitopes_training_anchor(mini):
    """A group confined to training can anchor other groups of its epitope."""
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "GILGFVFTL"),
                        row("CASSYYYYYYYYF", "NLVPMVATV")])
    write_reference(mini, train=[row("CASSWWWWWWWWF", "GILGFVFTL")])
    sp = planned(mini)
    placed = sp.positives.set_index("cdr3_canon")["split"].to_dict()
    assert placed["CASSWWWWWWWWF"] == "train"          # the exposed group, confined
    assert placed["CASSLAPGATNEKLFF"] == "internal_test"   # its epitope is still seen
    assert placed["CASSYYYYYYYYF"] == "external_test"
    assert not any(c["falsified"] for c in sp.feasibility["necessary_conditions"])


def exhausted(mini):
    """A corpus with no legal split whose infeasibility no necessary condition proves.

    GILGFVFTL sits in two Atomic Groups, so N2 holds, and each epitope does have a legal
    donor somewhere, so N6 holds - but the only receptors available are each other's known
    binders, so every assignment leaves a split short of legal donors.
    """
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"),
    ], donors=False)
    return infeasible(mini)


def test_search_exhausted_is_not_a_proof(mini):
    """No necessary condition was falsified, so the verdict is the unproven one."""
    error = exhausted(mini)
    assert error.code == SEARCH_EXHAUSTED
    assert not any(c["falsified"] for c in error.evidence["necessary_conditions"])
    assert error.evidence["guarantee"].startswith("not proven")


def test_search_exhausted_reports_attempts_scope_stop_reason_and_closest_miss(mini):
    """The report must say how many splits were tried, how wide the search was,
    why it stopped, and which constraints the closest attempt violated."""
    evidence = exhausted(mini).evidence
    assert 1 <= evidence["attempts"] <= MAX_SPLIT_ATTEMPTS
    assert evidence["stop_reason"]
    assert evidence["scope"]["max_attempts"] == MAX_SPLIT_ATTEMPTS
    assert "isolation thresholds" in evidence["scope"]["never_varied"]
    closest = evidence["closest_attempt"]
    assert closest["violated_constraints"]
    assert all(v["constraint"] for v in closest["violated_constraints"])


def test_search_exhausted_never_claims_that_no_split_exists(mini):
    """The wording must not read as a proof of non-existence."""
    evidence = exhausted(mini).evidence
    text = " ".join(str(v) for v in evidence.values()).lower()
    for forbidden in ("no feasible split exists", "proven infeasible", "no legal split exists",
                      "proved infeasible", "impossible"):
        assert forbidden not in text
    assert "not a result about whether a legal split exists" in evidence["summary"]


def test_the_search_stops_when_no_further_candidate_can_be_produced(mini):
    """Duplicate assignments are not retried, so a corpus with few distinct
    candidates stops on the candidate space rather than burning the budget."""
    evidence = exhausted(mini).evidence
    assert evidence["attempts"] < MAX_SPLIT_ATTEMPTS
    assert "no further distinct candidate assignment" in evidence["stop_reason"]
    # and it says whose supply ran out - not that the legal splits were enumerated
    assert "restarts" in evidence["stop_reason"]


@pytest.mark.parametrize("verdict", [PROVEN_INFEASIBLE, SEARCH_EXHAUSTED])
def test_both_verdicts_carry_the_component_diagnostics(mini, verdict):
    """Both failure modes identify the largest group and the unmet constraints."""
    if verdict == SEARCH_EXHAUSTED:
        error = exhausted(mini)
        unsatisfied = error.evidence["closest_attempt"]["violated_constraints"]
    else:
        # N2: every epitope sits in a single Atomic Group, the first two sequences being
        # neighbours and therefore one component - which is also the largest one.
        write_corpus(mini, [row("CASSLRGNEQFF", "GILGFVFTL"),
                            row("CASSLRGNEQYF", "GILGFVFTL"),
                            row("CASSWWWWWWWWF", "NLVPMVATV"),
                            row("CASSYYYYYYYYF", "LLWNGPMAV")])
        error = infeasible(mini)
        unsatisfied = error.evidence["falsified_conditions"]
    assert error.code == verdict
    groups = error.evidence["atomic_groups"]
    assert groups["count"] > 0 and groups["size_distribution"]
    assert groups["largest"]["size"] > 0 and 0 < groups["largest"]["share_of_sequences"] <= 1
    assert groups["largest"]["epitopes"] and groups["largest"]["hla"]
    assert error.evidence["placement_units"]["count"] > 0
    assert error.evidence["eligible_positive_samples"] > 0
    assert unsatisfied and all(isinstance(item, dict) for item in unsatisfied)


def test_the_same_input_and_seed_give_the_same_split(feasible):
    """Identical inputs, configuration and seed produce an equivalent product."""
    first, second = planned(feasible), planned(feasible)
    assert first.positives.equals(second.positives)
    assert first.donors.equals(second.donors)
    assert first.groups.equals(second.groups)
    assert first.feasibility["search"] == second.feasibility["search"]


def test_permuting_the_input_rows_does_not_change_the_split(mini):
    """The traversal order is canonical-identity lexicographic, not input order."""
    rows = write_corpus(mini, FEASIBLE_CORPUS)
    first = planned(mini)
    write_corpus(mini, list(reversed(rows)), donors=False)
    second = planned(mini)
    assert first.positives.equals(second.positives)
    assert first.donors.equals(second.donors)
    assert first.groups.equals(second.groups)


def test_reference_never_contributes_donors_or_positives(feasible):
    cdr3 = "CASSIRSSYEQYF"
    write_reference(feasible, [row(cdr3, "GILGFVFTL")])
    plan = planned(feasible)
    assert cdr3 not in set(plan.donors.cdr3_canon) | set(plan.positives.cdr3_canon)
