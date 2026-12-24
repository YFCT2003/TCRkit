"""Stage 2 - Atomic Groups, the three splits' isolation conditions, donor allocation and the
two-level feasibility verdict (spec §5.1, §5.3, §5.4.1, §5.4.2, §8.2).

These tests write their own corpus over the mini fixture rather than using its own rows.
Stage 2 needs a donor pool that can cover every split under §5.4.2, which the shared corpus
does not supply once only the User Corpus may furnish candidates (§3.1): Training alone would
need three donors that are not known binders of GILGFVFTL and the corpus holds two. Writing
a corpus per test keeps each case's point visible and leaves the Stage 1 fixture counts
alone. The original reference covers all the usual test epitopes, so tests unrelated
to reference exclusion use a disjoint training record.
"""
from collections import Counter

import pytest

from conftest import (
    A2,
    NEUTRAL_REFERENCE,
    edit_yaml,
    ref_row,
    row,
    write_reference,
)
from conftest import write_corpus as _write_corpus
from tcrkit.curation import curate
from tcrkit.run import validate
from tcrkit.split import (
    MAX_SPLIT_ATTEMPTS,
    PROVEN_INFEASIBLE,
    SEARCH_EXHAUSTED,
    SPLITS,
    Infeasible,
    plan_split,
)

pytestmark = pytest.mark.stage

# Donor-only receptors: reliable positives for a 10-mer, so the task's epitope length keeps
# them out of the final positives while they stay AS Donor eligible (4.6). They bind none of
# the task epitopes, so they are the legal donors 5.4.2 counts.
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


@pytest.fixture(autouse=True)
def disjoint_training_history(mini):
    """Tests of reference overlap replace this history with their own cases."""
    write_reference(mini, train=[ref_row("CASSIRSSYEQYF", "SLYNTVATL", label=0)])


def write_corpus(mini, rows, donors=True):
    """The shared writer, plus the donor pool every split needs to satisfy 5.4.2."""
    return _write_corpus(mini, [*rows, *DONOR_ROWS] if donors else rows)


def planned(mini):
    val = validate(mini / "config.yaml", mini / "resources")
    return plan_split(val.config, curate(val))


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


# --- Atomic Groups (§5.3) ---------------------------------------------------------------


def test_the_same_canonical_cdr3_is_always_one_group(mini):
    """§5.3: a Hard Edge joins records with the same canonical CDR3beta, so two records
    writing one sequence are never torn apart."""
    write_corpus(mini, [*FEASIBLE_CORPUS, row("CASSLAPGATNEKLFF", "GILGFVFTL", study="s2")])
    sp = planned(mini)
    groups = sp.groups.set_index("cdr3_canon")["atomic_group_id"]
    assert groups.index.is_unique                     # one node per canonical sequence
    repeated = sp.positives[sp.positives["cdr3_canon"] == "CASSLAPGATNEKLFF"]
    assert repeated["atomic_group_id"].nunique() == 1


def test_sequences_closer_than_the_threshold_form_one_indivisible_group(mini):
    """§5.3: edges join CDR3beta closer than `k`, and the connected component is atomic -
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
    """§5.1 [H]: the same CDR3beta, or a forbidden neighbour, must not land in two splits -
    donor-only receptors included."""
    for frame in (sp.positives, sp.donors):
        assert (frame.groupby("atomic_group_id")["split"].nunique() == 1).all()
    both = sp.positives[["atomic_group_id", "split"]].merge(
        sp.donors[["atomic_group_id", "split"]], on="atomic_group_id", suffixes=("_p", "_d"))
    assert len(both) > 0 and (both["split_p"] == both["split_d"]).all()


def test_donor_only_receptors_are_in_the_graph_and_allocated(sp):
    """§5.3 [H]: donor-only CDR3beta take part in the graph and the allocation, and each
    donor actually used belongs to exactly one split."""
    donor_only = sp.donors[sp.donors["donor_only"]]
    assert len(donor_only) == len(DONOR_ROWS)
    assert donor_only["atomic_group_id"].notna().all()
    assert donor_only["split"].isin(SPLITS).all()
    assert sp.donors.groupby("cdr3_canon")["split"].nunique().eq(1).all()


def test_epitope_conditions_are_not_global_hard_edges(sp):
    """§5.3 [H]: were the epitope split conditions global Hard Edges, every record of one
    epitope would collapse into a single indivisible component."""
    shared = sp.positives[sp.positives["epitope_canon"] == "GILGFVFTL"]
    assert shared["atomic_group_id"].nunique() > 1
    assert shared["split"].nunique() > 1


def test_every_record_carries_its_atomic_group_id(sp):
    """§8.2: `atomic_group_id` travels with each record, for grouped cross-validation."""
    assert sp.positives["atomic_group_id"].notna().all()
    assert sp.donors["atomic_group_id"].notna().all()
    assert set(sp.groups["cdr3_canon"]) == set(sp.positives["cdr3_canon"]) | set(
        sp.donors["cdr3_canon"])


def test_the_group_id_is_derived_from_its_members_not_from_an_ordering(mini):
    """§3.2: a stable identifier, so permuting the input rows does not rename a group."""
    rows = write_corpus(mini, FEASIBLE_CORPUS)
    first = planned(mini).groups.set_index("cdr3_canon")["atomic_group_id"].to_dict()
    write_corpus(mini, list(reversed(rows)), donors=False)
    assert planned(mini).groups.set_index("cdr3_canon")["atomic_group_id"].to_dict() == first


# --- the three splits' conditions (§5.1) --------------------------------------------------


def test_internal_epitopes_appear_exactly_in_training(sp):
    """§5.1 [H]: Internal is the seen-epitope split."""
    internal = set(sp.positives.loc[sp.positives["split"] == "internal_test", "epitope_canon"])
    training = set(sp.positives.loc[sp.positives["split"] == "train", "epitope_canon"])
    assert internal and internal <= training


def test_external_epitopes_are_isolated_from_training(mini):
    """§5.1, §5.2 [H]: External forbids exact *and* neighbour epitope exposure. At `k = 2`
    GILGFVFTL and GILGFVFTV are neighbours and may not be put on opposite sides."""
    edit_yaml(mini / "config.yaml",
              lambda d: d["isolation"]["epitope"].update(min_allowed_distance=2))
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "GILGFVFTV"),   # distance 1 from GILGFVFTL
        row("CASSPDRGEQYF", "NLVPMVATV"), row("CASSTTTTTTTTF", "NLVPMVATV"),
    ])
    sp = planned(mini)
    external = set(sp.positives.loc[sp.positives["split"] == "external_test", "epitope_canon"])
    training = set(sp.positives.loc[sp.positives["split"] == "train", "epitope_canon"])
    assert external and not external & training
    # the two neighbouring epitopes share a side, whichever side that is
    neighbours = {"GILGFVFTL", "GILGFVFTV"}
    assert not (external & neighbours) or neighbours <= external
    assert sp.isolation_report["nearest_cross_split_distance"]["epitope"][
        "violating_pairs"] == []


def test_exact_triplet_and_tcr_epitope_are_never_shared_with_training(sp):
    """§5.1 [H]: both are forbidden against Training in Internal and in External."""
    train = sp.positives[sp.positives["split"] == "train"]
    for split in ("internal_test", "external_test"):
        other = sp.positives[sp.positives["split"] == split]
        assert not set(other["entity_id"]) & set(train["entity_id"])
        assert not (set(zip(other["cdr3_canon"], other["epitope_canon"]))
                    & set(zip(train["cdr3_canon"], train["epitope_canon"])))


def test_internal_pmhc_overlap_is_allowed_and_reported(sp):
    """§5.1: pMHC overlap with Training is permitted in Internal and reported on its own."""
    assert sp.isolation_report["internal_pmhc_shared_with_training"] == [("GILGFVFTL", A2)]


def test_external_is_isolated_from_verified_reference_development_exposure(mini):
    """§5.1, §4.8 [H]: against a `verified_complete` model's `train` + `validation`, External
    forbids exact and neighbour exposure of both CDR3beta and epitope. `validation` carries
    the same hard weight as `train` (§3.1)."""
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"), row("CASSTTTTTTTTF", "NLVPMVATV"),
        row("CASSMMMMMMMMF", "LLWNGPMAV"), row("CASSFFFFFFFFF", "LLWNGPMAV"),
    ])
    write_reference(mini,
                    train=[ref_row("CASSYYYYYYYYF", "NLVPMVATV")],
                    validation=[ref_row("CASSMMMMMMMMF", "LLWNGPMAV")],
                    coverage="verified_complete")
    val = validate(mini / "config.yaml", mini / "resources")
    cur = curate(val)
    assert cur.exposure_report["verified_complete_models"] == ["mini_ref"]
    sp = plan_split(val.config, cur)

    external = sp.positives[sp.positives["split"] == "external_test"]
    assert len(external) > 0
    # neither the receptor the model trained on nor the one it validated on may be here,
    # and nor may their epitopes
    assert not set(external["cdr3_canon"]) & {"CASSYYYYYYYYF", "CASSMMMMMMMMF"}
    assert not set(external["epitope_canon"]) & {"NLVPMVATV", "LLWNGPMAV"}
    assert not set(sp.donors.loc[sp.donors["split"] == "external_test", "cdr3_canon"]) \
        & {"CASSYYYYYYYYF", "CASSMMMMMMMMF"}


def test_internal_cdr3_is_isolated_from_verified_reference_development_exposure(mini):
    """§5.1 [H] (Rev 1.5): on the receptor axis Internal is as strict as External - a
    CDR3beta the verified reference developed on may appear in neither test split, so its
    whole Atomic Group is confined to Training."""
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSPDRGEQYF", "GILGFVFTL"), row("CASSYYYYYYYYF", "NLVPMVATV"),
        row("CASSTTTTTTTTF", "NLVPMVATV"), row("CASSMMMMMMMMF", "LLWNGPMAV"),
    ])
    write_reference(mini, train=[ref_row("CASSWWWWWWWWF", "GILGFVFTL")],
                    coverage="verified_complete")
    val = validate(mini / "config.yaml", mini / "resources")
    cur = curate(val)
    assert cur.exposure_report["verified_complete_models"] == ["mini_ref"]
    sp = plan_split(val.config, cur)
    exposed = sp.positives[sp.positives["cdr3_canon"] == "CASSWWWWWWWWF"]
    assert len(exposed) == 1 and exposed["split"].iloc[0] == "train"
    for split in ("internal_test", "external_test"):
        assert "CASSWWWWWWWWF" not in set(
            sp.positives.loc[sp.positives["split"] == split, "cdr3_canon"])


def test_internal_epitopes_may_be_exposed_in_the_reference_development_exposure(mini):
    """§5.1 [H] (Rev 1.5): the peptide axis is asymmetric - Internal keeps an epitope the
    reference trained on, which is what preserves its epitope diversity (§12 L18). Only
    External's epitopes must be unseen."""
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"), row("CASSTTTTTTTTF", "NLVPMVATV"),
    ])
    # the reference developed on GILGFVFTL, through a receptor of its own
    write_reference(mini, train=[ref_row("CASSQEQEQEQEF", "GILGFVFTL")],
                    coverage="verified_complete")
    val = validate(mini / "config.yaml", mini / "resources")
    cur = curate(val)
    sp = plan_split(val.config, cur)
    internal = set(sp.positives.loc[sp.positives["split"] == "internal_test", "epitope_canon"])
    external = set(sp.positives.loc[sp.positives["split"] == "external_test", "epitope_canon"])
    assert internal == {"GILGFVFTL"}        # exposed, and allowed to be
    assert external == {"NLVPMVATV"}        # unexposed, as External requires


def test_a_donor_only_receptor_the_reference_developed_on_stays_out_of_both_test_splits(mini):
    """§5.1 [H] (Rev 1.5): the receptor rule covers donor-only CDR3beta, for Internal as
    well as External - a donor allocated to a split is one of that split's receptors."""
    exposed = DONOR_ROWS[0].split(",")[0]
    write_corpus(mini, FEASIBLE_CORPUS)
    write_reference(mini, train=[ref_row(exposed, "NLVPMVATVK")], test=[NEUTRAL_REFERENCE],
                    coverage="verified_complete")
    val = validate(mini / "config.yaml", mini / "resources")
    cur = curate(val)
    sp = plan_split(val.config, cur)
    donor = sp.donors[sp.donors["cdr3_canon"] == exposed]
    assert len(donor) == 1 and donor["donor_only"].all()
    assert donor["split"].iloc[0] == "train"


@pytest.mark.parametrize("status", ["declared_complete", "partial", "unavailable"])
def test_incomplete_source_still_excludes_known_overlaps(feasible, status):
    write_reference(feasible, train=[ref_row("CASSWWWWWWWWF", "GILGFVFTL", label=0)],
                    coverage=status)
    placed = planned(feasible).positives.set_index("cdr3_canon")
    assert placed.loc["CASSWWWWWWWWF", "split"] == "train"
    write_reference(feasible, train=[ref_row("CASSNNNNNNNNF", "NLVPMVATV", label=0),
                                     ref_row("CASS*F", "GILGFVFTL")], coverage=status)
    assert "N1" in falsified(infeasible(feasible))


def test_reference_history_is_never_a_candidate_of_this_run(feasible):
    """§3.1 [H]: reference model history is a fixed external constraint and a source of PKB
    relations - it is not mixed into this run's own records just because it was supplied."""
    write_reference(feasible, train=[ref_row("CASSIRSSYEQYF", "GILGFVFTL")])
    val = validate(feasible / "config.yaml", feasible / "resources")
    cur = curate(val)
    sp = plan_split(val.config, cur)
    reference = cur.evidence[cur.evidence["role"] == "reference_model"]
    assert len(reference) > 0 and reference["final_positive_eligible"].any()
    assert not set(sp.positives["entity_id"]) & set(reference["entity_id"])
    assert not set(sp.donors["cdr3_canon"]) & set(reference["cdr3_canon"])
    # yet its positives still bind, through the global PKB (§4.5)
    assert cur.pkb.binders_of("GILGFVFTL") & set(reference["cdr3_canon"])


# --- priorities: hard constraints over [P] preferences (§5.3) -----------------------------


def test_minimum_sizes_outrank_the_ratio_target(feasible):
    """§5.3 [H]: `minimum_sizes` is a hard constraint and `target_ratios` a preference, so a
    ratio of zero may not starve a split below its minimum."""
    edit_yaml(feasible / "config.yaml", lambda d: d["split"].update(
        target_ratios={"train": 1.0, "internal_test": 0.0, "external_test": 0.0},
        minimum_sizes={"min_positives_per_split": 1, "min_distinct_epitopes_per_split": None}))
    counts = planned(feasible).positives["split"].value_counts()
    assert all(counts.get(split, 0) >= 1 for split in SPLITS)


def test_the_ratio_target_is_never_a_size_ceiling(mini):
    """§5.4.1 [H]: no infeasibility conclusion may be derived from `target_ratios`. A target
    far below the minimum still yields a split that meets the minimum."""
    edit_yaml(mini / "config.yaml", lambda d: d["split"].update(
        target_ratios={"train": 0.98, "internal_test": 0.01, "external_test": 0.01},
        minimum_sizes={"min_positives_per_split": 2, "min_distinct_epitopes_per_split": None}))
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "GILGFVFTL"), row("CASSTTTTTTTTF", "GILGFVFTL"),
        row("CASSPDRGEQYF", "NLVPMVATV"), row("CASSFFFFFFFFF", "NLVPMVATV"),
    ])
    counts = planned(mini).positives["split"].value_counts()
    assert all(counts.get(split, 0) >= 2 for split in SPLITS)


@pytest.mark.parametrize("ratios", [
    (0.6, 0.2, 0.2), (0.3, 0.3, 0.4), (0.8, 0.1, 0.1), (0.9, 0.1, 0.1), (0.34, 0.33, 0.33),
])
def test_the_ratio_preference_never_decides_feasibility(feasible, ratios):
    """§5.3 [H] (Rev 1.5): changing only `target_ratios` may change which legal split is
    committed, never whether one is found. The regression: a greedy that was forced to keep
    filling External until it reached the target swallowed the only unit Training and
    Internal could have used, and the run came out `split_search_exhausted`."""
    train, internal, external = ratios
    edit_yaml(feasible / "config.yaml", lambda d: d["split"].update(
        target_ratios={"train": train, "internal_test": internal,
                       "external_test": external}))
    counts = planned(feasible).positives["split"].value_counts()
    assert all(counts.get(split, 0) >= 1 for split in SPLITS)


def test_an_oversized_unit_is_not_forced_in_to_reach_the_ratio(mini):
    """§5.3 [H] (Rev 1.5): the placement units here hold 5, 3 and 3 positives, so External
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
    achieved = sp.isolation_report["ratios"]
    assert achieved["target"]["external_test"] == 0.1
    assert achieved["achieved"]["external_test"] == round(3 / 11, 4)


def test_a_contested_unit_is_left_to_internal_when_all_else_is_equal(mini):
    """§5.3 [P] (Rev 1.5): External's eligibility is the strictest, so its scarcity is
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


def test_a_split_closes_its_hard_minimum_instead_of_chasing_a_smaller_ratio(mini):
    """§5.3 [H]: the hard minimum outranks the [P] ratio in the *choice* as well as in the
    stop rule. With a 1% target and a minimum of 3, External passes its target share while
    still short, so ranking by distance to the target alone would pick the smallest unit
    each time and crawl to the minimum - taking more units than it needs and narrowing what
    the remaining splits can still use. It must close the gap in one step instead."""
    edit_yaml(mini / "config.yaml", lambda d: d["split"].update(
        target_ratios={"train": 0.98, "internal_test": 0.01, "external_test": 0.01},
        minimum_sizes={"min_positives_per_split": 3, "min_distinct_epitopes_per_split": None}))
    write_corpus(mini, [
        # one epitope in three groups: the only unit that meets the minimum on its own
        row("CASSWWWWWWWWF", "KLGGALQAK"), row("CASSYYYYYYYYF", "KLGGALQAK"),
        row("CASSTTTTTTTTF", "KLGGALQAK"),
        # and three two-group units, each too small on its own
        row("CASSFFFFFFFFF", "GILGFVFTL"), row("CASSDDDDDDDDF", "GILGFVFTL"),
        row("CASSNNNNNNNNF", "NLVPMVATV"), row("CASSEEEEEEEEF", "NLVPMVATV"),
        row("CASSVVVVVVVVF", "LLWNGPMAV"), row("CASSRRRRRRRRF", "LLWNGPMAV"),
    ])
    sp = planned(mini)
    external = sp.positives[sp.positives["split"] == "external_test"]
    assert len(external) == 3 and set(external["epitope_canon"]) == {"KLGGALQAK"}
    for split in SPLITS:
        assert (sp.positives["split"] == split).sum() >= 3


def test_the_two_minimums_are_judged_in_every_combination(mini):
    """§5.4.1 [H] (Rev 1.5): either minimum alone makes a split's candidate set matter. With
    `min_positives_per_split = 0` and `min_distinct_epitopes_per_split = 1`, an Internal with
    no candidate epitope is still a falsified N2 - the regression reported it as the unproven
    `split_search_exhausted` instead, because N2 only read the positive minimum."""
    edit_yaml(mini / "config.yaml", lambda d: d["split"]["minimum_sizes"].update(
        min_positives_per_split=0, min_distinct_epitopes_per_split=1))
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "NLVPMVATV"),
                        row("CASSYYYYYYYYF", "LLWNGPMAV")])
    error = infeasible(mini)
    assert error.code == PROVEN_INFEASIBLE and "N2" in falsified(error)
    evidence = next(c for c in error.evidence["falsified_conditions"] if c["id"] == "N2")
    assert evidence["evidence"]["candidate_epitopes"] == []


def test_both_minimums_zero_leaves_an_empty_split_unproven(mini):
    """§5.4.1 [H]: the mirror image - with *both* minimums zero a split may legitimately be
    empty, so an empty candidate set falsifies nothing and no proven verdict may be given."""
    edit_yaml(mini / "config.yaml", lambda d: d["split"]["minimum_sizes"].update(
        min_positives_per_split=0, min_distinct_epitopes_per_split=0))
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "NLVPMVATV"),
                        row("CASSYYYYYYYYF", "LLWNGPMAV")])
    sp = planned(mini)
    assert not any(c["falsified"] for c in sp.feasibility["necessary_conditions"])


# --- §5.4.2 recomputation before committing ----------------------------------------------


def test_the_closed_form_criterion_is_recomputed_for_the_committed_split(sp):
    """§5.4.2 [H]: `|D_S \\ Binders(E_p)| >= k_{S,p}` holds for every committed pMHC."""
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
    """§5.4.2 [H]: the criterion is rechecked for every candidate before it is committed, so
    no committed split can fail it - even where donors are scarce."""
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"),
    ], donors=True)
    sp = planned(mini)
    for entry in sp.feasibility["negative_sampling_precheck"]["per_pmhc"]:
        assert entry["satisfied"] and entry["legal_donors"] >= entry["k"]


# --- necessary conditions N1-N6 (§5.4.1) --------------------------------------------------


def test_n1_external_has_no_candidate_epitope(mini):
    """N1: every epitope is exposed in the verified reference Development Exposure, so no
    epitope can carry External at all."""
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"), row("CASSTTTTTTTTF", "NLVPMVATV"),
    ])
    write_reference(mini, train=[ref_row("CASSEEEEEEEEF", "GILGFVFTL"),
                                 ref_row("CASSVVVVVVVVF", "NLVPMVATV"),
                                 ref_row("CASSDDDDDDDDF", "NLVPMVATVK")],
                    coverage="verified_complete")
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
    write_reference(mini, train=[ref_row("CASSYYYYYYYYF", "NLVPMVATV")],
                    coverage="verified_complete")
    error = infeasible(mini)
    assert error.code == PROVEN_INFEASIBLE and "N4" in falsified(error)
    evidence = next(c for c in error.evidence["falsified_conditions"] if c["id"] == "N4")
    demanded = evidence["evidence"]["groups_demanded_by_both"]
    assert demanded and all(d["epitopes"] == ["GILGFVFTL"] for d in demanded)


def test_n5_a_forced_group_starves_the_other_splits(mini):
    """N5: a group the reference history bars from External, whose epitope appears in no
    other group, is forced into Training - and what is left cannot fill the other splits.

    GILGFVFTL has two groups of one positive each, so at most one of them can leave Training
    and Internal can never reach two; NLVPMVATV's group is barred from External and cannot
    serve Internal either, so it is forced into Training.
    """
    edit_yaml(mini / "config.yaml", lambda d: d["split"]["minimum_sizes"].update(
        min_positives_per_split=2))
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"), row("CASSYYYYYYYYF", "NLVPMVATV", hla="HLA-B*07:02"),
        row("CASSTTTTTTTTF", "LLWNGPMAV"), row("CASSTTTTTTTTF", "LLWNGPMAV",
                                               hla="HLA-B*07:02"),
    ], donors=False)
    write_reference(mini, train=[ref_row("CASSYYYYYYYYF", "NLVPMVATV")],
                    coverage="verified_complete")
    error = infeasible(mini)
    assert error.code == PROVEN_INFEASIBLE and "N5" in falsified(error)
    evidence = next(c for c in error.evidence["falsified_conditions"] if c["id"] == "N5")
    forced = evidence["evidence"]["forced_groups"]
    assert [f["epitopes"] for f in forced] == [["NLVPMVATV"]]
    assert forced[0]["forced_into"] == "train"
    assert (forced[0]["internal_positives_with_it_confined_to_training"]
            < forced[0]["min_positives_per_split"])
    for condition in error.evidence["falsified_conditions"]:
        assert condition["evidence"]                      # never an empty justification


def test_a_group_confined_to_training_is_still_its_epitopes_training_anchor(mini):
    """§5.4.1 [H]: N5 must not prove an infeasibility that is not there. A group the
    reference history confines to Training is unusable *by Internal*, but it is exactly what
    keeps its epitope seen in Training, so the epitope's other groups stay free to move.
    Reading "confined to Training" as "gone from the corpus" deducts a second Training
    anchor that no assignment needs and turns a splittable corpus into a proven verdict."""
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "GILGFVFTL"),
                        row("CASSYYYYYYYYF", "NLVPMVATV")])
    write_reference(mini, train=[ref_row("CASSWWWWWWWWF", "GILGFVFTL")],
                    coverage="verified_complete")
    sp = planned(mini)
    placed = sp.positives.set_index("cdr3_canon")["split"].to_dict()
    assert placed["CASSWWWWWWWWF"] == "train"          # the exposed group, confined
    assert placed["CASSLAPGATNEKLFF"] == "internal_test"   # its epitope is still seen
    assert placed["CASSYYYYYYYYF"] == "external_test"
    assert not any(c["falsified"] for c in sp.feasibility["necessary_conditions"])


def test_the_epitope_minimum_is_a_hard_lower_bound_not_a_ratio(mini):
    """§5.3, §5.4.1 [H]: `min_distinct_epitopes_per_split` is a hard minimum, so a tiny
    `target_ratios` share may not stop a split below it - a ratio is never a size ceiling.
    Without this the greedy could satisfy the ratio first and leave the minimum unmet."""
    edit_yaml(mini / "config.yaml", lambda d: d["split"].update(
        target_ratios={"train": 0.98, "internal_test": 0.01, "external_test": 0.01},
        minimum_sizes={"min_positives_per_split": 2, "min_distinct_epitopes_per_split": 2}))
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"), row("CASSTTTTTTTTF", "NLVPMVATV"),
        row("CASSPDRGEQYF", "LLWNGPMAV"), row("CASSFFFFFFFFF", "LLWNGPMAV"),
        row("CASSDDDDDDDDF", "KLGGALQAK"), row("CASSNNNNNNNNF", "KLGGALQAK"),
    ])
    sp = planned(mini)
    for split in SPLITS:
        rows = sp.positives[sp.positives["split"] == split]
        assert len(rows) >= 2
        assert rows["epitope_canon"].nunique() >= 2
    assert sp.isolation_report["split_sizes"]["external_test"]["distinct_epitopes"] >= 2


def test_the_epitope_minimum_can_prove_infeasibility(mini):
    """N1: `min_distinct_epitopes_per_split` is a hard lower bound, so too few candidate
    epitopes for External is a proven verdict - derived from the minimum, never a ratio."""
    edit_yaml(mini / "config.yaml", lambda d: d["split"]["minimum_sizes"].update(
        min_distinct_epitopes_per_split=5))
    write_corpus(mini, FEASIBLE_CORPUS)
    error = infeasible(mini)
    assert error.code == PROVEN_INFEASIBLE and "N1" in falsified(error)
    evidence = next(c for c in error.evidence["falsified_conditions"] if c["id"] == "N1")
    assert evidence["evidence"]["min_distinct_epitopes_per_split"] == 5
    assert len(evidence["evidence"]["candidate_epitopes"]) < 5


def test_n6_an_epitope_without_a_legal_donor(mini):
    """N6: every eligible donor is a known binder of this epitope, so its positives can get
    no negative under any split (§6.4 L3). The multi-target positive is retained by policy
    but is never a donor, which is what leaves the donor pool all binders."""
    edit_yaml(mini / "config.yaml",
              lambda d: d["task"].update(cross_reactivity="retain_and_flag"))
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSLAPGATNEKLFF", "NLVPMVATV"),
        row("CASSWWWWWWWWF", "GILGFVFTL"), row("CASSYYYYYYYYF", "GILGFVFTL"),
        row("CASSTTTTTTTTF", "GILGFVFTL"),
    ], donors=False)
    write_reference(mini, test=[NEUTRAL_REFERENCE])
    error = infeasible(mini)
    assert error.code == PROVEN_INFEASIBLE and "N6" in falsified(error)
    evidence = next(c for c in error.evidence["falsified_conditions"] if c["id"] == "N6")
    empty = evidence["evidence"]["epitopes_without_a_legal_donor"]
    assert [e["epitope"] for e in empty] == ["GILGFVFTL"]
    assert empty[0]["known_binders_excluded"] == empty[0]["eligible_donors"]


def test_every_condition_is_reported_whether_or_not_it_is_falsified(sp):
    """§5.4.1 [H]: all six are implemented and reported separately."""
    conditions = sp.feasibility["necessary_conditions"]
    assert [c["id"] for c in conditions] == ["N1", "N2", "N3", "N4", "N5", "N6"]
    assert not any(c["falsified"] for c in conditions)
    assert all(c["statement"] and isinstance(c["evidence"], dict) for c in conditions)


def test_a_falsified_condition_is_a_proven_verdict(feasible):
    """§5.4.1 [H]: a falsified necessary condition is `split_proven_infeasible`, with the
    condition and its evidence attached."""
    edit_yaml(feasible / "config.yaml", lambda d: d["split"]["minimum_sizes"].update(
        min_positives_per_split=50))
    error = infeasible(feasible)
    assert error.code == PROVEN_INFEASIBLE
    assert error.evidence["guarantee"].startswith("proven")
    assert falsified(error) and error.evidence["necessary_conditions"]


# --- search exhausted, and how it must be worded (§5.4.1, §7.2) ----------------------------


def exhausted(mini):
    """A corpus with no legal split whose infeasibility no necessary condition proves.

    GILGFVFTL sits in two Atomic Groups, so N2 holds, and each epitope does have a legal
    donor somewhere, so N6 holds - but the only receptors available are each other's known
    binders, so whichever way the groups fall some split is left short under §5.4.2.
    """
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"),
    ], donors=False)
    write_reference(mini, test=[NEUTRAL_REFERENCE])
    return infeasible(mini)


def test_search_exhausted_is_not_a_proof(mini):
    """§5.4.1 [H]: no necessary condition was falsified, so the verdict is the unproven one."""
    error = exhausted(mini)
    assert error.code == SEARCH_EXHAUSTED
    assert not any(c["falsified"] for c in error.evidence["necessary_conditions"])
    assert error.evidence["guarantee"].startswith("not proven")


def test_search_exhausted_reports_attempts_scope_stop_reason_and_closest_miss(mini):
    """§5.4.1 [H]: the report must say how many splits were tried, how wide the search was,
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
    """§5.4.1, §7.2 [H]: the wording must not read as a proof of non-existence."""
    evidence = exhausted(mini).evidence
    text = " ".join(str(v) for v in evidence.values()).lower()
    for forbidden in ("no feasible split exists", "proven infeasible", "no legal split exists",
                      "proved infeasible", "impossible"):
        assert forbidden not in text
    assert "not a result about whether a legal split exists" in evidence["summary"]


def test_the_search_stops_when_no_further_candidate_can_be_produced(mini):
    """§5.4.1: duplicate assignments are not retried, so a corpus with few distinct
    candidates stops on the candidate space rather than burning the budget."""
    evidence = exhausted(mini).evidence
    assert evidence["attempts"] < MAX_SPLIT_ATTEMPTS
    assert "no further distinct candidate assignment" in evidence["stop_reason"]
    # and it says whose supply ran out - not that the legal splits were enumerated
    assert "restarts" in evidence["stop_reason"]


@pytest.mark.parametrize("verdict", [PROVEN_INFEASIBLE, SEARCH_EXHAUSTED])
def test_both_verdicts_carry_the_component_diagnostics(mini, verdict):
    """§5.3 [H] (Rev 1.5): the two verdicts differ in guarantee level, not in how locatable
    their evidence is. Both must report the Atomic Group size distribution, the largest
    component with what it holds, and the constraints that could not be satisfied."""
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


def test_nothing_is_relaxed_to_find_a_split(mini):
    """§5.3 [H]: no threshold is widened, no Hard Edge cut, no sequence dropped - the
    infeasible corpus keeps its own thresholds and all of its records."""
    assert exhausted(mini).code == SEARCH_EXHAUSTED
    val = validate(mini / "config.yaml", mini / "resources")
    cur = curate(val)
    assert val.config.isolation.cdr3.min_allowed_distance == 2
    corpus = cur.evidence[cur.evidence["role"] == "user_corpus"]
    assert len(corpus) == 3 and corpus["final_positive_eligible"].sum() == 3


# --- oversized components reported honestly (§5.3) -----------------------------------------


def test_an_oversized_component_is_reported_and_never_broken(mini):
    """§5.3 [H]: report the size distribution, the largest component and what it holds -
    do not widen the threshold, cut the chain or drop sequences."""
    chain = ["CASSLRGNEQFF", "CASSLRGNEQYF", "CASSLRGNEQYYF", "CASSLRGNEQYYYF"]
    write_corpus(mini, [row(seq, "GILGFVFTL") for seq in chain]
                 + [row("CASSWWWWWWWWF", "GILGFVFTL"), row("CASSYYYYYYYYF", "NLVPMVATV")])
    sp = planned(mini)
    groups = sp.isolation_report["atomic_groups"]
    assert groups["largest"]["size"] == len(chain)
    assert groups["largest"]["epitopes"] == ["GILGFVFTL"] and groups["largest"]["hla"] == [A2]
    assert 0 < groups["largest"]["share_of_sequences"] <= 1
    assert sum(int(n) for n in groups["size_distribution"].values()) == groups["count"]
    # every sequence is still there, in one component
    assert set(sp.groups["cdr3_canon"]) >= set(chain)
    assert sp.groups[sp.groups["cdr3_canon"].isin(chain)]["atomic_group_id"].nunique() == 1


# --- isolation_report (§8.2) ----------------------------------------------------------------


def test_the_isolation_report_holds_what_8_2_requires(sp):
    """§8.2: nearest-neighbour distances under the enabled thresholds, locatable violations,
    the Atomic Group size distribution, and the largest component with its epitopes and HLA."""
    report = sp.isolation_report
    assert report["thresholds"] == {"cdr3_min_allowed_distance": 2,
                                    "epitope_min_allowed_distance": 1}
    for kind in ("cdr3", "epitope"):
        section = report["nearest_cross_split_distance"][kind]
        assert section["violating_pairs"] == []
        forbidden = [d for d in section["pairs_at_distance"]
                     if int(d) < section["counted_up_to"]]
        assert forbidden == []
    assert set(report["atomic_groups"]) == {"count", "size_distribution", "largest"}
    assert set(report["split_sizes"]) == set(SPLITS)
    assert all(set(v) == {"positives", "donors", "distinct_epitopes"}
               for v in report["split_sizes"].values())
    # §5.3: source ids are preserved and reported, but are not global Hard Edges in V1
    assert report["source_ids_as_hard_edges"] is False
    assert report["hard_edges"] == ["same canonical CDR3beta", "CDR3beta Levenshtein < 2"]


# --- determinism and the seed (§9) -----------------------------------------------------------


def test_the_same_input_and_seed_give_the_same_split(feasible):
    """§9 [H]: identical inputs, configuration and seed produce an equivalent product."""
    first, second = planned(feasible), planned(feasible)
    assert first.positives.equals(second.positives)
    assert first.donors.equals(second.donors)
    assert first.groups.equals(second.groups)
    assert first.feasibility["search"] == second.feasibility["search"]


def test_permuting_the_input_rows_does_not_change_the_split(mini):
    """§9 [H]: the traversal order is canonical-identity lexicographic, not input order."""
    rows = write_corpus(mini, FEASIBLE_CORPUS)
    first = planned(mini)
    write_corpus(mini, list(reversed(rows)), donors=False)
    second = planned(mini)
    assert first.positives.equals(second.positives)
    assert first.donors.equals(second.donors)
    assert first.groups.equals(second.groups)


def test_a_different_seed_changes_no_hard_conclusion(feasible):
    """§9 [H]: the seed may only decide [P] tie-breaks - never eligibility, never a hard
    constraint, never the feasibility verdict."""
    first = planned(feasible)
    edit_yaml(feasible / "config.yaml", lambda d: d["random"].update(split_seed=7))
    second = planned(feasible)
    assert first.groups.equals(second.groups)
    assert (first.feasibility["necessary_conditions"]
            == second.feasibility["necessary_conditions"])
    assert second.feasibility["status"] == "feasible"
    assert second.feasibility["negative_sampling_precheck"]["satisfied"]
    assert set(first.positives["entity_id"]) == set(second.positives["entity_id"])


def test_a_different_seed_does_not_change_an_infeasible_verdict(mini):
    """§9 [H]: a seed change cannot turn a proven verdict into another conclusion."""
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "NLVPMVATV"),
                        row("CASSYYYYYYYYF", "LLWNGPMAV")])
    first = infeasible(mini)
    edit_yaml(mini / "config.yaml", lambda d: d["random"].update(split_seed=1234))
    second = infeasible(mini)
    assert first.code == second.code == PROVEN_INFEASIBLE
    assert falsified(first) == falsified(second)
