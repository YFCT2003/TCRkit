"""Isolation, donor allocation and bounded split search over user CSVs."""

import pytest

from tcrkit import readers
from tcrkit.cleaning import clean_user
from tcrkit.defaults import SPLITS
from tcrkit.reference import build_reference
from tcrkit.split import MAX_SPLIT_ATTEMPTS, Infeasible, SearchExhausted, plan_csv_split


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


def group_ids(plan):
    return plan.donors.set_index("cdr3_canon")["atomic_group_id"]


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
    groups = group_ids(sp)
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
    chain = sp.donors[sp.donors["cdr3_canon"].str.startswith("CASSLRGNEQ")]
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
    donor_only = sp.donors[~sp.donors["cdr3_canon"].isin(sp.positives["cdr3_canon"])]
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
    assert set(sp.positives["cdr3_canon"]) <= set(sp.donors["cdr3_canon"])
    assert group_ids(sp).index.is_unique
    assert sp.positives["cdr3_canon"].map(group_ids(sp)).equals(sp.positives["atomic_group_id"])


def test_the_group_id_is_derived_from_its_members_not_from_an_ordering(mini):
    """A stable identifier, so permuting the input rows does not rename a group."""
    rows = write_corpus(mini, FEASIBLE_CORPUS)
    first = group_ids(planned(mini)).to_dict()
    write_corpus(mini, list(reversed(rows)), donors=False)
    assert group_ids(planned(mini)).to_dict() == first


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


def test_donor_capacity_for_every_placed_target(sp):
    """Check actual allocations independently of the search's feasibility calculation."""
    known = {(row.cdr3_canon, row.epitope_canon) for row in sp.positives.itertuples()}
    for (split, peptide, _), rows in sp.positives.groupby(["split", "epitope_canon", "hla_canon"]):
        pool = set(sp.donors.loc[sp.donors.split == split, "cdr3_canon"])
        assert len({c for c in pool if (c, peptide) not in known}) >= len(rows)


def test_no_donor_for_a_peptide_even_across_splits(mini):
    # No receptor can donate to its sole known peptide.
    write_corpus(mini, [row("CASSWWWWWWWWF", "GILGFVFTL"),
                        row("CASSYYYYYYYYF", "GILGFVFTL"),
                        row("CASSQQQQQQQQF", "GILGFVFTL")], donors=False)
    error = infeasible(mini)
    assert "no eligible negative donor for GILGFVFTL" in str(error)


# Necessary conditions for the three splits


def test_external_has_no_candidate_epitope(mini):
    """Every peptide occurs in the reference training set."""
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"), row("CASSTTTTTTTTF", "NLVPMVATV"),
    ])
    write_reference(mini, train=[row("CASSEEEEEEEEF", "GILGFVFTL"),
                                 row("CASSVVVVVVVVF", "NLVPMVATV"),
                                 row("CASSDDDDDDDDF", "NLVPMVATVK")])
    error = infeasible(mini)
    assert not isinstance(error, SearchExhausted)
    assert "no eligible external_test epitope" in str(error)


def test_internal_has_no_candidate_epitope(mini):
    """No epitope has separate groups for training and internal testing."""
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "NLVPMVATV"),
                        row("CASSYYYYYYYYF", "LLWNGPMAV")])
    error = infeasible(mini)
    assert not isinstance(error, SearchExhausted)
    assert "internal_test needs a train epitope" in str(error)


def test_fewer_positives_than_the_minimums_require(mini):
    """Each of the three splits needs at least one positive."""
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "GILGFVFTL")])
    error = infeasible(mini)
    assert not isinstance(error, SearchExhausted)
    assert "need at least 3 eligible positives" in str(error)


def test_one_group_is_demanded_by_two_mutually_exclusive_conditions(mini):
    """The sole external unit would consume every possible internal anchor."""
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"),
    ], donors=False)
    write_reference(mini, train=[row("CASSYYYYYYYYF", "NLVPMVATV")])
    error = infeasible(mini)
    assert not isinstance(error, SearchExhausted)
    assert "too few independent receptor groups" in str(error)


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


def exhausted(mini):
    """A corpus with no legal split whose infeasibility no necessary condition proves.

    Each peptide has a possible donor somewhere, but each split must have
    one positive and contains only its own receptor.
    """
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"),
    ], donors=False)
    return infeasible(mini)


def test_search_exhausted_is_not_a_proof(mini):
    error = exhausted(mini)
    assert isinstance(error, SearchExhausted)
    assert "A valid split may still exist" in str(error)


def test_search_exhausted_reports_closest_donor_shortage(mini):
    message = str(exhausted(mini))
    assert "Closest attempt" in message
    assert "GILGFVFTL" in message and "HLA-A*02:01" in message
    assert "needs 1 negative donor, found 0" in message


def test_duplicate_candidate_assignments_are_not_counted_twice(mini):
    error = exhausted(mini)
    assert 1 <= error.attempts < MAX_SPLIT_ATTEMPTS
    assert f"{error.attempts} distinct" in str(error)


def test_search_failure_does_not_depend_on_input_order(mini):
    first = exhausted(mini)
    write_corpus(mini, list(reversed(FEASIBLE_CORPUS)), donors=False)
    second = infeasible(mini)
    assert isinstance(second, SearchExhausted)
    assert str(first) == str(second)


def test_the_same_input_and_seed_give_the_same_split(feasible):
    """Identical inputs and seed produce an equivalent product."""
    first, second = planned(feasible), planned(feasible)
    assert first.positives.equals(second.positives)
    assert first.donors.equals(second.donors)


def test_permuting_the_input_rows_does_not_change_the_split(mini):
    """The traversal order is canonical-identity lexicographic, not input order."""
    rows = write_corpus(mini, FEASIBLE_CORPUS)
    first = planned(mini)
    write_corpus(mini, list(reversed(rows)), donors=False)
    second = planned(mini)
    assert first.positives.equals(second.positives)
    assert first.donors.equals(second.donors)


def test_reference_never_contributes_donors_or_positives(feasible):
    cdr3 = "CASSIRSSYEQYF"
    write_reference(feasible, [row(cdr3, "GILGFVFTL")])
    plan = planned(feasible)
    assert cdr3 not in set(plan.donors.cdr3_canon) | set(plan.positives.cdr3_canon)
