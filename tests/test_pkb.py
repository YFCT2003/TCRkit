"""Positive Knowledge Base: global, full + partial, artificial negatives kept out
(spec §4.1, §4.5, §6.4 L3, §8.2)."""
import pytest

from conftest import edit_yaml
from tcrkit.curation import curate
from tcrkit.run import validate

pytestmark = pytest.mark.stage


@pytest.fixture
def cur(mini):
    return curate(validate(mini / "config.yaml", mini / "resources"))


def test_binders_are_indexed_by_epitope(cur):
    """§4.5: the query surface is `Binders(E)`, the sole exclusion set of §6.4 L3."""
    assert cur.pkb.binders_of("GILGFVFTL") >= {"CASSLAPGATNEKLFF", "CASSIRSSYEQYF"}
    assert cur.pkb.binders_of("NEVER_SEEN") == frozenset()


def test_task_filtered_positives_still_block_a_negative(cur):
    """§4.5: a reliable positive the task filters removed is still in the PKB, so no
    negative can be generated against it. The 10-mer epitope and the short CDR3beta are
    both outside the task but both known binders."""
    ev = cur.evidence
    off_task = ev[ev["source_cdr3b"].isin(["CASSLGQAYEQYF", "CASSYF"])]
    assert not off_task["final_positive_eligible"].any()
    assert cur.pkb.binders_of("NLVPMVATVK") == frozenset({"CASSLGQAYEQYF"})
    assert "CASSYF" in cur.pkb.binders_of("GILGFVFTL")


def test_partial_relation_without_hla_is_effective(cur):
    """§4.5: a reliable (CDR3beta, Epitope) positive counts even with no HLA at all."""
    assert "CASSQDLNTEAFF" in cur.pkb.binders_of("KLGGALQAK")
    assert cur.pkb.reason[("CASSQDLNTEAFF", "KLGGALQAK")] == "partial"


def test_full_and_partial_are_recorded_separately(cur):
    """§4.5, §8.2: both exclude, but reports must break the reason down separately."""
    assert cur.pkb.reason[("CASSLAPGATNEKLFF", "GILGFVFTL")] == "full"
    assert set(cur.pkb.reason.values()) == {"full", "partial"}
    assert cur.retention["pkb_relations"]["full"] > cur.retention["pkb_relations"]["partial"] > 0


def test_a_positive_without_canonical_identity_gets_no_relation_but_is_counted(cur):
    """§4.5 (Rev 1.4): a reliable positive whose canonical identity could not be established
    is kept and counted, never given a fabricated Full or Partial relation - and never
    indexed under its raw sequence."""
    ev = cur.evidence
    unresolved = ev[ev["reliable_positive"] & (ev["cdr3_canon"] == "")]
    assert len(unresolved) > 0
    assert (unresolved["pkb_relation"] == "").all()
    indexed = {cdr3 for binders in cur.pkb.binders.values() for cdr3 in binders}
    assert indexed.isdisjoint(set(unresolved["source_cdr3b"]))
    assert "" not in indexed

    counted = cur.retention["reliable_positives_without_canonical_identity"]
    assert counted == int(
        (ev["reliable_positive"] & ((ev["cdr3_canon"] == "") | (ev["epitope_canon"] == ""))).sum()
    ) > 0
    # the loss is disclosed as a measured count only; no theoretical bound is estimated (L16d)
    assert isinstance(counted, int)


def test_a_restriction_absent_from_the_pinned_release_is_partial_not_full(cur):
    """§4.4, §4.5: an unconfirmed restriction is "not fully determined", so Partial."""
    assert cur.pkb.reason[("CASSLQRGNEQFF", "GILGFVFTL")] == "partial"


def test_historical_artificial_negatives_never_enter_the_pkb(cur):
    """§4.1.6, §4.5: a reference model's `historical_negative` label is not a non-binding
    conclusion. Its receptor is no binder of that epitope unless other evidence says so."""
    ev = cur.evidence
    historical = ev[(ev["label_meaning"] == "historical_negative")
                    & (ev["source_cdr3b"] == "CAWGGVQGINEQYF")]
    assert len(historical) == 1 and historical["pkb_relation"].iloc[0] == ""
    assert "CAWGGVQGINEQYF" not in cur.pkb.binders_of("KLGGALQAK")


def test_experimental_negatives_never_enter_the_pkb(cur):
    assert "CAWSVGQGNTEAFF" not in cur.pkb.binders_of("KLGGALQAK")


def test_a_reference_historical_positive_enters_the_pkb(cur):
    """§4.5: the PKB is global - reference history is one of its sources."""
    assert cur.pkb.binders_of("GLCTLVAML") == frozenset({"CASSLEGGKAFF"})
    source = cur.evidence.set_index("evidence_id").loc[
        list(cur.pkb.evidence[("CASSLEGGKAFF", "GLCTLVAML")]), "role"]
    assert set(source) == {"reference_model"}


def test_an_entity_with_both_labels_keeps_its_positive_relation(cur):
    """§4.1.6: a model holding the same triplet as positive and as artificial negative does
    not cancel the positive - the artificial label was never evidence of non-binding."""
    ev = cur.evidence
    both = ev[ev["source_cdr3b"] == "CASSLEGGKAFF"]
    assert set(both["label_meaning"]) == {"historical_positive", "historical_negative"}
    assert "CASSLEGGKAFF" in cur.pkb.binders_of("GLCTLVAML")


def test_conflict_isolated_positives_stay_in_the_pkb(cur):
    """§4.1.5: isolation removes the record from the strict task, not its positive relation."""
    ev = cur.evidence
    isolated = ev[ev["conflict_isolated"]]
    assert len(isolated) > 0 and not isolated["final_positive_eligible"].any()
    assert "CASSPDRGEQYF" in cur.pkb.binders_of("NLVPMVATV")


def test_multi_target_positives_stay_in_the_pkb_under_both_policies(mini):
    """§4.7: both cross-reactivity policies keep the reliable positive in the PKB."""
    for policy in ("strict_exclusion", "retain_and_flag"):
        edit_yaml(mini / "config.yaml", lambda d: d["task"].update(cross_reactivity=policy))
        pkb = curate(validate(mini / "config.yaml", mini / "resources")).pkb
        assert "CASSIRSSYEQYF" in pkb.binders_of("GILGFVFTL")
        assert "CASSIRSSYEQYF" in pkb.binders_of("NLVPMVATV")


def test_every_relation_is_traceable_to_its_source_and_evidence_policy(cur):
    """§4.5: each relation can be traced back to the source and the evidence policy."""
    ev = cur.evidence.set_index("evidence_id")
    for pair, evidence_ids in cur.pkb.evidence.items():
        assert evidence_ids
        rows = ev.loc[list(evidence_ids)]
        assert (rows["cdr3_canon"] == pair[0]).all() and (rows["epitope_canon"] == pair[1]).all()
        assert rows["asset_id"].notna().all() and (rows["source"] != "").all()
    traced = ev.loc[list(cur.pkb.evidence[("CASSLAPGATNEKLFF", "GILGFVFTL")])]
    assert set(traced["source"]) == {"mini_corpus"}
    assert set(traced["label_meaning"]) == {"experimental_positive"}


def test_the_index_is_built_from_the_stage1_relation_column(cur):
    """One source of truth: `build_pkb` indexes `pkb_relation` and decides nothing itself."""
    ev = cur.evidence
    expected = set(zip(ev.loc[ev["pkb_relation"] != "", "cdr3_canon"],
                       ev.loc[ev["pkb_relation"] != "", "epitope_canon"]))
    assert set(cur.pkb.reason) == expected
    assert sum(len(c) for c in cur.pkb.binders.values()) == len({p for p in expected})

