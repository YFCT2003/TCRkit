"""Spec §11 acceptance scenarios that Stage 1 answers on its own (merge gate).

One test per §11 row reachable from Stage 1. Rows that also depend on later stages assert
their Stage 1 clauses here and say which clause is still to come; the remaining rows (PKB,
Exposure, Distance, Split, Feasibility, Refined AS tier, Assignment, Failure, Audit,
Reproducibility, End-to-end) belong to Tickets 03-08.
"""
import pytest

from conftest import edit_json, edit_yaml
from tcrkit.curation import curate
from tcrkit.run import validate

pytestmark = pytest.mark.acceptance


@pytest.fixture
def ev(mini):
    return curate(validate(mini / "config.yaml", mini / "resources")).evidence


def test_source_adapter(ev):
    """§11 Source adapter: two different schemas; raw values, boundary convention, source
    ids and extra fields all survive."""
    corpus = ev[ev["adapter"] == "generic_table"]
    piste = ev[ev["adapter"] == "piste"]
    assert len(corpus) == 27 and len(piste) == 12
    raw = piste[piste["source_cdr3b"] == "CAWGGVQGINEQYF"].iloc[0]
    assert raw["source_hla"] == "HLA-A02:01"             # raw value, not the completed one
    assert raw["cdr3_boundary_convention"] == "undeclared"
    assert (raw["asset_id"], raw["namespace"], raw["split"]) == ("mini_ref.train", "mini_ref", "train")
    assert raw["source_HLA_sequence"].startswith("YFAMY")  # field no mapping names
    assert not ev["source_note"].eq("").all()              # and the corpus' own extra column


def test_evidence_policy(ev):
    """§11 Evidence policy: source confidence semantics are not mixed; a mirrored import is
    told apart from a possible duplicate; contradicting experimental labels are isolated."""
    assert not [c for c in ev.columns if "confidence" in c or "score" in c]
    mirror = ev[ev["source_cdr3b"] == "CASSLAPGATNEKLFF"]
    assert set(mirror["evidence_cluster_id"]) == {"UP1"}
    assert not mirror["possible_evidence_duplicate"].any()
    possible = ev[ev["source_cdr3b"] == "CASSLVVGNEQFF"]
    assert possible["possible_evidence_duplicate"].all()
    assert set(possible["evidence_cluster_id"]) == {""}
    conflict = ev[(ev["source_cdr3b"] == "CASSPDRGEQYF") & (ev["source_hla"] == "HLA-A*02:01")]
    assert conflict["conflict_isolated"].all()
    assert not conflict["final_positive_eligible"].any()
    assert "full" in set(conflict["pkb_relation"])  # the positive relation still reaches the PKB


def test_cdr3_beta(mini, ev):
    """§11 CDR3beta: an anchor convention is converted when the source declares one and
    never guessed otherwise; internal stops and unresolved residues are excluded. The row's
    last clause - an excluded record still entering the exposure index - is Ticket 04's."""
    corpus = ev[ev["adapter"] == "generic_table"]
    unknown = corpus[corpus["source_cdr3b"] == "CATSSTGTGGGETQY"].iloc[0]
    assert (unknown["cdr3_canon"], unknown["cdr3_reason"]) == ("", "cdr3_boundary_unknown")
    assert unknown["epitope_canon"] and unknown["hla_canon"]  # identity kept for Ticket 04
    assert ev.loc[ev["source_cdr3b"] == "CASS*YEQYF", "cdr3_reason"].iloc[0] == "cdr3_internal_stop"
    assert ev.loc[ev["source_cdr3b"] == "CASSXXXYEQYF", "cdr3_reason"].iloc[0] == "cdr3_unresolved_residue"

    # §4.2.3 B3a: conversion needs the source to declare *which* residues it omitted.
    edit_json(mini / "corpus_manifest.json",
              lambda m: m["corpus"].update(cdr3_boundary_convention="anchor_trimmed_cf"))
    declared = curate(validate(mini / "config.yaml", mini / "resources")).evidence
    declared = declared[declared["adapter"] == "generic_table"]
    converted = declared[declared["source_cdr3b"] == "CATSSTGTGGGETQY"].iloc[0]
    assert converted["cdr3_canon"] == "CCATSSTGTGGGETQYF"
    assert converted["cdr3_identity_basis"] == "source_declared"
    assert "anchor_trimmed_cf" in converted["cdr3_conversion_basis"]

    # B3b: `anchor_trimmed` on its own does not say which residues were omitted, so the same
    # row gets no canonical identity rather than a guessed one (final ruling 1).
    edit_json(mini / "corpus_manifest.json",
              lambda m: m["corpus"].update(cdr3_boundary_convention="anchor_trimmed"))
    vague = curate(validate(mini / "config.yaml", mini / "resources")).evidence
    vague = vague[vague["adapter"] == "generic_table"]   # the same sequence is in PISTE too
    vague = vague[vague["source_cdr3b"] == "CATSSTGTGGGETQY"].iloc[0]
    assert (vague["cdr3_canon"], vague["cdr3_reason"]) == ("", "cdr3_anchor_residues_undeclared")

    # B2: under a declared anchor-inclusive convention an atypical anchor is a real residue.
    edit_json(mini / "corpus_manifest.json",
              lambda m: m["corpus"].update(cdr3_boundary_convention="anchor_inclusive"))
    inclusive = curate(validate(mini / "config.yaml", mini / "resources")).evidence
    atypical = inclusive[inclusive["source_cdr3b"] == "CASSLGQAYEQYV"].iloc[0]
    assert atypical["cdr3_canon"] == "CASSLGQAYEQYV"
    assert atypical["cdr3_atypical_anchor"] == "j_anchor"
    assert atypical["final_positive_eligible"]


def test_cdr3_beta_boundary(mini, ev):
    """§11 "CDR3β 边界 (Rev 1.4)": the B1-B5 table decided row by row, the three identity
    bases kept apart from task eligibility and from the retention of the source record, and
    a reliable positive with no canonical identity counted instead of faked into the PKB."""
    def corpus_row(cur, cdr3):
        rows = cur.evidence
        rows = rows[(rows["adapter"] == "generic_table") & (rows["source_cdr3b"] == cdr3)]
        return rows.iloc[0]

    def recurate(convention):
        edit_json(mini / "corpus_manifest.json",
                  lambda m: m["corpus"].update(cdr3_boundary_convention=convention))
        return curate(validate(mini / "config.yaml", mini / "resources"))

    # B4/B5 - nothing declared: C...F is taken under the named assumption, anything else is
    # not released, and `C...YV` is deliberately among the latter.
    assumed = ev[(ev["adapter"] == "generic_table") & (ev["source_cdr3b"] == "CASSIRSSYEQYF")].iloc[0]
    assert (assumed["cdr3_canon"], assumed["cdr3_identity_basis"]) == (
        "CASSIRSSYEQYF", "format_assumed")
    assert "default_anchor_inclusive_cf" in assumed["cdr3_conversion_basis"]
    undeclared_yv = ev[ev["source_cdr3b"] == "CASSLGQAYEQYV"].iloc[0]
    assert (undeclared_yv["cdr3_canon"], undeclared_yv["cdr3_reason"]) == (
        "", "cdr3_boundary_unknown")
    assert undeclared_yv["cdr3_identity_basis"] == "unresolved"

    # B1/B2 - declared anchor-inclusive: the same `C...YV` now keeps its real residue, is
    # flagged, and is eligible. The declaration is source evidence about the boundary.
    inclusive = recurate("anchor_inclusive")
    declared_yv = corpus_row(inclusive, "CASSLGQAYEQYV")
    assert declared_yv["cdr3_canon"] == "CASSLGQAYEQYV"
    assert (declared_yv["cdr3_identity_basis"], declared_yv["cdr3_atypical_anchor"]) == (
        "source_declared", "j_anchor")
    assert declared_yv["final_positive_eligible"] and declared_yv["as_donor_eligible"]
    assert inclusive.retention["cdr3_atypical_anchor"]["j_anchor"] >= 1

    # B3a/B3b - the two trimmed declarations differ: only the one that says *which* residues
    # were omitted makes restoring them determinate.
    assert corpus_row(recurate("anchor_trimmed_cf"), "ASSLWEKLAKNIQY")["cdr3_canon"] == \
        "CASSLWEKLAKNIQYF"
    vague = corpus_row(recurate("anchor_trimmed"), "ASSLWEKLAKNIQY")
    assert (vague["cdr3_canon"], vague["cdr3_reason"]) == (
        "", "cdr3_anchor_residues_undeclared")

    # the three layers stay separate: every source record is retained whatever its basis
    for cur in (inclusive, recurate("anchor_trimmed")):
        assert len(cur.evidence) == 39
        assert set(cur.retention["cdr3_identity_basis"]) <= {
            "source_declared", "format_assumed", "unresolved"}
        assert sum(cur.retention["cdr3_identity_basis"].values()) == len(cur.evidence)
        # §4.5: no fabricated relation for an identity that could not be established
        assert cur.retention["reliable_positives_without_canonical_identity"] > 0
        assert all(c for binders in cur.pkb.binders.values() for c in binders)


def test_epitope(ev):
    """§11 Epitope: a legal peptide and a modified one stay apart; the task length filter
    does not destroy reliable source evidence."""
    legal = ev[ev["source_epitope"] == "GILGFVFTL"]
    assert (legal["epitope_canon"] == "GILGFVFTL").all()
    modified = ev[ev["source_epitope"] == "GILGpFVFTL"].iloc[0]
    assert (modified["epitope_canon"], modified["epitope_reason"]) == ("", "epitope_mixed_case")
    other_length = ev[ev["source_epitope"] == "NLVPMVATVK"].iloc[0]
    assert other_length["epitope_canon"] == "NLVPMVATVK"
    assert not other_length["final_positive_eligible"]
    assert other_length["as_donor_eligible"] and other_length["pkb_relation"] == "full"


def test_hla(ev):
    """§11 HLA: a syntactically valid allele that does not exist is recognised against the
    small pinned IPD fixture. The donor-resolution clause is Ticket 06's."""
    absent = ev[ev["source_hla"] == "HLA-A*02:999"].iloc[0]
    assert (absent["hla_two_field"], absent["hla_reason"]) == ("", "hla_allele_not_in_release")
    assert ev.loc[ev["source_hla"] == "A*02:01", "hla_two_field"].iloc[0] == "HLA-A*02:01"
    assert ev.loc[ev["source_hla"] == "HLA-A02:01", "hla_two_field"].eq("HLA-A*02:01").all()
    class_ii = ev[ev["source_hla"] == "DQA1*01:02/DQB1*06:02"].iloc[0]
    assert class_ii["mhc_class"] == "II" and class_ii["as_donor_eligible"]


def test_cross_reactivity(mini):
    """§11 Cross-reactivity: both policies change final eligibility by definition; a
    multi-target beta chain is no donor; one epitope under two HLA is not multi-target."""
    eligibility = {}
    for policy in ("strict_exclusion", "retain_and_flag"):
        edit_yaml(mini / "config.yaml", lambda d: d["task"].update(cross_reactivity=policy))
        ev = curate(validate(mini / "config.yaml", mini / "resources")).evidence
        multi = ev[ev["source_cdr3b"] == "CASSIRSSYEQYF"]
        assert multi["multi_target"].all() and not multi["as_donor_eligible"].any()
        eligibility[policy] = multi["final_positive_eligible"].all()
        one_epitope = ev[ev["source_cdr3b"] == "CASSPDRGEQYF"]
        assert not one_epitope["multi_target"].any()
        assert set(one_epitope["source_hla"]) == {"HLA-A*02:01", "HLA-B*07:02"}
    assert eligibility == {"strict_exclusion": False, "retain_and_flag": True}
