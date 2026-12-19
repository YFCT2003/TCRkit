"""Stage 4 - the independent audit (spec §7.1, §7.2).

Two kinds of test live here. The first checks the audit's own contract: the twelve §7.1 rows
of a run's audit are all present with the independence level the spec gives them, the
module depends on neither production implementation it judges, and it writes nothing. The
second injects a defect into a frozen product and requires the matching check to reject it
and locate it - one injection per check, which is what makes the checks more than
decoration. The acceptance gate over the whole injection catalogue, the determinism gates
and the golden hashes belong to Ticket 08.

Ruling 8 of `.scratch/tcrkit-v1/spec.md`: the checks that rest on shared canonicalisation
(identity, the four exposure states, neighbour relations) also have tests whose expected
values are **written out by hand** from raw inputs, so a common error in the canonicaliser
cannot make the audit agree with the production path by construction. Those are at the
bottom of this file.
"""
import ast
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from conftest import ref_row, row, write_reference
from test_split import NEUTRAL_REFERENCE, write_corpus
from tcrkit.audit import (
    CERTIFIED_PASS,
    CERTIFIED_PASS_WITH_WARNINGS,
    CONFIRMED,
    FAILED,
    NOT_FOUND,
    POSSIBLE,
    UNVERIFIABLE,
    _exposure_states,
    _forbidden_pairs,
    audit,
)
from tcrkit.curation import curate
from tcrkit.negatives import sample_negatives
from tcrkit.run import validate
from tcrkit.split import plan_split

pytestmark = pytest.mark.stage

# The §7.1 table: every check, with the independence level the spec assigns it.
EXPECTED_INDEPENDENCE = {
    "source_lineage": "input_only",
    "eligibility": "shared_impl",
    "boundary_standardisation": "independent_impl",
    "exact_conflicts": "independent_impl",
    "pkb_conflicts": "independent_impl",
    "split_isolation": "shared_impl",
    "near_sequence": "independent_impl",
    "reference_exposure": "independent_impl",
    "tier_correctness": "independent_impl",
    "negative_lineage": "input_only",
    "class_balance": "independent_impl",
    "reproducibility": "input_only",
}

CORPUS = [
    row("CASSLAPGATNEKLFF", "GILGFVFTL", antigen="Influenza"),
    row("CASSWWWWWWWWF", "GILGFVFTL", antigen="Influenza"),
    row("CASSYYYYYYYYF", "NLVPMVATV", antigen="HHV"),
]


@dataclasses.dataclass
class Products:
    """One run's frozen products, as the audit receives them."""

    validation: object
    cur: object
    sp: object
    neg: object

    def audited(self):
        return audit(self.validation.config, self.cur, self.sp, self.neg,
                     self.validation.assets)


def pipeline(mini, corpus=CORPUS, **reference) -> Products:
    write_corpus(mini, corpus)
    write_reference(mini, **(reference or {"test": [NEUTRAL_REFERENCE]}))
    validation = validate(mini / "config.yaml", mini / "resources")
    cur = curate(validation)
    sp = plan_split(validation.config, cur)
    return Products(validation, cur, sp, sample_negatives(validation.config, cur, sp))


@pytest.fixture
def products(mini):
    return pipeline(mini)


def failures(report) -> set[str]:
    return {c.name for c in report.failures}


def violations(report, name: str) -> dict:
    (check,) = [c for c in report.checks if c.name == name]
    return check.evidence["violations"]


# --- the audit's own contract (§7.1) ----------------------------------------------------


def test_every_check_of_the_table_runs_and_a_legal_run_passes(products):
    report = products.audited()
    assert [c.name for c in report.checks] == list(EXPECTED_INDEPENDENCE)
    assert failures(report) == set()
    # the reference source declares `declared_complete`, which §4.8 caps at with_warnings
    assert report.status == CERTIFIED_PASS_WITH_WARNINGS
    assert "reference_source_without_a_verified_complete_history" in {
        w["warning"] for w in report.warnings}


def test_each_check_declares_the_independence_level_the_spec_gives_it(products):
    report = products.audited()
    assert {c.name: c.independence for c in report.checks} == EXPECTED_INDEPENDENCE


def test_the_audit_imports_neither_split_nor_negatives():
    """§7.1 / architecture §5: the production path's splitting and sampling implementations
    are unavailable here at the module dependency level, so no check can be a restatement of
    the implementation it judges."""
    import tcrkit.audit
    source = Path(tcrkit.audit.__file__).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported |= {f"{node.module}.{a.name}" for a in node.names}
    assert not {name for name in imported if name.startswith("tcrkit.")
                and name.split(".")[1] in {"split", "negatives", "distance", "exposure",
                                           "pkb", "curation"}}
    assert "neighbor_pairs(" not in source  # the near-sequence recheck is its own


def test_the_audit_writes_nothing_into_the_products(products):
    """§7.1 [H]: read-only. It verifies and reports; it repairs nothing."""
    before = {name: frame.copy(deep=True) for name, frame in
              (("evidence", products.cur.evidence), ("exposure", products.cur.exposure),
               ("positives", products.sp.positives), ("donors", products.sp.donors),
               ("negatives", products.neg.rows))}
    products.audited()
    for name, frame in before.items():
        after = {"evidence": products.cur.evidence, "exposure": products.cur.exposure,
                 "positives": products.sp.positives, "donors": products.sp.donors,
                 "negatives": products.neg.rows}[name]
        pd.testing.assert_frame_equal(frame, after)


def test_the_near_sequence_check_reports_how_much_it_compared(products):
    """§5.2 [H]: the recheck is complete, and says so in numbers rather than in words."""
    (check,) = [c for c in products.audited().checks if c.name == "near_sequence"]
    cdr3 = check.evidence["sequences_compared"]["cdr3"]
    expected = sum(cdr3[a] * cdr3[b] for a, b in
                   (("train", "internal_test"), ("train", "external_test"),
                    ("internal_test", "external_test")))
    assert check.evidence["pairwise_comparisons"] >= expected
    assert "no sampling" in check.evidence["method"]


def test_a_history_with_test_records_only_claims_no_reference_unseen_guarantee(mini):
    """§4.8 / §5.1: historical `test` is reported, never a hard exclusion, so a reference
    model that supplied `test` records alone leaves the Reference Universe empty - and the
    run is then certified only with a warning, never a plain `certified_pass`."""
    report = pipeline(mini).audited()        # the fixture's reference holds `test` rows only
    assert report.status == CERTIFIED_PASS_WITH_WARNINGS != CERTIFIED_PASS
    assert "no_reference_development_exposure_provided" in {w["warning"]
                                                            for w in report.warnings}


# --- one injected defect per check (§7.1, §7.2) -------------------------------------------


def _with_negatives(products: Products, rows: pd.DataFrame) -> Products:
    return dataclasses.replace(products, neg=dataclasses.replace(products.neg, rows=rows))


def test_a_repeated_negative_triplet_is_rejected(products):
    """§6.4 L4 read off the triplets themselves, not derived from the construction."""
    rows = products.neg.rows.copy()
    rows.loc[1, ["split", "epitope_canon", "hla_canon", "cdr3_canon"]] = \
        list(rows.loc[0, ["split", "epitope_canon", "hla_canon", "cdr3_canon"]])
    report = _with_negatives(products, rows).audited()
    assert "exact_conflicts" in failures(report)
    assert violations(report, "exact_conflicts")["repeated_negative_triplets"]["count"] == 1
    assert report.status == FAILED


def test_a_negative_that_is_a_known_binder_is_rejected(products):
    """§6.4 L3: the PKB is rebuilt from the raw evidence columns, not read from `pkb.py`."""
    rows = products.neg.rows.copy()
    target = products.sp.positives.iloc[0]
    rows.loc[0, ["epitope_canon", "cdr3_canon"]] = [target.epitope_canon, target.cdr3_canon]
    report = _with_negatives(products, rows).audited()
    assert "pkb_conflicts" in failures(report)
    listed = violations(report, "pkb_conflicts")["negatives_contradicting_a_known_binder"]
    assert listed["listed"][0]["cdr3"] == target.cdr3_canon


def test_a_donor_borrowed_from_another_split_is_rejected(products):
    """§6.1 [H]: a donor must come from the receptor's own split."""
    rows = products.neg.rows.copy()
    other = products.sp.donors[products.sp.donors["split"] != rows.loc[0, "split"]]
    rows.loc[0, "cdr3_canon"] = other.iloc[0]["cdr3_canon"]
    report = _with_negatives(products, rows).audited()
    assert "split_isolation" in failures(report)
    assert violations(report, "split_isolation")[
        "negatives_whose_donor_belongs_to_another_split"]["count"] == 1


def test_a_wrong_tier_is_rejected_and_located(products):
    """§6.2 recomputed from the predicate, row by row."""
    rows = products.neg.rows.copy()
    rows.loc[0, ["tier", "tier_name"]] = [1, "cross_mhc_class"]
    report = _with_negatives(products, rows).audited()
    assert "tier_correctness" in failures(report)
    found = violations(report, "tier_correctness")["tiers_that_disagree"]["listed"][0]
    assert found["recorded"] == [1, "cross_mhc_class"] and found["recomputed"][0] != 1


def test_a_positive_listed_twice_in_the_frozen_split_is_rejected(products):
    """§6.6 / §6.4 L6: one negative per positive **row**. A positive listed twice would be
    matched by a single negative and still look 1:1 as a set, while the exported datasets
    would carry two positive rows against one negative - so the rows are counted too."""
    positives = products.sp.positives
    doubled = pd.concat([positives, positives.iloc[[0]]], ignore_index=True)
    report = dataclasses.replace(
        products, sp=dataclasses.replace(products.sp, positives=doubled)).audited()
    assert "class_balance" in failures(report) and report.status == FAILED
    listed = violations(report, "class_balance")["frozen_positives_listed_more_than_once"]
    assert listed["listed"][0]["entity_id"] == positives.iloc[0]["entity_id"]
    assert listed["listed"][0]["times"] == 2
    (check,) = [c for c in report.checks if c.name == "class_balance"]
    counts = check.evidence["per_split"][positives.iloc[0]["split"]]
    assert counts["positive_rows"] != counts["negatives"]


def test_equal_counts_with_different_target_sets_are_rejected(products):
    """§6.4 L6 / §6.6 (ruling 2 of spec.md §2c): the bijection is compared as **sets** against
    the frozen Stage 2 positives, so a run whose four counts agree but whose targets are the
    wrong ones is still rejected - as `failed`, never as an infeasibility."""
    rows = products.neg.rows.copy()
    # one target is used twice and this one by nobody: the per-split counts are untouched
    swapped = rows.loc[0, "target_id"]
    rows.loc[0, "target_id"] = rows.loc[1, "target_id"]
    report = _with_negatives(products, rows).audited()
    assert "class_balance" in failures(report) and report.status == FAILED
    found = violations(report, "class_balance")["targets_that_do_not_match_the_frozen_positives"]
    assert swapped in [item.get("entity_id") for item in found["listed"]]


def test_a_near_neighbour_across_two_splits_is_rejected(products):
    """§5.2 [H]: the complete recheck finds a forbidden pair the production path let through."""
    rows = products.neg.rows.copy()
    train = products.sp.positives[products.sp.positives["split"] == "train"].iloc[0]
    neighbour = train.cdr3_canon[:-2] + "F"          # one deletion away from a Training receptor
    external = rows.index[rows["split"] == "external_test"][0]
    rows.loc[external, "cdr3_canon"] = neighbour
    report = _with_negatives(products, rows).audited()
    assert "near_sequence" in failures(report)
    found = violations(report, "near_sequence")["forbidden_cross_split_pairs"]["listed"][0]
    assert found["kind"] == "cdr3" and found["distance"] < found["min_allowed_distance"]


def test_an_unverifiable_exposure_recorded_as_unexposed_is_rejected(mini):
    """§4.8 [H]: `unverifiable` and `possible_exposure` are never `no_exposure_found`."""
    # this reference record establishes no canonical receptor (§4.2.3 B5), so its receptor
    # dimensions cannot be settled either way
    products = pipeline(mini, test=[ref_row("CATSSTGTGGGETQY", "GILGFVFTL")])
    exposure = products.cur.exposure.copy()
    target = exposure.index[exposure["state"] == UNVERIFIABLE][0]
    exposure.loc[target, "state"] = NOT_FOUND
    tampered = dataclasses.replace(products,
                                   cur=dataclasses.replace(products.cur, exposure=exposure))
    report = tampered.audited()
    assert "reference_exposure" in failures(report)
    found = violations(report, "reference_exposure")[
        "unverifiable_or_possible_recorded_as_no_exposure_found"]
    assert found["count"] == 1 and found["listed"][0]["recomputed"] == UNVERIFIABLE


def test_an_overclaimed_verified_complete_source_is_rejected(mini):
    """§4.8 [H]: a Development Exposure holding an unverifiable record cannot be
    `verified_complete`, and the audit recomputes that from the records."""
    products = pipeline(
        mini,
        # `CATSSTGTGGGETQY` does not read C...F and the source declares no convention, so it
        # has no canonical identity and is unverifiable (§4.2.3 B5).
        train=[ref_row("CATSSTGTGGGETQY", "GILGFVFTL")],
        coverage="verified_complete",
    )
    report = products.audited()
    assert failures(report) == set()          # Stage 1 already degraded it correctly
    assert products.cur.exposure_report["models"]["mini_ref"]["coverage_status"] == "partial"

    overclaimed = {**products.cur.exposure_report, "verified_complete_models": ["mini_ref"]}
    tampered = dataclasses.replace(
        products, cur=dataclasses.replace(products.cur, exposure_report=overclaimed))
    report = tampered.audited()
    assert "reference_exposure" in failures(report)
    assert violations(report, "reference_exposure")[
        "models_claimed_verified_complete_without_grounds"]["listed"] == ["mini_ref"]


def test_a_negative_without_donor_lineage_is_rejected(products):
    """§6.6 [H]: every negative keeps its donor evidence, tier, phase and use count."""
    rows = products.neg.rows.copy()
    rows.loc[0, "donor_evidence_ids"] = ()
    report = _with_negatives(products, rows).audited()
    assert {"negative_lineage", "source_lineage"} & failures(report)
    assert violations(report, "negative_lineage")["rows_with_incomplete_lineage"]["count"] == 1


def test_a_canonical_identity_without_a_named_basis_is_rejected(products):
    """§7.1 Boundary standardisation: no canonical junction without a locatable basis."""
    evidence = products.cur.evidence.copy()
    target = evidence.index[evidence["cdr3_canon"] != ""][0]
    evidence.loc[target, "cdr3_conversion_basis"] = ""
    tampered = dataclasses.replace(products,
                                   cur=dataclasses.replace(products.cur, evidence=evidence))
    report = tampered.audited()
    assert "boundary_standardisation" in failures(report)
    assert violations(report, "boundary_standardisation")[
        "canonical_identities_without_a_named_basis"]["count"] == 1


def test_a_rewritten_sequence_without_a_declaration_is_rejected(products):
    """§4.2.3 B2 [H]: a real residue is never rewritten to reach the C...F format."""
    evidence = products.cur.evidence.copy()
    target = evidence.index[evidence["cdr3_canon"] != ""][0]
    evidence.loc[target, "cdr3_canon"] = "C" + evidence.loc[target, "cdr3_canon"] + "F"
    tampered = dataclasses.replace(products,
                                   cur=dataclasses.replace(products.cur, evidence=evidence))
    assert "boundary_standardisation" in failures(tampered.audited())


def test_a_disclosed_count_that_does_not_match_the_measurement_is_rejected(products):
    """§8.2 [H]: the `data_retention` identity-basis counts are the measured ones."""
    retention = {**products.cur.retention, "cdr3_identity_basis": {"source_declared": 999}}
    tampered = dataclasses.replace(products,
                                   cur=dataclasses.replace(products.cur, retention=retention))
    report = tampered.audited()
    assert "boundary_standardisation" in failures(report)
    assert violations(report, "boundary_standardisation")[
        "disclosed_counts_that_disagree"]["count"] == 1


# --- hand-written expectations (ruling 8) ---------------------------------------------------


def _frame(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["evidence_id", "cdr3_canon", "epitope_canon",
                                       "hla_canon"])


def test_the_four_states_against_hand_written_expectations():
    """§4.8, ruling 8: raw canonical values in, the four states written out by hand.

    The expected values below are read off the §4.8 table by a person, not produced by any
    canonicaliser or by the production exposure index, so a shared mistake in either cannot
    make this test agree.
    """
    candidates = _frame([
        ("c1", "CASSLAPGATNEKLFF", "GILGFVFTL", "HLA-A*02:01"),
        ("c2", "CASSWWWWWWWWF", "NLVPMVATV", "HLA-B*07:02"),
    ])
    reference = _frame([
        # every field comparable and the whole triplet present in the corpus
        ("r1", "CASSLAPGATNEKLFF", "GILGFVFTL", "HLA-A*02:01"),
        # no HLA: the comparable part matches, the dimension needing HLA cannot be settled
        ("r2", "CASSLAPGATNEKLFF", "GILGFVFTL", ""),
        # every field comparable and nothing matches
        ("r3", "CASSKKKKKKKKF", "AAAAAAAAA", "HLA-A*01:01"),
        # no canonical receptor at all
        ("r4", "", "GILGFVFTL", "HLA-A*02:01"),
    ])
    states = _exposure_states(reference, candidates, {"cdr3": 1, "epitope": 1})
    expected = {
        ("r1", "exact_triplet"): CONFIRMED,
        ("r1", "tcr_epitope"): CONFIRMED,
        ("r1", "pmhc"): CONFIRMED,
        ("r1", "cdr3"): CONFIRMED,
        ("r1", "epitope"): CONFIRMED,
        ("r1", "near_cdr3"): CONFIRMED,
        ("r1", "near_epitope"): CONFIRMED,
        ("r2", "exact_triplet"): POSSIBLE,
        ("r2", "tcr_epitope"): CONFIRMED,
        ("r2", "pmhc"): POSSIBLE,
        ("r2", "cdr3"): CONFIRMED,
        ("r2", "epitope"): CONFIRMED,
        ("r2", "near_cdr3"): CONFIRMED,
        ("r2", "near_epitope"): CONFIRMED,
        ("r3", "exact_triplet"): NOT_FOUND,
        ("r3", "tcr_epitope"): NOT_FOUND,
        ("r3", "pmhc"): NOT_FOUND,
        ("r3", "cdr3"): NOT_FOUND,
        ("r3", "epitope"): NOT_FOUND,
        ("r3", "near_cdr3"): NOT_FOUND,
        ("r3", "near_epitope"): NOT_FOUND,
        # only part of what these two need is comparable, and that part matches
        ("r4", "exact_triplet"): POSSIBLE,
        ("r4", "tcr_epitope"): POSSIBLE,
        ("r4", "pmhc"): CONFIRMED,
        ("r4", "cdr3"): UNVERIFIABLE,
        ("r4", "epitope"): CONFIRMED,
        ("r4", "near_cdr3"): UNVERIFIABLE,
        ("r4", "near_epitope"): CONFIRMED,
    }
    assert states == expected


def test_the_near_sequence_recheck_against_hand_written_pairs():
    """§5.2, ruling 8: the forbidden pairs at k = 1, 2 and 3, counted by hand.

    `CASSLF` and `CASSLY` differ by one substitution; `CASSL` is `CASSLF` with the last
    residue deleted; `CAF` needs three edits to reach `CASSLF` (insert S, S, L) and three to
    reach `CASSL` (substitute S for F, insert S and L), and four to reach `CASSLY`. None of
    these numbers comes from the production neighbour index.
    """
    left = {"CASSLF", "CAF"}
    right = {"CASSLF", "CASSLY", "CASSL"}
    near = [("CASSLF", "CASSL"), ("CASSLF", "CASSLF"), ("CASSLF", "CASSLY")]
    assert _forbidden_pairs(left, right, 1) == [("CASSLF", "CASSLF")]
    assert _forbidden_pairs(left, right, 2) == near
    assert _forbidden_pairs(left, right, 3) == near        # distance 3 is not below 3
    assert _forbidden_pairs(left, right, 4) == sorted(
        [*near, ("CAF", "CASSL"), ("CAF", "CASSLF")])
    assert _forbidden_pairs(left, set(), 4) == [] and _forbidden_pairs(set(), right, 4) == []


def test_exact_overlap_is_found_whatever_the_threshold():
    """§5.2 [H]: distance 0 is always checked, independently of k - and it is the identity of
    a sequence with itself, which a pair enumerator never returns."""
    assert _forbidden_pairs({"CASSLF"}, {"CASSLF"}, 1) == [("CASSLF", "CASSLF")]
    assert _forbidden_pairs({"CASSLF"}, {"CASSLF"}, 5) == [("CASSLF", "CASSLF")]


def test_the_boundary_check_against_hand_written_identities():
    """§4.2.3, ruling 8: raw source sequences in, the canonical form each rule allows written
    out by hand - so a canonicaliser that rewrote a residue could not satisfy both sides.

    `CASSLF` declared `anchor_inclusive` stays as it is; `ASSL` declared `anchor_trimmed_cf`
    becomes `CASSLF` and nothing else; `CASSLY` under no declaration still reads itself; and
    a record with no canonical identity may carry no basis, no eligibility and no PKB
    relation.
    """
    from tcrkit.audit import _boundary_standardisation

    def record(evidence_id, source, canon, convention, basis, identity_basis,
               eligible=False, relation=""):
        return {"evidence_id": evidence_id, "source_cdr3b": source, "cdr3_canon": canon,
                "cdr3_boundary_convention": convention, "cdr3_conversion_basis": basis,
                "cdr3_identity_basis": identity_basis, "cdr3_atypical_anchor": "",
                "final_positive_eligible": eligible, "as_donor_eligible": eligible,
                "pkb_relation": relation}

    legal = pd.DataFrame([
        record("a", "CASSLF", "CASSLF", "anchor_inclusive", "declared", "source_declared",
               eligible=True, relation="full"),
        record("b", "ASSL", "CASSLF", "anchor_trimmed_cf", "restored", "source_declared"),
        record("c", "CASSLY", "CASSLY", "undeclared", "", "unresolved"),
        record("d", "CASSLF", "CASSLF", "undeclared", "assumed", "format_assumed"),
    ])
    legal.loc[2, "cdr3_canon"] = ""          # row c establishes no canonical identity

    retention = {"cdr3_identity_basis": {"source_declared": 2, "format_assumed": 1,
                                         "unresolved": 1},
                 "cdr3_atypical_anchor": {},
                 "cdr3_anchor_restored_from_declaration": 1}
    assert _boundary_standardisation(
        SimpleNamespace(evidence=legal, retention=retention)).passed

    # the same records, with the one rewrite §4.2.3 B2 forbids and a B5 record let into the
    # strict task: both must be rejected and located
    broken = legal.copy()
    broken.loc[0, "cdr3_canon"] = "CASSLFF"
    broken.loc[2, ["final_positive_eligible", "pkb_relation"]] = [True, "full"]
    result = _boundary_standardisation(
        SimpleNamespace(evidence=broken, retention=retention))
    assert not result.passed
    assert result.evidence["violations"]["sequences_rewritten_without_a_declaration"]["count"] == 1
    assert result.evidence["violations"]["unresolved_records_in_the_strict_task"]["count"] == 1
    assert result.evidence["violations"]["unresolved_records_with_a_pkb_relation"]["count"] == 1


def test_the_known_binder_index_against_hand_written_relations():
    """§4.5, ruling 8: Full needs a confirmed restriction, Partial is still a known binder.

    The four rows and the three expected relations below are written out here, not taken
    from `pkb.py` or from the `pkb_relation` column it indexes: a reliable positive with a
    confirmed restriction is Full, one whose restriction is missing or unconfirmed is
    Partial, and evidence that is not a reliable positive carries no relation at all.
    """
    from tcrkit.audit import _binders
    evidence = pd.DataFrame([
        ("CASSLAPGATNEKLFF", "GILGFVFTL", True, True),
        ("CASSQDLNTEAFF", "KLGGALQAK", True, False),
        ("CASSWWWWWWWWF", "GILGFVFTL", False, True),
        ("", "GILGFVFTL", True, True),
    ], columns=["cdr3_canon", "epitope_canon", "reliable_positive", "hla_confirmed"])
    binders, reason = _binders(evidence)
    assert binders == {"GILGFVFTL": {"CASSLAPGATNEKLFF"},
                       "KLGGALQAK": {"CASSQDLNTEAFF"}}
    assert reason == {("CASSLAPGATNEKLFF", "GILGFVFTL"): "full",
                      ("CASSQDLNTEAFF", "KLGGALQAK"): "partial"}


def test_eligibility_declares_what_it_does_not_recompute(products):
    """§7.1 [H]: a check may not be read as more independent than it is. `shared_impl` here
    covers the task window, the restriction and the identity basis; the §4.2-§4.6 verdicts
    are read from Stage 1, and the report says so by name."""
    check = {c.name: c for c in products.audited().checks}["eligibility"]
    assert check.independence == EXPECTED_INDEPENDENCE["eligibility"]
    not_recomputed = check.evidence["not_recomputed_here"]
    assert not_recomputed["columns"] == ["final_positive_eligible", "as_donor_eligible",
                                         "multi_target"]
    assert check.evidence["recomputed_here"]
