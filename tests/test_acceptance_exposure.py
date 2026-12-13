"""Spec §11 acceptance rows that the PKB and the exposure index answer (merge gate).

One test per §11 row: PKB, Exposure and Development Exposure. The clauses of those rows that
depend on later stages (a PKB relation actually blocking a generated negative, External
isolation using the exposure index) assert what Stage 1 can show and name the ticket that
closes them.
"""
import pytest

from conftest import edit_json
from tcrkit.curation import curate
from tcrkit.exposure import CONFIRMED, DEV_ROLES, NOT_FOUND, POSSIBLE, UNVERIFIABLE, exposed_candidates
from tcrkit.run import validate

pytestmark = pytest.mark.acceptance


@pytest.fixture
def cur(mini):
    return curate(validate(mini / "config.yaml", mini / "resources"))


def test_pkb(cur):
    """§11 PKB: a filtered-out reliable positive still blocks a negative; a partial positive
    with no HLA is still effective; full and partial exclusion reasons are recorded apart.
    Ticket 06 consumes `Binders(E)` as the L3 exclusion set."""
    pkb = cur.pkb
    ev = cur.evidence
    filtered = ev[ev["source_cdr3b"].isin(["CASSLGQAYEQYF", "CASSYF"])]
    assert not filtered["final_positive_eligible"].any()         # kept out of the strict task
    assert "CASSLGQAYEQYF" in pkb.binders_of("NLVPMVATVK")       # yet a known binder
    assert "CASSYF" in pkb.binders_of("GILGFVFTL")
    assert pkb.reason[("CASSQDLNTEAFF", "KLGGALQAK")] == "partial"   # no HLA at all
    assert pkb.reason[("CASSLAPGATNEKLFF", "GILGFVFTL")] == "full"
    assert cur.retention["pkb_relations"] == {"full": 19, "partial": 4}
    # artificial negatives are no evidence of non-binding and never enter the PKB (§4.1.6)
    assert "CAWGGVQGINEQYF" not in pkb.binders_of("KLGGALQAK")
    # §4.5 (Rev 1.4): a reliable positive with no canonical identity is counted, not faked
    assert cur.retention["reliable_positives_without_canonical_identity"] > 0
    assert all(cdr3 for binders in pkb.binders.values() for cdr3 in binders)


def test_exposure(cur):
    """§11 Exposure: the four states; historical positive, negative, both, test-only and
    missing-field records each handled separately; `unverifiable` is never counted as
    `no_exposure_found`; an anchor-trimmed reference source does not hide a real exposure."""
    exposure = cur.exposure
    assert set(exposure["state"]) == {CONFIRMED, POSSIBLE, NOT_FOUND, UNVERIFIABLE}

    by_label = exposure.drop_duplicates("evidence_id")["historical_label"].value_counts()
    assert set(by_label.index) == {"positive", "negative", "both"}
    assert set(exposure.loc[exposure["role"] == "test", "state"]) == {UNVERIFIABLE, NOT_FOUND}

    # no row that matched nothing-but-could-not-be-compared is reported as not exposed
    assert (exposure.loc[exposure["state"] == NOT_FOUND, "matched"].map(len) == 0).all()
    unverifiable = exposure[exposure["state"] == UNVERIFIABLE]
    assert len(unverifiable) > 0 and not (unverifiable["state"] == NOT_FOUND).any()

    # §4.2/§4.8: the reference writes `ASSPDRGEQY`, the anchor-trimmed form of the corpus
    # candidate `CASSPDRGEQYF`. With no declared convention it cannot be converted, so the
    # exposure is not claimed as absent - it is unverifiable, and that forbids
    # verified_complete (asserted in test_development_exposure).
    trimmed = cur.evidence.loc[cur.evidence["source_cdr3b"] == "ASSPDRGEQY", "evidence_id"]
    rows = exposure[exposure["evidence_id"].isin(trimmed)].set_index("dimension")["state"]
    assert rows["cdr3"] == UNVERIFIABLE and rows["near_cdr3"] == UNVERIFIABLE
    # the dimensions that do not need the receptor are still computed, and the ones that do
    # report what is actually known - possible or unverifiable, never no_exposure_found
    assert rows["epitope"] == CONFIRMED and rows["pmhc"] == CONFIRMED
    assert rows["exact_triplet"] == POSSIBLE and rows["tcr_epitope"] == POSSIBLE
    assert NOT_FOUND not in set(rows)


def test_development_exposure(mini):
    """§11 Development Exposure: a `validation` record takes part in the exact and near
    exclusion exactly like a `train` one; the original split identity survives and can be
    counted separately; an `unverifiable` record in train/validation forbids
    `verified_complete`, while one in `test` alone does not. Ticket 05 applies the exclusion
    to External, Ticket 07 caps the terminal status."""
    edit_json(mini / "reference_manifest.json",
              lambda m: m["reference_model"].update(coverage_status="verified_complete"))
    cur = curate(validate(mini / "config.yaml", mini / "resources"))

    assert DEV_ROLES == {"train", "validation"}
    report = cur.exposure_report["models"]["mini_ref"]
    assert set(report["by_split"]) == {"train", "validation", "test"}
    assert report["development_exposure"]["splits"] == ["train", "validation"]

    # validation contributes a near-sequence exposure on the same footing as train
    dev = exposed_candidates(cur.exposure, "near_cdr3")
    from_train_only = exposed_candidates(cur.exposure, "near_cdr3", roles={"train"})
    assert "CASSLRGNEQFF" in dev and "CASSLRGNEQFF" not in from_train_only
    assert "CASSPDRGEQYF" in from_train_only

    # one unverifiable Development Exposure record is enough to forbid verified_complete
    assert report["development_exposure"]["unverifiable_records"] == 2
    assert report["coverage_status"] == "partial"
    assert "verified_complete" in report["degradation_reason"]
    assert cur.exposure_report["verified_complete_models"] == []
    # the test split holds two unverifiable records and is reported, not charged
    assert report["by_split"]["test"]["unverifiable_records"] == 2
