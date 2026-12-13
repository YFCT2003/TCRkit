"""Reference history exposure index: the four states, the dimensions, Development Exposure
and the per-source coverage status (spec §3.1, §4.2, §4.8, §8.2)."""
import pytest

from conftest import edit_json, edit_yaml
from tcrkit.curation import curate
from tcrkit.exposure import (
    ALL_DIMENSIONS,
    CONFIRMED,
    DEV_ROLES,
    NOT_FOUND,
    POSSIBLE,
    STATES,
    UNVERIFIABLE,
    exposed_candidates,
)
from tcrkit.io import sha256_file
from tcrkit.run import validate

pytestmark = pytest.mark.stage


def curated(mini):
    return curate(validate(mini / "config.yaml", mini / "resources"))


@pytest.fixture
def cur(mini):
    return curated(mini)


def state(cur, cdr3, dimension, split=None, hla=None):
    """The conclusion drawn for the reference record(s) written with this CDR3beta.

    Several records may share a CDR3beta - the fixture has one with and one without HLA, and
    one triplet carrying both labels - so `hla` narrows it and records that are left must
    agree on their conclusion.
    """
    ev = cur.evidence
    selected = ev["source_cdr3b"] == cdr3
    if hla is not None:
        selected &= ev["source_hla"] == hla
    rows = cur.exposure[cur.exposure["evidence_id"].isin(ev.loc[selected, "evidence_id"])
                        & (cur.exposure["dimension"] == dimension)]
    if split is not None:
        rows = rows[rows["role"] == split]
    assert len(rows) >= 1, f"no row for {cdr3}/{dimension}"
    agreed = set(zip(rows["state"], rows["matched"]))
    assert len(agreed) == 1, f"records written {cdr3} disagree on {dimension}: {agreed}"
    return rows.iloc[0]


# --- the four states (§4.8) -------------------------------------------------------------


def test_every_conclusion_is_one_of_the_four_states(cur):
    assert set(cur.exposure["state"]) <= set(STATES)
    assert set(cur.exposure["dimension"]) == set(ALL_DIMENSIONS)


def test_confirmed_exposure_is_an_exact_match_of_every_required_field(cur):
    """§4.8: the reference model's own training record is also a corpus candidate."""
    row = state(cur, "CASSIRSSYEQYF", "exact_triplet", split="train", hla="HLA-A02:01")
    assert row["state"] == CONFIRMED
    assert row["matched"] == (("CASSIRSSYEQYF", "GILGFVFTL", "HLA-A*02:01"),)


def test_possible_exposure_when_only_the_comparable_part_matches(cur):
    """§4.8: only part of the required fields is comparable and those match.

    The reference record written with no HLA is still compared on everything that does not
    need one: its epitope is a corpus epitope, its receptor is not, so pMHC - whose only
    comparable field matches - is `possible_exposure`.
    """
    rows = _dimensions(cur, "CASSKDRGNEQFF")
    assert rows["pmhc"] == POSSIBLE
    assert rows["epitope"] == CONFIRMED
    assert rows["cdr3"] == NOT_FOUND and rows["tcr_epitope"] == NOT_FOUND
    # the triplet keeps an uncomparable field, so it is not settled either way
    assert rows["exact_triplet"] == UNVERIFIABLE


def _dimensions(cur, cdr3):
    """Every dimension's state for the one reference record written with this CDR3beta."""
    ids = cur.evidence.loc[cur.evidence["source_cdr3b"] == cdr3, "evidence_id"]
    rows = cur.exposure[cur.exposure["evidence_id"].isin(ids)]
    assert len(rows) == len(ALL_DIMENSIONS)
    return rows.set_index("dimension")["state"]


def test_no_exposure_found_only_when_everything_was_comparable(cur):
    """§4.8: a reference record fully canonical and absent from the corpus."""
    row = state(cur, "CASSLEGGKAFF", "cdr3", split="train")
    assert row["state"] == NOT_FOUND and row["matched"] == ()
    found = cur.exposure[cur.exposure["state"] == NOT_FOUND]
    assert (found["matched"].map(len) == 0).all()


def test_unverifiable_when_canonicalisation_failed(cur):
    """§4.2, §4.8: a record kept out of the strict task still enters the exposure index, and
    its conclusion is `unverifiable` - never "not exposed"."""
    row = state(cur, "ASSPDRGEQY", "cdr3")
    assert row["state"] == UNVERIFIABLE
    assert cur.evidence.loc[cur.evidence["source_cdr3b"] == "ASSPDRGEQY",
                            "cdr3_reason"].iloc[0] == "cdr3_boundary_unknown"


def test_unverifiable_and_possible_are_never_counted_as_no_exposure_found(cur):
    """§4.8 core rule, checked on the table and on every count the report derives from it.

    `no_exposure_found` holds only rows that matched nothing with every required field
    comparable, and the report's per-dimension counts reproduce the table exactly, so an
    `unverifiable` or `possible_exposure` row cannot be folded into it anywhere.
    """
    exposure = cur.exposure
    assert (exposure.loc[exposure["state"] == NOT_FOUND, "matched"].map(len) == 0).all()
    # every unverifiable row belongs to a record whose canonicalisation actually failed
    unverifiable = exposure[exposure["state"] == UNVERIFIABLE]
    reasons = cur.evidence.set_index("evidence_id")
    assert (reasons.loc[unverifiable["evidence_id"], ["cdr3_reason", "epitope_reason",
                                                      "hla_reason"]] != "").any(axis=1).all()

    for model, report in cur.exposure_report["models"].items():
        for role, split in report["by_split"].items():
            rows = exposure[(exposure["model"] == model) & (exposure["role"] == role)]
            for dimension, counts in split["dimensions"].items():
                actual = rows[rows["dimension"] == dimension]["state"].value_counts()
                assert counts == {s: int(n) for s, n in sorted(actual.items())}
                assert sum(counts.values()) == split["records"]


# --- the dimensions (§4.8) ---------------------------------------------------------------


def test_near_sequence_uses_the_isolation_threshold_and_spans_exact_overlap(cur):
    """§4.8: `Near Sequence` uses the distance definition and threshold of §5.2 with no
    threshold of its own, so at k_c = 2 a receptor one edit away is confirmed exposure
    while the exact CDR3beta dimension finds nothing."""
    near = state(cur, "CASSPERGEQYF", "near_cdr3", split="train")
    assert near["state"] == CONFIRMED and near["matched"] == ("CASSPDRGEQYF",)
    assert state(cur, "CASSPERGEQYF", "cdr3", split="train")["state"] == NOT_FOUND
    # distance 0 is included, and is found by set intersection, not by neighbor_pairs
    assert state(cur, "CASSIRSSYEQYF", "near_cdr3", split="train")["matched"] == ("CASSIRSSYEQYF",)


def test_a_near_threshold_of_one_is_exact_only(mini):
    """§5.2 boundary semantics: k = 1 forbids distance 0 alone, so the near dimension and
    the exact dimension agree."""
    edit_yaml(mini / "config.yaml", lambda d: d["isolation"]["cdr3"].update(min_allowed_distance=1))
    cur = curated(mini)
    near = cur.exposure[cur.exposure["dimension"] == "near_cdr3"].set_index("evidence_id")
    exact = cur.exposure[cur.exposure["dimension"] == "cdr3"].set_index("evidence_id")
    assert near["state"].to_dict() == exact["state"].to_dict()
    assert state(cur, "CASSPERGEQYF", "near_cdr3", split="train")["state"] == NOT_FOUND


def test_pmhc_and_tcr_epitope_do_not_require_the_other_field(cur):
    """§4.8: pMHC ignores the receptor, TCR-Epitope ignores the restriction."""
    pmhc = state(cur, "CASSPERGEQYF", "pmhc", split="train")
    assert pmhc["state"] == CONFIRMED and pmhc["matched"] == (("NLVPMVATV", "HLA-A*02:01"),)
    assert state(cur, "CASSPERGEQYF", "tcr_epitope", split="train")["state"] == NOT_FOUND


def test_missing_hla_does_not_stop_the_cdr3_and_epitope_dimensions(cur):
    """§4.8: when reference data lacks HLA, CDR3beta and epitope are still determined, and
    only the dimensions that need the restriction fall back to possible or unverifiable."""
    rows = _dimensions(cur, "CASSKDRGNEQFF")
    assert set(rows.index) == set(ALL_DIMENSIONS)
    assert rows["cdr3"] in (CONFIRMED, NOT_FOUND) and rows["epitope"] == CONFIRMED
    assert rows["near_cdr3"] in (CONFIRMED, NOT_FOUND)
    assert {rows["exact_triplet"], rows["pmhc"]} <= {POSSIBLE, UNVERIFIABLE}


def test_matching_is_exact_on_the_exact_dimensions(cur):
    """§4.8 [E]: one canonical identity index, not a multi-layer fuzzy matching system - a
    sequence one edit away matches only through the declared near-sequence rule."""
    assert state(cur, "CASSPERGEQYF", "cdr3", split="train")["state"] == NOT_FOUND
    exact = cur.exposure[cur.exposure["dimension"] == "cdr3"]
    corpus = set(cur.evidence.loc[cur.evidence["role"] == "user_corpus", "cdr3_canon"])
    assert all(key in corpus for matched in exact["matched"] for key in matched)


# --- historical label and role (§3.1, §4.8, §11) -----------------------------------------


def test_the_five_kinds_of_reference_record_are_handled_separately(cur):
    """§11 Exposure: historical positive, negative, both, test-only and missing-field records
    are each given their own conclusion and can each be counted separately."""
    labels = cur.exposure.drop_duplicates("evidence_id").set_index("evidence_id")["historical_label"]
    ev = cur.evidence[cur.evidence["role"] == "reference_model"].set_index("evidence_id")
    kinds = {cdr3: labels[ev.index[ev["source_cdr3b"] == cdr3][0]]
             for cdr3 in ("CASSIRSSYEQYF", "CAWGGVQGINEQYF", "CASSLEGGKAFF")}
    assert kinds == {"CASSIRSSYEQYF": "positive", "CAWGGVQGINEQYF": "negative",
                     "CASSLEGGKAFF": "both"}
    test_only = cur.exposure[cur.exposure["role"] == "test"]
    assert len(test_only) > 0 and set(test_only["role"]) == {"test"}
    missing = state(cur, "ASSPDRGEQY", "cdr3")
    assert missing["state"] == UNVERIFIABLE and missing["entity_id"] == ""


def test_the_original_split_identity_is_kept_and_reported_per_split(cur):
    """§3.1, §4.8: `train` and `validation` are never merged away in the products."""
    assert set(cur.exposure["role"]) == {"train", "validation", "test"}
    by_split = cur.exposure_report["models"]["mini_ref"]["by_split"]
    assert set(by_split) == {"train", "validation", "test"}
    assert by_split["train"]["records"] == 7 and by_split["validation"]["records"] == 3


def test_validation_takes_part_in_the_hard_exclusion_exactly_like_train(cur):
    """§3.1 [H], §5.1: Development Exposure is train + validation, so a receptor a model saw
    only in validation is exposed just as one it saw in training."""
    assert DEV_ROLES == {"train", "validation"}
    row = state(cur, "CASSLRGNEQYF", "near_cdr3", split="validation")
    assert row["state"] == CONFIRMED and row["matched"] == ("CASSLRGNEQFF",)
    dev_near = exposed_candidates(cur.exposure, "near_cdr3")
    assert "CASSLRGNEQFF" in dev_near                       # contributed by validation
    assert "CASSLRGNEQFF" not in exposed_candidates(cur.exposure, "near_cdr3", roles={"train"})


# --- what Stage 2 consumes ---------------------------------------------------------------


def test_a_development_negative_is_exposure_just_like_a_positive(cur):
    """§4.8 [H]: both the positives and the negatives of Development Exposure are data the
    model may have learnt from, so a historically negative record is exposure too - even
    though its label never enters the PKB (§4.1.6)."""
    negative = state(cur, "CAWGGVQGINEQYF", "epitope", split="train")
    assert negative["historical_label"] == "negative"
    assert negative["state"] == CONFIRMED and negative["matched"] == ("KLGGALQAK",)
    assert "KLGGALQAK" in exposed_candidates(cur.exposure, "epitope")
    assert "CAWGGVQGINEQYF" not in cur.pkb.binders_of("KLGGALQAK")


def test_exposed_candidates_returns_the_candidate_keys_for_stage2(cur):
    """The reference-side four-state summary cannot be inverted on its own, so each row
    keeps the candidate keys it matched (Ticket 05's input)."""
    assert exposed_candidates(cur.exposure, "cdr3") >= {"CASSIRSSYEQYF"}
    assert exposed_candidates(cur.exposure, "epitope") >= {"GILGFVFTL", "KLGGALQAK"}
    assert ("CASSIRSSYEQYF", "GILGFVFTL", "HLA-A*02:01") in exposed_candidates(
        cur.exposure, "exact_triplet")
    assert exposed_candidates(cur.exposure, "cdr3", models={"nobody"}) == set()
    with pytest.raises(ValueError, match="unknown exposure dimension"):
        exposed_candidates(cur.exposure, "near_hla")


def test_test_split_exposure_is_reported_but_not_part_of_development_exposure(cur):
    """§4.8, §12 L7: historical `test` overlap is reported and constrains nothing."""
    assert "test" not in DEV_ROLES
    test_rows = cur.exposure[cur.exposure["role"] == "test"]
    assert set(test_rows["dimension"]) == set(ALL_DIMENSIONS)   # reported on every dimension
    # this model's test records hold no corpus candidate, so they contribute nothing at all
    assert exposed_candidates(cur.exposure, "epitope", roles={"test"}) == set()
    assert cur.exposure_report["models"]["mini_ref"]["development_exposure"] == {
        "splits": ["train", "validation"], "records": 10, "unverifiable_records": 2}


# --- coverage status (§4.8) ---------------------------------------------------------------


def test_coverage_reports_every_source_with_its_unverifiable_count(cur):
    """§4.8, §8.2: parsed records, normalisation rates and `unverifiable` counts per source,
    broken down by original split."""
    coverage = cur.coverage.set_index("role")
    assert list(coverage.index) == ["test", "train", "validation"]
    assert coverage.loc["train", "records"] == 7
    # the anchor-trimmed record and the one with no HLA at all
    assert coverage.loc["train", "unverifiable_records"] == 2
    assert coverage.loc["test", "unverifiable_records"] == 2
    assert coverage.loc["validation", "unverifiable_records"] == 0
    rates = cur.exposure_report["models"]["mini_ref"]["by_split"]["train"]["normalisation"]
    assert rates["cdr3_rate"] == round(6 / 7, 4) and rates["epitope_rate"] == 1.0


def test_a_declared_complete_source_is_never_treated_as_verified_complete(cur):
    """§4.8, ruling 3: PISTE-style sources declare `declared_complete`, so the strict
    Reference-Unseen guarantee may not rest on them."""
    model = cur.exposure_report["models"]["mini_ref"]
    assert model["declared_coverage_status"] == "declared_complete"
    assert model["coverage_status"] == "declared_complete"
    assert cur.exposure_report["verified_complete_models"] == []


def test_an_unverifiable_development_record_forbids_verified_complete(mini):
    """§4.8 [H]: one `unverifiable` record in train + validation degrades the model to
    `partial`, with a locatable reason. The cross-source writing convention of §4.2 is
    exactly this case: the reference writes the trimmed form of a corpus candidate, so the
    model cannot reach `verified_complete`."""
    edit_json(mini / "reference_manifest.json",
              lambda m: m["reference_model"].update(coverage_status="verified_complete"))
    cur = curated(mini)
    model = cur.exposure_report["models"]["mini_ref"]
    assert model["declared_coverage_status"] == "verified_complete"
    assert model["coverage_status"] == "partial"
    assert "unverifiable" in model["degradation_reason"]
    assert cur.exposure_report["degraded_sources"] == {"mini_ref": model["degradation_reason"]}
    assert cur.exposure_report["verified_complete_models"] == []
    reasons = model["by_split"]["train"]["unverifiable_reasons"]
    assert reasons == {"cdr3_boundary_unknown": 1, "hla_missing": 1}


def test_unverifiable_records_in_test_alone_do_not_change_the_coverage_status(mini):
    """§4.8 [H]: the strict guarantee does not rest on `test`, so its `unverifiable` records
    are reported and change nothing."""
    train = mini / "ref_train.csv"
    unverifiable_rows = ("ASSPDRGEQY,", "CASSKDRGNEQFF,")  # no convention declared; no HLA
    kept = [line for line in train.read_text(encoding="utf-8").strip("\n").split("\n")
            if not line.startswith(unverifiable_rows)]
    train.write_text("\n".join(kept) + "\n", encoding="utf-8", newline="\n")
    edit_json(mini / "reference_manifest.json", lambda m: (
        m["reference_model"].update(coverage_status="verified_complete"),
        m["inputs"][0].update(sha256=sha256_file(train),
                             expected_counts={"row_count": 5, "accepted_count": 5,
                                              "label_counts": {"0": 2, "1": 3}}),
    ))
    cur = curated(mini)
    coverage = cur.coverage.set_index("role")
    assert coverage.loc["train", "unverifiable_records"] == 0
    assert coverage.loc["test", "unverifiable_records"] == 2
    model = cur.exposure_report["models"]["mini_ref"]
    assert model["coverage_status"] == "verified_complete"
    assert model["degradation_reason"] == ""
    assert cur.exposure_report["verified_complete_models"] == ["mini_ref"]


def test_the_report_holds_the_four_state_matrix_per_model_and_split(cur):
    """§8.2 exposure_report: the matrix, the coverage status, the `unverifiable` counts with
    their reason distribution, and the degraded sources."""
    report = cur.exposure_report
    assert report["states"] == list(STATES)
    assert set(report["dimensions"]) == set(ALL_DIMENSIONS)
    train = report["models"]["mini_ref"]["by_split"]["train"]
    assert set(train["dimensions"]) == set(ALL_DIMENSIONS)
    assert sum(train["dimensions"]["cdr3"].values()) == train["records"]
    assert train["unverifiable_reasons"] == {"cdr3_boundary_unknown": 1, "hla_missing": 1}
    assert train["historical_label"] == {"both": 2, "negative": 1, "positive": 4}


def test_the_report_discloses_what_each_source_identity_rests_on(cur):
    """§4.8, §8.2 (Rev 1.4): per source, the three-state `cdr3_identity_basis` distribution,
    the atypical-anchor count and the compatibility assumption its verdicts depend on."""
    report = cur.exposure_report
    train = report["models"]["mini_ref"]["by_split"]["train"]
    # PISTE declares no convention, so its canonical identities are format_assumed and the
    # rest could not be resolved. Nothing here is source_declared.
    assert train["declared_cdr3_boundary_conventions"] == ["undeclared"]
    assert train["cdr3_identity_basis"] == {"format_assumed": 6, "unresolved": 1}
    assert sum(train["cdr3_identity_basis"].values()) == train["records"]
    assert train["cdr3_atypical_anchor"] == 0
    assert report["compatibility_assumptions"] == {
        "format_assumed": "default_anchor_inclusive_cf"
    }


def test_a_declared_source_identity_is_told_apart_from_an_assumed_one(mini):
    """§4.2.2: the same sequences, now with a traceable source declaration behind them, are
    `source_declared` rather than resting on the default compatibility assumption."""
    edit_json(mini / "reference_manifest.json",
              lambda m: m["reference_model"].update(cdr3_boundary_convention="anchor_inclusive"))
    train = curated(mini).exposure_report["models"]["mini_ref"]["by_split"]["train"]
    assert train["declared_cdr3_boundary_conventions"] == ["anchor_inclusive"]
    # under the declaration the one unresolved record is kept verbatim as an atypical anchor
    assert train["cdr3_identity_basis"] == {"source_declared": 7}
    assert train["cdr3_atypical_anchor"] == 1


def test_identity_basis_does_not_change_the_four_state_verdict(mini):
    """§4.8 (Rev 1.4): the four states describe whether identities matched, not how reliable
    the identity basis is. A corpus candidate and a reference record that canonicalise to the
    same junction are `confirmed_exposure` whether that rests on a declaration or on the
    default assumption - the dependence is disclosed per source, not re-encoded per record."""
    assumed = state(curated(mini), "CASSIRSSYEQYF", "cdr3", split="train")
    edit_json(mini / "reference_manifest.json",
              lambda m: m["reference_model"].update(cdr3_boundary_convention="anchor_inclusive"))
    declared = state(curated(mini), "CASSIRSSYEQYF", "cdr3", split="train")
    assert assumed["state"] == declared["state"] == CONFIRMED
    assert assumed["matched"] == declared["matched"]


# --- determinism (§9) ---------------------------------------------------------------------


def test_the_exposure_table_does_not_depend_on_input_row_order(mini):
    """§9: permuting the corpus rows changes neither the states nor the matched keys."""
    before = curated(mini).exposure
    csv = mini / "corpus.csv"
    head, *body = csv.read_text(encoding="utf-8").strip("\n").split("\n")
    csv.write_text("\n".join([head, *reversed(body)]) + "\n", encoding="utf-8", newline="\n")
    edit_json(mini / "corpus_manifest.json",
              lambda m: m["inputs"][0].update(sha256=sha256_file(csv)))
    after = curated(mini).exposure
    assert before.equals(after)
