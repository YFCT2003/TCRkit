"""The Run Bundle: exports, reports, certificate, manifest and the four terminal states
(spec §1, §7.2, §8).

The scientific conclusions are tested where they are computed; what is tested here is what a
run leaves on disk - exactly three CSVs with the fixed columns, one sectioned production
report, an audit report and a certificate that bounds its own scope, a manifest that ties
every file to a checksum, and the rule that an uncertified run keeps its products and says
so without ever looking like a publishable one.
"""
import dataclasses
import json

import yaml

import pandas as pd
import pytest

from conftest import edit_yaml, ref_row, row, write_reference
from test_audit import CORPUS
from test_split import NEUTRAL_REFERENCE, write_corpus
from tcrkit.io import InputError, sha256_file
from tcrkit.report import CSV_COLUMNS, CSV_DTYPES, LIMITATIONS
from tcrkit import run as run_module
from tcrkit.run import audit_run, run

pytestmark = pytest.mark.stage

SPLITS = ("train", "internal_test", "external_test")


def built(mini, corpus=CORPUS, out="runs", **reference):
    write_corpus(mini, corpus)
    write_reference(mini, **(reference or {"test": [NEUTRAL_REFERENCE]}))
    return run(mini / "config.yaml", mini.parent / out, mini / "resources")


@pytest.fixture
def bundle(mini):
    result = built(mini)
    assert result.status == "certified_pass_with_warnings", result.message
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksums(root):
    return {p.relative_to(root).as_posix(): sha256_file(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


# --- the three datasets (§1, §1.1) ----------------------------------------------------


def test_exactly_three_csv_files_are_exported(bundle):
    """§1 [H]: no `validation.csv` and no cross-validation fold file of any kind."""
    datasets = bundle.path / "datasets"
    assert sorted(p.name for p in datasets.glob("*.csv")) == [
        "external_test.csv", "internal_test.csv", "train.csv"]
    assert sorted(p.name for p in datasets.iterdir()) == [
        "external_test.csv", "internal_test.csv", "metadata.parquet", "train.csv"]
    assert not list(bundle.path.rglob("*fold*")) and not list(bundle.path.rglob("validation*"))


def test_the_first_four_columns_are_fixed_and_each_split_is_one_to_one(bundle):
    """§1.1 [H] the column contract, §6.6 [H] the 1:1 ratio, read off the exported file."""
    for split in SPLITS:
        table = pd.read_csv(bundle.path / "datasets" / f"{split}.csv")
        assert list(table.columns)[:4] == ["Epitope", "HLA", "CDR3beta", "Label"]
        assert list(table.columns) == list(CSV_COLUMNS)
        assert int((table["Label"] == 1).sum()) == int((table["Label"] == 0).sum()) > 0
        assert table["example_id"].is_unique


def test_the_metadata_sidecar_carries_the_identities_and_the_negative_lineage(bundle):
    """§8.2 [H]: `example_id`, `entity_id`, `atomic_group_id`, the label source and the
    negative lineage, with `atomic_group_id` the one Stage 2 assigned."""
    metadata = pd.read_parquet(bundle.path / "datasets" / "metadata.parquet")
    groups = pd.read_parquet(bundle.path / "stage2" / "atomic_groups.parquet")
    group_of = dict(zip(groups["cdr3_canon"], groups["atomic_group_id"]))
    assert {"example_id", "entity_id", "atomic_group_id", "label_source"} <= set(metadata.columns)
    for r in metadata.itertuples():
        assert r.atomic_group_id == group_of[r.CDR3beta]
    positives, negatives = metadata[metadata["Label"] == 1], metadata[metadata["Label"] == 0]
    assert set(negatives["label_source"]) == {"as_generated_presumed_negative"}
    assert negatives["target_id"].ne("").all() and negatives["tier"].notna().all()
    assert positives["target_id"].eq("").all() and positives["tier"].isna().all()
    assert positives["label_source"].str.contains("experimental_positive").all()

    for split in SPLITS:
        csv = pd.read_csv(bundle.path / "datasets" / f"{split}.csv")
        rows = metadata[metadata["split"] == split]
        assert set(csv["example_id"]) == set(rows["example_id"])


def test_the_atomic_group_of_every_training_row_is_exported(bundle):
    """§12 L14: `train.csv` keeps neighbours inside it by design, so the group id downstream
    needs for a grouped k-fold must travel with every row."""
    metadata = pd.read_parquet(bundle.path / "datasets" / "metadata.parquet")
    train = metadata[metadata["split"] == "train"]
    assert len(train) and train["atomic_group_id"].ne("").all()


# --- the production report (§8.1, §8.2) -------------------------------------------------


def test_one_production_report_holds_all_six_sections(bundle):
    """§8.1 [E] merges the seven illustrative files into one; §8.2 [H] keeps the content."""
    assert sorted(p.name for p in (bundle.path / "reports").iterdir()) == [
        "audit_report.json", "certificate.json", "report.json"]
    report = read(bundle.path / "reports" / "report.json")
    for section in ("data_retention", "split_composition", "datasets_metadata",
                    "exposure_report", "isolation_report", "negative_sampling"):
        assert isinstance(report[section], dict) and report[section]
    assert report["certified"] is True and report["status"] == bundle.status


def test_the_achieved_split_ratios_are_transcribed_not_recomputed(bundle):
    """§8.2 (Rev 1.5): the [P] preference is disclosed quantitatively, and Stage 2's own
    measurement is the one disclosed."""
    report = read(bundle.path / "reports" / "report.json")
    stage2 = read(bundle.path / "stage2" / "isolation_report.json")
    ratios = report["split_composition"]["ratios"]
    assert ratios["target"] == stage2["ratios"]["target"]
    assert ratios["achieved"] == stage2["ratios"]["achieved"]
    assert "not recomputed" in ratios["source"]


def test_internal_epitopes_disclose_their_per_model_reference_exposure(bundle):
    """§8.2 / §12 L18: Internal's peptide axis is not reference-unseen, so each epitope's
    status is disclosed per reference model instead of being summarised away."""
    composition = read(bundle.path / "reports" / "report.json")["split_composition"]
    disclosure = composition["internal_epitope_reference_development_exposure"]
    internal = pd.read_csv(bundle.path / "datasets" / "internal_test.csv")
    assert set(disclosure["states"]) == set(internal["Epitope"])
    for states in disclosure["states"].values():
        assert set(states) == {"mini_ref"}
    assert disclosure["models"]["mini_ref"]["coverage_status"] == "declared_complete"


# --- the certificate (§4.8, §7.0, §7.2, §12) ---------------------------------------------


def test_the_certificate_bounds_its_scope(bundle):
    """§7.2 [H]: Reference Universe with per-source coverage, isolation thresholds and the
    distance definition, resource versions, Evidence Policies, cross-reactivity, AS policy
    and preferences, seeds and software version."""
    scope = read(bundle.path / "reports" / "certificate.json")["scope"]
    assert set(scope) == {"reference_universe", "isolation", "resources", "evidence_policies",
                          "cross_reactivity", "as_policy", "task", "random", "software",
                          "resolved_config"}
    assert scope["isolation"]["cdr3_min_allowed_distance"] == 2
    assert "Levenshtein" in scope["isolation"]["distance"]
    assert scope["resources"]["ipd_imgt_hla_release"] == "3.66.0"
    assert scope["random"] == {"split_seed": 42, "sampling_seed": 42, **scope["random"]}
    assert scope["as_policy"]["negatives_per_positive"] == 1
    assert scope["evidence_policies"]["mini_corpus"]["label_semantics"]
    assert scope["software"]["name"] == "tcrkit"


def test_the_certificate_lists_every_known_limitation(bundle):
    """§7.2 [H] / §12 [H]: L1-L19, L18's single axis and L19's tier reading included."""
    certificate = read(bundle.path / "reports" / "certificate.json")
    limitations = certificate["known_limitations"]
    assert list(limitations) == [f"L{n}" for n in range(1, 20)]
    assert limitations == dict(LIMITATIONS)
    assert "receptor axis" in limitations["L18"]
    assert "must not be claimed to reflect the full §6.2 judgement" in limitations["L19"]
    assert "GroupKFold" in limitations["L14"]


def test_the_certificate_makes_no_absolute_claim(bundle):
    """§7.2 [H]: no `leakage-free` and no `all true negatives`; what certification does and
    does not mean is stated instead."""
    certificate = read(bundle.path / "reports" / "certificate.json")
    text = json.dumps(certificate).lower()
    assert "leakage-free" not in text and "leakage free" not in text
    assert "all true negatives" not in text
    assert "passed independent" in certificate["certification_means"]
    assert any("statistical bias" in s for s in certificate["certification_does_not_mean"])
    assert any("presumed negative" in s.lower()
               for s in certificate["certification_does_not_mean"])


def test_a_source_without_a_verified_history_gets_no_reference_unseen_claim(bundle):
    """§4.8 [H]: for a `declared_complete` source the certificate claims no guarantee and
    reports the observed conclusions, and the run is capped at with_warnings (§7.2)."""
    certificate = read(bundle.path / "reports" / "certificate.json")
    universe = certificate["scope"]["reference_universe"]
    model = universe["models"]["mini_ref"]
    assert model["coverage_status"] == "declared_complete"
    assert model["reference_unseen_guarantee"] is False
    assert "no Reference-Unseen guarantee is claimed" in model["claim"]
    assert model["observed_exposure"]["test"]["dimensions"]
    assert universe["strict_guarantee_rests_on"] == []
    assert "never counted as" in universe["unverifiable_rule"]
    # §12 L17 [H]: the inaccurate "can never be verified_complete" wording is not used
    assert "never" not in universe["coverage_status_note"]
    assert bundle.status == "certified_pass_with_warnings" and bundle.exit_code == 0


def test_a_degraded_source_is_listed_with_its_reason(mini):
    """§4.8 [H] / §7.2: a source that declares `verified_complete` but whose Development
    Exposure holds an unverifiable record is listed as degraded, with the reason."""
    result = built(mini, train=[ref_row("CATSSTGTGGGETQY", "GILGFVFTL")],
                   coverage="verified_complete")
    certificate = read(result.path / "reports" / "certificate.json")
    assert result.status == "certified_pass_with_warnings"
    assert "unverifiable" in certificate["degraded_or_excluded_sources"]["mini_ref"]
    model = certificate["scope"]["reference_universe"]["models"]["mini_ref"]
    assert (model["declared_coverage_status"], model["coverage_status"]) == (
        "verified_complete", "partial")
    assert model["reference_unseen_guarantee"] is False


# --- the audit report (§7.1, §8.1) --------------------------------------------------------


def test_the_audit_report_states_each_check_and_its_independence(bundle):
    report = read(bundle.path / "reports" / "audit_report.json")
    assert report["read_only"] is True and report["failed_checks"] == []
    assert {c["check"] for c in report["checks"]} >= {"near_sequence", "class_balance",
                                                     "reference_exposure"}
    for check in report["checks"]:
        assert check["independence"] in {"independent_impl", "shared_impl", "input_only"}
        assert check["verified"]


# --- the manifest (§8.1) --------------------------------------------------------------------


def test_the_manifest_records_every_file_and_the_csv_schema(bundle):
    """§8.1 [H]: the checksum and row count of every file, and the columns and dtypes of the
    three datasets."""
    manifest = read(bundle.path / "manifest.json")
    present = {p.relative_to(bundle.path).as_posix()
               for p in bundle.path.rglob("*") if p.is_file()} - {"manifest.json"}
    assert set(manifest["files"]) == present
    for name, entry in manifest["files"].items():
        assert entry["sha256"] == sha256_file(bundle.path / name)
        assert "rows" in entry or "lines" in entry
    for split in SPLITS:
        dataset = manifest["datasets"][split]
        assert dataset["columns"] == list(CSV_COLUMNS) and dataset["dtypes"] == CSV_DTYPES
        rows = manifest["files"][dataset["file"]]["rows"]
        assert rows == len(pd.read_csv(bundle.path / "datasets" / f"{split}.csv"))
    assert {a["asset_id"] for a in manifest["inputs"]} == {
        "mini.corpus", "mini_ref.train", "mini_ref.validation", "mini_ref.test"}


def test_the_bundle_echoes_the_resolved_configuration_and_the_frozen_inputs(bundle):
    """§8.1: the resolved config with the fixed constants, and the input records the run was
    built from, so the audit can be rerun from the bundle alone (§7.1)."""
    resolved = yaml.safe_load((bundle.path / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert resolved["task"]["target_mhc_class"] == "I"
    assert resolved["negative_sampling"]["final_negative_per_positive"] == 1
    inputs = read(bundle.path / "inputs.json")["inputs"]
    assert len(inputs) == 4 and all(len(a["sha256"]) == 64 for a in inputs)


# --- terminal states (§7.2, §8.1, §10) -------------------------------------------------------


def test_an_infeasible_run_keeps_its_products_and_is_marked_uncertified(mini):
    """§8.1 [H] / §10: the stage products it reached stay, the artefacts say `certified:
    false`, there is no `datasets/`, and the user can reconfigure and rerun."""
    result = built(mini, corpus=[row("CASSLAPGATNEKLFF", "GILGFVFTL")])
    assert (result.status, result.exit_code) == ("infeasible", 2)
    assert (result.path / "stage1" / "evidence.parquet").is_file()
    assert not (result.path / "datasets").exists()
    certificate = read(result.path / "reports" / "certificate.json")
    assert certificate["certified"] is False
    assert read(result.path / "manifest.json")["certified"] is False
    assert read(result.path / "reports" / "report.json")["certified"] is False
    # one epitope in one Atomic Group falsifies a necessary condition, which is proven
    assert certificate["infeasibility"]["guarantee_level"] == "proven"
    assert certificate["infeasibility"]["code"] == "split_proven_infeasible"


def test_an_exhausted_search_shows_its_guarantee_level_and_avoids_proof_wording(mini):
    """§5.4.1 [H] / §7.2 [H]: `split_search_exhausted` is displayed as not proven, with the
    component diagnostics §5.3 requires, and never as "no legal split exists".

    The bundled fixture's own corpus is deliberately one the greedy construction cannot
    split, while no necessary condition of §5.4.1 is falsified.
    """
    result = run(mini / "config.yaml", mini.parent / "runs", mini / "resources")
    infeasibility = read(result.path / "reports" / "certificate.json")["infeasibility"]
    assert (result.status, result.exit_code) == ("infeasible", 2)
    assert infeasibility["code"] == "split_search_exhausted"
    assert infeasibility["guarantee_level"] == "not proven"
    assert infeasibility["evidence"]["atomic_groups"]["size_distribution"]
    assert infeasibility["evidence"]["placement_units"]["count"]
    text = json.dumps(infeasibility).lower()
    assert "proven infeasible" not in text and "no legal split exists" not in text


def test_a_failed_audit_produces_no_datasets_and_exits_three(mini, monkeypatch):
    """§6.6 [H] / §7.2: an illegal generated negative ends the run as `failed`; the products
    stay, nothing is repaired in place, and no publishable dataset is written."""
    original = run_module.sample_negatives

    def duplicate_a_triplet(cfg, cur, sp):
        neg = original(cfg, cur, sp)
        rows = neg.rows.copy()
        columns = ["split", "epitope_canon", "hla_canon", "cdr3_canon"]
        rows.loc[1, columns] = list(rows.loc[0, columns])
        return dataclasses.replace(neg, rows=rows)

    monkeypatch.setattr(run_module, "sample_negatives", duplicate_a_triplet)
    result = built(mini)
    assert (result.status, result.exit_code) == ("failed", 3)
    assert not (result.path / "datasets").exists()
    assert (result.path / "stage3" / "negative_assignments.parquet").is_file()
    audit_report = read(result.path / "reports" / "audit_report.json")
    assert "exact_conflicts" in audit_report["failed_checks"]
    assert "never patched in place" in audit_report["note"]


def test_an_implementation_defect_ends_the_run_as_failed_not_infeasible(mini, monkeypatch):
    """§6.5.1 [H]: a defect is `failed` and is recorded as such, never as an infeasibility."""

    def defect(cfg, cur, sp):
        raise RuntimeError("implementation defect: no legal donor left")

    monkeypatch.setattr(run_module, "sample_negatives", defect)
    result = built(mini)
    assert (result.status, result.exit_code) == ("failed", 3)
    certificate = read(result.path / "reports" / "certificate.json")
    assert "implementation defect" in certificate["failure"]["error"]
    assert "not an infeasibility" in certificate["failure"]["note"]
    assert "infeasibility" not in certificate


# --- rerunning Stage 3 on frozen products (§2, §6.6) -------------------------------------------


def test_sample_reuse_reruns_stage_three_alone_and_records_a_new_identity(mini, bundle):
    """§2 [H]: Stage 3 can be rerun without recurating or resplitting, and the resampling is
    a new product identity rather than an amendment of the old one (§6.6)."""
    reused = run(mini / "config.yaml", mini.parent / "runs2", mini / "resources",
                 reuse=bundle.path)
    assert reused.status == bundle.status
    assert reused.run_id != bundle.run_id      # a resampling is its own product identity
    record = read(reused.path / "manifest.json")["reuse"]
    assert record["source_run"] == bundle.run_id and record["reused_stages"] == ["stage1",
                                                                                "stage2"]
    assert record["sampling_product"]["run_id"] == reused.run_id
    # the frozen split is reused exactly, and the same seed reproduces the same negatives
    for stage in ("stage1", "stage2"):
        for original in sorted((bundle.path / stage).glob("*.json")):
            assert read(original) == read(reused.path / stage / original.name)
    pd.testing.assert_frame_equal(
        pd.read_parquet(bundle.path / "stage2" / "positive_split_plan.parquet"),
        pd.read_parquet(reused.path / "stage2" / "positive_split_plan.parquet"))
    for split in SPLITS:
        assert (bundle.path / "datasets" / f"{split}.csv").read_text() == \
               (reused.path / "datasets" / f"{split}.csv").read_text()


def test_reuse_is_refused_when_the_configuration_would_change_the_split(mini, bundle):
    """Reusing a frozen curation and split is only valid for the configuration they were
    produced under; `random.sampling_seed` is the one key a resampling may change (§9)."""
    edit_yaml(mini / "config.yaml", lambda d: d["isolation"]["cdr3"].update(
        min_allowed_distance=3))
    with pytest.raises(InputError, match="isolation.cdr3.min_allowed_distance"):
        run(mini / "config.yaml", mini.parent / "runs3", mini / "resources", reuse=bundle.path)

    edit_yaml(mini / "config.yaml", lambda d: d["isolation"]["cdr3"].update(
        min_allowed_distance=2))
    edit_yaml(mini / "config.yaml", lambda d: d["random"].update(sampling_seed=7))
    result = run(mini / "config.yaml", mini.parent / "runs4", mini / "resources",
                 reuse=bundle.path)
    assert result.status == bundle.status


def test_reuse_is_refused_when_the_inputs_are_not_the_ones_curated(mini, bundle):
    """§2: the frozen Stage 1 belongs to the files it was curated from."""
    write_corpus(mini, [*CORPUS, row("CASSZZZZZZZZF", "GILGFVFTL")])
    with pytest.raises(InputError, match="different input files"):
        run(mini / "config.yaml", mini.parent / "runs5", mini / "resources", reuse=bundle.path)


# --- auditing a finished run (§7.1) ---------------------------------------------------------


def test_auditing_a_finished_run_reproduces_its_status_and_writes_nothing(bundle):
    """§7.1 [H]: the audit reads the bundle - configuration, frozen inputs and products - and
    leaves every byte of it as it was. It never reads the production report."""
    before = checksums(bundle.path)
    report = audit_run(bundle.path)
    assert report.status == bundle.status and not report.failures
    assert checksums(bundle.path) == before


def test_auditing_a_run_without_a_stage_three_product_is_an_input_error(mini):
    result = built(mini, corpus=[row("CASSLAPGATNEKLFF", "GILGFVFTL")])
    with pytest.raises(InputError, match="no Stage 3 product"):
        audit_run(result.path)


def test_auditing_a_bundle_rechecks_every_artefact_against_its_manifest(bundle):
    """§7.1 Reproducibility: `tcrkit audit --run` recomputes the checksum of every file the
    manifest names, so a product replaced after certification cannot pass a second audit."""
    report = audit_run(bundle.path)
    identity_check = {c.name: c for c in report.checks}["artefact_identity"]
    assert identity_check.passed and identity_check.independence == "independent_impl"
    assert identity_check.evidence["files_checked"] == len(
        read(bundle.path / "manifest.json")["files"])

    train = bundle.path / "datasets" / "train.csv"
    train.write_text(train.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    report = audit_run(bundle.path)
    assert report.status == "failed"
    changed = {c.name: c for c in report.checks}["artefact_identity"].evidence[
        "violations"]["files_whose_checksum_changed"]
    assert [v["file"] for v in changed["listed"]] == ["datasets/train.csv"]


def test_internal_epitope_exposure_is_disclosed_in_the_four_states(bundle):
    """§8.2 / §4.8 [H]: the per-epitope disclosure keeps the state of the record that
    matched, so a `possible_exposure` is never reported as confirmed, and the silence of a
    history holding unverifiable records is never reported as `no_exposure_found`."""
    composition = read(bundle.path / "reports" / "report.json")["split_composition"]
    disclosure = composition["internal_epitope_reference_development_exposure"]
    states = {v for row in disclosure["states"].values() for v in row.values()}
    assert states <= {"confirmed_exposure", "possible_exposure", "no_exposure_found",
                      "unverifiable"}
    assert "no_confirmed_exposure_found" not in states


def test_the_certificate_gives_the_measured_counts_its_limitations_need(bundle):
    """The ticket's Rev 1.4 comment: L16's compatibility assumption is named with the count
    of identities resting on it, and L3's gap is the measured count, not an estimate."""
    disclosures = read(bundle.path / "reports" / "certificate.json")[
        "measured_limitation_disclosures"]
    assert disclosures["L16"]["assumption"] == "default_anchor_inclusive_cf"
    assert disclosures["L16"]["cdr3_identity_basis"]
    assert isinstance(disclosures["L16"]["identities_resting_on_the_assumption"], int)
    assert isinstance(
        disclosures["L3"]["reliable_positives_without_canonical_identity"], int)
    assert "bound" in disclosures["L3"]["note"]


def test_an_infeasible_report_carries_the_code_and_guarantee_level_too(mini):
    """The ticket: the guarantee level of an exhausted search is shown in the certificate
    **and** in the report, so neither has to be read beside the other (§5.4.1, §7.2)."""
    result = run(mini / "config.yaml", mini.parent / "runs", mini / "resources")
    feasibility = read(result.path / "reports" / "report.json")["feasibility"]
    assert feasibility["infeasibility"]["code"] == "split_search_exhausted"
    assert feasibility["infeasibility"]["guarantee_level"] == "not proven"


def test_reuse_is_refused_when_a_frozen_product_no_longer_matches_its_manifest(mini, bundle):
    """§2 [H]: reusing a product means standing behind it, so its checksum is recomputed
    before Stage 3 runs again. A changed product stops the resampling as an input error -
    no second bundle is written, and nothing is repaired in place (§6.6, §7.2)."""
    frozen = bundle.path / "stage2" / "atomic_groups.parquet"
    frozen.write_bytes(frozen.read_bytes() + b"\0")
    out = mini.parent / "runs2"
    with pytest.raises(InputError, match="stage2/atomic_groups.parquet"):
        run(mini / "config.yaml", out, mini / "resources", reuse=bundle.path)
    assert not out.exists() or not list(out.iterdir())


def test_reuse_is_refused_without_a_manifest_to_verify_against(mini, bundle):
    """A bundle with no manifest cannot vouch for its own products, so it is not a source to
    resample from (§2, §8.1)."""
    (bundle.path / "manifest.json").unlink()
    with pytest.raises(InputError, match="no manifest.json"):
        run(mini / "config.yaml", mini.parent / "runs2", mini / "resources", reuse=bundle.path)


def test_two_runs_in_the_same_second_never_share_a_directory(mini, monkeypatch):
    """§8.1 [H]: an uncertified run must not be mistaken for a publishable one. Runs over the
    same inputs and configuration within one second would otherwise be given the same
    directory, where the second overwrites the first's products and a failed run could be
    left holding a certified run's `datasets/`."""
    monkeypatch.setattr(run_module, "_run_id", lambda validation, resample=False: "FIXED")
    first = built(mini)
    assert (first.run_id, first.path.name) == ("FIXED", "FIXED")

    def no_negatives(cfg, cur, sp):
        raise RuntimeError("a defect in Stage 3")

    monkeypatch.setattr(run_module, "sample_negatives", no_negatives)
    second = built(mini)
    assert (second.status, second.run_id) == ("failed", "FIXED-2")
    assert second.path != first.path and second.path.name == "FIXED-2"
    # the failed run holds no datasets, and the certified one still holds its own
    assert not (second.path / "datasets").exists()
    assert (first.path / "datasets" / "train.csv").is_file()
    assert read(first.path / "manifest.json")["run_id"] == "FIXED"
    assert read(second.path / "manifest.json")["run_id"] == "FIXED-2"
