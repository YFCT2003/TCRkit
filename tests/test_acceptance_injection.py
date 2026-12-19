"""Spec §11 "Audit" row: the fault-injection gate (merge gate).

Every injection here is made in a **frozen stage product or an exported artefact of a
complete run**, not in the arguments of a unit: the run is driven end to end with one defect
planted on the way out, and three things must then hold - the run ends uncertified, it
publishes no dataset, and the audit names the check that failed and locates the offending
record. `test_audit.py` injects one defect per check at the unit level to show each check is
more than decoration; this file is the catalogue §11 requires of the pipeline as a whole,
together with the Rev 1.4 boundary regressions the ticket lists beside it.

Two entries were transferred from Ticket 07 on 2026-12-19: the exported CSVs and the
metadata sidecar must agree with the frozen products row by row - not only in row count and
column names - and a missing or corrupt Run Bundle must produce a locatable input error or
`failed`, never a crash and never a silent pass.
"""
import dataclasses
import json

import pandas as pd
import pytest

from conftest import (
    ACCEPTANCE_CORPUS,
    acceptance_run,
    edit_json,
    ref_row,
    row,
    write_corpus,
    write_reference,
)
from tcrkit import run as run_module
from tcrkit.io import InputError, sha256_file, write_table
from tcrkit.run import FROZEN_PRODUCTS, audit_run, run
from tcrkit.split import SPLITS

pytestmark = pytest.mark.acceptance

# A reference history whose Development Exposure is verifiable, so the model really is
# `verified_complete` and the hard exclusion of §5.1 is in force. `CASSMMMMMMMMF` is a
# Training receptor of the acceptance corpus and `CASSQQQQQQQQF` one of its donors.
EXPOSED_RECEPTOR = "CASSMMMMMMMMF"
EXPOSED_DONOR = "CASSQQQQQQQQF"
VERIFIED_HISTORY = {
    "train": [ref_row(EXPOSED_RECEPTOR, "GILGFVFTL"), ref_row(EXPOSED_DONOR, "NLVPMVATVK")],
    "coverage": "verified_complete",
}
# The acceptance corpus' atypical J anchor and its anchor-trimmed form (§4.2.3 B2, B3, B5).
ATYPICAL = "CASSLGQAYEQYV"
TRIMMED = "ASSLWEKLAKNIQY"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tampered_run(mini, monkeypatch, *, curation=None, split=None, negatives=None,
                 corpus=ACCEPTANCE_CORPUS, out="runs", **reference):
    """One complete run with a defect planted in the product a stage hands on.

    The tampering functions receive the stage's own product - and, for Stage 3, the frozen
    split it was built against - and return the product the run then writes and audits.
    """
    if curation is not None:
        original = run_module.curate
        monkeypatch.setattr(run_module, "curate", lambda v: curation(original(v)))
    if split is not None:
        original = run_module.plan_split
        monkeypatch.setattr(run_module, "plan_split",
                            lambda cfg, cur: split(original(cfg, cur)))
    if negatives is not None:
        original = run_module.sample_negatives
        monkeypatch.setattr(run_module, "sample_negatives",
                            lambda cfg, cur, sp: negatives(original(cfg, cur, sp), sp))
    return acceptance_run(mini, corpus=corpus, out=out, **reference)


def rejected(result, check):
    """The run is uncertified, publishes nothing, and locates the defect; its violations."""
    assert (result.status, result.exit_code) == ("failed", 3), result.message
    assert not (result.path / "datasets").exists()
    report = read(result.path / "reports" / "audit_report.json")
    assert report["certified"] is False and check in report["failed_checks"], \
        report["failed_checks"]
    (found,) = [c for c in report["checks"] if c["check"] == check]
    return found["evidence"]["violations"]


def rows_of(product, rows):
    return dataclasses.replace(product, rows=rows)


# --- the injection catalogue (§11 "Audit", §7.1, §7.2) ------------------------------------


def test_a_repeated_final_negative_triplet_is_rejected(mini, monkeypatch):
    """§11 Audit: a repeated negative triplet, injected into the frozen Stage 3 product.
    §6.6, §7.1: global uniqueness of the generated negatives is read off the triplets
    themselves, so a repeat survives neither the audit nor the export."""
    columns = ["split", "epitope_canon", "hla_canon", "cdr3_canon"]

    def repeat_a_triplet(neg, sp):
        rows = neg.rows.copy()
        rows.loc[1, columns] = list(rows.loc[0, columns])
        return rows_of(neg, rows)

    violations = rejected(tampered_run(mini, monkeypatch, negatives=repeat_a_triplet),
                          "exact_conflicts")
    repeated = violations["repeated_negative_triplets"]
    assert repeated["count"] == 1 and repeated["listed"][0]["times"] == 2


def test_a_cdr3_beta_leaking_across_two_splits_is_rejected(mini, monkeypatch):
    """§5.1, §5.2 [H]: both an exact overlap and a near neighbour between two splits are
    found by the complete recheck, whichever side of the threshold they sit on."""
    def leak(distance):
        def tamper(neg, sp):
            rows = neg.rows.copy()
            train = rows.index[rows["split"] == "train"][0]
            external = rows.index[rows["split"] == "external_test"][0]
            receptor = rows.loc[train, "cdr3_canon"]
            rows.loc[external, "cdr3_canon"] = (receptor if not distance
                                                else receptor[:-2] + "F")
            return rows_of(neg, rows)
        return tamper

    for distance in (0, 1):
        violations = rejected(
            tampered_run(mini, monkeypatch, negatives=leak(distance), out=f"runs{distance}"),
            "near_sequence")
        found = violations["forbidden_cross_split_pairs"]["listed"][0]
        assert found["kind"] == "cdr3" and found["distance"] == distance
        assert found["distance"] < found["min_allowed_distance"]
        assert sorted(found["splits"]) == ["external_test", "train"]


def test_a_receptor_the_reference_developed_on_is_rejected_in_internal(mini, monkeypatch):
    """§5.1 (Rev 1.5) / §7.1: a CDR3beta the `verified_complete` Development Exposure holds
    may appear in neither test split - as a positive's receptor or as an allocated donor.

    Stage 2 confines such a receptor's whole Atomic Group to Training, so the defect is
    planted by moving the frozen assignment afterwards: the exposed positive swaps places
    with Internal's own group, which leaves every split's size and donor demand unchanged,
    and the exposed donor is simply reallocated to Internal.
    """
    def move_the_exposed_positive(sp):
        positives, donors = sp.positives.copy(), sp.donors.copy()
        internal = positives.loc[positives["split"] == "internal_test", "cdr3_canon"].iloc[0]
        for frame in (positives, donors):
            for cdr3, split in ((EXPOSED_RECEPTOR, "internal_test"), (internal, "train")):
                frame.loc[frame["cdr3_canon"] == cdr3, "split"] = split
        return dataclasses.replace(sp, positives=positives, donors=donors)

    def move_the_exposed_donor(sp):
        donors = sp.donors.copy()
        donors.loc[donors["cdr3_canon"] == EXPOSED_DONOR, "split"] = "internal_test"
        return dataclasses.replace(sp, donors=donors)

    for n, tamper in enumerate((move_the_exposed_positive, move_the_exposed_donor)):
        violations = rejected(
            tampered_run(mini, monkeypatch, split=tamper, out=f"runs{n}", **VERIFIED_HISTORY),
            "reference_exposure")
        seen = violations["test_split_receptors_seen_in_reference_development"]
        assert seen["count"] >= 1
        assert {v["split"] for v in seen["listed"]} == {"internal_test"}
        assert {EXPOSED_RECEPTOR, EXPOSED_DONOR} & {v["cdr3"] for v in seen["listed"]}


def test_a_wrong_tier_is_rejected_and_unknown_is_never_different(mini, monkeypatch):
    """§6.2 [H]: every negative's tier is recomputed from the predicate, and a donor whose
    antigen type is Unknown is not a cross-antigen donor however the product recorded it.

    The acceptance corpus holds both kinds of donor: one donor epitope declares an antigen
    category (Tier 3 against the task's targets) and one declares none (Tier 4, because
    Unknown is not Different, §6.3). The injection promotes an Unknown donor to Tier 3, and
    then an Ambiguous one - a donor epitope two sources declare two categories for.
    """
    def claim_cross_antigen(neg, sp):
        rows = neg.rows.copy()
        target = rows.index[rows["tier"] == 4][0]
        rows.loc[target, ["tier", "tier_name"]] = [3, "cross_antigen_type"]
        return rows_of(neg, rows)

    # `KLGGALQAKK` is the acceptance corpus' undeclared donor epitope; two records declaring
    # two categories for it make §6.3 resolve it to `ambiguous` instead of to either one.
    ambiguous = [*ACCEPTANCE_CORPUS,
                 row("CASSEEEEEEEEF", "KLGGALQAKK", antigen="HIV"),
                 row("CASSDDDDDDDDF", "KLGGALQAKK", antigen="Cancer")]

    for n, corpus in enumerate((ACCEPTANCE_CORPUS, ambiguous)):
        violations = rejected(
            tampered_run(mini, monkeypatch, negatives=claim_cross_antigen, corpus=corpus,
                         out=f"runs{n}"),
            "tier_correctness")
        found = violations["tiers_that_disagree"]["listed"][0]
        assert found["recorded"] == [3, "cross_antigen_type"]
        assert found["recomputed"][0] == 4


def test_a_triplet_carrying_both_labels_is_rejected(mini, monkeypatch):
    """§6.4 [H] / §7.1: no final triplet may carry label 1 and label 0 at once, and the
    conflict is read off the exported triplets rather than argued away from §6.4."""
    def contradict_a_positive(neg, sp):
        rows, positive = neg.rows.copy(), sp.positives.iloc[0]
        rows.loc[0, ["split", "epitope_canon", "hla_canon", "cdr3_canon"]] = [
            positive["split"], positive["epitope_canon"], positive["hla_canon"],
            positive["cdr3_canon"]]
        return rows_of(neg, rows)

    violations = rejected(tampered_run(mini, monkeypatch, negatives=contradict_a_positive),
                          "exact_conflicts")
    assert violations["triplets_labelled_both_1_and_0"]["count"] == 1


def test_a_negative_whose_lineage_is_broken_is_rejected(mini, monkeypatch):
    """§6.6 [H]: donor evidence, tier, phase and use count travel with every negative, and a
    target that is no frozen positive is a broken lineage, never a warning."""
    def erase_the_donor_evidence(neg, sp):
        rows = neg.rows.copy()
        rows.loc[0, "donor_evidence_ids"] = ()
        return rows_of(neg, rows)

    def point_at_no_positive(neg, sp):
        rows = neg.rows.copy()
        rows.loc[0, "target_id"] = "0" * 16
        return rows_of(neg, rows)

    violations = rejected(tampered_run(mini, monkeypatch, negatives=erase_the_donor_evidence),
                          "negative_lineage")
    assert violations["rows_with_incomplete_lineage"]["count"] == 1

    violations = rejected(
        tampered_run(mini, monkeypatch, negatives=point_at_no_positive, out="runs2"),
        "source_lineage")
    found = violations["negatives_whose_target_is_not_a_frozen_positive"]
    assert found["listed"][0]["target_id"] == "0" * 16


def test_an_unverifiable_exposure_recorded_as_unexposed_is_rejected(mini, monkeypatch):
    """§4.8 [H]: an unverifiable history is never read as "not seen". The reference record
    below establishes no canonical receptor, so its receptor dimensions cannot be settled
    either way, and recording them as `no_exposure_found` must fail the run."""
    def call_it_unexposed(cur):
        exposure = cur.exposure.copy()
        target = exposure.index[exposure["state"] == "unverifiable"][0]
        exposure.loc[target, "state"] = "no_exposure_found"
        return dataclasses.replace(cur, exposure=exposure)

    violations = rejected(
        tampered_run(mini, monkeypatch, curation=call_it_unexposed,
                     test=[ref_row("CATSSTGTGGGETQY", "GILGFVFTL")]),
        "reference_exposure")
    found = violations["unverifiable_or_possible_recorded_as_no_exposure_found"]
    assert found["count"] == 1 and found["listed"][0]["recomputed"] == "unverifiable"


def test_a_donor_taken_from_another_split_is_rejected(mini, monkeypatch):
    """§6.4 L1 [H]: a donor comes from the receptor's own split; no split borrows one."""
    def borrow_a_donor(neg, sp):
        rows = neg.rows.copy()
        other = sp.donors[sp.donors["split"] != rows.loc[0, "split"]]
        rows.loc[0, "cdr3_canon"] = other.iloc[0]["cdr3_canon"]
        return rows_of(neg, rows)

    violations = rejected(tampered_run(mini, monkeypatch, negatives=borrow_a_donor),
                          "split_isolation")
    found = violations["negatives_whose_donor_belongs_to_another_split"]["listed"][0]
    assert found["allocated_to"] and found["split"] not in found["allocated_to"]


# --- the Rev 1.4 boundary regressions (§4.2.3, §4.8, §11) ---------------------------------


def test_an_anchor_trimmed_reference_source_never_certifies_an_external_split(mini):
    """§4.2 / §4.8 [H]: a reference history that declares only `anchor_trimmed` states which
    residues it omitted for no record, so its sequences establish no canonical identity even
    where they are in truth the same sequence as an External candidate. That history cannot
    be `verified_complete`, no Reference-Unseen guarantee may be claimed for External, and
    the run must never reach a plain `certified_pass` (§7.2).
    """
    external_receptor = "CASSRRRRRRRRF"
    write_corpus(mini, ACCEPTANCE_CORPUS)
    write_reference(mini, train=[ref_row(external_receptor[1:-1], "NLVPMVATV")],
                    coverage="verified_complete")
    edit_json(mini / "reference_manifest.json", lambda m: m["reference_model"].update(
        cdr3_boundary_convention="anchor_trimmed"))
    result = run(mini / "config.yaml", mini.parent / "runs", mini / "resources")

    assert result.status == "certified_pass_with_warnings" and result.exit_code == 0
    certificate = read(result.path / "reports" / "certificate.json")
    universe = certificate["scope"]["reference_universe"]
    assert universe["models"]["mini_ref"]["coverage_status"] == "partial"
    assert universe["models"]["mini_ref"]["reference_unseen_guarantee"] is False
    assert universe["strict_guarantee_rests_on"] == []
    # the trimmed sequence was not completed, so it is unverifiable - never "not seen"
    evidence = pd.read_parquet(result.path / "stage1" / "evidence.parquet")
    trimmed = evidence[evidence["source_cdr3b"] == external_receptor[1:-1]]
    assert (trimmed["cdr3_canon"] == "").all()
    assert (trimmed["cdr3_reason"] == "cdr3_anchor_residues_undeclared").all()
    external = pd.read_csv(result.path / "datasets" / "external_test.csv")
    assert external_receptor in set(external["CDR3beta"])   # kept, but not certified unseen


def test_an_undeclared_atypical_anchor_is_handled_opposite_to_a_declared_one(mini):
    """§4.2.3 B2 / B5 [H], §11: the declaration is source evidence about the boundary, and
    nothing else decides it. Undeclared, `C...YV` establishes no canonical identity and
    reaches neither the three CSVs nor the PKB; declared `anchor_inclusive`, the same shape
    keeps its real residues, is flagged `atypical_junction_anchor` and is fully eligible.

    The two verdicts also meet inside one run: the corpus declares nothing while the
    reference source declares `anchor_inclusive`, so the same sequence is unresolved on one
    side and canonical on the other at once.
    """
    write_corpus(mini, ACCEPTANCE_CORPUS)
    write_reference(mini, test=[ref_row(ATYPICAL, "GILGFVFTL")])
    edit_json(mini / "reference_manifest.json", lambda m: m["reference_model"].update(
        cdr3_boundary_convention="anchor_inclusive"))
    undeclared = run(mini / "config.yaml", mini.parent / "undeclared", mini / "resources")
    assert undeclared.status == "certified_pass_with_warnings", undeclared.message
    evidence = pd.read_parquet(undeclared.path / "stage1" / "evidence.parquet")
    corpus_row = evidence[(evidence["role"] == "user_corpus")
                          & (evidence["source_cdr3b"] == ATYPICAL)]
    assert (corpus_row["cdr3_canon"] == "").all() and (corpus_row["pkb_relation"] == "").all()
    assert (corpus_row["cdr3_identity_basis"] == "unresolved").all()
    assert not corpus_row["final_positive_eligible"].any()
    for split in SPLITS:
        table = pd.read_csv(undeclared.path / "datasets" / f"{split}.csv")
        assert ATYPICAL not in set(table["CDR3beta"])

    # the reference source of the same run declares the convention: opposite verdict
    reference_row = evidence[(evidence["role"] == "reference_model")
                             & (evidence["source_cdr3b"] == ATYPICAL)]
    assert (reference_row["cdr3_canon"] == ATYPICAL).all()
    assert (reference_row["cdr3_atypical_anchor"] == "j_anchor").all()

    edit_json(mini / "corpus_manifest.json", lambda m: m["corpus"].update(
        cdr3_boundary_convention="anchor_inclusive"))
    declared = run(mini / "config.yaml", mini.parent / "declared", mini / "resources")
    assert declared.status == "certified_pass_with_warnings", declared.message
    evidence = pd.read_parquet(declared.path / "stage1" / "evidence.parquet")
    corpus_row = evidence[(evidence["role"] == "user_corpus")
                          & (evidence["source_cdr3b"] == ATYPICAL)]
    assert (corpus_row["cdr3_canon"] == ATYPICAL).all()
    assert (corpus_row["cdr3_identity_basis"] == "source_declared").all()
    assert (corpus_row["cdr3_atypical_anchor"] == "j_anchor").all()
    assert corpus_row["final_positive_eligible"].all()
    exported = {cdr3 for split in SPLITS
                for cdr3 in pd.read_csv(declared.path / "datasets" / f"{split}.csv")["CDR3beta"]}
    assert ATYPICAL in exported


def test_only_the_declaration_that_names_the_omitted_residues_restores_them(mini):
    """§4.2.3 B3a / B3b [H]: `anchor_trimmed` alone does not say which residues were omitted,
    so nothing is completed and the sequence reaches no CSV; `anchor_trimmed_cf` names them,
    and the restoration is deterministic."""
    write_corpus(mini, ACCEPTANCE_CORPUS)
    write_reference(mini)
    results = {}
    for convention in ("anchor_trimmed", "anchor_trimmed_cf"):
        edit_json(mini / "corpus_manifest.json", lambda m, c=convention: m["corpus"].update(
            cdr3_boundary_convention=c))
        results[convention] = run(mini / "config.yaml", mini.parent / convention,
                                 mini / "resources")

    vague = results["anchor_trimmed"]
    evidence = pd.read_parquet(vague.path / "stage1" / "evidence.parquet")
    found = evidence[evidence["source_cdr3b"] == TRIMMED]
    assert (found["cdr3_canon"] == "").all()
    assert (found["cdr3_reason"] == "cdr3_anchor_residues_undeclared").all()
    assert not list(vague.path.rglob("*.csv"))      # it reaches no exported dataset at all

    named = results["anchor_trimmed_cf"]
    assert named.status == "certified_pass_with_warnings", named.message
    evidence = pd.read_parquet(named.path / "stage1" / "evidence.parquet")
    found = evidence[evidence["source_cdr3b"] == TRIMMED]
    assert (found["cdr3_canon"] == f"C{TRIMMED}F").all()
    assert (found["cdr3_identity_basis"] == "source_declared").all()
    exported = {cdr3 for split in SPLITS
                for cdr3 in pd.read_csv(named.path / "datasets" / f"{split}.csv")["CDR3beta"]}
    assert f"C{TRIMMED}F" in exported


def test_the_certificate_and_both_reports_agree_on_the_measured_boundary_counts(mini):
    """§7.1, §8.2, §12 L16 / L17 [H]: the certificate lists the two Rev 1.4 limitations, and
    the `format_assumed`, restored-anchor and atypical-anchor counts are one measurement -
    the same numbers in `report.json` and in `audit_report.json`."""
    result = acceptance_run(mini)
    certificate = read(result.path / "reports" / "certificate.json")
    retention = read(result.path / "reports" / "report.json")["data_retention"]
    audited = read(result.path / "reports" / "audit_report.json")
    (boundary,) = [c for c in audited["checks"] if c["check"] == "boundary_standardisation"]
    measured = boundary["evidence"]["measured_counts"]

    assert {"L16", "L17"} <= set(certificate["known_limitations"])
    for key in ("cdr3_identity_basis", "cdr3_atypical_anchor",
                "cdr3_anchor_restored_from_declaration"):
        assert retention[key] == measured[key], key
    assert measured["cdr3_identity_basis"]["format_assumed"] > 0
    disclosures = certificate["measured_limitation_disclosures"]["L16"]
    assert disclosures["assumption"] == "default_anchor_inclusive_cf"
    assert disclosures["cdr3_identity_basis"] == retention["cdr3_identity_basis"]


# --- transferred from Ticket 07: the export and the bundle itself (§7.1, §8.1) ------------


def test_an_export_that_disagrees_with_the_frozen_products_is_rejected(mini):
    """§7.1, §8.1 [H]: the three CSVs and the metadata sidecar are the frozen Stage 2 and
    Stage 3 products, row for row - the first four columns, the label, the identities, the
    Atomic Group and the negative lineage - and not merely tables of the right shape.

    The manifest's checksum is corrected after each edit, so only a content comparison can
    still find the defect; `artefact_identity` is deliberately left nothing to report.
    """
    bundle = acceptance_run(mini)
    assert bundle.status == "certified_pass_with_warnings", bundle.message
    report = audit_run(bundle.path)
    (check,) = [c for c in report.checks if c.name == "export_consistency"]
    assert check.passed and report.status == bundle.status

    def retampered(path, rewrite):
        rewrite(path)
        edit_json(bundle.path / "manifest.json", lambda m: m["files"][
            path.relative_to(bundle.path).as_posix()].update(sha256=sha256_file(path)))
        found = audit_run(bundle.path)
        assert found.status == "failed"
        assert {c.name for c in found.failures} == {"export_consistency"}
        return {c.name: c for c in found.checks}["export_consistency"].evidence["violations"]

    # a row of a CSV that no frozen product carries
    csv = bundle.path / "datasets" / "train.csv"
    original = csv.read_text(encoding="utf-8")

    def change_a_cell(path):
        lines = original.splitlines()
        parts = lines[1].split(",")
        parts[0] = "AAAAAAAAA"
        path.write_text("\n".join([lines[0], ",".join(parts), *lines[2:]]) + "\n",
                        encoding="utf-8", newline="\n")

    violations = retampered(csv, change_a_cell)
    assert violations["exported_rows_no_frozen_product_carries"]["count"] == 1
    assert violations["frozen_rows_that_were_not_exported"]["count"] == 1
    assert violations["exported_rows_no_frozen_product_carries"]["listed"][0]["split"] == "train"

    def drop_a_row(path):
        lines = original.splitlines()
        path.write_text("\n".join([lines[0], *lines[2:]]) + "\n", encoding="utf-8",
                        newline="\n")

    violations = retampered(csv, drop_a_row)
    assert violations["frozen_rows_that_were_not_exported"]["count"] == 1
    csv.write_text(original, encoding="utf-8", newline="\n")
    edit_json(bundle.path / "manifest.json", lambda m: m["files"][
        "datasets/train.csv"].update(sha256=sha256_file(csv)))

    # and the sidecar: a lineage column that no longer matches the frozen Stage 3 product
    def rewrite_a_lineage_cell(path):
        table = pd.read_parquet(path)
        negative = table.index[table["Label"] == 0][0]
        table.loc[negative, "target_id"] = "0" * 16
        table.to_parquet(path, index=False)

    violations = retampered(bundle.path / "datasets" / "metadata.parquet",
                            rewrite_a_lineage_cell)
    found = violations["metadata_rows_that_disagree_with_the_frozen_products"]
    assert found["count"] == 1 and found["listed"][0]["fields"] == ["target_id"]


def test_an_export_that_does_not_match_what_the_run_produced_is_never_published(
        mini, monkeypatch):
    """§8.1 [H]: the datasets are written after the audit, so a defect in the exporter
    itself would otherwise travel inside a certified bundle. The export is therefore checked
    once it exists - the only point at which it can be - and a disagreement withdraws the
    certification and the datasets with it, since an uncertified run publishes nothing."""
    original = run_module.report.examples

    def export_a_wrong_epitope(cur, sp, neg):
        table = original(cur, sp, neg)
        table.loc[0, "Epitope"] = "AAAAAAAAA"
        return table

    monkeypatch.setattr(run_module.report, "examples", export_a_wrong_epitope)
    violations = rejected(acceptance_run(mini), "export_consistency")
    assert violations["exported_rows_no_frozen_product_carries"]["count"] == 1
    assert violations["frozen_rows_that_were_not_exported"]["count"] == 1


def test_the_audit_knows_every_frozen_product_a_bundle_must_hold(mini):
    """§7.1 / §8.1: the list the audit requires is the list a certified run writes, so a
    stage product added later cannot be left out of the completeness check unnoticed."""
    bundle = acceptance_run(mini)
    written = {path.relative_to(bundle.path).as_posix()
               for stage in ("stage1", "stage2", "stage3")
               for path in (bundle.path / stage).iterdir()}
    assert written == {name for name in FROZEN_PRODUCTS if "/" in name}
    assert {"resolved_config.yaml", "inputs.json"} < set(FROZEN_PRODUCTS)


def test_an_incomplete_or_corrupt_bundle_is_a_locatable_input_error(mini):
    """§7.1, §7.2, §8.1: `tcrkit audit --run` over a bundle that is missing a stage product,
    whose Parquet or JSON cannot be read, or that is not a run bundle at all, ends in an
    input error naming the file. It never crashes and it never certifies what it could not
    read."""
    bundle = acceptance_run(mini)
    assert bundle.status == "certified_pass_with_warnings", bundle.message

    with pytest.raises(InputError, match="no Stage 3 product"):
        audit_run(mini.parent)                       # not a run bundle at all

    corrupted = {
        "stage1/evidence.parquet": b"not a parquet file",
        "stage2/feasibility_report.json": b"{ not json",
        "resolved_config.yaml": b"resolved: [config",
        "manifest.json": b"{ not json",      # read by the bundle-level checks alone
    }
    for name, content in corrupted.items():
        path = bundle.path / name
        keep = path.read_bytes()
        path.write_bytes(content)
        with pytest.raises(InputError, match=name.rsplit("/", 1)[-1]):
            audit_run(bundle.path)
        path.write_bytes(keep)

    # `manifest.json` among them: a bundle without one cannot be checked against it, and a
    # run writes one whatever its terminal status, so its absence is an incomplete bundle -
    # never a bundle to audit without the artefact and export checks.
    for name in ("stage1/coverage.parquet", "stage2/atomic_groups.parquet", "inputs.json",
                 "manifest.json"):
        path = bundle.path / name
        keep = path.read_bytes()
        path.unlink()
        with pytest.raises(InputError, match=f"missing {name}|missing .*, {name}"):
            audit_run(bundle.path)
        path.write_bytes(keep)

    assert audit_run(bundle.path).status == bundle.status   # and it is readable again


def test_a_metadata_sidecar_that_repeats_an_example_is_rejected(mini):
    """§3.2 [H] / §8.2: `example_id` identifies an exported example, so the sidecar carries
    each one once. A repeated row is reported, not collapsed into the row it duplicates: the
    audit compares the row count as well as the identities."""
    bundle = acceptance_run(mini)
    sidecar = bundle.path / "datasets" / "metadata.parquet"
    table = pd.read_parquet(sidecar)
    write_table(pd.concat([table, table.iloc[[0]]], ignore_index=True), sidecar)

    report = audit_run(bundle.path)
    assert report.status == "failed"
    (found,) = [c for c in report.checks if c.name == "export_consistency"]
    violations = found.evidence["violations"]
    assert violations["metadata_rows_with_a_repeated_example_id"]["listed"] == [
        {"example_id": table["example_id"][0], "split": table["split"][0]}]
    assert violations["metadata_row_count_that_disagrees_with_the_frozen_products"][
        "listed"] == [{"metadata_rows": len(table) + 1, "frozen_examples": len(table)}]
