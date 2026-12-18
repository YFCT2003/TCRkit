"""Spec §11 acceptance rows that the minimal closed loop answers (merge gate).

This file covers the §11 "End-to-end" row for what Ticket 07 delivers: exactly three CSVs
with the fixed columns and dtypes, 1:1 with complete identities and lineage, correct reports
and certificate, and a metadata sidecar whose `atomic_group_id` is Stage 2's own. The
injection catalogue of the §11 "Audit" row, the §11 "Reproducibility" row and the golden
content hashes belong to Ticket 08; the per-check rejections live in `test_audit.py`.
"""
import json

import pandas as pd
import pytest

from test_bundle import built
from tcrkit.report import CSV_DTYPES

pytestmark = pytest.mark.acceptance

SPLITS = ("train", "internal_test", "external_test")


@pytest.fixture
def bundle(mini):
    result = built(mini)
    assert result.status == "certified_pass_with_warnings", result.message
    return result


def test_end_to_end(bundle):
    """§11 End-to-end: exactly three CSVs (no `validation.csv`, no fold file), the first four
    columns and their dtypes, 1:1, identities and lineage, reports and certificate, and a
    metadata sidecar carrying `atomic_group_id` as Stage 2 assigned it (§1, §8.1, §8.2).
    """
    datasets = bundle.path / "datasets"
    assert sorted(p.name for p in datasets.glob("*.csv")) == [
        "external_test.csv", "internal_test.csv", "train.csv"]
    assert not list(bundle.path.rglob("validation.csv"))

    metadata = pd.read_parquet(datasets / "metadata.parquet")
    groups = pd.read_parquet(bundle.path / "stage2" / "atomic_groups.parquet")
    group_of = dict(zip(groups["cdr3_canon"], groups["atomic_group_id"]))
    positives = pd.read_parquet(bundle.path / "stage2" / "positive_split_plan.parquet")
    negatives = pd.read_parquet(bundle.path / "stage3" / "negative_assignments.parquet")

    exported = 0
    for split in SPLITS:
        table = pd.read_csv(datasets / f"{split}.csv")
        assert list(table.columns)[:4] == ["Epitope", "HLA", "CDR3beta", "Label"]
        assert table["Label"].dtype == CSV_DTYPES["Label"]
        assert int((table["Label"] == 1).sum()) == int((table["Label"] == 0).sum()) \
            == int((positives["split"] == split).sum()) > 0
        exported += len(table)

        rows = metadata[metadata["split"] == split]
        assert set(rows["example_id"]) == set(table["example_id"])
        assert rows["atomic_group_id"].tolist() == [group_of[c] for c in rows["CDR3beta"]]
        # every negative keeps the lineage §6.6 requires, every positive its label source
        assert rows.loc[rows["Label"] == 0, "target_id"].isin(set(positives["entity_id"])).all()
        assert rows.loc[rows["Label"] == 0, "tier"].between(1, 4).all()
        assert rows.loc[rows["Label"] == 1, "label_source"].str.len().gt(0).all()
    assert exported == len(positives) + len(negatives) == len(metadata)

    report = json.loads((bundle.path / "reports" / "report.json").read_text(encoding="utf-8"))
    certificate = json.loads(
        (bundle.path / "reports" / "certificate.json").read_text(encoding="utf-8"))
    audit_report = json.loads(
        (bundle.path / "reports" / "audit_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((bundle.path / "manifest.json").read_text(encoding="utf-8"))
    assert all(report[section] for section in report["report_sections"])
    assert list(certificate["known_limitations"]) == [f"L{n}" for n in range(1, 20)]
    assert audit_report["failed_checks"] == [] and audit_report["read_only"] is True
    assert manifest["certified"] is True and bundle.exit_code == 0
