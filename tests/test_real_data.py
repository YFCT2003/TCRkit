"""Stage 1 against the two real corpora in `example_data` (ruling 3 of .scratch/tcrkit-v1/spec.md).

Evidence that the normalisation rules fit real sources, and a count of every branch they
reach. The data itself is local only (46 MB, see .gitignore), so these tests skip when it
is absent. Ruling 3 and spec §10: real data may verify compatibility, but no scientific
constraint or threshold is ever tuned to it, and the tool never fills in a source's missing
metadata or label meaning - every value below is declared by the manifest, as a user would
declare it, and unknown values stay unknown.
"""
import json
import time
import tracemalloc

import pandas as pd
import pytest

from tcrkit.curation import curate
from tcrkit.distance import distance, neighbor_pairs
from tcrkit.io import sha256_file
from tcrkit.run import validate
from conftest import FIXTURES

pytestmark = pytest.mark.stage

EXAMPLE_DATA = FIXTURES.parent.parent / "example_data"
RESOURCES = FIXTURES.parent.parent / "resources"
REAL_DATA = [
    EXAMPLE_DATA / "self_model" / "training.csv",
    *(EXAMPLE_DATA / "PISTE").glob("*_data.csv"),
    RESOURCES / "ipd_imgt_hla" / "3.66.0" / "Allelelist.txt",
]


def _asset(path, role, adapter, **extra):
    label = {"piste": "Label"}.get(adapter, "label")
    table = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    counts = {k: int(n) for k, n in table[label].value_counts().items()}
    return {
        "asset_id": f"{path.parent.name}.{path.stem}",
        "namespace": path.parent.name,
        "role": role,
        "adapter": adapter,
        "path": str(path),  # absolute: the manifests are written outside the data directory
        "sha256": sha256_file(path),
        "expected_counts": {"row_count": len(table), "accepted_count": len(table),
                            "label_counts": counts},
        **extra,
    }


@pytest.fixture(scope="module")
def real_stage1(tmp_path_factory):
    """Stage 1 over `example_data/self_model` (user corpus) and `example_data/PISTE`
    (reference model history), with manifests written next to the data they describe."""
    for path in REAL_DATA:
        if not path.is_file():
            pytest.skip(f"{path} is not present (local-only input data)")
    tmp = tmp_path_factory.mktemp("real")
    piste = EXAMPLE_DATA / "PISTE"
    (tmp / "corpus_manifest.json").write_text(json.dumps({
        "schema_version": "3",
        "corpus": {
            "source": "self_model",
            # Declared by whoever writes the manifest, never inferred by the tool; what the
            # source does not state stays unknown (spec §3.1).
            "dataset_version": "unknown",
            "parser_version": "1",
            "label_semantics": {"1": "experimental_positive"},
            "acquisition_date": None,
            "source_url": None,
            "known_coverage_gaps": None,
        },
        "inputs": [_asset(
            EXAMPLE_DATA / "self_model" / "training.csv", "user_corpus", "generic_table",
            column_mapping={"cdr3b": "cdr3b", "epitope": "peptide", "hla": "mhc",
                            "label": "label", "tcr_species": "TCR_SPECIES"},
        )],
    }, indent=2), encoding="utf-8")
    (tmp / "reference_manifest.json").write_text(json.dumps({
        "schema_version": "3",
        "reference_model": {
            "model_id": "piste", "source": "PISTE", "dataset_version": "2026-10-21",
            "parser_version": "1", "coverage_status": "declared_complete",
            "label_semantics": {"0": "historical_negative", "1": "historical_positive"},
        },
        "inputs": [
            _asset(piste / f"{split}_data.csv", "reference_model", "piste",
                   split={"val": "validation"}.get(split, split))
            for split in ("train", "val", "test")
        ],
    }, indent=2), encoding="utf-8")
    config = (FIXTURES / "mini" / "config.yaml").read_text(encoding="utf-8").replace(
        "corpus_manifest: corpus_manifest.json", f"corpus_manifest: {tmp / 'corpus_manifest.json'}"
    ).replace(
        "reference_manifest: reference_manifest.json",
        f"reference_manifest: {tmp / 'reference_manifest.json'}",
    )
    (tmp / "config.yaml").write_text(config, encoding="utf-8")
    validation = validate(tmp / "config.yaml", RESOURCES)
    return validation, curate(validation)


@pytest.fixture(scope="module")
def real_evidence(real_stage1):
    return real_stage1[1].evidence


def test_real_corpora_normalise_and_every_branch_is_counted(real_stage1, tmp_path_factory):
    """Ruling 3: the actual count of each normalisation branch and rejection reason, written
    out as the compatibility evidence for this ticket."""
    validation, curation = real_stage1
    report = {
        "retention": curation.retention,
        "cdr3_reason": _counts(curation.evidence["cdr3_reason"]),
        "epitope_reason": _counts(curation.evidence["epitope_reason"]),
        "hla_reason": _counts(curation.evidence["hla_reason"]),
        "hla_completion_basis": _counts(curation.evidence["hla_completion_basis"]),
        "mhc_class": _counts(curation.evidence["mhc_class"]),
        "pkb_relation": _counts(curation.evidence["pkb_relation"]),
        "cdr3_identity_basis": _counts(curation.evidence["cdr3_identity_basis"]),
    }
    out = tmp_path_factory.getbasetemp() / "stage1_real_data.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nStage 1 on example_data -> {out}\n{json.dumps(report, indent=2)}")
    expected = sum(a["row_count"] for a in validation.assets)
    assert report["retention"]["source_records"] == report["retention"]["evidence_records"] == expected


def _counts(column):
    return {str(k): int(n) for k, n in column.value_counts().items()}


def test_real_cdr3_uses_first_c_in_both_corpora(real_evidence):
    ev = real_evidence
    raw = ev["source_cdr3b"].str.replace(r"\s+", "", regex=True).str.upper()
    valid = raw.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+")
    expected = raw.where(raw.str.startswith("C"), "C" + raw + "F").where(valid, "")
    assert (ev["cdr3_canon"] == expected).all()
    assert (ev["cdr3_padded"] == (valid & ~raw.str.startswith("C"))).all()


def test_real_identity_basis_shows_what_the_corpora_rest_on(real_evidence):
    """§4.2.2 (Rev 1.4): neither corpus declares a boundary convention, so every canonical
    CDR3beta here rests on the default compatibility assumption and none on a source
    declaration - which is exactly what the report must disclose rather than hide."""
    ev = real_evidence
    basis = ev["cdr3_identity_basis"].value_counts()
    assert set(basis.index) <= {"format_assumed", "unresolved"}
    assert (ev.loc[ev["cdr3_identity_basis"] == "format_assumed", "cdr3_canon"] != "").all()
    assert (ev.loc[ev["cdr3_identity_basis"] == "unresolved", "cdr3_canon"] == "").all()
    assert (ev["cdr3_atypical_anchor"] == "").all()   # no declaration, so no B2 row


def test_real_hla_spellings_are_both_completed(real_evidence):
    """§4.4: PISTE writes `HLA-A02:01` and self_model writes `A*02:01`; both reach the same
    two-field allele after the deterministic completion."""
    ev = real_evidence
    piste = ev[(ev["source"] == "PISTE") & (ev["source_hla"] == "HLA-A02:01")]
    self_model = ev[(ev["source"] == "self_model") & (ev["source_hla"] == "A*02:01")]
    assert len(piste) > 0 and len(self_model) > 0
    assert set(piste["hla_completion_basis"]) == {"inserted * separator"}
    assert set(self_model["hla_completion_basis"]) == {"added HLA- prefix"}
    assert set(piste["hla_two_field"]) == set(self_model["hla_two_field"]) == {"HLA-A*02:01"}


def test_real_mhc_ii_pairs_and_non_human_alleles_are_classified_not_dropped(real_evidence):
    """§4.4: `DQA1*01:02/DQB1*06:02` is class II evidence and `H-2-Db` is non-human MHC;
    both keep every source field and neither becomes a final positive."""
    ev = real_evidence
    pair = ev[ev["source_hla"] == "DQA1*01:02/DQB1*06:02"]
    mouse = ev[ev["source_hla"] == "H-2-Db"]
    assert len(pair) > 0 and len(mouse) > 0
    assert set(pair["mhc_class"]) == {"II"} and set(pair["hla_reason"]) == {"hla_class_ii_pair"}
    assert set(mouse["hla_reason"]) == {"hla_non_human"}
    assert not ev.loc[pair.index.union(mouse.index), "final_positive_eligible"].any()
    assert (pair["source_cdr3a"] != "").any()  # original fields are still there


def test_real_task_filters_do_not_remove_donor_or_pkb_evidence(real_evidence):
    """§4.2, §4.3: epitopes of other lengths and CDR3beta outside the task range are still
    donor candidates and PKB relations."""
    ev = real_evidence
    others = ev[[r == ("epitope_length_out_of_task",) for r in ev["final_positive_rejections"]]]
    assert len(others) > 0
    assert others["as_donor_eligible"].all()
    assert (others["pkb_relation"] != "").all()


def test_real_neighbor_index_cost_is_measured_and_recorded(real_stage1, tmp_path_factory):
    """Ruling 4: the cost of the neighbour index on the real, deduplicated canonical CDR3beta
    and epitope sets, at the k the configuration actually uses. A record only: no threshold
    is asserted, and nothing here is a promise about running time or data size (§10, §12 L13).
    Time is measured without tracing; peak memory is tracemalloc's peak of Python
    allocations in a second, traced call."""
    validation, curation = real_stage1
    iso = validation.config.isolation
    ev = curation.evidence
    report = {}
    for name, column, k in [("cdr3", "cdr3_canon", iso.cdr3.min_allowed_distance),
                            ("epitope", "epitope_canon", iso.epitope.min_allowed_distance)]:
        seqs = sorted(set(ev[column]) - {""})
        start = time.perf_counter()
        pairs = neighbor_pairs(seqs, k)
        seconds = time.perf_counter() - start
        tracemalloc.start()
        neighbor_pairs(seqs, k)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert all(a < b and distance(a, b) < k for a, b in pairs)
        report[name] = {"unique_sequences": len(seqs), "min_allowed_distance": k,
                        "neighbor_pairs": len(pairs), "seconds": round(seconds, 2),
                        "peak_traced_mib": round(peak / 2**20, 1)}
    out = tmp_path_factory.getbasetemp() / "neighbor_index_real_data.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nNeighbour index on example_data -> {out}\n{json.dumps(report, indent=2)}")


def test_real_reference_exposure_states_and_coverage_are_counted(real_stage1, tmp_path_factory):
    """Ticket 04, §4.8, §8.2: the actual four-state distribution and coverage status on the
    real PISTE reference corpus, which writes CDR3beta that do not end in F and HLA as
    `HLA-A02:01`. PISTE declares `declared_complete`, so it must never be treated as
    `verified_complete` in a strict Reference-Unseen guarantee (ruling 3)."""
    _, curation = real_stage1
    report = {
        "coverage": curation.coverage.to_dict("records"),
        "exposure_report": curation.exposure_report,
        "states_by_dimension": {
            dimension: {state: int(n) for state, n in sorted(group["state"].value_counts().items())}
            for dimension, group in curation.exposure.groupby("dimension")
        },
    }
    out = tmp_path_factory.getbasetemp() / "exposure_real_data.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nExposure on example_data -> {out}\n{json.dumps(report['states_by_dimension'], indent=2)}")

    piste = curation.exposure_report["models"]["PISTE"]
    assert piste["declared_coverage_status"] == "declared_complete"
    assert piste["coverage_status"] != "verified_complete"
    assert curation.exposure_report["verified_complete_models"] == []
    # A non-F ending alone no longer implies an unverifiable record.
    exposure = curation.exposure
    unknown = exposure["role"].isin(["train", "validation"]) & (exposure["state"] == "unverifiable")
    assert piste["development_exposure"]["unverifiable_records"] == (
        exposure.loc[unknown, "evidence_id"].nunique()
    )
    assert set(piste["by_split"]) == {"train", "validation", "test"}
    for split in piste["by_split"].values():
        assert sum(split["dimensions"]["cdr3"].values()) == split["records"]
        if split["unverifiable_records"]:
            assert split["unverifiable_reasons"]
