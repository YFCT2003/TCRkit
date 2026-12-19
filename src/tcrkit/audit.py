"""Stage 4 - the independent audit (spec §7.1, §7.2).

The audit recomputes the hard conditions from the frozen inputs, the frozen stage products
and the resolved configuration. It never trusts a `passed` flag an upstream module wrote
(§7.1), and it is **read-only**: it verifies and reports, and modifies, repairs and
recomputes no stage product whatsoever (§7.1, §6.6). When it finds a generated negative
illegal the run ends as `failed` - an implementation defect of Stage 3 - and the fix is to
rerun Stage 3 on the frozen upstream products, never to patch the product in place (§6.6).

Independence is a property of the implementation and of the tests, not of who wrote which
file (`.scratch/tcrkit-v1/spec.md` ruling 8). Two things follow, and both are deliberate:

- **This module imports neither `split.py` nor `negatives.py`.** The splitting and sampling
  implementations of the production path are therefore unavailable here at the module
  dependency level, and every conclusion about them is recomputed from the products
  themselves (§7.1, architecture §5). The three split names, the pairs of splits the
  isolation constraints cover, the four-state table, the antigen taxonomy and the tier
  predicate are all written out again here.
- The near-sequence recheck does **not** use `distance.neighbor_pairs`: it compares every
  pair the constraint covers directly, in blocks, with no deletion-variant index, no
  clustering and no sampling (§5.2, §7.1). `distance.py` is not imported either.

Each check reports the independence level it actually has - `independent_impl`,
`shared_impl` or `input_only` - and never claims more than the implementation gives (§7.1).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from tcrkit import identity
from tcrkit.config import Config, resolved_config

# The audit's own copy of the names and relations it checks: reading them from the modules
# under audit would make the check a restatement of the implementation (§7.1).
SPLITS = ("train", "internal_test", "external_test")
TEST_SPLITS = ("internal_test", "external_test")
CDR3_ISOLATED_PAIRS = (("train", "internal_test"), ("train", "external_test"),
                       ("internal_test", "external_test"))
# Internal's epitopes must appear in Training, so only External is isolated on the peptide
# axis; External vs Internal is the redundant check §5.1 offers the audit.
EPITOPE_ISOLATED_PAIRS = (("train", "external_test"), ("internal_test", "external_test"))
DEV_ROLES = ("train", "validation")

INDEPENDENT = "independent_impl"
SHARED = "shared_impl"
INPUT_ONLY = "input_only"

CERTIFIED_PASS = "certified_pass"
CERTIFIED_PASS_WITH_WARNINGS = "certified_pass_with_warnings"
FAILED = "failed"

CONFIRMED = "confirmed_exposure"
POSSIBLE = "possible_exposure"
NOT_FOUND = "no_exposure_found"
UNVERIFIABLE = "unverifiable"

DIMENSIONS: dict[str, tuple[str, ...]] = {
    "exact_triplet": ("cdr3_canon", "epitope_canon", "hla_canon"),
    "tcr_epitope": ("cdr3_canon", "epitope_canon"),
    "pmhc": ("epitope_canon", "hla_canon"),
    "cdr3": ("cdr3_canon",),
    "epitope": ("epitope_canon",),
}
NEAR_DIMENSIONS: dict[str, tuple[str, str]] = {
    "near_cdr3": ("cdr3_canon", "cdr3"),
    "near_epitope": ("epitope_canon", "epitope"),
}

LU9_V1_CATEGORIES = ("Cancer", "HBV", "HHV", "HIV", "Influenza", "Other",
                     "SARS-CoV-1", "SARS-CoV-2", "YFV")
AMBIGUOUS = "ambiguous"
UNKNOWN = "unknown"

TIER_NAMES = {1: "cross_mhc_class", 2: "cross_mhc_i_allele", 3: "cross_antigen_type",
              4: "random_reshuffling"}

# How many offending items a check lists before it only counts them.
_CAP = 50
# Rows of one distance block; only the block is held in memory at a time.
_BLOCK = 256

# The exported columns this module compares with the frozen products, written out here
# rather than imported from the export module it judges (§7.1, §8.2).
EXPORTED_COLUMNS = ("Epitope", "HLA", "CDR3beta", "Label")
EXPORTED_LINEAGE = ("target_id", "tier", "tier_name", "phase", "donor_used_count",
                    "donor_evidence_ids")
EXPORT_VERIFIED = (
    "every exported row is a row of the frozen Stage 2 or Stage 3 product and every frozen "
    "row was exported - the same first four columns, label and content-derived identity - "
    "and the metadata sidecar carries each example's entity, Atomic Group and, for a "
    "generated negative, the lineage the product recorded"
)

NEAR_METHOD = (
    "blocked exhaustive pairwise Levenshtein (rapidfuzz.process.cdist with an early-exit "
    "cutoff) over every pair the constraint covers, plus set intersection for distance 0; "
    "no deletion-variant index, no clustering, no cluster representative and no sampling"
)


@dataclass(frozen=True)
class CheckResult:
    """One row of the §7.1 table: what was verified, how independently, and what was found."""

    name: str
    passed: bool
    independence: str
    verified: str
    evidence: dict


@dataclass(frozen=True)
class AuditReport:
    checks: tuple[CheckResult, ...]
    status: str            # certified_pass | certified_pass_with_warnings | failed
    warnings: tuple[dict, ...]

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks if not c.passed)

    def as_dict(self, run_id: str) -> dict:
        """The `audit_report.json` content, independent of the production report (§8.1)."""
        return {
            "run_id": run_id,
            "status": self.status,
            "certified": self.status != FAILED,
            "read_only": True,
            "independence_levels": {
                "independent_impl": "recomputed by an implementation other than the "
                                    "production path's",
                "shared_impl": "recomputed, but over conclusions the production path's own "
                               "canonicalisation produced",
                "input_only": "checked against the frozen inputs and products themselves",
            },
            "checks": [
                {"check": c.name, "passed": c.passed, "independence": c.independence,
                 "verified": c.verified, "evidence": c.evidence}
                for c in self.checks
            ],
            "failed_checks": [c.name for c in self.failures],
            "warnings": list(self.warnings),
            "note": "the audit verifies and reports only; it modifies, repairs and "
                    "recomputes no stage product (§7.1). A failed check means the run "
                    "cannot be certified and Stage 3 must be rerun on the frozen upstream "
                    "products - never patched in place (§6.6)",
        }


def audit(cfg: Config, cur, sp, neg, inputs: list[dict]) -> AuditReport:
    """Recompute every §7.1 check over the frozen products. Nothing is written.

    `cur`, `sp` and `neg` are the frozen Stage 1, Stage 2 and Stage 3 products and `inputs`
    the validated input records; they are deliberately not annotated, because this module
    must not import the modules that produce them (§7.1).
    """
    checks = [
        _source_lineage(cur, sp, neg),
        _eligibility(cfg, cur, sp, neg),
        _boundary_standardisation(cur),
        _exact_conflicts(sp, neg),
        _pkb_conflicts(cur, sp, neg),
        _split_isolation(cfg, sp, neg),
        _near_sequence(cfg, sp, neg),
        _reference_exposure(cfg, cur, sp, neg, inputs),
        _tier_correctness(cur, sp, neg),
        _negative_lineage(cur, neg),
        _class_balance(sp, neg),
        _reproducibility(cfg, cur, sp, neg, inputs),
    ]
    warnings = _warnings(cur, inputs)
    status = (FAILED if any(not c.passed for c in checks)
              else CERTIFIED_PASS_WITH_WARNINGS if warnings else CERTIFIED_PASS)
    return AuditReport(checks=tuple(checks), status=status, warnings=tuple(warnings))


# --- helpers ----------------------------------------------------------------------------


def _result(name: str, independence: str, verified: str, problems: dict,
            measured: dict) -> CheckResult:
    """One check's result: it passed exactly when it found nothing to report."""
    found = {k: v for k, v in problems.items() if v}
    return CheckResult(
        name=name, passed=not found, independence=independence, verified=verified,
        evidence={**measured, "violations": {k: _cap(v) for k, v in found.items()}},
    )


def _cap(items) -> dict:
    listed = list(items)
    return {"count": len(listed), "listed": listed[:_CAP],
            **({"truncated": True} if len(listed) > _CAP else {})}


def _receptors(sp, neg, split: str) -> set[str]:
    """Every CDR3beta this split holds: its positives, its generated negatives and the
    donors allocated to it, donor-only receptors included (§5.1 [H], §5.3)."""
    return (set(sp.positives.loc[sp.positives["split"] == split, "cdr3_canon"])
            | set(neg.rows.loc[neg.rows["split"] == split, "cdr3_canon"])
            | set(sp.donors.loc[sp.donors["split"] == split, "cdr3_canon"])) - {""}


def _epitopes(sp, neg, split: str) -> set[str]:
    return (set(sp.positives.loc[sp.positives["split"] == split, "epitope_canon"])
            | set(neg.rows.loc[neg.rows["split"] == split, "epitope_canon"])) - {""}


def _forbidden_pairs(left: set[str], right: set[str], k: int) -> list[tuple[str, str]]:
    """Every pair (x in `left`, y in `right`) at Levenshtein distance < k.

    Distance 0 is the identity of a sequence with itself and is taken by set intersection;
    the rest is a direct, blocked all-pairs comparison with an early-exit cutoff. Every pair
    the constraint covers is compared: no index narrows the candidates, no cluster
    representative stands in for its members and nothing is sampled (§5.2 [H], §7.1).
    """
    found = [(s, s) for s in sorted(left & right)]
    radius = k - 1
    if radius < 1 or not left or not right:
        return found
    rows, columns = sorted(left), sorted(right)
    dtype = np.uint8 if radius < 255 else np.uint32
    for start in range(0, len(rows), _BLOCK):
        block = rows[start:start + _BLOCK]
        matrix = process.cdist(block, columns, scorer=Levenshtein.distance,
                               score_cutoff=radius, dtype=dtype, workers=-1)
        for i, j in zip(*np.nonzero(matrix <= radius)):
            x, y = block[i], columns[j]
            if x != y:
                found.append((x, y))
    return sorted(found)


def artefact_identity(run_dir: Path) -> CheckResult:
    """§7.1 Reproducibility, product side: the bundle on disk is the bundle the manifest
    names (`independent_impl`).

    Every checksum is recomputed here from the bytes, with this module's own digest rather
    than the helper that wrote them, and compared with `manifest.json`. A run being built
    cannot be checked this way - its files are written after the audit - so this belongs to
    an audit of an existing bundle, where it is the only thing that can tell a product that
    was replaced after certification from one that was not. The input files are checked too,
    when they are still where the manifest says they are; an input that has moved is
    reported as unavailable, not as a mismatch.
    """
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    changed, missing, unavailable = [], [], []
    for name, entry in sorted(manifest["files"].items()):
        path = run_dir / name
        if not path.is_file():
            missing.append({"file": name})
            continue
        digest = _digest_of(path)
        if digest != entry["sha256"]:
            changed.append({"file": name, "recorded": entry["sha256"],
                            "recomputed": digest})
    for asset in manifest["inputs"]:
        path = Path(asset["path"])
        if not path.is_file():
            unavailable.append({"asset_id": asset["asset_id"], "path": asset["path"]})
            continue
        digest = _digest_of(path)
        if digest != asset["sha256"]:
            changed.append({"file": asset["path"], "asset_id": asset["asset_id"],
                            "recorded": asset["sha256"], "recomputed": digest})
    return _result(
        "artefact_identity", INDEPENDENT,
        "every file the manifest names is still the file it names, by a checksum recomputed "
        "from the bytes; so is every input file still in place (§7.1, §8.1)",
        {"files_whose_checksum_changed": changed, "files_the_manifest_names_but_are_gone":
            missing},
        {"files_checked": len(manifest["files"]), "inputs_checked":
            len(manifest["inputs"]) - len(unavailable),
         "inputs_no_longer_at_their_recorded_path": unavailable,
         "note": "an input that has moved cannot be rechecked and is reported here, not "
                 "counted as a mismatch; the manifest keeps its checksum either way"},
    )


def export_consistency(run_dir: Path, sp, neg) -> CheckResult:
    """§7.1 / §8.1 [H], export side: the three CSVs and the metadata sidecar are the frozen
    Stage 2 and Stage 3 products, row for row (`input_only`).

    `artefact_identity` above shows a file is the file the manifest names; this shows the
    content is the content the products hold - the same rows, the same first four columns and
    label, the same identities and Atomic Group, and, on every generated negative, the same
    lineage (§6.6, §8.2). Neither the exporter nor its column lists are read here: the
    expected rows are rebuilt from the products, and the columns compared are named in this
    module. Like `artefact_identity` this belongs to an audit of an existing bundle, since a
    run writes its datasets after the audit has passed.
    """
    datasets = Path(run_dir) / "datasets"
    if not datasets.is_dir():
        return _result(
            "export_consistency", INPUT_ONLY, EXPORT_VERIFIED, {},
            {"note": "this run exported no dataset, which only a certified run does (§8.1); "
                     "there is nothing here that could disagree with the products"})

    expected_rows, expected_by_id = _expected_examples(sp, neg)
    unreadable: list[dict] = []
    exported_rows: Counter = Counter()
    exported_by_id: dict[str, dict] = {}
    per_split: dict[str, dict] = {}

    for split in SPLITS:
        path = datasets / f"{split}.csv"
        try:
            table = pd.read_csv(path, dtype=str, keep_default_na=False)
            rows = [(split, epitope, hla, cdr3, int(label), example_id)
                    for epitope, hla, cdr3, label, example_id
                    in zip(table["Epitope"], table["HLA"], table["CDR3beta"],
                           table["Label"], table["example_id"])]
        except (OSError, KeyError, ValueError) as e:
            unreadable.append({"file": f"datasets/{split}.csv",
                               "error": f"{type(e).__name__}: {e}"})
            continue
        exported_rows.update(rows)
        per_split[split] = {"csv_rows": len(rows)}

    sidecar_rows = 0
    repeated_ids: list[dict] = []
    try:
        sidecar = pd.read_parquet(datasets / "metadata.parquet")
        records = sidecar.to_dict("records")
        sidecar_rows = len(records)
        for r in records:
            example_id = str(r["example_id"])
            # The sidecar is keyed by `example_id` below, so a repeated one would be
            # overwritten and vanish from the comparison. §3.2 [H] makes the identity unique;
            # a repetition is reported here rather than silently collapsed.
            if example_id in exported_by_id:
                repeated_ids.append({"example_id": example_id,
                                     "split": _cell(r.get("split"))})
            exported_by_id[example_id] = r
    except (OSError, KeyError, ValueError) as e:
        unreadable.append({"file": "datasets/metadata.parquet",
                           "error": f"{type(e).__name__}: {e}"})

    unexpected = [{"split": row[0], "row": list(row[1:]), "times": n}
                  for row, n in sorted((exported_rows - expected_rows).items())]
    unexported = [{"split": row[0], "row": list(row[1:]), "times": n}
                  for row, n in sorted((expected_rows - exported_rows).items())]
    disagreeing, not_in_sidecar = [], []
    for example_id, record in sorted(expected_by_id.items()):
        found = exported_by_id.get(example_id)
        if found is None:
            not_in_sidecar.append({"example_id": example_id, "split": record["split"]})
            continue
        fields = [field for field, value in record.items()
                  if _cell(found.get(field)) != _cell(value)]
        if fields:
            disagreeing.append({"example_id": example_id, "split": record["split"],
                                "fields": fields,
                                "frozen": {f: record[f] for f in fields},
                                "exported": {f: found.get(f) for f in fields}})
    extra_in_sidecar = sorted(set(exported_by_id) - set(expected_by_id))
    # The row count itself, not only the identities: a sidecar holding one example twice is
    # the same length as the products only if another is missing (§8.2).
    wrong_row_count = ([] if unreadable or sidecar_rows == len(expected_by_id) else
                       [{"metadata_rows": sidecar_rows,
                         "frozen_examples": len(expected_by_id)}])

    for split in per_split:
        per_split[split].update(
            positives=int((sp.positives["split"] == split).sum()),
            negatives=int((neg.rows["split"] == split).sum()),
            metadata_rows=sum(1 for r in exported_by_id.values() if r.get("split") == split))

    return _result(
        "export_consistency", INPUT_ONLY, EXPORT_VERIFIED,
        {"datasets_that_cannot_be_read": unreadable,
         "exported_rows_no_frozen_product_carries": unexpected,
         "frozen_rows_that_were_not_exported": unexported,
         "metadata_rows_that_disagree_with_the_frozen_products": disagreeing,
         "frozen_examples_missing_from_the_metadata_sidecar": not_in_sidecar,
         "metadata_rows_no_frozen_product_carries": extra_in_sidecar,
         "metadata_rows_with_a_repeated_example_id": repeated_ids,
         "metadata_row_count_that_disagrees_with_the_frozen_products": wrong_row_count},
        {"metadata_rows_read": sidecar_rows,
         "frozen_examples": len(expected_by_id),
         "per_split": per_split,
         "compared_fields": ["split", *EXPORTED_COLUMNS, "example_id", "entity_id",
                             "atomic_group_id", *EXPORTED_LINEAGE],
         "note": "the lineage columns are compared on generated negatives, which are the "
                 "rows that carry one (§6.6)"},
    )


def _expected_examples(sp, neg) -> tuple[Counter, dict[str, dict]]:
    """The rows the three CSVs and the sidecar must hold, rebuilt from the frozen products.

    The identity of an exported example is a function of its content (§3.2), so it is
    recomputed here from the products rather than taken from the export.
    """
    group_of = dict(zip(sp.groups["cdr3_canon"], sp.groups["atomic_group_id"]))
    records: list[dict] = []
    for p in sp.positives.itertuples(index=False):
        records.append({"split": p.split, "Epitope": p.epitope_canon, "HLA": p.hla_canon,
                        "CDR3beta": p.cdr3_canon, "Label": 1, "entity_id": p.entity_id,
                        "atomic_group_id": p.atomic_group_id})
    for n in neg.rows.itertuples(index=False):
        records.append({"split": n.split, "Epitope": n.epitope_canon, "HLA": n.hla_canon,
                        "CDR3beta": n.cdr3_canon, "Label": 0,
                        "entity_id": identity.entity_id(n.cdr3_canon, n.epitope_canon,
                                                        n.hla_canon),
                        "atomic_group_id": group_of.get(n.cdr3_canon, ""),
                        **{field: getattr(n, field) for field in EXPORTED_LINEAGE}})
    rows: Counter = Counter()
    by_id: dict[str, dict] = {}
    for record in records:
        example_id = identity.example_id(record["split"], record["Label"],
                                         record["CDR3beta"], record["Epitope"],
                                         record["HLA"])
        rows[(record["split"], *(record[c] for c in EXPORTED_COLUMNS), example_id)] += 1
        by_id[example_id] = {**record, "example_id": example_id}
    return rows, by_id


def _cell(value):
    """One exported or frozen value, in a form the two sides can be compared in."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(str(v) for v in value)
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return str(value)


def _digest_of(path: Path) -> str:
    """This module's own sha256 of a file, not the one that wrote the manifest (§7.1)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --- Source lineage (input_only) ----------------------------------------------------------


def _source_lineage(cur, sp, neg) -> CheckResult:
    """§7.1 Source lineage: every final record traces back to its original evidence, and the
    identity mappings it was built on still hold.

    The datasets are written from these two frozen products row by row, so auditing the
    products is auditing the exported records; the manifest's checksums tie the exported
    files to this state (§8.1).
    """
    ev = cur.evidence
    by_entity = defaultdict(list)
    for entity, cdr3, epitope, hla, eligible, evidence_id in zip(
            ev["entity_id"], ev["cdr3_canon"], ev["epitope_canon"], ev["hla_canon"],
            ev["final_positive_eligible"], ev["evidence_id"]):
        if entity:
            by_entity[entity].append((cdr3, epitope, hla, bool(eligible), evidence_id))

    group_of = dict(zip(sp.groups["cdr3_canon"], sp.groups["atomic_group_id"]))
    reliable = {cdr3 for cdr3, ok in zip(ev["cdr3_canon"], ev["reliable_positive"]) if ok}
    evidence_of = dict(zip(ev["evidence_id"], ev["cdr3_canon"]))

    untraceable, wrong_identity, wrong_group = [], [], []
    for p in sp.positives.itertuples(index=False):
        backing = [e for e in by_entity.get(p.entity_id, ()) if e[3]]
        if not backing:
            untraceable.append({"entity_id": p.entity_id, "reason": "no eligible Evidence "
                                "Record carries this canonical entity"})
            continue
        triplet = (p.cdr3_canon, p.epitope_canon, p.hla_canon)
        if any(e[:3] != triplet for e in backing):
            wrong_identity.append({"entity_id": p.entity_id, "positive": list(triplet)})
        if p.entity_id != identity.entity_id(*triplet):
            wrong_identity.append({"entity_id": p.entity_id, "expected":
                                   identity.entity_id(*triplet)})
        if group_of.get(p.cdr3_canon) != p.atomic_group_id:
            wrong_group.append({"cdr3": p.cdr3_canon, "on_positive": p.atomic_group_id,
                                "in_groups": group_of.get(p.cdr3_canon)})

    targets = set(sp.positives["entity_id"])
    unknown_target, donor_not_traceable = [], []
    for n in neg.rows.itertuples(index=False):
        if n.target_id not in targets:
            unknown_target.append({"target_id": n.target_id, "split": n.split})
        ids = list(n.donor_evidence_ids)
        if not ids or any(evidence_of.get(i) != n.cdr3_canon for i in ids):
            donor_not_traceable.append({"cdr3": n.cdr3_canon, "donor_evidence_ids": ids})
        elif n.cdr3_canon not in reliable:
            donor_not_traceable.append({"cdr3": n.cdr3_canon,
                                        "reason": "donor has no reliable positive evidence"})

    return _result(
        "source_lineage", INPUT_ONLY,
        "every final positive traces to an eligible Evidence Record of the same canonical "
        "triplet, every negative to a target of the frozen split and to donor evidence of "
        "its own receptor, and every identity mapping is the one the identity rules give",
        {"positives_without_evidence": untraceable,
         "positives_with_a_different_identity": wrong_identity,
         "atomic_group_id_disagrees_with_the_group_table": wrong_group,
         "negatives_whose_target_is_not_a_frozen_positive": unknown_target,
         "negatives_whose_donor_evidence_does_not_trace": donor_not_traceable},
        {"positives": int(len(sp.positives)), "negatives": int(len(neg.rows)),
         "evidence_records": int(len(ev))},
    )


# --- Eligibility (shared_impl) ------------------------------------------------------------


def _eligibility(cfg: Config, cur, sp, neg) -> CheckResult:
    """§7.1 Eligibility: the positives, the donors, their HLA and their sequences satisfy the
    policies of §4.2-§4.6.

    `shared_impl`, and no higher: the task window of §4.7, the two-field class I restriction
    and the named identity basis are recomputed here from the frozen canonical columns, but
    the §4.2-§4.6 eligibility verdicts themselves (`final_positive_eligible`,
    `as_donor_eligible`, `multi_target`) are read from Stage 1 and are not recomputed -
    `evidence.not_recomputed_here` says so in the report rather than leaving the level to
    be read as more than it is (§7.1 [H]). What those verdicts rest on is rechecked by the
    boundary, conflict and known-binder checks, and the hand-written expectation tests guard
    the shared canonicalisation step against a common error (ruling 8).
    """
    ev = cur.evidence
    eligible = ev[ev["final_positive_eligible"]]
    by_entity = {e: g for e, g in eligible.groupby("entity_id")}
    length_range = cfg.task.cdr3_length_range

    not_eligible, off_task, no_basis = [], [], []
    for p in sp.positives.itertuples(index=False):
        rows = by_entity.get(p.entity_id)
        if rows is None:
            not_eligible.append({"entity_id": p.entity_id})
            continue
        # Every eligible record of the entity has to agree with the task, not just one of
        # them: a disagreeing row would otherwise be hidden behind its neighbour.
        if not (rows["mhc_class"] == "I").all() or not rows["hla_two_field"].all():
            off_task.append({"entity_id": p.entity_id, "hla": p.hla_canon,
                             "mhc_class": sorted(set(rows["mhc_class"])),
                             "two_field": sorted(set(rows["hla_two_field"]))})
        if len(p.epitope_canon) not in cfg.task.epitope_lengths:
            off_task.append({"entity_id": p.entity_id, "epitope_length": len(p.epitope_canon)})
        if length_range is not None and not (
                length_range[0] <= len(p.cdr3_canon) <= length_range[1]):
            off_task.append({"entity_id": p.entity_id, "cdr3_length": len(p.cdr3_canon)})
        named = {identity.SOURCE_DECLARED, identity.FORMAT_ASSUMED}
        if not set(rows["cdr3_identity_basis"]) & named:
            no_basis.append({"entity_id": p.entity_id,
                             "cdr3_identity_basis": sorted(set(rows["cdr3_identity_basis"]))})

    donors = set(sp.donors["cdr3_canon"])
    allowed = set(ev.loc[ev["as_donor_eligible"], "cdr3_canon"])
    multi_target = set(ev.loc[ev["multi_target"], "cdr3_canon"])
    ineligible_donors = sorted(donors - allowed)
    multi_target_donors = sorted(donors & multi_target)
    used = set(neg.rows["cdr3_canon"])
    used_but_not_allocated = sorted(used - donors)

    return _result(
        "eligibility", SHARED,
        "every final positive is Final-Positive eligible on a two-field class I "
        "restriction, within the configured epitope and CDR3beta lengths and on a named "
        "identity basis; every allocated and every used donor is AS-Donor eligible and no "
        "known multi-target receptor is a donor (§4.2-§4.7)",
        {"positives_not_eligible": not_eligible,
         "positives_outside_the_configured_task": off_task,
         "positives_without_a_named_identity_basis": no_basis,
         "donors_not_eligible": ineligible_donors,
         "multi_target_donors": multi_target_donors,
         "donors_used_but_not_allocated": used_but_not_allocated},
        {"positives": int(len(sp.positives)), "allocated_donors": len(donors),
         "donors_used": len(used),
         "task": {"epitope_lengths": list(cfg.task.epitope_lengths),
                  "cdr3_length_range": length_range,
                  "cross_reactivity": cfg.task.cross_reactivity},
         "recomputed_here": ["the §4.7 task window (epitope and CDR3beta lengths)",
                             "the two-field class I restriction",
                             "a named CDR3beta identity basis",
                             "donor allocation and donor use against the eligible set"],
         "not_recomputed_here": {
             "columns": ["final_positive_eligible", "as_donor_eligible", "multi_target"],
             "note": "the §4.2-§4.6 verdicts are read from the frozen Stage 1 evidence; "
                     "this check verifies that Stage 2 and Stage 3 used no row Stage 1 "
                     "excluded, not that those verdicts are themselves right. The records "
                     "behind them are rechecked by boundary_standardisation, "
                     "exact_conflicts and pkb_conflicts (§7.1 [H])"}},
    )


# --- Boundary standardisation (independent_impl) -------------------------------------------


def _boundary_standardisation(cur) -> CheckResult:
    """§7.1 Boundary standardisation (Rev 1.4): every canonical CDR3beta's identity basis and
    conversion basis is locatable row by row, no canonical identity rests on an unnamed
    basis, the real residues §4.2.3 B2 keeps are not rewritten, no B5 record reaches the
    strict task or the PKB, and the disclosed counts are the measured ones.

    The counts are recomputed here from the Evidence Records and compared with the frozen
    `data_retention` product, which `report.json` transcribes unchanged - so agreement with
    it is agreement with the report, and the audit still never reads the production report
    (§8.1, §8.2).
    """
    ev = cur.evidence
    unnamed, rewritten, unresolved_in_task, unresolved_in_pkb, bad_state = [], [], [], [], []
    for r in ev.itertuples(index=False):
        if r.cdr3_canon:
            if r.cdr3_identity_basis not in (identity.SOURCE_DECLARED, identity.FORMAT_ASSUMED):
                bad_state.append({"evidence_id": r.evidence_id,
                                  "cdr3_identity_basis": r.cdr3_identity_basis})
            if not r.cdr3_conversion_basis:
                unnamed.append({"evidence_id": r.evidence_id, "cdr3": r.cdr3_canon})
            raw = "".join(str(r.source_cdr3b).split()).upper()
            # B2 / B4: the residues are the source's own. Only an `anchor_trimmed_cf`
            # declaration adds residues, and then exactly the two it names.
            expected = (f"C{raw}F" if r.cdr3_boundary_convention == identity.ANCHOR_TRIMMED_CF
                        else raw)
            if r.cdr3_canon != expected:
                rewritten.append({"evidence_id": r.evidence_id, "source": raw,
                                  "canonical": r.cdr3_canon,
                                  "declared": r.cdr3_boundary_convention})
        else:
            if r.cdr3_identity_basis != identity.UNRESOLVED:
                bad_state.append({"evidence_id": r.evidence_id,
                                  "cdr3_identity_basis": r.cdr3_identity_basis})
            if r.final_positive_eligible or r.as_donor_eligible:
                unresolved_in_task.append({"evidence_id": r.evidence_id})
            if r.pkb_relation:
                unresolved_in_pkb.append({"evidence_id": r.evidence_id,
                                          "pkb_relation": r.pkb_relation})

    measured = {
        "cdr3_identity_basis": dict(Counter(ev["cdr3_identity_basis"])),
        "cdr3_atypical_anchor": dict(Counter(a for a in ev["cdr3_atypical_anchor"] if a)),
        "cdr3_anchor_restored_from_declaration": int(sum(
            1 for convention, canon in zip(ev["cdr3_boundary_convention"], ev["cdr3_canon"])
            if convention == identity.ANCHOR_TRIMMED_CF and canon)),
    }
    disclosed = {key: cur.retention.get(key) for key in measured}
    disagreeing = [{"count": key, "measured": measured[key], "disclosed": disclosed[key]}
                   for key in measured if measured[key] != disclosed[key]]

    return _result(
        "boundary_standardisation", INDEPENDENT,
        "every canonical CDR3beta carries a named conversion basis and one of the two "
        "resolved identity states; the source's own residues are kept verbatim except where "
        "an `anchor_trimmed_cf` declaration restores exactly C and F; no `unresolved` record "
        "reaches the strict task or the PKB; and the disclosed counts are the measured ones",
        {"canonical_identities_without_a_named_basis": unnamed,
         "sequences_rewritten_without_a_declaration": rewritten,
         "unresolved_records_in_the_strict_task": unresolved_in_task,
         "unresolved_records_with_a_pkb_relation": unresolved_in_pkb,
         "identity_basis_inconsistent_with_the_canonical_form": bad_state,
         "disclosed_counts_that_disagree": disagreeing},
        {"measured_counts": measured,
         "reliable_positives_without_canonical_identity": int(
             cur.retention.get("reliable_positives_without_canonical_identity", 0))},
    )


# --- Exact conflicts (independent_impl) -----------------------------------------------------


def _exact_conflicts(sp, neg) -> CheckResult:
    """§7.1 Exact conflicts: no final positive/negative label conflict and no repeated
    negative triplet.

    Global uniqueness is read off the generated triplets themselves rather than derived from
    the §6.4 argument that the construction makes it impossible (§6.4 L4, §7.1).
    """
    negatives = list(zip(neg.rows["epitope_canon"], neg.rows["hla_canon"],
                         neg.rows["cdr3_canon"]))
    positives = set(zip(sp.positives["epitope_canon"], sp.positives["hla_canon"],
                        sp.positives["cdr3_canon"]))
    repeated = [{"triplet": list(t), "times": n}
                for t, n in sorted(Counter(negatives).items()) if n > 1]
    conflicting = [{"triplet": list(t)} for t in sorted(set(negatives) & positives)]
    return _result(
        "exact_conflicts", INDEPENDENT,
        "no triplet carries both labels in the final datasets, and every generated negative "
        "triplet occurs exactly once across all three splits",
        {"triplets_labelled_both_1_and_0": conflicting,
         "repeated_negative_triplets": repeated},
        {"negative_triplets": len(negatives), "distinct_negative_triplets": len(set(negatives)),
         "positive_triplets": len(positives)},
    )


# --- PKB conflicts (independent_impl) ---------------------------------------------------------


def _binders(evidence: pd.DataFrame) -> tuple[dict[str, set[str]], dict[tuple[str, str], str]]:
    """`Binders(E)` rebuilt from the raw evidence columns (§4.5).

    Independent of `pkb.py` and of the `pkb_relation` column: the relation is re-derived
    from what §4.5 says makes one - reliable positive evidence with a canonical receptor and
    peptide, Full when the pinned release confirms the restriction and Partial otherwise.
    """
    binders: defaultdict[str, set[str]] = defaultdict(set)
    reason: dict[tuple[str, str], str] = {}
    rows = evidence.loc[evidence["reliable_positive"] & (evidence["cdr3_canon"] != "")
                        & (evidence["epitope_canon"] != ""),
                        ["cdr3_canon", "epitope_canon", "hla_confirmed"]]
    for cdr3, epitope, confirmed in rows.itertuples(index=False, name=None):
        binders[epitope].add(cdr3)
        relation = "full" if confirmed else "partial"
        if reason.get((cdr3, epitope)) != "full":
            reason[(cdr3, epitope)] = relation
    return dict(binders), reason


def _pkb_conflicts(cur, sp, neg) -> CheckResult:
    """§7.1 PKB conflicts: every negative passes §6.4 L3, and the exclusion counts are
    verifiable separately for Full and Partial relations (§8.2)."""
    binders, reason = _binders(cur.evidence)
    contradicted = [
        {"split": n.split, "epitope": n.epitope_canon, "cdr3": n.cdr3_canon,
         "relation": reason.get((n.cdr3_canon, n.epitope_canon))}
        for n in neg.rows.itertuples(index=False)
        if n.cdr3_canon in binders.get(n.epitope_canon, ())
    ]

    # The per-pMHC exclusion counts each row carries, recomputed from this index and the
    # frozen donor allocation.
    disagreeing = []
    pools = {s: set(sp.donors.loc[sp.donors["split"] == s, "cdr3_canon"]) for s in SPLITS}
    for (split, epitope), rows in neg.rows.groupby(["split", "epitope_canon"]):
        excluded = pools[split] & binders.get(epitope, set())
        counts = Counter(reason[(cdr3, epitope)] for cdr3 in excluded)
        recorded = (int(rows["l3_excluded_full"].iloc[0]), int(rows["l3_excluded_partial"].iloc[0]))
        if recorded != (counts["full"], counts["partial"]):
            disagreeing.append({"split": split, "epitope": epitope, "recorded": list(recorded),
                                "recomputed": [counts["full"], counts["partial"]]})

    return _result(
        "pkb_conflicts", INDEPENDENT,
        "no generated negative names a known binder of its epitope, and the Full and Partial "
        "exclusion counts disclosed per pMHC are the recomputed ones (§6.4 L3)",
        {"negatives_contradicting_a_known_binder": contradicted,
         "l3_exclusion_counts_that_disagree": disagreeing},
        {"epitopes_with_known_binders": len(binders),
         "binder_relations": {"full": sum(1 for r in reason.values() if r == "full"),
                              "partial": sum(1 for r in reason.values() if r == "partial")}},
    )


# --- Split isolation (shared_impl) ---------------------------------------------------------


def _split_isolation(cfg: Config, sp, neg) -> CheckResult:
    """§7.1 Split isolation: positives, negatives and the donors actually used satisfy the
    split conditions of §5.1 and §5.3 that are not about sequence distance.

    The distance part is the independent near-sequence check below; here are the conditions
    that read identities: indivisible Atomic Groups, Internal's epitopes seen in Training,
    no shared exact triplet or TCR-epitope pair, donors from the receptor's own split, and
    the configured minimum sizes.
    """
    positives, donors = sp.positives, sp.donors
    epitopes = {s: set(positives.loc[positives["split"] == s, "epitope_canon"]) for s in SPLITS}
    problems: dict[str, list] = {}

    straddling = []
    for frame, what in ((positives, "positive"), (donors, "donor")):
        counts = frame.groupby("atomic_group_id")["split"].nunique()
        straddling += [{"atomic_group_id": g, "subject": what,
                        "splits": sorted(set(frame.loc[frame["atomic_group_id"] == g, "split"]))}
                       for g in sorted(counts[counts > 1].index)]
    problems["atomic_groups_across_two_splits"] = straddling
    problems["internal_epitopes_absent_from_training"] = sorted(
        epitopes["internal_test"] - epitopes["train"])

    shared_triplet, shared_pair = [], []
    train = positives[positives["split"] == "train"]
    for split in TEST_SPLITS:
        rows = positives[positives["split"] == split]
        for entity in sorted(set(rows["entity_id"]) & set(train["entity_id"])):
            shared_triplet.append({"split": split, "entity_id": entity})
        pairs = set(zip(rows["cdr3_canon"], rows["epitope_canon"])) \
            & set(zip(train["cdr3_canon"], train["epitope_canon"]))
        shared_pair += [{"split": split, "pair": list(p)} for p in sorted(pairs)]
    problems["exact_triplets_shared_with_training"] = shared_triplet
    problems["tcr_epitope_pairs_shared_with_training"] = shared_pair

    pools = {s: set(donors.loc[donors["split"] == s, "cdr3_canon"]) for s in SPLITS}
    problems["negatives_whose_donor_belongs_to_another_split"] = [
        {"split": n.split, "cdr3": n.cdr3_canon,
         "allocated_to": sorted(s for s in SPLITS if n.cdr3_canon in pools[s])}
        for n in neg.rows.itertuples(index=False) if n.cdr3_canon not in pools[n.split]
    ]

    minimums = cfg.split.minimum_sizes
    too_small = []
    for split in SPLITS:
        have = int((positives["split"] == split).sum())
        if have < minimums.min_positives_per_split:
            too_small.append({"split": split, "positives": have,
                              "required": minimums.min_positives_per_split})
        if minimums.min_distinct_epitopes_per_split and \
                len(epitopes[split]) < minimums.min_distinct_epitopes_per_split:
            too_small.append({"split": split, "distinct_epitopes": len(epitopes[split]),
                              "required": minimums.min_distinct_epitopes_per_split})
    problems["splits_below_the_configured_minimum"] = too_small

    return _result(
        "split_isolation", SHARED,
        "no Atomic Group straddles two splits (donor-only receptors included), Internal's "
        "epitopes all appear in Training, neither test split shares an exact triplet or a "
        "TCR-epitope pair with Training, every negative's donor was allocated to that same "
        "split, and every split meets the configured minimum sizes",
        problems,
        {"split_sizes": {s: {"positives": int((positives["split"] == s).sum()),
                             "negatives": int((neg.rows["split"] == s).sum()),
                             "donors": len(pools[s]),
                             "distinct_epitopes": len(epitopes[s])} for s in SPLITS},
         "minimum_sizes": {"min_positives_per_split": minimums.min_positives_per_split,
                           "min_distinct_epitopes_per_split":
                               minimums.min_distinct_epitopes_per_split}},
    )


# --- Near sequence (independent_impl) ---------------------------------------------------------


def _near_sequence(cfg: Config, sp, neg) -> CheckResult:
    """§7.1 Near sequence: a **complete** recheck of every forbidden cross-split CDR3beta and
    epitope pair (§5.2 [H]).

    Nothing here narrows the work: for each pair of splits the constraint covers, every
    sequence of one is compared with every sequence of the other, and exact overlap is taken
    by set intersection because distance 0 is a sequence against itself. The number of
    comparisons performed is reported, so the completeness claim is checkable.
    """
    k_cdr3 = cfg.isolation.cdr3.min_allowed_distance
    k_epitope = cfg.isolation.epitope.min_allowed_distance
    cdr3 = {s: _receptors(sp, neg, s) for s in SPLITS}
    epitope = {s: _epitopes(sp, neg, s) for s in SPLITS}

    violations, comparisons = [], 0
    for kind, sets, k, constrained in (
            ("cdr3", cdr3, k_cdr3, CDR3_ISOLATED_PAIRS),
            ("epitope", epitope, k_epitope, EPITOPE_ISOLATED_PAIRS)):
        for left, right in constrained:
            comparisons += len(sets[left]) * len(sets[right])
            for a, b in _forbidden_pairs(sets[left], sets[right], k):
                violations.append({"kind": kind, "splits": [left, right], "pair": [a, b],
                                   "distance": int(Levenshtein.distance(a, b)),
                                   "min_allowed_distance": k})

    return _result(
        "near_sequence", INDEPENDENT,
        "every pair of sequences the isolation thresholds forbid between two splits was "
        "compared directly - receptors of positives, of negatives and of allocated donors "
        "alike - and none is closer than the threshold allows",
        {"forbidden_cross_split_pairs": violations},
        {"method": NEAR_METHOD,
         "thresholds": {"cdr3_min_allowed_distance": k_cdr3,
                        "epitope_min_allowed_distance": k_epitope},
         "constrained_split_pairs": {"cdr3": [list(p) for p in CDR3_ISOLATED_PAIRS],
                                     "epitope": [list(p) for p in EPITOPE_ISOLATED_PAIRS]},
         "sequences_compared": {"cdr3": {s: len(cdr3[s]) for s in SPLITS},
                                "epitope": {s: len(epitope[s]) for s in SPLITS}},
         "pairwise_comparisons": comparisons},
    )


# --- Reference exposure (independent_impl) -------------------------------------------------


def _reference_exposure(cfg: Config, cur, sp, neg, inputs: list[dict]) -> CheckResult:
    """§7.1 Reference exposure, as Rev 1.5 reads it.

    Three things are recomputed and compared: the four-state conclusion of every reference
    record on every dimension, the coverage status of every model, and the candidate side of
    the hard exclusion. On the receptor axis both test splits are strict - a CDR3beta the
    `verified_complete` Development Exposure holds may appear in neither, donor-only
    receptors included - while Internal's **epitope** exposure is allowed by §5.1 and is
    reported per model here, never counted as a violation (§12 L18).
    """
    ev = cur.evidence
    reference = ev[ev["role"] == "reference_model"]
    candidates = ev[ev["role"] == "user_corpus"]
    k = {"cdr3": cfg.isolation.cdr3.min_allowed_distance,
         "epitope": cfg.isolation.epitope.min_allowed_distance}

    recomputed = _exposure_states(reference, candidates, k)
    produced = {(r.evidence_id, r.dimension): r.state
                for r in cur.exposure.itertuples(index=False)}
    wrong_state = [
        {"evidence_id": key[0], "dimension": key[1], "recorded": produced.get(key),
         "recomputed": state}
        for key, state in sorted(recomputed.items()) if produced.get(key) != state
    ]
    # The one reading that must never happen, stated on its own so a report can cite it.
    read_as_unexposed = [v for v in wrong_state
                         if v["recorded"] == NOT_FOUND and v["recomputed"] in (UNVERIFIABLE,
                                                                              POSSIBLE)]
    missing_rows = sorted({key[0] for key in recomputed} - {key[0] for key in produced})

    # Original split identity: the historical role each reference asset declared survives
    # both the curation and the exposure table, and is never merged away (§3.1 [H]). An
    # asset that declared no rows contributes none, which is not a loss.
    with_records = {(a["asset_id"], a["split"]) for a in inputs
                    if a["role"] == "reference_model" and a["row_count"]}
    in_evidence = set(zip(reference["asset_id"], reference["split"]))
    in_exposure = set(zip(cur.exposure["asset_id"], cur.exposure["role"]))
    lost_roles = sorted((with_records - in_evidence) | (in_evidence - in_exposure))

    # Coverage: one unverifiable Development Exposure record forbids verified_complete, and
    # a record counts once however many dimensions it is unverifiable on (§4.8).
    dev_assets = {a["asset_id"] for a in inputs
                  if a["role"] == "reference_model" and a["split"] in DEV_ROLES}
    model_of = dict(zip(reference["asset_id"], reference["namespace"]))
    asset_of = dict(zip(reference["evidence_id"], reference["asset_id"]))
    unverifiable = {evidence_id for (evidence_id, _), state in recomputed.items()
                    if state == UNVERIFIABLE}
    per_model: Counter[str] = Counter()
    for evidence_id in unverifiable:
        asset = asset_of.get(evidence_id, "")
        if asset in dev_assets:
            per_model[model_of.get(asset, "")] += 1
    # A model that supplied no record at all has no exposure conclusion to recompute and no
    # section in the exposure report; the loss of a model that did supply records is caught
    # by `historical_split_identities_lost` above, not here (§4.8, §8.2).
    with_evidence = set(reference["namespace"])
    declared = {a["namespace"]: a["coverage_status"] for a in inputs
                if a["role"] == "reference_model" and a["namespace"] in with_evidence}
    status = {model: ("partial" if value == "verified_complete" and per_model[model]
                      else value) for model, value in declared.items()}
    reported = {model: m["coverage_status"] for model, m in cur.exposure_report["models"].items()}
    wrong_coverage = [{"model": model, "declared": declared[model], "recomputed": value,
                       "reported": reported.get(model),
                       "unverifiable_development_records": per_model[model]}
                      for model, value in sorted(status.items()) if reported.get(model) != value]
    # The other direction: a model the report gives a coverage status that no declared
    # reference model with evidence of its own accounts for (§4.8, §8.2).
    wrong_coverage += [{"model": model, "declared": None, "recomputed": None,
                        "reported": value, "unverifiable_development_records": 0,
                        "note": "the exposure report describes a coverage status for a "
                                "model with no declared reference evidence of its own"}
                       for model, value in sorted(reported.items()) if model not in status]
    verified = sorted(model for model, value in status.items() if value == "verified_complete")
    claimed = sorted(cur.exposure_report["verified_complete_models"])
    overclaimed = sorted(set(claimed) - set(verified))

    # The candidate side of the hard exclusion, recomputed from the records themselves.
    dev = reference[reference["split"].isin(DEV_ROLES) & reference["namespace"].isin(verified)]
    dev_cdr3 = set(dev["cdr3_canon"]) - {""}
    dev_epitope = set(dev["epitope_canon"]) - {""}
    exposed_receptors, exposed_epitopes = [], []
    for split in TEST_SPLITS:
        for a, b in _forbidden_pairs(_receptors(sp, neg, split), dev_cdr3, k["cdr3"]):
            exposed_receptors.append({"split": split, "cdr3": a, "reference_cdr3": b,
                                      "distance": int(Levenshtein.distance(a, b))})
    for a, b in _forbidden_pairs(_epitopes(sp, neg, "external_test"), dev_epitope, k["epitope"]):
        exposed_epitopes.append({"split": "external_test", "epitope": a, "reference_epitope": b,
                                 "distance": int(Levenshtein.distance(a, b))})
    internal_exposed = sorted(a for a, _ in _forbidden_pairs(
        _epitopes(sp, neg, "internal_test"), dev_epitope, k["epitope"]))

    return _result(
        "reference_exposure", INDEPENDENT,
        "the four-state conclusion of every reference record on every dimension was "
        "recomputed and agrees, no unverifiable or possible exposure is recorded as "
        "no_exposure_found, every historical split identity survives, the coverage status "
        "degrades where §4.8 requires it, and neither test split holds a receptor the "
        "`verified_complete` Development Exposure saw, while Internal's epitope exposure is "
        "allowed by §5.1 and reported per model rather than treated as a violation",
        {"four_state_conclusions_that_disagree": wrong_state,
         "unverifiable_or_possible_recorded_as_no_exposure_found": read_as_unexposed,
         "reference_records_missing_from_the_exposure_table": missing_rows,
         "historical_split_identities_lost": [list(r) for r in lost_roles],
         "coverage_statuses_that_disagree": wrong_coverage,
         "models_claimed_verified_complete_without_grounds": overclaimed,
         "test_split_receptors_seen_in_reference_development": exposed_receptors,
         "external_epitopes_seen_in_reference_development": exposed_epitopes},
        {"reference_records": int(len(reference)),
         "exposure_rows_recomputed": len(recomputed),
         "development_roles": list(DEV_ROLES),
         "coverage_status": status,
         "verified_complete_models": verified,
         "unverifiable_development_records": dict(per_model),
         "reference_universe_development_sequences": {"cdr3": len(dev_cdr3),
                                                      "epitope": len(dev_epitope)},
         # §5.1 / §12 L18: the single-axis guarantee, measured. These are not violations.
         "internal_epitopes_seen_in_reference_development": {
             "allowed_by": "§5.1 (Rev 1.5): Internal's peptide axis is deliberately not "
                           "reference-unseen; see §12 L18",
             "epitopes": internal_exposed},
         "historical_test_overlap": "reported only; never a hard exclusion (§5.1, §12 L7)"},
    )


def _exposure_states(reference: pd.DataFrame, candidates: pd.DataFrame,
                     k: dict[str, int]) -> dict[tuple[str, str], str]:
    """(evidence_id, dimension) -> the four-state conclusion, recomputed record by record.

    A different implementation of §4.8 from the production index: the candidate side is a
    plain set per comparable field subset, and each reference record is judged on its own.
    `no_exposure_found` needs every required field comparable, exactly as §4.8 writes it;
    anything less that does not match is `unverifiable`, never `no_exposure_found`.
    """
    index: dict[tuple[str, ...], set] = {}

    def known(fields: tuple[str, ...]) -> set:
        if fields not in index:
            sub = candidates[list(fields)]
            sub = sub[(sub != "").all(axis=1)]
            index[fields] = set(sub.itertuples(index=False, name=None))
        return index[fields]

    states: dict[tuple[str, str], str] = {}
    for dimension, fields in DIMENSIONS.items():
        for r in reference[["evidence_id", *fields]].itertuples(index=False, name=None):
            evidence_id, values = r[0], r[1:]
            comparable = tuple(f for f, v in zip(fields, values) if v)
            if not comparable:
                states[(evidence_id, dimension)] = UNVERIFIABLE
                continue
            key = tuple(v for v in values if v)
            hit = key in known(comparable)
            whole = len(comparable) == len(fields)
            states[(evidence_id, dimension)] = (
                CONFIRMED if hit and whole else POSSIBLE if hit
                else NOT_FOUND if whole else UNVERIFIABLE)

    for dimension, (field, kind) in NEAR_DIMENSIONS.items():
        matched = {a for a, _ in _forbidden_pairs(set(reference[field]) - {""},
                                                  set(candidates[field]) - {""}, k[kind])}
        for evidence_id, value in zip(reference["evidence_id"], reference[field]):
            states[(evidence_id, dimension)] = (
                CONFIRMED if value in matched else NOT_FOUND if value else UNVERIFIABLE)
    return states


# --- Tier correctness (independent_impl) ------------------------------------------------------


def _antigen_of(evidence: pd.DataFrame) -> dict[str, str]:
    """Canonical epitope -> its lu9_v1 antigen category, `ambiguous` or `unknown` (§6.3).

    Only letter case and the separator between the parts of a hyphenated name are read as
    spelling; no character is ever dropped to reach a match, and no synonym table exists.
    """
    def named(value: str) -> str:
        words = str(value).replace("_", " ").replace("-", " ").split()
        return " ".join(words).lower()

    by_name = {named(c): c for c in LU9_V1_CATEGORIES}
    found: dict[str, set[str]] = {}
    rows = evidence.loc[evidence["reliable_positive"] & (evidence["epitope_canon"] != ""),
                        ["epitope_canon", "source_antigen_type"]]
    for epitope, declared in rows.itertuples(index=False, name=None):
        category = by_name.get(named(declared))
        found.setdefault(epitope, set())
        if category:
            found[epitope].add(category)
    return {epitope: next(iter(c)) if len(c) == 1 else AMBIGUOUS if c else UNKNOWN
            for epitope, c in found.items()}


def _donor_aggregates(evidence: pd.DataFrame, receptors: set[str],
                      antigen: dict[str, str]) -> dict[str, dict]:
    """The §6.2 aggregates of each donor, over all its reliable positive evidence.

    A two-field allele is read from the same column Stage 1 fills for Final Positives, so
    the audit judges tiers on the same [H] definition the production path used: a donor at a
    non-classical class I locus counts as having no resolvable allele and can only fall to a
    *lower* tier. That conservatism is §12 L19, a declared limitation and not a violation.
    """
    aggregate = {cdr3: {"class_set": set(), "allele_set": set(), "allele_complete": True,
                        "antigen_set": set()} for cdr3 in receptors}
    rows = evidence.loc[evidence["reliable_positive"] & evidence["cdr3_canon"].isin(receptors),
                        ["cdr3_canon", "epitope_canon", "mhc_class", "hla_two_field"]]
    for cdr3, epitope, mhc_class, two_field in rows.itertuples(index=False, name=None):
        d = aggregate[cdr3]
        d["class_set"].add(mhc_class or UNKNOWN)
        if mhc_class == "I":
            if two_field:
                d["allele_set"].add(two_field)
            else:
                d["allele_complete"] = False
        d["antigen_set"].add(antigen.get(epitope, UNKNOWN))
    return aggregate


def _tier(target_allele: str, target_antigen: str, donor: dict) -> int:
    """The §6.2 cascade, written as the conditions that *disqualify* a tier.

    Unknown is not Different and Ambiguous is not Different: an undecidable value in the
    donor's or the target's attributes can only send the pairing to a lower tier.
    """
    classes = donor["class_set"]
    if classes == {"II"}:
        return 1
    if classes != {"I"} or not donor["allele_complete"]:
        return 4
    if target_allele not in donor["allele_set"]:
        return 2
    if target_antigen in (AMBIGUOUS, UNKNOWN):
        return 4
    if donor["antigen_set"] & {target_antigen, AMBIGUOUS, UNKNOWN}:
        return 4
    return 3


def _tier_correctness(cur, sp, neg) -> CheckResult:
    """§7.1 Tier correctness: the tier of every negative recomputed against the §6.2
    predicate, plus Target HLA Preservation and the donor's split."""
    ev = cur.evidence
    antigen = _antigen_of(ev)
    donors = _donor_aggregates(ev, set(neg.rows["cdr3_canon"]), antigen)
    allele_of = {hla: two for hla, two in zip(ev["hla_canon"], ev["hla_two_field"]) if hla}
    targets = {t.entity_id: t for t in sp.positives.itertuples(index=False)}

    wrong_tier, not_preserved, wrong_context = [], [], []
    undecidable = 0
    for n in neg.rows.itertuples(index=False):
        donor = donors[n.cdr3_canon]
        target = targets.get(n.target_id)
        allele = allele_of.get(n.hla_canon, "")
        antigen_type = antigen.get(n.epitope_canon, UNKNOWN)
        tier = _tier(allele, antigen_type, donor)
        if (tier, TIER_NAMES[tier]) != (int(n.tier), n.tier_name):
            wrong_tier.append({"target_id": n.target_id, "recorded": [int(n.tier), n.tier_name],
                               "recomputed": [tier, TIER_NAMES[tier]],
                               "donor_class_set": sorted(donor["class_set"]),
                               "donor_allele_set": sorted(donor["allele_set"]),
                               "donor_allele_complete": donor["allele_complete"],
                               "donor_antigen_set": sorted(donor["antigen_set"]),
                               "target_allele": allele, "target_antigen": antigen_type})
        if target is not None and (n.epitope_canon, n.hla_canon) != (target.epitope_canon,
                                                                     target.hla_canon):
            not_preserved.append({"target_id": n.target_id,
                                  "target_pmhc": [target.epitope_canon, target.hla_canon],
                                  "negative_pmhc": [n.epitope_canon, n.hla_canon]})
        if (allele, antigen_type) != (n.target_allele, n.target_antigen):
            wrong_context.append({"target_id": n.target_id,
                                  "recorded": [n.target_allele, n.target_antigen],
                                  "recomputed": [allele, antigen_type]})
        if UNKNOWN in donor["class_set"] or AMBIGUOUS in donor["antigen_set"] \
                or not donor["allele_complete"] or antigen_type in (UNKNOWN, AMBIGUOUS):
            undecidable += 1

    return _result(
        "tier_correctness", INDEPENDENT,
        "every negative's tier recomputed from the §6.2 predicate agrees with the recorded "
        "one, with Unknown and Ambiguous never counting as Different; every negative keeps "
        "its target's epitope and HLA (Target HLA Preservation); and the target context each "
        "row carries is the recomputed one",
        {"tiers_that_disagree": wrong_tier,
         "negatives_that_changed_the_target_pmhc": not_preserved,
         "target_context_that_disagrees": wrong_context},
        {"tiers": {str(t): int((neg.rows["tier"] == t).sum()) for t in sorted(TIER_NAMES)},
         "pairings_with_an_undecidable_attribute": undecidable,
         "tier_composition_note":
             "the measured composition is what is claimed; it does not reflect the full §6.2 "
             "judgement, because a donor restricted at a non-classical class I locus counts "
             "as having no resolvable allele and falls to Tier 4 (§12 L19)",
         "antigen_taxonomy_categories": list(LU9_V1_CATEGORIES)},
    )


# --- Negative lineage (input_only) --------------------------------------------------------


def _negative_lineage(cur, neg) -> CheckResult:
    """§7.1 Negative lineage: the donor, tier, phase, use count, exclusion reasons,
    configuration version and seed of every negative are complete and traceable (§6.6)."""
    required = ("target_id", "donor_evidence_ids", "tier", "tier_name", "phase",
                "donor_used_count", "config_digest", "sampling_seed")
    missing_columns = [c for c in required if c not in neg.rows.columns]
    incomplete, wrong_counts = [], []
    if not missing_columns:
        for n in neg.rows.itertuples(index=False):
            if (not n.target_id or not n.donor_evidence_ids or int(n.tier) not in TIER_NAMES
                    or n.tier_name != TIER_NAMES[int(n.tier)] or int(n.phase) not in (1, 2)
                    or int(n.donor_used_count) < 0 or not n.config_digest or n.label != 0):
                incomplete.append({"target_id": n.target_id, "split": n.split})
        # `donor_used_count` is the number of earlier uses in that split, so a donor used n
        # times carries exactly 0..n-1 once each.
        for (split, cdr3), rows in neg.rows.groupby(["split", "cdr3_canon"]):
            if sorted(int(v) for v in rows["donor_used_count"]) != list(range(len(rows))):
                wrong_counts.append({"split": split, "cdr3": cdr3,
                                     "counts": sorted(int(v) for v in rows["donor_used_count"])})
    return _result(
        "negative_lineage", INPUT_ONLY,
        "every negative carries its target id, donor evidence, tier, phase, donor use count, "
        "configuration digest and seed, and the use counts of one donor in one split run "
        "from zero without a gap or a repeat",
        {"missing_lineage_columns": missing_columns,
         "rows_with_incomplete_lineage": incomplete,
         "donor_use_counts_that_do_not_add_up": wrong_counts},
        {"negatives": int(len(neg.rows)),
         "label_semantics": "Label=0 is an AS-Generated Presumed Negative, not an "
                            "experimentally confirmed non-binder (§6.6, §12 L1)",
         "distinct_config_digests": sorted(set(neg.rows["config_digest"]))
         if "config_digest" in neg.rows.columns else []},
    )


# --- Class balance (independent_impl) -------------------------------------------------------


def _class_balance(sp, neg) -> CheckResult:
    """§7.1 Class balance: each split is exactly 1:1 **as a bijection of sets**, and no donor
    serves one pMHC twice (§6.4 L6, §6.6).

    Equal counts do not imply equal sets, so the target ids of the negatives are compared
    with the positive ids of the **frozen split product** - never with the negative table's
    own count. The positives are counted both as rows and as a set: a positive listed twice
    would otherwise be matched by one negative and still look 1:1, while the exported
    datasets would hold two positive rows against it. A difference is an implementation
    defect: the run is `failed`, and it must not be reported as any kind of infeasibility
    (ruling 2 of `spec.md` §2c).
    """
    unmatched, duplicated, repeated_donor, listed_twice = [], [], [], []
    per_split = {}
    for split in SPLITS:
        listed = list(sp.positives.loc[sp.positives["split"] == split, "entity_id"])
        positives = set(listed)
        rows = neg.rows[neg.rows["split"] == split]
        targets = list(rows["target_id"])
        per_split[split] = {"positive_rows": len(listed), "positives": len(positives),
                            "negatives": int(len(rows)),
                            "matched_targets": len(set(targets)),
                            "unique_triplets": len(set(zip(rows["epitope_canon"],
                                                           rows["hla_canon"],
                                                           rows["cdr3_canon"])))}
        listed_twice += [{"split": split, "entity_id": e, "times": n}
                         for e, n in sorted(Counter(listed).items()) if n > 1]
        for entity in sorted(positives - set(targets)):
            unmatched.append({"split": split, "entity_id": entity,
                              "reason": "frozen positive with no negative"})
        for entity in sorted(set(targets) - positives):
            unmatched.append({"split": split, "target_id": entity,
                              "reason": "target outside this split's frozen positives"})
        duplicated += [{"split": split, "target_id": t, "times": n}
                       for t, n in sorted(Counter(targets).items()) if n > 1]
        for (epitope, hla), group in rows.groupby(["epitope_canon", "hla_canon"]):
            counts = Counter(group["cdr3_canon"])
            repeated_donor += [{"split": split, "pmhc": [epitope, hla], "cdr3": c, "times": n}
                               for c, n in sorted(counts.items()) if n > 1]
    size_mismatch = [{"split": s, **counts} for s, counts in per_split.items()
                     if len(set(counts.values())) > 1]
    return _result(
        "class_balance", INDEPENDENT,
        "in every split the set of target ids equals the set of frozen positive ids - no "
        "unpaired positive, no target from outside the set, no target used twice and no "
        "positive listed twice - the five counts agree, and no donor serves one pMHC twice",
        {"targets_that_do_not_match_the_frozen_positives": unmatched,
         "targets_matched_more_than_once": duplicated,
         "frozen_positives_listed_more_than_once": listed_twice,
         "donors_used_twice_within_one_pmhc": repeated_donor,
         "splits_whose_counts_disagree": size_mismatch},
        {"per_split": per_split,
         "compared": "rows and set of frozen Stage 2 positive entity_id vs rows and set of "
                     "negative target_id, per split"},
    )


# --- Reproducibility (input_only) -----------------------------------------------------------


def _reproducibility(cfg: Config, cur, sp, neg, inputs: list[dict]) -> CheckResult:
    """§7.1 Reproducibility: inputs, configuration, versions, seeds and product identities
    agree with one another (§9)."""
    resolved = resolved_config(cfg)
    digest = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    recorded_digests = sorted(set(neg.rows["config_digest"])) if len(neg.rows) else [digest]
    recorded_seeds = sorted({int(s) for s in neg.rows["sampling_seed"]}) if len(neg.rows) \
        else [cfg.random.sampling_seed]

    ev = cur.evidence
    per_asset = Counter(ev["asset_id"])
    wrong_counts = [{"asset_id": a["asset_id"], "declared": a["row_count"],
                     "evidence_records": per_asset[a["asset_id"]]}
                    for a in inputs if per_asset[a["asset_id"]] != a["row_count"]]
    without_checksum = [a["asset_id"] for a in inputs if len(a.get("sha256", "")) != 64]

    return _result(
        "reproducibility", INPUT_ONLY,
        "every input file is recorded with its checksum and produced as many Evidence "
        "Records as it declared rows, the resolved configuration echoes every fixed "
        "constant, and the products carry the configuration digest and the seed they were "
        "produced under",
        {"assets_whose_record_count_disagrees": wrong_counts,
         "assets_without_a_checksum": without_checksum,
         "config_digests_other_than_the_resolved_one":
             [d for d in recorded_digests if d != digest],
         "sampling_seeds_other_than_the_configured_one":
             [s for s in recorded_seeds if s != cfg.random.sampling_seed]},
        {"inputs": [{"asset_id": a["asset_id"], "role": a["role"], "split": a["split"],
                     "source": a["source"], "dataset_version": a["dataset_version"],
                     "parser_version": a["parser_version"], "adapter": a["adapter"],
                     "sha256": a["sha256"], "row_count": a["row_count"]} for a in inputs],
         "resolved_config_digest": digest,
         "seeds": {"split_seed": cfg.random.split_seed,
                   "sampling_seed": cfg.random.sampling_seed},
         "products": {"evidence_records": int(len(ev)),
                      "positives": int(len(sp.positives)), "donors": int(len(sp.donors)),
                      "negatives": int(len(neg.rows))},
         "note": "identical inputs, configuration, resource versions, software version and "
                 "seeds produce equivalent content products; timestamps and other declared "
                 "non-deterministic metadata are kept apart (§7.0, §9)"},
    )


# --- warnings (§7.2) -------------------------------------------------------------------------


def _warnings(cur, inputs: list[dict]) -> list[dict]:
    """The non-blocking limitations that cap a run at `certified_pass_with_warnings` (§7.2).

    A reference model that is not `verified_complete` may be part of the Reference Universe,
    but then the run cannot be a plain `certified_pass` and the certificate must list the
    source and the reason (§4.8 [H]).
    """
    models = cur.exposure_report["models"]
    warnings = []
    for model in sorted(models):
        m = models[model]
        if m["coverage_status"] != "verified_complete":
            warnings.append({
                "warning": "reference_source_without_a_verified_complete_history",
                "model": model,
                "declared_coverage_status": m["declared_coverage_status"],
                "coverage_status": m["coverage_status"],
                "reason": m["degradation_reason"] or
                          f"the source declares {m['declared_coverage_status']}",
                "consequence": "no Reference-Unseen guarantee is claimed for this source; "
                               "its observed exposure conclusions are reported instead "
                               "(§4.8 [H])",
            })
    development_records = sum(a["row_count"] for a in inputs
                              if a["role"] == "reference_model" and a["split"] in DEV_ROLES)
    if not development_records:
        warnings.append({
            "warning": "no_reference_development_exposure_provided",
            "consequence": "no reference model supplied train or validation records, so "
                           "External Test is reference-unseen only with respect to this "
                           "run's own Training; historical `test` records are reported and "
                           "never exclude anything (§4.8, §5.1, §12 L7)",
        })
    return warnings
