"""Orchestration and the Run Bundle (spec §2, §8.1, §10).

`validate()` checks the configuration, the pinned resources and the input manifests, and is
also the first step of every run. `run()` then walks Stage 1 to Stage 4 once and writes one
Run Bundle, whose terminal status is one of `certified_pass`,
`certified_pass_with_warnings`, `infeasible` or `failed` (§7.2).

Three contracts this module keeps:

- **Stage products are frozen.** Each stage's product is written as soon as it exists and is
  never rewritten by a later stage (§2 [H]). `sample(reuse=...)` reads a previous run's
  frozen Stage 1 and Stage 2 products and reruns Stage 3 and the audit alone, recording a
  new sampling product identity (§2 [H], §6.6).
- **The audit is read-only and decides nothing else.** It runs after Stage 3 on the frozen
  products; a failed check ends the run as `failed`, and the fix is to rerun Stage 3 on
  those same frozen products - never to patch a product in place (§6.6, §7.1).
- **An uncertified run still keeps what it produced, and says so.** Every artefact carries
  the terminal status and `certified`, and the three CSVs - the publishable product - are
  written only by a certified run, so the two cannot be confused (§8.1 [H], §10).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from tcrkit import report
from tcrkit.audit import (
    FAILED,
    AuditReport,
    artefact_identity,
    audit,
    export_consistency,
)
from tcrkit.config import Config, config_from_resolved, load_config, resolved_config
from tcrkit.curation import Curation, curate
from tcrkit.io import (
    InputError,
    check_asset,
    check_ipd_release,
    load_manifest,
    read_json,
    read_table,
    sha256_file,
    write_json,
    write_table,
    write_yaml,
)
from tcrkit.negatives import Negatives, sample_negatives
from tcrkit.pkb import build_pkb
from tcrkit.split import Infeasible, Split, plan_split

INFEASIBLE = "infeasible"

# §7.2 / architecture §6: 0 certified (warnings included), 2 infeasible, 3 failed. A
# configuration or input error never reaches a terminal status and exits 4 from the CLI.
EXIT_CODE = {"certified_pass": 0, "certified_pass_with_warnings": 0, INFEASIBLE: 2, FAILED: 3}

# Columns stored as Parquet lists, which come back as arrays and are returned to tuples so a
# reused product is indistinguishable from a freshly computed one (§9).
_EVIDENCE_TUPLES = ("final_positive_rejections", "as_donor_rejections")
_NEGATIVE_TUPLES = ("donor_evidence_ids", "donor_class_set", "donor_allele_set",
                    "donor_antigen_set")

# Every file an audit of a finished bundle reads to recompute the §7.1 checks. A bundle
# missing any of them cannot be audited, and saying which one is missing is the whole of the
# answer a user needs (§7.2, §8.1).
FROZEN_PRODUCTS = (
    "manifest.json",
    "resolved_config.yaml",
    "inputs.json",
    "stage1/evidence.parquet",
    "stage1/exposure.parquet",
    "stage1/coverage.parquet",
    "stage1/data_retention.json",
    "stage1/exposure_report.json",
    "stage2/positive_split_plan.parquet",
    "stage2/donor_allocation.parquet",
    "stage2/atomic_groups.parquet",
    "stage2/feasibility_report.json",
    "stage2/isolation_report.json",
    "stage3/negative_assignments.parquet",
    "stage3/negative_sampling.json",
)


@dataclass(frozen=True)
class Validation:
    config: Config
    ipd_dir: Path       # resources/ipd_imgt_hla/<pinned release>/
    assets: list[dict]  # one source record per input file, corpus first


@dataclass(frozen=True)
class RunResult:
    path: Path
    run_id: str
    status: str
    audit: AuditReport | None
    message: str

    @property
    def exit_code(self) -> int:
        return EXIT_CODE[self.status]


def validate(config_path: Path, resources_root: Path) -> Validation:
    """Check config, then the pinned resources, then manifest structure, and only then
    the data files themselves (checksums and expected counts)."""
    config_path = Path(config_path)
    cfg = load_config(config_path)
    ipd_dir = check_ipd_release(resources_root, cfg.resources.ipd_imgt_hla_release)

    base = config_path.parent
    manifests = []
    for rel, kind in [(cfg.inputs.corpus_manifest, "corpus"), (cfg.inputs.reference_manifest, "reference_model")]:
        path = base / rel
        manifests.append((path, load_manifest(path, kind)))

    seen: set[str] = set()
    for path, m in manifests:
        for e in m.inputs:
            if e.asset_id in seen:
                raise InputError(f"{path}: duplicate asset_id '{e.asset_id}'")
            seen.add(e.asset_id)

    assets = [check_asset(e, m.meta, path.parent) for path, m in manifests for e in m.inputs]
    return Validation(cfg, ipd_dir, assets)


def run(config_path: Path, out_dir: Path, resources_root: Path = Path("resources"),
        reuse: Path | None = None) -> RunResult:
    """One run, from the validated inputs to a terminal status and a Run Bundle.

    Returns the result instead of raising, except for a configuration or input error, which
    stops before the run begins and produces no bundle and no certificate (§7.2, §9).
    """
    validation = validate(config_path, resources_root)
    cfg = validation.config
    run_id = _run_id(validation, resample=reuse is not None)
    # Reading the products to reuse is part of checking the inputs, so a mismatch stops
    # before the run begins and produces no bundle and no terminal status (§7.2, §9).
    cur: Curation | None = None
    sp: Split | None = None
    reuse_record = None
    if reuse is not None:
        cur, sp, reuse_record = _reuse(Path(reuse), validation)

    root, run_id = _fresh_bundle(Path(out_dir), run_id)
    if reuse_record is not None:
        # §6.6: a resampling run is a new sampling product identity, not an amendment - and
        # it is the identity of the directory this run actually got.
        reuse_record["sampling_product"] = {
            "run_id": run_id, "sampling_seed": cfg.random.sampling_seed}
    write_yaml(resolved_config(cfg), root / "resolved_config.yaml")
    write_json({"inputs": validation.assets}, root / "inputs.json")

    try:
        if reuse is None:
            cur = curate(validation)
            _write_stage1(root, cur)
            sp = plan_split(cfg, cur)
            _write_stage2(root, sp)
        else:
            _write_stage1(root, cur)
            _write_stage2(root, sp)
        neg = sample_negatives(cfg, cur, sp)
        _write_stage3(root, neg)
    except Infeasible as e:
        return _finish(root, run_id, INFEASIBLE, cfg, validation, cur=cur, sp=sp,
                       infeasibility={"code": e.code, **e.evidence}, reuse=reuse_record,
                       message=f"{e.code}: see reports/certificate.json")
    except Exception as e:                      # an implementation defect: §7.2 `failed`
        return _finish(root, run_id, FAILED, cfg, validation, cur=cur, sp=sp,
                       failure={"error": f"{type(e).__name__}: {e}",
                                "traceback": traceback.format_exc(),
                                "note": "an implementation defect, not an infeasibility: "
                                        "the declared criteria were satisfied (§6.5.1 [H])"},
                       reuse=reuse_record, message=f"{type(e).__name__}: {e}")

    audit_report = audit(cfg, cur, sp, neg, validation.assets)
    certified = audit_report.status != FAILED
    table = report.examples(cur, sp, neg)
    if certified:
        report.write_datasets(table, root / "datasets")
        write_table(table, root / "datasets" / "metadata.parquet")
        # What is published must be the frozen products themselves, so the export is checked
        # once it exists - the only point at which it can be. A disagreement withdraws the
        # certification and the datasets go with it: an uncertified run has none (§8.1 [H]).
        exported = export_consistency(root, sp, neg)
        audit_report = dataclasses.replace(
            audit_report, checks=(*audit_report.checks, exported),
            status=audit_report.status if exported.passed else FAILED)
        if not exported.passed:
            shutil.rmtree(root / "datasets")
            certified = False
    return _finish(root, run_id, audit_report.status, cfg, validation, cur=cur, sp=sp,
                   neg=neg, table=table if certified else None, audit_report=audit_report,
                   reuse=reuse_record,
                   message="certified" if certified else
                   "failed audit checks: " + ", ".join(c.name for c in audit_report.failures))


def audit_run(run_dir: Path) -> AuditReport:
    """Audit a finished run from its bundle alone, writing nothing (§7.1).

    The configuration comes from the run's own `resolved_config.yaml`, the inputs from its
    frozen `inputs.json` and the products from its stage directories; the production report
    is never read, so the audit is producible without it (§8.1). The bundle is additionally
    checked against its `manifest.json`, file by recomputed checksum, and its exported
    datasets against the frozen products: a bundle without a manifest is incomplete and is
    refused rather than audited, since a run writes one whatever its terminal status.
    """
    run_dir = Path(run_dir)
    negatives = run_dir / "stage3" / "negative_assignments.parquet"
    if not negatives.is_file():
        status = _status_of(run_dir)
        raise InputError(
            f"{run_dir}: no Stage 3 product to audit"
            + (f": the run ended as {status}" if status else "")
        )
    missing = [name for name in FROZEN_PRODUCTS if not (run_dir / name).is_file()]
    if missing:
        raise InputError(
            f"{run_dir}: incomplete run bundle: missing {', '.join(missing)}; "
            "an audit recomputes the hard conditions from the frozen products alone (§7.1)"
        )
    try:
        cfg = _config_of(run_dir)
        cur = _read_stage1(run_dir)
        sp = _read_stage2(run_dir)
        neg = _read_stage3(run_dir)
        inputs = read_json(run_dir / "inputs.json")["inputs"]
    except (KeyError, AttributeError, TypeError) as e:
        # Each file is there and parses, but it does not hold what a stage product holds: a
        # locatable input error, never a crash and never a silent pass (§7.2, §8.1).
        raise InputError(f"{run_dir}: its frozen products cannot be read as a run bundle: "
                         f"{type(e).__name__}: {e}") from e
    report_ = audit(cfg, cur, sp, neg, inputs)
    # Every finished run writes a manifest, whatever its terminal status, so a bundle without
    # one is incomplete and was rejected above - it is never audited without the two checks
    # below. When a run is built both the manifest and the datasets are written after the
    # audit, which is why these two belong here and not in `audit()`: they are what can tell a
    # product replaced after certification from one that was not (§7.1, §8.1).
    try:
        bundle_checks = (artefact_identity(run_dir), export_consistency(run_dir, sp, neg))
    except (OSError, ValueError, KeyError) as e:
        raise InputError(f"{run_dir / 'manifest.json'}: cannot be read as a run manifest, "
                         f"so the bundle cannot be checked against it: {e}") from e
    checks = (*report_.checks, *bundle_checks)
    status = FAILED if any(not c.passed for c in checks) else report_.status
    return dataclasses.replace(report_, checks=checks, status=status)


# --- the bundle -------------------------------------------------------------------------


def _fresh_bundle(out_dir: Path, run_id: str) -> tuple[Path, str]:
    """A directory of this run's own, and the run id that matches it.

    Two runs over the same inputs and configuration in the same second would otherwise be
    given the same directory, where the second would overwrite the first's products and a
    failed run could inherit a certified run's `datasets/` - which §8.1 [H] forbids, since
    an uncertified run's files must never be mistaken for a publishable product. A run
    never writes into an existing directory: it takes the next free name instead.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    unique, nth = run_id, 1
    while (out_dir / unique).exists():
        nth += 1
        unique = f"{run_id}-{nth}"
    (out_dir / unique).mkdir()
    return out_dir / unique, unique


def _run_id(validation: Validation, resample: bool = False) -> str:
    """A run's directory name: when it ran, and what it ran on.

    The timestamp is declared non-deterministic metadata (§9); the digest is a function of
    the resolved configuration, the input checksums and whether this is a resampling, so two
    runs over the same inputs and configuration are recognisable as such and a resampling is
    a product identity of its own (§6.6).
    """
    payload = json.dumps(
        {"config": resolved_config(validation.config),
         "inputs": sorted((a["asset_id"], a["sha256"]) for a in validation.assets),
         "resample": resample},
        sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{digest}"


def _finish(root: Path, run_id: str, status: str, cfg: Config, validation: Validation,
            cur=None, sp=None, neg=None, table: pd.DataFrame | None = None,
            audit_report: AuditReport | None = None, infeasibility: dict | None = None,
            failure: dict | None = None, reuse: dict | None = None,
            message: str = "") -> RunResult:
    """Write the reports, the certificate and the manifest, and return the terminal status.

    An uncertified run keeps every product it reached and says `certified: false` in each of
    them; it has no `datasets/` directory, so an uncertified run cannot be mistaken for a
    publishable one (§8.1 [H]).
    """
    if cur is not None:
        write_json(report.production_report(run_id, status, cfg, cur, sp, neg, table,
                                            infeasibility),
                   root / "reports" / "report.json")
        write_json(report.certificate(run_id, status, cfg, cur, validation.assets,
                                      audit_report, infeasibility, failure),
                   root / "reports" / "certificate.json")
    else:
        write_json({"run_id": run_id, "status": status, "certified": False,
                    "failure": failure, "infeasibility": infeasibility,
                    "note": "the run ended before Stage 1 produced a report section"},
                   root / "reports" / "certificate.json")
    if audit_report is not None:
        write_json(audit_report.as_dict(run_id), root / "reports" / "audit_report.json")
    write_json(report.manifest(run_id, status, root, validation.assets, reuse),
               root / "manifest.json")
    return RunResult(path=root, run_id=run_id, status=status, audit=audit_report,
                     message=message)


def _write_stage1(root: Path, cur: Curation) -> None:
    write_table(cur.evidence, root / "stage1" / "evidence.parquet")
    write_table(_encode(cur.exposure, ["matched"]), root / "stage1" / "exposure.parquet")
    write_table(_encode(cur.coverage, ["cdr3_identity_basis"]),
                root / "stage1" / "coverage.parquet")
    write_json(cur.retention, root / "stage1" / "data_retention.json")
    write_json(cur.exposure_report, root / "stage1" / "exposure_report.json")


def _write_stage2(root: Path, sp: Split) -> None:
    write_table(sp.positives, root / "stage2" / "positive_split_plan.parquet")
    write_table(sp.donors, root / "stage2" / "donor_allocation.parquet")
    write_table(sp.groups, root / "stage2" / "atomic_groups.parquet")
    write_json(sp.feasibility, root / "stage2" / "feasibility_report.json")
    write_json(sp.isolation_report, root / "stage2" / "isolation_report.json")


def _write_stage3(root: Path, neg: Negatives) -> None:
    write_table(neg.rows, root / "stage3" / "negative_assignments.parquet")
    write_json(neg.report, root / "stage3" / "negative_sampling.json")


def _read_stage1(root: Path) -> Curation:
    evidence = _tuples(read_table(root / "stage1" / "evidence.parquet"), _EVIDENCE_TUPLES)
    exposure = _decode(read_table(root / "stage1" / "exposure.parquet"), ["matched"])
    coverage = _decode(read_table(root / "stage1" / "coverage.parquet"),
                       ["cdr3_identity_basis"])
    return Curation(
        evidence=evidence,
        retention=read_json(root / "stage1" / "data_retention.json"),
        # Rebuilt from the frozen `pkb_relation` column, so it is the same index the run
        # used; the audit does not read it but re-derives §4.5 for itself (§7.1).
        pkb=build_pkb(evidence),
        exposure=exposure,
        coverage=coverage,
        exposure_report=read_json(root / "stage1" / "exposure_report.json"),
    )


def _read_stage2(root: Path) -> Split:
    return Split(
        positives=read_table(root / "stage2" / "positive_split_plan.parquet"),
        donors=read_table(root / "stage2" / "donor_allocation.parquet"),
        groups=read_table(root / "stage2" / "atomic_groups.parquet"),
        feasibility=read_json(root / "stage2" / "feasibility_report.json"),
        isolation_report=read_json(root / "stage2" / "isolation_report.json"),
    )


def _read_stage3(root: Path) -> Negatives:
    return Negatives(
        rows=_tuples(read_table(root / "stage3" / "negative_assignments.parquet"),
                     _NEGATIVE_TUPLES),
        report=read_json(root / "stage3" / "negative_sampling.json"),
    )


def _config_of(root: Path) -> Config:
    path = root / "resolved_config.yaml"
    try:
        echoed = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as e:
        raise InputError(f"{path}: cannot be read as a resolved configuration: {e}") from e
    if not isinstance(echoed, dict):
        raise InputError(f"{path}: not a resolved configuration (expected a mapping)")
    return config_from_resolved(echoed)


def _status_of(root: Path) -> str:
    manifest = root / "manifest.json"
    return read_json(manifest).get("status", "") if manifest.is_file() else ""


def _reuse(source: Path, validation: Validation) -> tuple[Curation, Split, dict]:
    """Read a previous run's frozen Stage 1 and Stage 2 products for a new sampling run.

    Only Stage 3 and the audit are rerun; the curation and the split are reused exactly as
    they were committed, which is what §2 [H] requires to be possible. The reused run must
    have been produced from the same inputs and the same configuration apart from
    `random.sampling_seed` - that is the one key a resampling run is allowed to change, and
    the only [P] choice it moves (§9).
    """
    if not (source / "stage2" / "positive_split_plan.parquet").is_file():
        raise InputError(f"{source}: no frozen Stage 2 product to reuse")
    if not (source / "manifest.json").is_file():
        raise InputError(
            f"{source}: no manifest.json, so the frozen products cannot be verified; "
            "Stage 1 and Stage 2 may only be reused from a complete run bundle"
        )
    wanted = resolved_config(validation.config)
    found = resolved_config(_config_of(source))
    differing = sorted(_differences(found, wanted) - {("random", "sampling_seed")})
    if differing:
        raise InputError(
            f"{source}: its resolved configuration differs from this one at "
            f"{', '.join('.'.join(k) for k in differing)}; reusing Stage 1 and Stage 2 "
            "products is only valid when nothing but random.sampling_seed differs"
        )
    reused_inputs = {(a["asset_id"], a["sha256"])
                     for a in read_json(source / "inputs.json")["inputs"]}
    if reused_inputs != {(a["asset_id"], a["sha256"]) for a in validation.assets}:
        raise InputError(
            f"{source}: it was produced from different input files; Stage 1 and Stage 2 "
            "products may only be reused with the inputs they were curated from"
        )
    manifest = read_json(source / "manifest.json")
    reused_files = _verify_frozen(source, manifest)
    cur, sp = _read_stage1(source), _read_stage2(source)
    record = {
        "source_run": manifest.get("run_id", source.name),
        "source_path": str(source),
        "reused_stages": ["stage1", "stage2"],
        "reused_files": reused_files,
        "verified_against": "the source bundle's manifest.json, by recomputed sha256",
        "note": "Stage 1 and Stage 2 were not recomputed; Stage 3 and the audit ran again on "
                "these frozen products (§2 [H], §6.6)",
    }
    return cur, sp, record


def _verify_frozen(source: Path, manifest: dict) -> dict[str, str]:
    """The frozen Stage 1 and Stage 2 files are still the ones the source run committed.

    Reusing a product means standing behind it, so its checksum is recomputed and compared
    with the manifest that recorded it. A product that changed, or that the manifest names
    and is now gone, is an input error: the resampling does not start, and no bundle is
    written (§2 [H], §7.2, §9).
    """
    recorded = {name: entry["sha256"] for name, entry in manifest["files"].items()
                if name.startswith(("stage1/", "stage2/"))}
    found = {path.relative_to(source).as_posix(): sha256_file(path)
             for stage in ("stage1", "stage2")
             for path in sorted((source / stage).glob("*")) if path.is_file()}
    altered = sorted(name for name, digest in recorded.items() if found.get(name) != digest)
    if altered:
        raise InputError(
            f"{source}: its frozen products no longer match its manifest.json at "
            f"{', '.join(altered)}; Stage 1 and Stage 2 may only be reused unchanged"
        )
    return found


def _differences(left: dict, right: dict, path: tuple = ()) -> set[tuple]:
    keys = set(left) | set(right)
    found = set()
    for key in keys:
        a, b = left.get(key), right.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            found |= _differences(a, b, (*path, key))
        elif a != b:
            found.add((*path, key))
    return found


def _encode(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """JSON-encode the columns whose values are nested, which a Parquet column cannot hold
    when its rows have different shapes (the exposure table's `matched` is the case)."""
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = [json.dumps(v) for v in out[column]]
    return out


def _decode(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = [_retuple(json.loads(v)) for v in out[column]]
    return out


def _retuple(value):
    """Lists become tuples again, so a decoded key is hashable as it was when written."""
    if isinstance(value, list):
        return tuple(_retuple(v) for v in value)
    return value


def _tuples(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Parquet list columns come back as arrays; make them tuples again."""
    for column in columns:
        if column in frame.columns:
            frame[column] = [tuple(v) for v in frame[column]]
    return frame
