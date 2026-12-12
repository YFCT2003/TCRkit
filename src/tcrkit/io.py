"""Input manifests (structure of example_data/PISTE/manifest.json), file checksums,
and the pinned IPD-IMGT/HLA release (spec §3.1, §4.8, §9)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import Field, ValidationError

from tcrkit.adapters import ADAPTERS
from tcrkit.config import StrictModel, describe_errors


class InputError(Exception):
    """An input manifest, input file or pinned resource is invalid (CLI exit code 4)."""


Count = Annotated[int, Field(ge=0)]


class ExpectedCounts(StrictModel):
    row_count: Count
    accepted_count: Count
    label_counts: dict[str, Count]


class InputEntry(StrictModel):
    asset_id: str
    namespace: str
    role: Literal["user_corpus", "reference_model"]
    adapter: str
    split: Literal["train", "validation", "test"] | None = None
    path: str
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    expected_counts: ExpectedCounts
    column_mapping: dict[str, str] | None = None


class SourceMeta(StrictModel):
    source: str
    dataset_version: str
    parser_version: str
    label_semantics: Annotated[dict[str, str], Field(min_length=1)]
    acquired_on: str | None = None
    source_url: str | None = None
    known_coverage_gaps: list[str] = []


class ReferenceModelMeta(SourceMeta):
    model_id: str
    coverage_status: Literal["verified_complete", "declared_complete", "partial", "unavailable"]


class Manifest(StrictModel):
    schema_version: Literal["3"]
    corpus: SourceMeta | None = None
    reference_model: ReferenceModelMeta | None = None
    inputs: Annotated[list[InputEntry], Field(min_length=1)]

    @property
    def meta(self) -> SourceMeta:
        return self.corpus or self.reference_model


def load_manifest(path: Path, kind: Literal["corpus", "reference_model"]) -> Manifest:
    """Parse and check a manifest's structure; reads no data file."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # JSON is valid YAML
        m = Manifest.model_validate(raw)
    except (OSError, yaml.YAMLError) as e:
        raise InputError(f"{path}: cannot read manifest: {e}") from e
    except ValidationError as e:
        raise InputError(f"{path}: {describe_errors(e)}") from e

    other = "reference_model" if kind == "corpus" else "corpus"
    if getattr(m, kind) is None or getattr(m, other) is not None:
        raise InputError(f"{path}: expected a '{kind}' manifest (one '{kind}' block, no '{other}' block)")
    role = "user_corpus" if kind == "corpus" else "reference_model"
    for i, e in enumerate(m.inputs):
        where = f"{path}: inputs.{i} ({e.asset_id})"
        if e.role != role:
            raise InputError(f"{where}: role '{e.role}' not allowed in a {kind} manifest (expected '{role}')")
        if kind == "reference_model" and e.split is None:
            raise InputError(f"{where}: split is required for reference_model inputs (train/validation/test)")
        if e.adapter not in ADAPTERS:
            raise InputError(f"{where}: unknown adapter '{e.adapter}' (known: {', '.join(sorted(ADAPTERS))})")
    return m


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_asset(entry: InputEntry, meta: SourceMeta, base_dir: Path) -> dict:
    """Verify one input file against its manifest entry; return its source record."""
    file = base_dir / entry.path
    if not file.is_file():
        raise InputError(f"{file}: file not found (asset {entry.asset_id})")
    digest = sha256_file(file)
    if digest != entry.sha256:
        raise InputError(f"{file}: sha256 mismatch: manifest {entry.sha256}, file {digest}")
    try:
        table, mapping = ADAPTERS[entry.adapter](file, entry.column_mapping)
    except ValueError as e:
        raise InputError(f"{file}: {e}") from e

    labels = table[mapping["label"]]
    accepted = labels[labels.isin(list(meta.label_semantics))]  # label meaning must be declared
    found = {
        "row_count": len(table),
        "accepted_count": len(accepted),
        "label_counts": {k: int(n) for k, n in sorted(accepted.value_counts().items())},
    }
    expected = entry.expected_counts.model_dump()
    expected["label_counts"] = dict(sorted(expected["label_counts"].items()))
    diffs = [f"{k}: expected {expected[k]}, found {found[k]}" for k in found if found[k] != expected[k]]
    if diffs:
        raise InputError(f"{file}: expected_counts mismatch: {'; '.join(diffs)}")

    return {
        "asset_id": entry.asset_id,
        "namespace": entry.namespace,
        "role": entry.role,
        "split": entry.split,
        "adapter": entry.adapter,
        "path": entry.path,
        **meta.model_dump(),
        "sha256": digest,
        **found,
        "column_mapping": mapping,
    }


def check_ipd_release(resources_root: Path, release: str) -> Path:
    """The configured release must exist under resources/ipd_imgt_hla/ and its
    Allelelist.txt must declare that same release (no mixing of releases)."""
    root = Path(resources_root) / "ipd_imgt_hla"
    release_dir = root / release
    if not release_dir.is_dir():
        available = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
        raise InputError(
            f"IPD-IMGT/HLA release '{release}' not found under {root}; "
            f"available: {', '.join(available) or 'none'}"
        )
    allelelist = release_dir / "Allelelist.txt"
    if not allelelist.is_file():
        raise InputError(f"{allelelist}: missing; cannot confirm the IPD-IMGT/HLA release")
    declared = None
    with open(allelelist, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            if line.startswith("# version:"):
                declared = line.split(":", 1)[1].strip().removeprefix("IPD-IMGT/HLA").strip()
    if declared != release:
        raise InputError(
            f"{allelelist}: declares release '{declared}' but the config pins '{release}'; "
            "IPD-IMGT/HLA releases must not be mixed"
        )
    return release_dir
