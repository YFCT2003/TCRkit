"""Input manifests (structure of example_data/PISTE/manifest.json), file checksums,
the pinned IPD-IMGT/HLA release, and the run bundle's file formats (spec §3.1, §4.8, §8.1,
§9)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import Field, ValidationError, model_validator

from tcrkit.adapters import ADAPTERS
from tcrkit.config import NonNegativeInt, StrictModel, describe_errors


class InputError(Exception):
    """An input manifest, input file or pinned resource is invalid (CLI exit code 4)."""


class ExpectedCounts(StrictModel):
    row_count: NonNegativeInt       # data rows in the file
    accepted_count: NonNegativeInt  # rows the adapter turned into Source Records
    label_counts: dict[str, NonNegativeInt]  # raw label value -> rows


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

    @model_validator(mode="after")
    def _split_matches_role(self):
        # split is a reference model's historical role (spec §3.1); a user corpus has none
        if self.role == "reference_model" and self.split is None:
            raise ValueError("split is required for reference_model inputs (train/validation/test)")
        if self.role == "user_corpus" and "split" in self.model_fields_set:
            raise ValueError("split is a reference-model history role; user_corpus inputs must not carry it")
        return self


class SourceMeta(StrictModel):
    source: str
    dataset_version: str
    parser_version: str
    label_semantics: Annotated[dict[str, str], Field(min_length=1)]
    # What the source declares about its own CDR3beta boundaries (spec §4.2.3), which must
    # itself have a traceable basis in the source's documentation. Absent means the source
    # declares nothing, and Stage 1 then never adds or removes anchor residues. Only
    # `anchor_trimmed_cf` - the source states the omitted residues are C and F - makes
    # restoring them determinate; `anchor_trimmed` alone does not (§4.2.3 B3).
    cdr3_boundary_convention: (
        Literal["anchor_inclusive", "anchor_trimmed_cf", "anchor_trimmed"] | None
    ) = None
    # None = unknown, never invented; known_coverage_gaps [] = declared to have none
    acquisition_date: str | None = None
    source_url: str | None = None
    known_coverage_gaps: list[str] | None = None


class ReferenceModelMeta(SourceMeta):
    model_id: str
    model_version: str | None = None
    coverage_status: Literal["verified_complete", "declared_complete", "partial", "unavailable"]


class Manifest(StrictModel):
    schema_version: Literal["3"]
    corpus: SourceMeta | None = None
    reference_model: ReferenceModelMeta | None = None
    inputs: Annotated[list[InputEntry], Field(min_length=1)]

    @property
    def meta(self) -> SourceMeta:
        return self.corpus or self.reference_model


_ROLE_OF_KIND = {"corpus": "user_corpus", "reference_model": "reference_model"}


def load_manifest(path: Path, kind: Literal["corpus", "reference_model"]) -> Manifest:
    """Parse and check a manifest's structure; reads no data file."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # JSON is valid YAML
        m = Manifest.model_validate(raw)
    except (OSError, yaml.YAMLError) as e:
        raise InputError(f"{path}: cannot read manifest: {e}") from e
    except ValidationError as e:
        raise InputError(f"{path}: {describe_errors(e)}") from e

    blocks = [k for k in _ROLE_OF_KIND if getattr(m, k) is not None]
    if blocks != [kind]:
        raise InputError(f"{path}: expected exactly one '{kind}' block, found {blocks or 'none'}")
    role = _ROLE_OF_KIND[kind]
    for i, e in enumerate(m.inputs):
        where = f"{path}: inputs.{i} ({e.asset_id})"
        if e.role != role:
            raise InputError(f"{where}: role '{e.role}' not allowed in a {kind} manifest (expected '{role}')")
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
    """Verify one input file against its manifest entry; return its source record.

    Only reading and label mapping happen here; quality curation is Stage 1 and never
    removes Source Records (spec §3.2).
    - row_count: data rows read from the file.
    - accepted_count: rows the adapter kept as Source Records. V1 adapters keep every
      row of a well-formed file (a malformed file fails to read), so it equals row_count.
    - label_counts: rows per raw label value. Every observed value must have a declared
      meaning in label_semantics, otherwise the file cannot be interpreted (spec §3.1).
    """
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

    label_counts = {k: int(n) for k, n in sorted(table[mapping["label"]].value_counts().items())}
    found = {"row_count": len(table), "accepted_count": len(table), "label_counts": label_counts}
    expected = entry.expected_counts.model_dump()
    # a label declared with count 0 is never observed, so it cannot appear in found
    expected["label_counts"] = {k: n for k, n in sorted(expected["label_counts"].items()) if n}
    diffs = [f"{k}: expected {expected[k]}, found {found[k]}" for k in found if found[k] != expected[k]]
    if diffs:
        raise InputError(f"{file}: expected_counts mismatch: {'; '.join(diffs)}")
    undeclared = sorted(set(label_counts) - set(meta.label_semantics))
    if undeclared:
        raise InputError(
            f"{file}: label value(s) {undeclared} in column '{mapping['label']}' have no declared "
            f"meaning in label_semantics {sorted(meta.label_semantics)}"
        )

    return {
        "asset_id": entry.asset_id,
        "namespace": entry.namespace,
        "role": entry.role,
        "split": entry.split,
        "adapter": entry.adapter,
        "path": entry.path,
        # Where the asset was read from, so Stage 1 can re-read it through its adapter;
        # a string, because the source record is written to the run bundle as JSON.
        "file": str(file),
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


# --- run bundle files (spec §8.1; the formats themselves are [E]) ------------------------


def write_table(frame: pd.DataFrame, path: Path) -> Path:
    """Write one stage product as Parquet, which keeps the dtypes a CSV round trip loses."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def read_table(path: Path) -> pd.DataFrame:
    """Read back a frozen stage product. Nothing here recomputes it (§7.1).

    A product that is absent or unreadable is an input error naming the file: an audit or a
    resampling reads a bundle the way a run reads its inputs, and a corrupt bundle must say
    which file it could not read rather than raise whatever the reader raised (§7.2, §8.1).
    """
    try:
        return pd.read_parquet(path)
    except (OSError, ValueError) as e:      # pyarrow's ArrowInvalid is a ValueError
        raise InputError(f"{path}: cannot be read as a stored table: {e}") from e


def write_json(data: dict, path: Path) -> Path:
    """Write a report, certificate or frozen dict product, key order as written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_plain) + "\n",
                    encoding="utf-8")
    return path


def read_json(path: Path) -> dict:
    """Read back a report or a frozen dict product; an unreadable one names itself."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:      # JSONDecodeError and UnicodeDecodeError both
        raise InputError(f"{path}: cannot be read as JSON: {e}") from e


def write_yaml(data: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
                    encoding="utf-8")
    return path


def _plain(value):
    """JSON fallback for the types a product legitimately holds: sets, numpy scalars and
    paths. Anything else is a bug in the producer and must not be silently stringified."""
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not a JSON product value: {value!r}")
