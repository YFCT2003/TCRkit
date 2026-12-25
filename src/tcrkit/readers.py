"""Read each CSV independently and retain all comparable evidence in memory."""
from __future__ import annotations

import csv
import hashlib
import re
import sys
from collections import Counter
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd

from tcrkit import identity
from tcrkit.cleaning import normalize

# The release and digest are pinned together in resources/ipd_imgt_hla/3.66.0.source.json.
# Editable installs use the checkout even when the CLI runs in another directory.
# Wheels carry the same files in tcrkit/_resources.
_PACKAGE = Path(__file__).resolve().parent
RESOURCE_ROOT = (_PACKAGE.parents[1] / "resources" if _PACKAGE.parent.name == "src"
                 else _PACKAGE / "_resources")
RELEASE = "3.66.0"
BASE_URL = ("https://raw.githubusercontent.com/ANHIG/IMGTHLA/"
            "b2055ea33ef464781b9e8ecab20b275b6704f878/")
URL = BASE_URL + "Allelelist.txt"
SHA256 = "1913c5f748e6d649017996686e135dc6ffedc53215d4da7efad8f9165f3d2f35"
ALLELE_FILE = Path("ipd_imgt_hla") / RELEASE / "Allelelist.txt"


class InputError(Exception):
    """An input CSV or the pinned HLA resource cannot be used."""


def pinned_resource(name: Path, digest: str) -> Path:
    """Read and restore verified files in the project resource directory."""
    relative = ALLELE_FILE.parent / name
    url = BASE_URL + name.as_posix()
    path = RESOURCE_ROOT / relative
    try:
        if path.is_file():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError("SHA-256 mismatch")
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("SHA-256 mismatch")
        tmp = NamedTemporaryFile(dir=path.parent, delete=False)
        pending = Path(tmp.name)
        try:
            with tmp:
                tmp.write(data)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
        return path
    except (OSError, HTTPException, ValueError, RuntimeError) as exc:
        raise InputError(
            f"IPD-IMGT/HLA {RELEASE} at {path}: {exc}. Check network and write access, "
            f"or restore {path} from {url} (SHA-256 {digest})."
        ) from exc


def load_pinned_alleles() -> frozenset[str]:
    path = pinned_resource(Path(ALLELE_FILE.name), SHA256)
    try:
        return identity.load_alleles(path)
    except (OSError, ValueError) as exc:
        raise InputError(f"Cannot read IPD-IMGT/HLA allele list at {path}: {exc}") from exc


@dataclass
class CsvInput:
    path: Path
    columns: dict[str, str]


NAMES = {"cdr3b": "CDR3B", "epitope": "Epitope", "hla": "HLA", "label": "Label",
         "chain": "chain", "species": "species"}


def print_message(message: str, stream) -> None:
    """Escape unsupported path and header characters only on limited consoles."""
    try:
        print(message, file=stream)
    except UnicodeEncodeError:
        print(message.encode("ascii", "backslashreplace").decode("ascii"), file=stream)


def _mapping(header: list[str], reference: bool, columns: dict[str, str]) -> dict[str, int]:
    required = ("cdr3b", "epitope") if reference else ("cdr3b", "epitope", "hla", "label")
    missing = [f"--{field} COLUMN" for field in required if field not in columns]
    if missing:
        raise ValueError(f"missing required options: {' '.join(missing)}")
    # Match positions before constructing a DataFrame so duplicate headers stay visible.
    mapping = {}
    for field, name in columns.items():
        name = name.strip()
        matches = [i for i, value in enumerate(header) if value.strip() == name]
        if not name or len(matches) != 1:
            raise ValueError(f"--{field} expects exactly one column named {name!r}. "
                             "Check spelling, capitalization and duplicate headers")
        if matches[0] in mapping.values():
            raise ValueError(f"{name!r} selected twice. Use distinct columns for each field")
        if field == "cdr3b":
            key = re.sub(r"[\s_.-]+", "", name.casefold())
            if key in {"cdr3a", "cdr3α", "cdr3alpha", "tracdr3", "cdr3tra", "alphacdr3", "αcdr3"}:
                raise ValueError(f"{name!r} identifies an alpha chain. Select a beta column")
        mapping[field] = matches[0]
    return mapping


def read_csv(source: CsvInput, *, reference: bool = False) -> pd.DataFrame:
    """Use only explicitly selected columns. Keep unselected optional fields empty."""
    path = source.path
    header = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            rows = (row for row in reader if any(cell.strip() for cell in row))
            header = next(rows, [])
            mapping = _mapping(header, reference, source.columns)
            values = {field: [] for field in mapping}
            for row in rows:
                if len(row) != len(header):
                    raise ValueError(f"line {reader.line_num} has {len(row)} fields, "
                                     f"expected {len(header)}")
                for field, index in mapping.items():
                    values[field].append(row[index])
        table = pd.DataFrame(values)
        if table.empty:
            raise ValueError("no data rows")
        for field in NAMES.keys() - mapping.keys():
            table[field] = ""
        if "chain" in mapping and header[mapping["cdr3b"]].strip().casefold() == "cdr3":
            # A missing chain on a generic column cannot inherit another row's chain.
            table.loc[table["chain"].str.strip() == "", "chain"] = "unknown"
            if not table["chain"].str.strip().str.upper().isin(identity.BETA_CHAINS).any():
                raise ValueError("CDR3 has no rows with a recognized beta chain (e.g. TRB)")
        labels = table["label"].str.strip()
        allowed = {"0", "1", ""} if reference else {"0", "1"}
        invalid = labels[~labels.isin(allowed)]
        if not invalid.empty:
            raise ValueError(f"unknown Label {invalid.iloc[0]!r}. Use 1 for positive or 0 for negative")
        table["label"] = labels
    except (OSError, csv.Error, ValueError) as exc:
        hint = "Check the UTF-8 CSV and specify exact column names after this file."
        if not reference and "--label" in str(exc):
            hint += " For positive-only user data add Label=1 and use --label Label."
        raise InputError(f"{path}: {exc}. Header: {header!r}. {hint}") from exc

    columns_found = ", ".join(
        f"{NAMES.get(field, field)}={header[index]!r}" for field, index in mapping.items()
    )
    print_message(f"{path}: {columns_found}", sys.stdout)
    if not reference and "species" not in mapping:
        print_message(f"Warning: {path}: no --species column supplied. Use human data or "
                      "select the TCR species column with --species COLUMN.", sys.stderr)
    if reference and labels.eq("").all():
        unmapped = [name for i, name in enumerate(header) if i not in mapping.values()]
        issue = "no --label column supplied" if "label" not in mapping else "all labels are blank"
        print_message(
            f"Warning: {path}: {issue}. Unmapped columns: {unmapped!r}. "
            "Comparable sequences still constrain test sets. This file contributes no "
            "known positive pairs. If labels are available, use --label COLUMN (1 positive, 0 negative).",
            sys.stderr,
        )
    return table[list(NAMES)].rename(columns={"species": "tcr_species"}).add_prefix("source_")


def _summarize(path: Path, ev: pd.DataFrame) -> None:
    padded = int(ev["cdr3_padded"].sum())
    invalid = int(ev["cdr3_reason"].ne("").sum())
    counts = Counter(reason for col in ("cdr3_reason", "epitope_reason")
                     for reason in ev[col] if reason)
    summary = (f"{path}: CDR3B kept={len(ev) - padded - invalid} padded={padded} "
               f"invalid={invalid} padded_fraction={padded / len(ev):.4%}")
    print_message(summary + "".join(f" {k}={v}" for k, v in counts.items()), sys.stdout)


def read_inputs(user: CsvInput, references: list[CsvInput]) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Return normalized rows before filtering. Preserve the order of reference groups."""
    raw = read_csv(user)
    alleles = load_pinned_alleles()
    mine = normalize(raw, alleles)
    _summarize(user.path, mine)
    refs = []
    for source in references:
        path = source.path
        raw = read_csv(source, reference=True)
        ev = normalize(raw, alleles)
        _summarize(path, ev)
        for field, name in (("cdr3_canon", "CDR3B"), ("epitope_canon", "Epitope")):
            if ev[field].eq("").all():
                raise InputError(f"{path}: no comparable {name}. Check the column and "
                                 "provide valid standard amino acid sequences.")
        refs.append(ev)
    return mine, refs
