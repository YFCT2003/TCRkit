"""Read each CSV independently and retain all comparable evidence in memory."""
from __future__ import annotations

import csv
import hashlib
import re
import sys
from collections import Counter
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


ALIASES = {
    "cdr3b": {"cdr3beta", "cdr3b", "trbcdr3"},
    "epitope": {"epitope", "peptide", "mtpep"},
    "hla": {"hla", "mhc", "hlatype", "mhcallele"},
    "label": {"label", "binding", "binder"},
    "chain": {"chain", "tcrchain"},
    "tcr_species": {"species", "tcrspecies"},
}
NAMES = {"cdr3b": "CDR3beta", "epitope": "Epitope", "hla": "HLA", "label": "Label"}


def _header_key(name: str) -> str:
    return re.sub(r"[\s_.-]+", "", name.casefold()).replace("β", "beta")


def _print_header(message: str, stream) -> None:
    """Escape unsupported header characters only on limited consoles."""
    try:
        print(message, file=stream)
    except UnicodeEncodeError:
        print(message.encode("ascii", "backslashreplace").decode("ascii"), file=stream)


def _mapping(header: list[str], reference: bool) -> dict[str, int]:
    # Match positions before constructing a DataFrame so duplicate headers stay visible.
    keys = [_header_key(name) for name in header]
    mapping = {}
    for field, aliases in ALIASES.items():
        indices = [i for i, key in enumerate(keys) if key in aliases]
        if len(indices) > 1:
            names = [header[i] for i in indices]
            hint = ("Keep the intended column and rename the others, "
                    f"for example to extra_{field}")
            if field == "hla" and "mhc" in keys and "hla" in keys:
                hint = ("If HLA contains allele names and MHC contains sequences, "
                        "rename MHC to MHC_sequence")
            raise ValueError(
                f"multiple columns for {NAMES.get(field, field)}: {names!r}. {hint}"
            )
        if indices:
            mapping[field] = indices[0]
    if "cdr3" in keys and ("chain" in mapping or "cdr3b" not in mapping):
        if "chain" not in mapping:
            raise ValueError("CDR3 requires a chain column identifying TRB rows. "
                             "Rename to CDR3beta only if the source confirms beta chains")
        if "cdr3b" in mapping or keys.count("cdr3") != 1:
            raise ValueError("multiple candidate CDR3beta columns including CDR3. "
                             "Keep the confirmed beta column and rename the other "
                             "column to e.g. extra_cdr3b")
        mapping["cdr3b"] = keys.index("cdr3")
    for field in ("cdr3b", "epitope", "hla", "label"):
        if field not in mapping and (not reference or field in {"cdr3b", "epitope"}):
            if field == "label":
                raise ValueError("missing Label. For a positive-only table, add Label=1")
            raise ValueError(f"missing {NAMES[field]}")
    return mapping


def read_csv(path: Path, *, reference: bool = False) -> pd.DataFrame:
    """Read text cells literally. Never infer an index, a label, or a missing value."""
    header = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            rows = (row for row in reader if any(cell.strip() for cell in row))
            header = next(rows, [])
            mapping = _mapping(header, reference)
            columns = {field: [] for field in mapping}
            for row in rows:
                if len(row) != len(header):
                    raise ValueError(f"line {reader.line_num} has {len(row)} fields, "
                                     f"expected {len(header)}")
                for field, index in mapping.items():
                    columns[field].append(row[index])
        table = pd.DataFrame(columns)
        if table.empty:
            raise ValueError("no data rows")
        for field in ALIASES.keys() - mapping.keys():
            table[field] = ""
        if _header_key(header[mapping["cdr3b"]]) == "cdr3":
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
        raise InputError(
            f"{path}: {exc}. Header: {header!r}. Check the UTF-8 CSV and rename columns "
            "to match e.g. CDR3beta,Epitope,HLA,Label (HLA and Label optional for references)."
        ) from exc

    columns_found = ", ".join(
        f"{NAMES.get(field, field)}={header[index]!r}" for field, index in mapping.items()
    )
    _print_header(f"{path}: {columns_found}", sys.stdout)
    if reference and labels.eq("").all():
        unmapped = [name for i, name in enumerate(header) if i not in mapping.values()]
        issue = "no recognized Label column" if "label" not in mapping else "all labels are blank"
        _print_header(
            f"Warning: {path}: {issue}. Unmapped columns: {unmapped!r}. "
            "Comparable sequences still constrain test sets. This file contributes no "
            "known positive pairs. If labels are available, use Label (1 positive, 0 negative).",
            sys.stderr,
        )
    return table[list(ALIASES)].add_prefix("source_")


def _summarize(path: Path, ev: pd.DataFrame) -> None:
    padded = int(ev["cdr3_padded"].sum())
    invalid = int(ev["cdr3_reason"].ne("").sum())
    counts = Counter(reason for col in ("cdr3_reason", "epitope_reason")
                     for reason in ev[col] if reason)
    print(f"{path}: CDR3beta kept={len(ev) - padded - invalid} padded={padded} "
          f"invalid={invalid} padded_fraction={padded / len(ev):.4%}",
          *(f"{k}={v}" for k, v in counts.items()))


def read_inputs(user: Path, references: list[Path]) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Return normalized rows before filtering. Preserve the order of reference paths."""
    raw = read_csv(user)
    alleles = load_pinned_alleles()
    mine = normalize(raw, alleles)
    _summarize(user, mine)
    refs = []
    for path in references:
        ev = normalize(read_csv(path, reference=True), alleles)
        _summarize(path, ev)
        for field, name in (("cdr3_canon", "CDR3beta"), ("epitope_canon", "Epitope")):
            if ev[field].eq("").all():
                raise InputError(f"{path}: no comparable {name}. Check the column and "
                                 "provide valid standard amino acid sequences.")
        refs.append(ev)
    return mine, refs
