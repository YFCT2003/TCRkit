"""Column-mapping driven adapter: the manifest entry names which source column holds each field."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

FIELDS = {"cdr3b", "epitope", "hla", "label"}
REQUIRED = {"cdr3b", "epitope", "label"}  # reference data may lack HLA (spec §4.8)


def read_raw(path: Path) -> pd.DataFrame:
    """Every cell as the exact source string: no type inference, no NA conversion."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8")


def read(path: Path, column_mapping: dict[str, str] | None) -> tuple[pd.DataFrame, dict[str, str]]:
    if column_mapping is None:
        raise ValueError("adapter 'generic_table' needs a column_mapping in the manifest entry")
    unknown = sorted(set(column_mapping) - FIELDS)
    if unknown:
        raise ValueError(f"column_mapping: unknown field(s) {unknown}; allowed {sorted(FIELDS)}")
    missing = sorted(REQUIRED - set(column_mapping))
    if missing:
        raise ValueError(f"column_mapping: required field(s) {missing} not mapped")
    table = read_raw(path)
    absent = [c for c in column_mapping.values() if c not in table.columns]
    if absent:
        raise ValueError(f"mapped column(s) {absent} not in file; columns are {list(table.columns)}")
    return table, dict(column_mapping)
