"""PISTE reference-model tables (example_data/PISTE): fixed column mapping."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from tcrkit.adapters import generic_table

COLUMN_MAPPING = {"cdr3b": "CDR3", "epitope": "MT_pep", "hla": "HLA_type", "label": "Label"}


def read(path: Path, column_mapping: dict[str, str] | None) -> tuple[pd.DataFrame, dict[str, str]]:
    if column_mapping is not None:
        raise ValueError("adapter 'piste' has a fixed column mapping; remove column_mapping from the entry")
    return generic_table.read(path, COLUMN_MAPPING)
