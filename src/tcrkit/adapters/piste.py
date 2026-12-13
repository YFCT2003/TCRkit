"""PISTE reference-model tables (example_data/PISTE): fixed column mapping."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from tcrkit.adapters import generic_table

COLUMN_MAPPING = {"cdr3b": "CDR3", "epitope": "MT_pep", "hla": "HLA_type", "label": "Label"}


def read(path: Path, column_mapping: dict[str, str] | None) -> tuple[pd.DataFrame, dict[str, str]]:
    # A manifest entry must declare None. The adapter's own mapping is also accepted
    # because Stage 1 re-reads each asset through its adapter with the effective mapping
    # that reading it returned (curation._read_asset), which for this adapter is this one.
    if column_mapping not in (None, COLUMN_MAPPING):
        raise ValueError("adapter 'piste' has a fixed column mapping; remove column_mapping from the entry")
    return generic_table.read(path, COLUMN_MAPPING)
