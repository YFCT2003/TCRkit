"""Column-mapping driven adapter: the manifest entry names which source column holds each field."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

FIELDS = {
    "cdr3b", "epitope", "hla", "label",
    # Optional source declarations. Stage 1 interprets them; it never infers them from the
    # sequences themselves (spec §4.1, §4.2).
    "chain",              # chain the CDR3 column holds, e.g. TRB
    "tcr_species",        # species of the receptor; the canonical junction convention is human TRB
    "upstream_record_id", # id of the upstream record this row was imported from (§4.1 Evidence Cluster)
    "publication",        # publication the evidence comes from (§4.1 possible_evidence_duplicate)
    "antigen_type",       # antigen category the source declares for this epitope (§6.3 taxonomy)
}
REQUIRED = {"cdr3b", "epitope", "label"}  # reference data may lack HLA (spec §4.8)


def read(path: Path, column_mapping: dict[str, str] | None) -> tuple[pd.DataFrame, dict[str, str]]:
    if column_mapping is None:
        raise ValueError("adapter 'generic_table' needs a column_mapping in the manifest entry")
    unknown = sorted(set(column_mapping) - FIELDS)
    if unknown:
        raise ValueError(f"column_mapping: unknown field(s) {unknown}; allowed {sorted(FIELDS)}")
    missing = sorted(REQUIRED - set(column_mapping))
    if missing:
        raise ValueError(f"column_mapping: required field(s) {missing} not mapped")
    # every cell as the exact source string: no type inference, no NA conversion
    table = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8")
    absent = [c for c in column_mapping.values() if c not in table.columns]
    if absent:
        raise ValueError(f"mapped column(s) {absent} not in file; columns are {list(table.columns)}")
    return table, dict(column_mapping)
