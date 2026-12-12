"""Source adapters: the only extension point. Each maps (file, manifest column_mapping)
to (raw table with every source column kept, effective column mapping)."""
from tcrkit.adapters import generic_table, piste

ADAPTERS = {
    "generic_table": generic_table.read,
    "piste": piste.read,
}
