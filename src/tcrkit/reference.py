"""Exclusion sets for normalized CSV inputs, independent of source coverage."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from tcrkit.distance import cross_pairs

Binders = dict[str, frozenset[str]]  # epitope -> known positive CDR3beta sequences


@dataclass(frozen=True)
class ReferenceIndex:
    cdr3: set[str]
    epitopes: set[str]
    binders: Binders

    def blocked_candidates(self, receptors: set[str], epitopes: set[str],
                           k_cdr3: int, k_epitope: int) -> dict[str, set[str]]:
        """Return user-side hits, including donor-only receptors."""
        return {
            "cdr3": _hits(receptors, self.cdr3, k_cdr3),
            "epitope": _hits(epitopes, self.epitopes, k_epitope),
        }


def _hits(candidates: set[str], reference: set[str], k: int) -> set[str]:
    if k == 1:
        return candidates & reference
    return {seq for seq, _ in cross_pairs(candidates, reference, k)}


def build_reference(user: pd.DataFrame, references: list[pd.DataFrame]) -> ReferenceIndex:
    """Use all normalized rows, before task filtering or conflict isolation."""
    receptors, epitopes = set(), set()
    for table in references:
        # A bad value on one axis leaves the other axis comparable, for every label.
        receptors.update(table["cdr3_canon"])
        epitopes.update(table["epitope_canon"])
    receptors.discard("")
    epitopes.discard("")

    # Negative sampling excludes reliable pairs across all HLA restrictions.
    binders: defaultdict[str, set[str]] = defaultdict(set)
    for table in (user, *references):
        pairs = table.loc[table["reliable_positive"], ["cdr3_canon", "epitope_canon"]]
        for cdr3, epitope in pairs.itertuples(index=False, name=None):
            if cdr3 and epitope:
                binders[epitope].add(cdr3)
    return ReferenceIndex(receptors, epitopes, {e: frozenset(cs) for e, cs in binders.items()})
