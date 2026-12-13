"""Positive Knowledge Base (spec §4.5): the global index of known binding relations.

The PKB exists to stop the tool from generating an artificial negative that contradicts a
known positive, not to select final positives. It is therefore **global**: every reliable
positive relation reaches it, including ones the User Corpus, the reference history, the
task filters or conflict isolation keep out of the strict task (§4.5). Historical
artificial negatives never enter it: their label is not a non-binding conclusion (§4.1.6).

Two relations are kept apart (§4.5):

- Full:    a reliable (CDR3beta, HLA, Epitope) positive, the restriction confirmed.
- Partial: a reliable (CDR3beta, Epitope) positive whose HLA is missing or not fully
           determined - still a known binder of that epitope.

The query surface is `binders`, indexed by epitope, which is the sole exclusion set of
§6.4 L3; `reason` keeps the full/partial distinction that reports must still break down
separately (§8.2 negative_sampling). Deciding which Evidence Records carry a relation is
Stage 1's job (`curation.pkb_relation`); this module only indexes that column, so the
relation of one row and the index over all rows cannot drift apart.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True, slots=True)
class Pkb:
    binders: dict[str, frozenset[str]]              # epitope -> known binder CDR3beta
    reason: dict[tuple[str, str], str]              # (cdr3, epitope) -> 'full' | 'partial'
    evidence: dict[tuple[str, str], tuple[str, ...]]  # (cdr3, epitope) -> evidence_ids

    def binders_of(self, epitope: str) -> frozenset[str]:
        """`Binders(E)` of §4.5: every CDR3beta with a reliable full or partial relation."""
        return self.binders.get(epitope, frozenset())


def build_pkb(evidence: pd.DataFrame) -> Pkb:
    """Index every Evidence Record that Stage 1 marked as a PKB relation.

    A pair with both a full and a partial relation is reported as full: the stronger
    evidence is what is known about it. Both relations exclude identically (§6.4 L3).
    """
    rows = evidence.loc[evidence["pkb_relation"] != "",
                        ["cdr3_canon", "epitope_canon", "pkb_relation", "evidence_id"]]
    binders: defaultdict[str, set[str]] = defaultdict(set)
    reason: dict[tuple[str, str], str] = {}
    sources: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for cdr3, epitope, relation, evidence_id in rows.itertuples(index=False, name=None):
        binders[epitope].add(cdr3)
        pair = (cdr3, epitope)
        if reason.get(pair) != "full":
            reason[pair] = relation
        sources[pair].append(evidence_id)
    return Pkb(
        binders={e: frozenset(c) for e, c in binders.items()},
        reason=reason,
        evidence={pair: tuple(ids) for pair, ids in sources.items()},
    )
