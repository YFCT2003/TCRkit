"""Normalize all evidence before selecting user positives and donor candidates."""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from tcrkit import defaults, identity
from tcrkit.reference import Binders

HUMAN = {"human", "homosapiens", "9606"}


def _map_unique(keys: list, fn):
    """Apply `fn` to each distinct key once; canonicalisation depends on nothing else."""
    cache = {k: fn(*k) for k in dict.fromkeys(keys)}
    return [cache[k] for k in keys]


def canonical_columns(src: pd.DataFrame, alleles: frozenset[str]) -> pd.DataFrame:
    """Keep comparable dimensions even when another field is invalid."""
    cdr3 = _map_unique(
        list(zip(src["source_cdr3b"], src["source_chain"])),
        lambda seq, chain: identity.canon_cdr3(seq, chain=chain),
    )
    epitope = _map_unique([(e,) for e in src["source_epitope"]], identity.canon_epitope)
    hla = _map_unique([(h,) for h in src["source_hla"]], lambda h: identity.canon_hla(h, alleles))

    return pd.DataFrame(
        {
            "species_declared_non_human": [
                bool(s.strip()) and re.sub(r"[\s_-]+", "", s.casefold()) not in HUMAN
                for s in src["source_tcr_species"]
            ],
            "cdr3_canon": [c.canon for c in cdr3],
            "cdr3_reason": [c.reason for c in cdr3],
            "cdr3_padded": [c.padded for c in cdr3],
            "cdr3_length": [len(c.canon) for c in cdr3],
            "epitope_canon": [e.canon for e in epitope],
            "epitope_reason": [e.reason for e in epitope],
            "epitope_length": [len(e.canon) for e in epitope],
            "hla_canon": [h.canon for h in hla],
            "hla_two_field": [h.two_field for h in hla],
            "hla_reason": [h.reason for h in hla],
            "hla_confirmed": [h.confirmed for h in hla],
            "mhc_class": [h.mhc_class for h in hla],
        },
        index=src.index,
    )


def normalize(src: pd.DataFrame, alleles: frozenset[str]) -> pd.DataFrame:
    ev = pd.concat([src, canonical_columns(src, alleles)], axis=1)
    ev["reliable_positive"] = ev["source_label"] == "1"
    return ev


def _mark_conflicts(ev: pd.DataFrame) -> None:
    # Compare verified A/B/C alleles at two fields. Keep other restrictions
    # distinct in the evidence even when they cannot become final positives.
    hla = ev["hla_two_field"].where(ev["hla_two_field"] != "", ev["hla_canon"])
    ev["entity_id"] = [
        identity.entity_id(c, e, h) if c and e else ""
        for c, e, h in zip(ev["cdr3_canon"], ev["epitope_canon"], hla)
    ]
    negative = ev["source_label"].eq("0")
    # Isolate conflicting labels on the same triplet. A negative without a
    # confirmed restriction conflicts with every HLA for the same pair.
    pair = list(zip(ev["cdr3_canon"], ev["epitope_canon"]))
    ev["_pair"] = [p if all(p) else None for p in pair]
    entity = ev["entity_id"].where(ev["entity_id"] != "")
    conflicting_triplets = set(entity[ev["reliable_positive"]].dropna()) & set(
        entity[negative].dropna()
    )
    conflicting_pairs = set(
        ev.loc[negative & ev["hla_confirmed"].eq(False), "_pair"].dropna()
    ) & set(ev.loc[ev["reliable_positive"], "_pair"].dropna())
    ev["conflict_isolated"] = (
        ev["entity_id"].isin(conflicting_triplets) & (ev["entity_id"] != "")
    ) | (ev["_pair"].isin(conflicting_pairs) & ev["_pair"].notna())
    del ev["_pair"]


def _reasons(row, donor: bool) -> tuple[str, ...]:
    """Only final targets require a 9-mer and a verified HLA allele."""
    out = []
    if not row.reliable_positive:
        out.append("label_not_reliable_positive")
    if row.species_declared_non_human:
        # Keep positive evidence for exclusions even if the species is off task.
        out.append("species_not_human")
    if row.cdr3_reason:
        out.append(row.cdr3_reason)
    if row.epitope_reason:
        out.append(row.epitope_reason)
    if row.conflict_isolated:
        out.append("evidence_conflict_isolated")

    if not donor and row.hla_reason:
        out.append(row.hla_reason)
    low, high = defaults.CDR3_LENGTH_RANGE
    if row.cdr3_canon and not low <= row.cdr3_length <= high:
        out.append("cdr3_length_out_of_task_range")
    if not donor and row.epitope_canon and row.epitope_length != defaults.EPITOPE_LENGTH:
        out.append("epitope_length_out_of_task")
    if row.multi_target:
        out.append("multi_target_donor_excluded" if donor else "cross_reactivity_strict_exclusion")
    return tuple(out)


def clean_user(normalized: pd.DataFrame, binders: Binders) -> pd.DataFrame:
    """Count all known targets but isolate label conflicts only within user data."""
    ev = normalized.copy()
    _mark_conflicts(ev)
    # Each binder set counts a receptor once per peptide across all inputs.
    counts = Counter(c for receptors in binders.values() for c in receptors)
    ev["distinct_epitopes"] = [counts[c] for c in ev["cdr3_canon"]]
    ev["multi_target"] = ev["distinct_epitopes"] > 1
    for prefix in ("final_positive", "as_donor"):
        flag = f"{prefix}_eligible"
        reasons = f"{prefix}_rejections"
        ev[reasons] = [_reasons(row, prefix == "as_donor") for row in ev.itertuples(index=False)]
        ev[flag] = ~ev[reasons].astype(bool)
        duplicate = ev[flag] & ev.duplicated([flag, "entity_id"])
        ev.loc[duplicate, flag] = False
        ev.loc[duplicate, reasons] = ev.loc[duplicate, reasons].map(
            lambda _: ("duplicate_triplet",)
        )
    return ev
