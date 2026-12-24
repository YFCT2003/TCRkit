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
            "hla_completion_basis": [h.basis for h in hla],
            "hla_confirmed": [h.confirmed for h in hla],
            "mhc_class": [h.mhc_class for h in hla],
        },
        index=src.index,
    )


def entity_ids(canon: pd.DataFrame, hla: pd.Series) -> list[str]:
    """Build triplet identifiers at the HLA resolution used for comparison."""
    return [
        identity.entity_id(c, e, h) if c and e else ""
        for c, e, h in zip(canon["cdr3_canon"], canon["epitope_canon"], hla)
    ]


def normalize(src: pd.DataFrame, alleles: frozenset[str]) -> pd.DataFrame:
    ev = pd.concat([src, canonical_columns(src, alleles)], axis=1)
    # Compare verified A/B/C alleles at two fields. Keep other restrictions
    # distinct in the evidence even when they cannot become final positives.
    hla = ev["hla_two_field"].where(ev["hla_two_field"] != "", ev["hla_canon"])
    ev["entity_id"] = entity_ids(ev, hla)
    ev["reliable_positive"] = ev["source_label"] == "1"
    return ev


def add_relations(ev: pd.DataFrame, negative: pd.Series, binders: Binders | None = None) -> None:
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

    # Multi-target is keyed on canonical epitope identity: the same epitope under different
    # HLA is not a second target (§4.7).
    if binders is None:
        pairs = ev.loc[ev["reliable_positive"] & ev["cdr3_canon"].ne("")
                       & ev["epitope_canon"].ne("")]
        targets = pairs.groupby("cdr3_canon")["epitope_canon"].nunique()
        ev["distinct_epitopes"] = ev["cdr3_canon"].map(targets).fillna(0).astype(int)
    else:
        # One set per epitope across the user and all references, before filtering.
        counts = Counter(c for receptors in binders.values() for c in receptors)
        ev["distinct_epitopes"] = [counts[c] for c in ev["cdr3_canon"]]
    ev["multi_target"] = ev["distinct_epitopes"] > 1


def _reasons(row, donor: bool, cdr3_range, epitope_lengths, strict: bool) -> tuple[str, ...]:
    """Why this Evidence Record is not eligible, in spec order; empty means eligible."""
    out = []
    if not row.reliable_positive:
        out.append("label_not_reliable_positive")
    if row.species_declared_non_human:
        # §4.2 [L]: the canonical junction convention is defined for human TRB and must not
        # be carried over to another species, so a record that declares one is out of the
        # strict task. It stays a reliable positive and keeps its PKB relation.
        out.append("species_not_human")
    if row.cdr3_reason:
        out.append(row.cdr3_reason)
    if row.epitope_reason:
        out.append(row.epitope_reason)
    if row.conflict_isolated:
        out.append("evidence_conflict_isolated")

    if donor:
        # AS donors need no target epitope length, MHC range or complete HLA restriction;
        # a known multi-target CDR3beta is excluded under both policies (§4.6, §4.7).
        if row.multi_target:
            out.append("multi_target_donor_excluded")
        return tuple(out)

    if row.hla_reason:
        out.append(row.hla_reason)
    if (row.cdr3_canon and cdr3_range is not None
            and not cdr3_range[0] <= row.cdr3_length <= cdr3_range[1]):
        out.append("cdr3_length_out_of_task_range")
    if row.epitope_canon and row.epitope_length not in epitope_lengths:
        out.append("epitope_length_out_of_task")
    if row.multi_target and strict:
        out.append("cross_reactivity_strict_exclusion")
    return tuple(out)


def add_eligibility(ev: pd.DataFrame, cdr3_range=defaults.CDR3_LENGTH_RANGE,
                    epitope_lengths=(defaults.EPITOPE_LENGTH,),
                    strict: bool = True) -> None:
    """Task length and HLA filters apply to targets. Donors retain off-task evidence."""
    for prefix, donor in (("final_positive", False), ("as_donor", True)):
        reasons = [
            _reasons(row, donor, cdr3_range, epitope_lengths, strict)
            for row in ev.itertuples(index=False)
        ]
        ev[f"{prefix}_rejections"] = reasons
        ev[f"{prefix}_eligible"] = [not r for r in reasons]


def clean_user(normalized: pd.DataFrame, binders: Binders | None = None) -> pd.DataFrame:
    """Use all known targets but isolate label conflicts only within the user data."""
    ev = normalized.copy()
    add_relations(ev, ev["source_label"] == "0", binders)
    add_eligibility(ev)
    # Only the receptor is copied from a donor into a CSV. Its length must
    # match the task even when its original epitope or HLA is off task.
    outside = ev["as_donor_eligible"] & ~ev["cdr3_length"].between(*defaults.CDR3_LENGTH_RANGE)
    ev.loc[outside, "as_donor_eligible"] = False
    ev.loc[outside, "as_donor_rejections"] = ev.loc[outside, "as_donor_rejections"].map(
        lambda _: ("cdr3_length_out_of_task_range",)
    )
    for prefix in ("final_positive", "as_donor"):
        flag = f"{prefix}_eligible"
        reasons = f"{prefix}_rejections"
        duplicate = ev[flag] & ev.duplicated([flag, "entity_id"])
        ev.loc[duplicate, flag] = False
        ev.loc[duplicate, reasons] = ev.loc[duplicate, reasons].map(
            lambda _: ("duplicate_triplet",)
        )
    return ev
