"""Stage 1 - Data Curation (spec §4.1-§4.4, §4.6, §4.7).

One Evidence Record per row of one long table: the source record's own values under
`source_*`, the canonical identity derived from them, the eligibility conclusions and the
reason for every exclusion. Filtering never removes a row (§3.2), and a record kept out of
the strict task keeps whatever canonical identity could be derived, so that Ticket 04 can
decide its exposure state from the identity or from a named normalisation failure (§4.2).

Stage 1 is deterministic and uses no randomness: no sub-seed is derived here (§9). Its
traversal order is canonical-identity lexicographic order, so permuting the input rows
changes neither the canonical identity nor any eligibility conclusion.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from tcrkit import identity
from tcrkit.adapters import ADAPTERS, generic_table
from tcrkit.cleaning import add_eligibility, add_relations, canonical_columns, entity_ids
from tcrkit.config import Config
from tcrkit.exposure import coverage_table, exposure_index, exposure_report
from tcrkit.io import InputError
from tcrkit.pkb import Pkb, build_pkb

if TYPE_CHECKING:  # Validation lives in run.py, which orchestrates this module
    from tcrkit.run import Validation

# Evidence Policy: how a source's declared label meaning is interpreted (§4.1). Historical
# artificial negatives are not experimental negatives and never enter the PKB (§4.1.6).
LABEL_CLASSES = {
    "experimental_positive": "positive",
    "historical_positive": "positive",
    "experimental_negative": "experimental_negative",
    "historical_negative": "artificial_negative",
    "unknown": "unknown",
}

# Reason codes this module adds to those of identity.REASONS (§8.2 data_retention).
REASONS: dict[str, str] = {
    "label_not_reliable_positive": "the source's declared label is not a reliable positive",
    "species_not_human": "source declares a non-human receptor; the canonical junction convention is human TRB",
    "cdr3_length_out_of_task_range": "canonical CDR3beta outside task.cdr3_length_range",
    "epitope_length_out_of_task": "canonical epitope length outside task.epitope_lengths",
    "evidence_conflict_isolated": "reliable positive and experimental negative evidence for the same triplet",
    "cross_reactivity_strict_exclusion": "multi-target CDR3beta excluded by task.cross_reactivity",
    "multi_target_donor_excluded": "known multi-target CDR3beta is never an AS donor",
}

# The fields a manifest may map, as `source_<field>` columns; `source_<name>` keeps every
# other column of the file. One source of truth: the adapter contract decides the set.
_MAPPED_FIELDS = tuple(sorted(generic_table.FIELDS))
# Canonical-identity lexicographic order, the deterministic traversal order of §9. The last
# key is content-derived, so the order does not depend on the order of the input rows.
_TRAVERSAL_ORDER = ["cdr3_canon", "epitope_canon", "hla_canon", "evidence_id"]


@dataclass(frozen=True)
class Curation:
    evidence: pd.DataFrame   # one Evidence Record per row; see the module docstring
    retention: dict          # §8.2 data_retention counts
    pkb: Pkb                 # §4.5 global positive knowledge base
    exposure: pd.DataFrame   # §4.8 reference history exposure, one row per record+dimension
    coverage: pd.DataFrame   # §4.8 coverage status and unverifiable counts, per source
    exposure_report: dict    # §8.2 exposure_report content (assembled into report.json by 07)


def curate(validation: "Validation") -> Curation:
    """Stage 1 over the validated inputs: canonicalise, relate and decide eligibility."""
    alleles = identity.load_alleles(validation.ipd_dir / "Allelelist.txt")
    cfg = validation.config
    frames = [_read_asset(asset, alleles) for asset in validation.assets]
    evidence = pd.concat(frames, ignore_index=True).fillna("")
    _add_relations(evidence)
    _add_eligibility(evidence, cfg)
    evidence = evidence.sort_values(_TRAVERSAL_ORDER, kind="stable").reset_index(drop=True)

    exposure = exposure_index(evidence, cfg)
    reference_meta = {
        a["asset_id"]: {"model": a["namespace"], "coverage_status": a["coverage_status"],
                        "dataset_version": a["dataset_version"]}
        for a in validation.assets if a["role"] == "reference_model"
    }
    coverage = coverage_table(exposure, evidence, reference_meta)
    return Curation(
        evidence=evidence,
        retention=_retention(evidence),
        pkb=build_pkb(evidence),
        exposure=exposure,
        coverage=coverage,
        exposure_report=exposure_report(exposure, coverage, evidence),
    )


# --- reading and canonicalisation ------------------------------------------------------


def _read_asset(asset: dict, alleles: frozenset[str]) -> pd.DataFrame:
    table, mapping = ADAPTERS[asset["adapter"]](Path(asset["file"]), asset["column_mapping"])
    col = {field: table[mapping[field]] if field in mapping else "" for field in _MAPPED_FIELDS}
    src = pd.DataFrame({f"source_{field}": col[field] for field in _MAPPED_FIELDS}, index=table.index)

    mapped = set(mapping.values())
    extra = [c for c in table.columns if c not in mapped]
    clash = sorted(set(src.columns) & {f"source_{c}" for c in extra})
    if clash:
        raise InputError(
            f"{asset['file']}: source column(s) {[c.removeprefix('source_') for c in clash]} "
            f"collide with a mapped field of the same name; rename them in the source file"
        )
    src = pd.concat([src, table[extra].add_prefix("source_")], axis=1)

    unknown = sorted(set(asset["label_semantics"].values()) - set(LABEL_CLASSES))
    if unknown:
        raise InputError(
            f"{asset['asset_id']}: label_semantics declares meaning(s) {unknown}; "
            f"V1 interprets {sorted(LABEL_CLASSES)}"
        )
    meaning = src["source_label"].map(asset["label_semantics"])

    canon = canonical_columns(src, alleles)
    # The legacy bundle audit reconstructs IDs at the source resolution.
    canon["entity_id"] = entity_ids(canon, canon["hla_canon"])
    canon["label_meaning"] = meaning
    canon["label_class"] = meaning.map(LABEL_CLASSES)
    # The legacy manifest field is retained as metadata only.
    canon["cdr3_boundary_convention"] = asset["cdr3_boundary_convention"] or identity.UNDECLARED
    canon["cdr3_identity_basis"] = [
        identity.FORMAT_ASSUMED if seq else identity.UNRESOLVED for seq in canon["cdr3_canon"]
    ]
    canon["cdr3_conversion_basis"] = [
        ("first_c: added C and F" if padded else "first_c: kept") if seq else ""
        for seq, padded in zip(canon["cdr3_canon"], canon["cdr3_padded"])
    ]
    canon["cdr3_atypical_anchor"] = ""
    lineage = pd.DataFrame(
        {
            "asset_id": asset["asset_id"],
            "namespace": asset["namespace"],
            "source": asset["source"],
            "role": asset["role"],
            "split": asset["split"] or "",
            "adapter": asset["adapter"],
            "source_row": range(len(table)),  # provenance only: never an identity (§3.2)
        },
        index=table.index,
    )
    evidence_ids = [
        identity.evidence_id(asset["asset_id"], values, occurrence)
        for values, occurrence in zip(
            src.itertuples(index=False, name=None),
            src.groupby(list(src.columns), sort=False).cumcount(),
        )
    ]
    return pd.concat(
        [pd.DataFrame({"evidence_id": evidence_ids}, index=table.index), lineage, src, canon], axis=1
    )


# --- evidence relations (§4.1, §4.7) ---------------------------------------------------


def _add_relations(ev: pd.DataFrame) -> None:
    """Add evidence clusters, possible duplicates, label conflicts and cross-reactivity.

    Confidence scores are never compared across sources and no unified confidence score is
    derived (§4.1.2); nothing here merges fields of different records into one record
    (§1.1) - identical triplets are grouped by `entity_id` and every Evidence Record stays.
    """
    # Reliability is a statement about the evidence, not about task fitness: a positive from
    # a non-human receptor or an off-task length is still reliable positive evidence, and the
    # PKB must hold it so that no negative is generated against it (§4.5, §6.4 L3).
    ev["reliable_positive"] = ev["label_class"] == "positive"
    # Only one decidable case of mirrored data: the sources declare the same upstream id (§4.1.4).
    ev["evidence_cluster_id"] = ev["source_upstream_record_id"]
    # Same publication and the same canonical triplet is not proof of one experiment.
    pub_triplet = list(zip(ev["source_publication"], ev["entity_id"]))
    counts = Counter(pub_triplet)
    ev["possible_evidence_duplicate"] = [
        bool(pub) and bool(ent) and counts[(pub, ent)] > 1 and not cluster
        for (pub, ent), cluster in zip(pub_triplet, ev["evidence_cluster_id"])
    ]

    add_relations(ev, ev["label_class"] == "experimental_negative")
    # beta-only observation is never proof of cross-reactivity of a whole alpha-beta TCR
    # (§4.7, §12 L6); the two flags are recorded separately and never conflated. V1 has no
    # input channel for a source-declared confirmation, so the confirmed flag stays false.
    ev["possible_cross_reactivity"] = ev["multi_target"]
    ev["confirmed_cross_reactivity"] = False


# --- eligibility (§4.2, §4.3, §4.4, §4.6, §4.7) -----------------------------------------


def _add_eligibility(ev: pd.DataFrame, cfg: Config) -> None:
    add_eligibility(ev, cfg.task.cdr3_length_range, cfg.task.epitope_lengths,
                    cfg.task.cross_reactivity == "strict_exclusion")
    # Positives that would qualify but for the multi-target judgement (§8.2, §9).
    ev["final_positive_lost_to_multi_target"] = [
        r == ("cross_reactivity_strict_exclusion",) for r in ev["final_positive_rejections"]
    ]
    ev["as_donor_lost_to_multi_target"] = [
        r == ("multi_target_donor_excluded",) for r in ev["as_donor_rejections"]
    ]

    # Positive Knowledge Base membership is global: neither the cross-reactivity policy nor
    # conflict isolation removes a reliable positive from it (§4.5, §4.1.5, §4.7).
    # Full needs a restriction the pinned release confirms; "HLA 缺失或不完全明确" - missing,
    # ambiguous, below two fields, a group designation or absent from the release - is
    # Partial, never Full (§4.5).
    ev["pkb_relation"] = [
        "" if not (rel and cdr3 and epi) else "full" if confirmed else "partial"
        for rel, cdr3, epi, confirmed in zip(
            ev["reliable_positive"], ev["cdr3_canon"], ev["epitope_canon"], ev["hla_confirmed"]
        )
    ]


# --- data_retention (§8.2) -------------------------------------------------------------


def _retention(ev: pd.DataFrame) -> dict:
    """Counts before and after each filter, with source records, Evidence Records and
    unique triplets kept apart and every rejection reason countable one by one."""
    def reason_counts(column):
        counts = Counter(reason for row in ev[column] for reason in row)
        return {reason: n for reason, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))}

    donors = ev["as_donor_eligible"]
    finals = ev["final_positive_eligible"]
    return {
        # V1 adapters keep every row of a well-formed file, so one source record is one
        # Evidence Record; the three counts are reported separately all the same.
        "source_records": int(len(ev)),
        "evidence_records": int(len(ev)),
        "unique_triplets": int(ev.loc[ev["entity_id"] != "", "entity_id"].nunique()),
        "evidence_by_role": {k: int(v) for k, v in ev["role"].value_counts().items()},
        "evidence_by_label_class": {k: int(v) for k, v in ev["label_class"].value_counts().items()},
        "reliable_positives": int(ev["reliable_positive"].sum()),
        "final_positive_eligible": int(finals.sum()),
        # Positives with the same canonical triplet are one candidate sample, while every
        # Evidence Record behind it stays in the table (§4.1.3).
        "final_positive_candidate_samples": int(ev.loc[finals, "entity_id"].nunique()),
        "final_positive_rejections": reason_counts("final_positive_rejections"),
        "as_donor_eligible": int(donors.sum()),
        "as_donor_only": int((donors & ~finals).sum()),
        "as_donor_rejections": reason_counts("as_donor_rejections"),
        "pkb_relations": {
            k: int(v) for k, v in ev.loc[ev["pkb_relation"] != "", "pkb_relation"].value_counts().items()
        },
        # §4.5: a reliable positive with no canonical identity is kept and counted here
        # instead of being given a fabricated Full or Partial relation. These known binders
        # cannot take part in the §6.4 L3 exclusion - the measured count is the disclosure,
        # and no theoretical bound is estimated (§12 L16d).
        "reliable_positives_without_canonical_identity": int(
            (ev["reliable_positive"] & ((ev["cdr3_canon"] == "") | (ev["epitope_canon"] == ""))).sum()
        ),
        # §4.2.2 / §8.2: what the canonical CDR3beta identities rest on.
        "cdr3_identity_basis": {
            k: int(v) for k, v in ev["cdr3_identity_basis"].value_counts().items()
        },
        "cdr3_atypical_anchor": {
            k: int(v)
            for k, v in ev.loc[ev["cdr3_atypical_anchor"] != "", "cdr3_atypical_anchor"]
            .value_counts().items()
        },
        "cdr3_padded": int(ev["cdr3_padded"].sum()),
        "final_positive_lost_to_multi_target": int(ev["final_positive_lost_to_multi_target"].sum()),
        "as_donor_lost_to_multi_target": int(ev["as_donor_lost_to_multi_target"].sum()),
        "conflict_isolated": int(ev["conflict_isolated"].sum()),
        "evidence_clusters": int(ev.loc[ev["evidence_cluster_id"] != "", "evidence_cluster_id"].nunique()),
        "possible_evidence_duplicates": int(ev["possible_evidence_duplicate"].sum()),
    }
