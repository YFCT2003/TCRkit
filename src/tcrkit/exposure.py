"""Reference history exposure index (spec §3.1, §4.8, §8.2).

Per §4.8 the row subject is the **reference record**: for each reference Evidence Record and
each exposure dimension, the conclusion is one of four states, computed against the User
Corpus' canonical entities. The table therefore answers "has this reference model seen this
historical record of its own, in a form the corpus also holds?" - and never silently answers
"not seen" when the truth is "cannot be told".

    confirmed_exposure  every required field is comparable and matches a corpus candidate
    possible_exposure   only part of the required fields is comparable, and those match
    no_exposure_found   every required field is comparable and none matches
    unverifiable        canonicalisation failed or a required field is missing, so the
                        comparable part (if any) does not settle the question

`unverifiable` and `possible_exposure` are never counted as `no_exposure_found` (§4.8). The
`no_exposure_found` state is deliberately read as §4.8 writes it - it needs *all* required
fields comparable - even where a mismatch on a comparable field would already be conclusive
for a conjunctive dimension: the stricter reading can only degrade coverage, never certify
something it should not. Relaxing it would touch an [H] clause and needs a spec revision.

Required fields per dimension (§4.8): Exact Triplet needs all three, TCR-Epitope the
receptor and the peptide, pMHC the peptide and the restriction, CDR3beta and Epitope one
each. `Near Sequence` is reported per sequence kind (`near_cdr3`, `near_epitope`) because
the two use different thresholds and constrain different things downstream; each uses
exactly the isolation definition and threshold of §5.2 - `isolation.*.min_allowed_distance`,
with no exposure threshold of its own - and spans distances 0..k-1, so it includes exact
overlap, which is found by set intersection as `distance.neighbor_pairs` requires of its
callers. At `k = 1` a near dimension is exact-only by definition.

`Historical Label` and `Historical Role` are facets of the record, not comparisons against
the corpus, so they are columns on every row (`historical_label`, `role`) rather than
dimensions with a four-state verdict. `role` keeps the original split identity (§3.1); the
hard exclusion uses `DEV_ROLES`, and reports break down by `role` itself.

What Stage 2 (Ticket 05) consumes: the `matched` column of each row holds the canonical
candidate keys that produced the match, so the candidate side of the isolation constraint is
read off with `exposed_candidates()` rather than re-derived from the reference-side counts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import compress, product

import pandas as pd

from tcrkit.config import Config
from tcrkit.distance import neighbor_pairs
from tcrkit.identity import DEFAULT_ANCHOR_ASSUMPTION, FORMAT_ASSUMED

# train + validation = Development Exposure: both were seen while fitting and selecting the
# model, so both take part in the hard exclusion. `test` is reported only (§3.1, §4.8).
DEV_ROLES = frozenset({"train", "validation"})

CONFIRMED = "confirmed_exposure"
POSSIBLE = "possible_exposure"
NOT_FOUND = "no_exposure_found"
UNVERIFIABLE = "unverifiable"
STATES = (CONFIRMED, POSSIBLE, NOT_FOUND, UNVERIFIABLE)

# One canonical identity index per dimension, keyed on the fields an exact match needs.
DIMENSIONS: dict[str, tuple[str, ...]] = {
    "exact_triplet": ("cdr3_canon", "epitope_canon", "hla_canon"),
    "tcr_epitope": ("cdr3_canon", "epitope_canon"),
    "pmhc": ("epitope_canon", "hla_canon"),
    "cdr3": ("cdr3_canon",),
    "epitope": ("epitope_canon",),
}
# Near Sequence, per sequence kind: dimension -> (field, isolation threshold attribute)
NEAR_DIMENSIONS: dict[str, tuple[str, str]] = {
    "near_cdr3": ("cdr3_canon", "cdr3"),
    "near_epitope": ("epitope_canon", "epitope"),
}
ALL_DIMENSIONS = (*DIMENSIONS, *NEAR_DIMENSIONS)

_NONE: tuple = ()  # one shared empty tuple; most records match nothing on most dimensions

# The exposure long table's schema. `entity_id` is empty when canonicalisation failed, so
# `evidence_id` is the row's identity; `matched` holds the canonical candidate keys of this
# dimension, which is what Stage 2 reads through `exposed_candidates()`.
# `role` is the record's **historical split** (§4.8 Historical Role), not the input role of
# the evidence table it came from, where `role` is user_corpus / reference_model.
COLUMNS = ("model", "asset_id", "role", "evidence_id", "entity_id", "historical_label",
           "dimension", "state", "matched")

# Historical Label (§4.8): positive, negative, both or unknown, per model and entity.
_LABEL_FACET = {
    "positive": "positive",
    "experimental_negative": "negative",
    "artificial_negative": "negative",
    "unknown": "unknown",
}

COVERAGE_DEGRADED = (
    "development exposure (train + validation) holds {n} unverifiable record(s); "
    "§4.8 forbids verified_complete"
)


def exposure_index(evidence: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The exposure long table: one row per reference record, dimension and conclusion.

    Deterministic and order-independent: every index is a set of canonical values and the
    result is sorted by canonical identity, so permuting input rows cannot change it (§9).
    """
    reference = evidence[evidence["role"] == "reference_model"]
    candidates = evidence[evidence["role"] == "user_corpus"]

    # A missing field leaves a comparable subset, which is matched against the index of
    # exactly that subset - this is the single canonical-identity index of §4.8, queried on
    # fewer keys, not a second, fuzzier matching layer. Any subset of a dimension's fields
    # can be the comparable one, so every one of them is indexed.
    index = {sub: _index(candidates, sub)
             for fields in DIMENSIONS.values() for sub in _subsets(fields)}

    common = pd.DataFrame({
        "model": reference["namespace"],
        "asset_id": reference["asset_id"],
        "role": reference["split"],
        "evidence_id": reference["evidence_id"],
        "entity_id": reference["entity_id"],
        "historical_label": _historical_label(reference),
    })

    frames = []
    for dim, fields in DIMENSIONS.items():
        matched = _exact_matches(reference, fields, index)
        frames.append(common.assign(dimension=dim, matched=matched,
                                    state=_states(matched, _comparable(reference, fields))))
    for dim, (field, attr) in NEAR_DIMENSIONS.items():
        near = _near_matches(
            set(reference[field]) - {""},
            set(candidates[field]) - {""},
            getattr(cfg.isolation, attr).min_allowed_distance,
        )
        matched = pd.Series([near.get(v, _NONE) if v else _NONE for v in reference[field]],
                            index=reference.index, dtype=object)
        frames.append(common.assign(dimension=dim, matched=matched,
                                    state=_states(matched, reference[field] != "")))

    table = pd.concat(frames, ignore_index=True)[list(COLUMNS)]
    return table.sort_values(["model", "role", "dimension", "entity_id", "evidence_id"],
                             kind="stable").reset_index(drop=True)


def _subsets(fields: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Every non-empty subset of `fields`, in the fields' own order."""
    return [tuple(compress(fields, bits))
            for bits in product([True, False], repeat=len(fields)) if any(bits)]


def _comparable(reference: pd.DataFrame, fields: tuple[str, ...]) -> pd.Series:
    """Whether every field this dimension requires is comparable on the reference record."""
    complete = reference[fields[0]] != ""
    for field in fields[1:]:
        complete &= reference[field] != ""
    return complete


def _exact_matches(reference: pd.DataFrame, fields: tuple[str, ...], index: dict) -> pd.Series:
    """The candidate keys each reference record matches on this dimension's comparable fields.

    Records are handled in groups of equal comparability - at most one group per subset of
    the dimension's fields - so each group is matched against the index of exactly those
    fields. A single-field key is stored unwrapped, so `matched` always holds candidate keys
    of that dimension's own shape.
    """
    pattern = [tuple(f for f, ok in zip(fields, present) if ok)
               for present in zip(*((reference[f] != "") for f in fields))]
    matched = pd.Series([_NONE] * len(reference), index=reference.index, dtype=object)
    for comparable in set(pattern):
        if not comparable:
            continue  # nothing is comparable: the record stays unverifiable
        rows = reference.loc[[p == comparable for p in pattern], list(comparable)]
        known, single = index[comparable], len(comparable) == 1
        matched.loc[rows.index] = pd.Series(
            [((key[0] if single else key),) if key in known else _NONE
             for key in rows.itertuples(index=False, name=None)],
            index=rows.index, dtype=object,
        )
    return matched


def _states(matched: pd.Series, complete: pd.Series) -> pd.Series:
    """The four states of §4.8: a match on every required field is confirmed, a match on
    only the comparable part is possible, no match with everything comparable is
    no_exposure_found, and anything else is unverifiable - never no_exposure_found."""
    return pd.Series(
        [CONFIRMED if hit and whole else POSSIBLE if hit else NOT_FOUND if whole else UNVERIFIABLE
         for hit, whole in zip(matched.map(bool), complete)],
        index=matched.index,
    )


def _index(candidates: pd.DataFrame, fields: tuple[str, ...]) -> set[tuple[str, ...]]:
    """Canonical identity index over the candidate corpus, always keyed by a tuple of the
    fields in order; rows missing a field cannot be compared on it and are left out rather
    than matched on a blank."""
    sub = candidates[list(fields)]
    sub = sub[(sub != "").all(axis=1)]
    return set(sub.itertuples(index=False, name=None))


def _near_matches(reference: set[str], candidates: set[str], k: int) -> dict[str, tuple[str, ...]]:
    """Reference sequence -> the candidate sequences at distance < k, exact overlap included.

    `neighbor_pairs` returns pairs of *distinct* sequences only, so distance 0 is taken by
    set intersection, as Ticket 03's contract requires of its callers.
    """
    matches: defaultdict[str, set[str]] = defaultdict(set)
    for seq in reference & candidates:
        matches[seq].add(seq)
    for a, b in neighbor_pairs(reference | candidates, k):
        if a in reference and b in candidates:
            matches[a].add(b)
        if b in reference and a in candidates:
            matches[b].add(a)
    return {seq: tuple(sorted(found)) for seq, found in matches.items()}


def _historical_label(reference: pd.DataFrame) -> pd.Series:
    """Historical Label (§4.8): positive, negative, both or unknown, per model, historical
    split and canonical entity - the key of an Exposure Vector - where "both" is one entity
    the model holds under both a positive and a negative label in that split. A record whose
    canonical identity could not be derived can only speak for itself, so it carries its own
    label class."""
    facet = reference["label_class"].map(_LABEL_FACET)
    key = reference["namespace"] + "\x1f" + reference["split"] + "\x1f" + reference["entity_id"]
    positive = facet.eq("positive").groupby(key).transform("any")
    negative = facet.eq("negative").groupby(key).transform("any")
    label = [
        "both" if p and n else "positive" if p else "negative" if n else "unknown"
        for p, n in zip(positive, negative)
    ]
    return pd.Series(label, index=reference.index).where(reference["entity_id"] != "", facet)


def exposed_candidates(exposure: pd.DataFrame, dimension: str,
                       roles: Iterable[str] = DEV_ROLES,
                       models: Iterable[str] | None = None) -> set:
    """The candidate keys a reference history was found to hold, for Stage 2 (Ticket 05).

    The reference-side four-state summary cannot be inverted into candidate-side isolation
    on its own, so each row keeps the canonical candidate keys it matched; this reads them
    back. `roles` defaults to Development Exposure, the only exposure the hard exclusion of
    §5.1 uses; `models` limits the Reference Universe, which §4.8 requires when the strict
    Reference-Unseen guarantee may only rest on `verified_complete` sources.
    """
    if dimension not in ALL_DIMENSIONS:
        raise ValueError(f"unknown exposure dimension {dimension!r}; known: {ALL_DIMENSIONS}")
    rows = exposure[(exposure["dimension"] == dimension) & exposure["role"].isin(set(roles))]
    if models is not None:
        rows = rows[rows["model"].isin(set(models))]
    return {key for matched in rows["matched"] for key in matched}


def coverage_table(exposure: pd.DataFrame, evidence: pd.DataFrame,
                   reference_meta: dict[str, dict]) -> pd.DataFrame:
    """Per reference source: its records, its `unverifiable` count and its model's coverage.

    Coverage is assessed over Development Exposure assets alone: one `unverifiable` record
    there forbids `verified_complete` and degrades the model to `partial`, with a locatable
    reason; `unverifiable` records in `test` are reported and change nothing, because the
    strict Reference-Unseen guarantee does not rest on `test` (§4.8, §5.1).
    """
    unverifiable = (
        exposure[exposure["state"] == UNVERIFIABLE].groupby("asset_id")["evidence_id"].nunique()
    )
    reference = evidence[evidence["role"] == "reference_model"]
    rows = []
    for asset_id, group in reference.groupby("asset_id", sort=True):
        meta = reference_meta[asset_id]
        rows.append({
            "model": meta["model"],
            # §4.8 keeps an Exposure Vector per model, dataset version and historical split
            "dataset_version": meta["dataset_version"],
            "asset_id": asset_id,
            "role": group["split"].iloc[0],
            "development_exposure": group["split"].iloc[0] in DEV_ROLES,
            "declared_coverage_status": meta["coverage_status"],
            "records": int(len(group)),
            "unverifiable_records": int(unverifiable.get(asset_id, 0)),
            # §8.2 cross-source writing convention diagnostics, per original split.
            "cdr3_canonical": int((group["cdr3_canon"] != "").sum()),
            "epitope_canonical": int((group["epitope_canon"] != "").sum()),
            "hla_canonical": int((group["hla_canon"] != "").sum()),
            # §4.8 (Rev 1.4): what this source's canonical CDR3beta identities rest on, so a
            # reader can see how much of its exposure verdict depends on the default
            # compatibility assumption rather than on a source declaration.
            "declared_cdr3_boundary_convention": group["cdr3_boundary_convention"].iloc[0],
            "cdr3_identity_basis": {
                basis: int(n)
                for basis, n in sorted(Counter(group["cdr3_identity_basis"]).items())
            },
            "cdr3_atypical_anchor": int((group["cdr3_atypical_anchor"] != "").sum()),
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table

    dev_unverifiable = table[table["development_exposure"]].groupby("model")["unverifiable_records"].sum()
    statuses, reasons = [], []
    for model, status in zip(table["model"], table["declared_coverage_status"]):
        n = int(dev_unverifiable.get(model, 0))
        degrade = status == "verified_complete" and n > 0
        statuses.append("partial" if degrade else status)
        reasons.append(COVERAGE_DEGRADED.format(n=n) if degrade else "")
    table["coverage_status"] = statuses
    table["degradation_reason"] = reasons
    return table


def exposure_report(exposure: pd.DataFrame, coverage: pd.DataFrame,
                    evidence: pd.DataFrame) -> dict:
    """§8.2 exposure_report: the four-state matrix per model and original split, the
    Development Exposure coverage status, the `unverifiable` counts with their reason
    distribution, and the sources degraded or excluded with the reason why."""
    reference = evidence[evidence["role"] == "reference_model"].set_index("evidence_id")
    models = {}
    # A reference model may supply no records at all - every asset of its manifest empty -
    # which leaves the coverage table without even its columns, and this report with no
    # model to describe. That is a Reference Universe without Development Exposure, not an
    # error (§4.8, §5.1).
    by_model = coverage.groupby("model", sort=True) if not coverage.empty else []
    for model, rows in by_model:
        exposures = exposure[exposure["model"] == model]
        by_split = {}
        for role, split_rows in exposures.groupby("role", sort=True):
            # a model may hold several assets for one split, so its counts are summed
            asset = rows[rows["role"] == role].sum(numeric_only=True)
            by_split[role] = {
                "records": int(asset["records"]),
                "unverifiable_records": int(asset["unverifiable_records"]),
                "dimensions": {
                    dim: {state: int(n) for state, n in sorted(Counter(group["state"]).items())}
                    for dim, group in split_rows.groupby("dimension", sort=True)
                },
                "unverifiable_reasons": _reason_counts(split_rows, reference),
                "historical_label": {
                    label: int(n) for label, n in
                    sorted(Counter(split_rows.drop_duplicates("evidence_id")["historical_label"]).items())
                },
                "normalisation": {
                    f"{field}_rate": round(int(asset[f"{field}_canonical"]) / int(asset["records"]), 4)
                    for field in ("cdr3", "epitope", "hla")
                } if int(asset["records"]) else {},
                # §4.8 / §8.2 (Rev 1.4): per source, what its canonical CDR3beta identities
                # rest on and which compatibility assumptions its exposure verdicts depend on.
                "cdr3_identity_basis": _sum_dicts(
                    rows.loc[rows["role"] == role, "cdr3_identity_basis"]
                ),
                "cdr3_atypical_anchor": int(asset.get("cdr3_atypical_anchor", 0)),
                "declared_cdr3_boundary_conventions": sorted(
                    set(rows.loc[rows["role"] == role, "declared_cdr3_boundary_convention"])
                ),
            }
        dev = rows[rows["development_exposure"]]
        models[model] = {
            "dataset_versions": sorted(set(rows["dataset_version"])),
            "declared_coverage_status": rows["declared_coverage_status"].iloc[0],
            "coverage_status": rows["coverage_status"].iloc[0],
            "degradation_reason": rows["degradation_reason"].iloc[0],
            "development_exposure": {
                "splits": sorted(dev["role"]),
                "records": int(dev["records"].sum()),
                "unverifiable_records": int(dev["unverifiable_records"].sum()),
            },
            "by_split": by_split,
        }
    degraded = {
        model: m["degradation_reason"] for model, m in models.items() if m["degradation_reason"]
    }
    return {
        "states": list(STATES),
        "dimensions": list(ALL_DIMENSIONS),
        # §4.8 lists Historical Label and Historical Role among its Exposure Vector rows.
        # Both describe the record instead of comparing it with the corpus, so they are
        # columns of the table (`historical_label`, `role`) with no four-state verdict.
        "facets": ["historical_label", "role"],
        "development_roles": sorted(DEV_ROLES),
        "models": models,
        # §4.8: the certificate may claim no Reference-Unseen guarantee for these sources.
        "degraded_sources": degraded,
        # §4.2.2 / §12 L16a: the one named compatibility assumption a `format_assumed`
        # identity rests on. It is a statement about writing format, not source evidence, so
        # a match it took part in must not be described as verified by the source.
        "compatibility_assumptions": {
            FORMAT_ASSUMED: DEFAULT_ANCHOR_ASSUMPTION,
        },
        "verified_complete_models": sorted(
            model for model, m in models.items() if m["coverage_status"] == "verified_complete"
        ),
    }


def _sum_dicts(column: Iterable[dict[str, int]]) -> dict[str, int]:
    """Add up per-asset count dictionaries; one split may hold several assets."""
    total: Counter[str] = Counter()
    for counts in column:
        total.update(counts)
    return {key: int(n) for key, n in sorted(total.items())}


def _reason_counts(rows: pd.DataFrame, reference: pd.DataFrame) -> dict[str, int]:
    """Why the unverifiable records of this split could not be judged: the normalisation
    reason codes those records carry, so every count is locatable (§8.2).

    This is a distribution over reason codes, not a partition of `unverifiable_records`: a
    record carrying more than one reason is counted under each, and a record unverifiable on
    one dimension contributes every reason it carries, not only the one that caused it.
    """
    ids = rows.loc[rows["state"] == UNVERIFIABLE, "evidence_id"].unique()
    counts: Counter[str] = Counter()
    for reason_column in ("cdr3_reason", "epitope_reason", "hla_reason"):
        counts.update(r for r in reference.loc[ids, reason_column] if r)
    return {reason: int(n) for reason, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))}
