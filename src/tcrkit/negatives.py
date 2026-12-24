"""Pair each positive with a presumed negative from the same split.

Keep the target peptide and HLA. Exclude all known binders, prefer unused
donors, then prefer lower tiers and use a seeded tie-break. A donor may
serve several targets but never the same peptide and HLA twice.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from tcrkit import defaults
from tcrkit.reference import Binders
from tcrkit.split import SPLITS, Split

UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Pmhc:
    """One peptide and its verified two-field HLA."""

    epitope: str
    hla: str


@dataclass(frozen=True, slots=True)
class Donor:
    """All observed positive MHC classes and verified class I alleles of a receptor."""

    cdr3: str
    class_set: frozenset[str]
    allele_set: frozenset[str]
    allele_complete: bool


@dataclass(frozen=True, slots=True)
class TargetRow:
    """One final positive to be matched: its identity, its receptor and its pMHC."""

    entity_id: str
    cdr3: str
    pmhc: Pmhc


@dataclass(frozen=True, slots=True)
class Pairing:
    target: TargetRow
    donor: Donor
    tier: int
    phase: int
    donor_used_count: int   # uses of this donor in this split *before* this pairing


def tier_of(target: Pmhc, donor: Donor) -> int:
    """Rank legal donors by MHC evidence. Keep the original tier numbers.

    Only unambiguous class and allele differences earn priority. The CSV
    inputs have no antigen categories, so all remaining donors use tier 4.
    """
    if donor.class_set == {"II"}:
        return 1
    if (donor.class_set == {"I"} and donor.allele_complete
            and target.hla not in donor.allele_set):
        return 2
    return 4


def donor_contexts(evidence: pd.DataFrame, receptors: set[str]) -> dict[str, Donor]:
    """Aggregate positive evidence across user and reference files for user donors."""
    columns = ["cdr3_canon", "mhc_class", "hla_two_field"]
    rows = evidence.loc[evidence["reliable_positive"] & evidence["cdr3_canon"].isin(receptors),
                        columns]
    classes: dict[str, set[str]] = {c: set() for c in receptors}
    alleles: dict[str, set[str]] = {c: set() for c in receptors}
    complete = dict.fromkeys(receptors, True)
    for cdr3, mhc_class, two_field in rows.itertuples(index=False, name=None):
        classes[cdr3].add(mhc_class or UNKNOWN)
        if mhc_class == "I":
            if two_field:
                alleles[cdr3].add(two_field)
            else:
                complete[cdr3] = False
    return {
        cdr3: Donor(cdr3=cdr3, class_set=frozenset(classes[cdr3]),
                    allele_set=frozenset(alleles[cdr3]), allele_complete=complete[cdr3])
        for cdr3 in sorted(receptors)
    }


def pair_split(targets: Iterable[TargetRow], pool: tuple[Donor, ...], binders: Binders,
               seed: str) -> list[Pairing]:
    """Round robin across targets. Validate availability before reusing a donor."""
    by_pmhc: dict[Pmhc, list[TargetRow]] = {}
    for target in targets:
        by_pmhc.setdefault(target.pmhc, []).append(target)
    order = sorted(by_pmhc, key=lambda p: (p.epitope, p.hla))
    for p in order:
        by_pmhc[p].sort(key=lambda t: (t.cdr3, t.entity_id))

    # Targets with the same HLA share the donor ranking. Each keeps its own
    # cursor because their excluded binders depend on the peptide. A used
    # donor can never become unused again.
    tie = {d.cdr3: _tie_break(seed, d.cdr3) for d in pool}
    rankings = {}
    unused = {}
    for p in order:
        if p.hla not in rankings:
            rankings[p.hla] = sorted(pool, key=lambda d: (tier_of(p, d), tie[d.cdr3]))
        unused[p] = iter(rankings[p.hla])

    used_count: Counter[str] = Counter()
    used_in_pmhc: dict[Pmhc, set[str]] = {p: set() for p in order}

    pairings = []
    for round_index in range(max((len(t) for t in by_pmhc.values()), default=0)):
        for p in order:
            if round_index >= len(by_pmhc[p]):
                continue
            target = by_pmhc[p][round_index]
            excluded = binders[p.epitope]
            chosen = next((d for d in unused[p] if not used_count[d.cdr3]
                           and d.cdr3 not in excluded), None)
            phase = 1
            if chosen is None:
                rest = [d for d in pool if d.cdr3 not in used_in_pmhc[p]
                        and d.cdr3 not in excluded]
                if not rest:
                    raise RuntimeError(f"implementation defect: no legal donor left for "
                                       f"{target.entity_id} ({p.epitope}, {p.hla})")
                phase = 2
                chosen = min(
                    rest, key=lambda d: (used_count[d.cdr3], tier_of(p, d), tie[d.cdr3])
                )
            pairings.append(Pairing(target=target, donor=chosen, tier=tier_of(p, chosen),
                                    phase=phase, donor_used_count=used_count[chosen.cdr3]))
            used_count[chosen.cdr3] += 1
            used_in_pmhc[p].add(chosen.cdr3)
    return pairings


def sample_csv_negatives(plan: Split, binders: Binders, user: pd.DataFrame,
                         references: list[pd.DataFrame]) -> dict[str, str]:
    """Map each positive ID to its replacement CDR3beta, keeping the target intact."""
    # References inform donor properties but only the user's allocated pool can donate.
    fields = ["reliable_positive", "cdr3_canon", "mhc_class", "hla_two_field"]
    evidence = pd.concat([table[fields] for table in (user, *references)], ignore_index=True)
    donors = donor_contexts(evidence, set(plan.donors["cdr3_canon"]))
    seed = _subseed(defaults.SEED)
    replacements = {}
    for split in SPLITS:
        pool = sorted(plan.donors.loc[plan.donors["split"] == split, "cdr3_canon"])
        targets = []
        positives = plan.positives.loc[plan.positives["split"] == split]
        for row in positives.itertuples(index=False):
            p = Pmhc(row.epitope_canon, row.hla_canon)
            targets.append(TargetRow(row.entity_id, row.cdr3_canon, p))
        for match in pair_split(targets, tuple(donors[c] for c in pool), binders, seed):
            replacements[match.target.entity_id] = match.donor.cdr3
    return replacements


def _subseed(sampling_seed: int) -> str:
    """Derive a separate sampling seed. Keep the prefix stable for reproducibility."""
    return hashlib.sha256(f"stage3:{sampling_seed}".encode("utf-8")).hexdigest()


def _tie_break(seed: str, cdr3: str) -> str:
    """Break ties between donors with the same use count and tier."""
    return hashlib.sha256(f"{seed}:{cdr3}".encode("utf-8")).hexdigest()
