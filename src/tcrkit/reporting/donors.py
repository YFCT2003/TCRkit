"""Describe realized donor assignments without running selection again."""
from collections import Counter

import pandas as pd

from tcrkit.negatives import Pmhc, donor_contexts, tier_of


def _histogram(counts: Counter[int]) -> dict:
    total = counts.total()
    bins = {str(k): n for k, n in sorted(counts.items())}
    return {"denominator": total, "counts": bins,
            "fractions": {k: n / total if total else None for k, n in bins.items()}}


def _lengths(receptors: Counter[str]) -> dict:
    counts = Counter()
    for cdr3, n in receptors.items():
        counts[len(cdr3)] += n
    return _histogram(counts)


def donor_statistics(positives: dict[str, Counter[str]],
                     negatives: dict[str, list[tuple[str, Pmhc]]],
                     user: pd.DataFrame, references: list[pd.DataFrame]) -> dict:
    """Rank each exported pairing using all positive evidence for its receptor."""
    used = {cdr3 for rows in negatives.values() for cdr3, _ in rows}
    # A missing or invalid peptide does not invalidate the donor's MHC evidence.
    fields = ["reliable_positive", "cdr3_canon", "mhc_class", "hla_two_field"]
    evidence = pd.concat([table[fields] for table in (user, *references)], ignore_index=True)
    contexts = donor_contexts(evidence, used)
    tiers, reuse, lengths = {}, {}, {}
    for split, rows in negatives.items():
        counts = Counter({1: 0, 2: 0, 4: 0})
        counts.update(tier_of(target, contexts[cdr3]) for cdr3, target in rows)
        tiers[split] = _histogram(counts)
        uses = Counter(cdr3 for cdr3, _ in rows)
        overlap = len(uses.keys() & positives[split].keys())
        reuse[split] = {
            "distinct_donors": len(uses),
            "max_uses": max(uses.values(), default=None),
            "distribution": _histogram(Counter(uses.values())),
            "positive_overlap": {"count": overlap, "denominator": len(uses),
                                 "fraction": overlap / len(uses) if uses else None},
        }
        lengths[split] = {"positive": _lengths(positives[split]),
                          "presumed_negative": _lengths(uses)}
    return {"donor_distribution": tiers, "donor_reuse": reuse,
            "positive_negative_cdr3_length": lengths}
