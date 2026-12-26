"""Split sizes and positive epitope abundance from the checked exports (figures 5–6)."""
import csv
from collections import Counter
from pathlib import Path

from tcrkit import defaults


def _share(count: int, denominator: int) -> dict:
    return {"count": count, "denominator": denominator,
            "fraction": count / denominator if denominator else None}


def _abundance(counts: Counter[str]) -> dict:
    # Keep only frequencies in the report. Equal counts at the cutoff contribute
    # the same mass regardless of which epitope occupies the last rank.
    ranked = sorted(counts.values(), reverse=True)
    histogram = Counter(ranked)
    total = counts.total()
    return {
        "positives": total,
        "distinct_epitopes": len(counts),
        "distribution": {str(n): histogram[n] for n in sorted(histogram)},
        "top_1": _share(sum(ranked[:1]), total),
        "top_10": _share(sum(ranked[:10]), total),
        "singletons": _share(histogram[1], len(counts)),
    }


def split_statistics(directory: Path) -> dict:
    """Count both labels for output diversity and only positive triplets for abundance."""
    splits, abundance = {}, {}
    for name in defaults.SPLITS:
        receptors, epitopes, alleles = set(), set(), set()
        counts = Counter()
        negatives = 0
        with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, strict=True):
                receptors.add(row["CDR3B"])
                epitopes.add(row["Epitope"])
                alleles.add(row["HLA"])
                if row["Label"] == "1":
                    counts[row["Epitope"]] += 1
                else:
                    negatives += 1
        positives = counts.total()
        splits[name] = {
            "positives": positives, "presumed_negatives": negatives, "rows": positives + negatives,
            "distinct_cdr3b": len(receptors), "distinct_epitopes": len(epitopes),
            "distinct_hla": len(alleles), "target_share": defaults.TARGET_RATIOS[name],
        }
        abundance[name] = _abundance(counts)
    total = sum(split["positives"] for split in splits.values())
    for split in splits.values():
        split["positive_share"] = split["positives"] / total if total else None
    return {"split_summary": {"total_positives": total, "splits": splits},
            "epitope_abundance": abundance}
