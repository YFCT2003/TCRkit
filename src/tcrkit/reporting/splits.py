"""Statistics from the checked CSVs and normalized input evidence."""
import csv
from collections import Counter
from pathlib import Path

import pandas as pd

from tcrkit import defaults
from tcrkit.negatives import Pmhc
from tcrkit.readers import CsvInput
from tcrkit.reporting.donors import donor_statistics
from tcrkit.reporting.sequences import sequence_statistics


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


def split_statistics(
    directory: Path, user: pd.DataFrame, references: list[tuple[CsvInput, pd.DataFrame]],
) -> tuple[dict, dict[str, dict[str, set[str]]]]:
    """Return aggregate statistics and both-label CSV sequence sets for joint fits."""
    splits, abundance = {}, {}
    positive_receptors, negatives = {}, {}
    exports = {"cdr3b": {}, "epitope": {}}
    for name in defaults.SPLITS:
        receptors, epitopes, alleles = set(), set(), set()
        counts = Counter()
        positive_receptors[name] = Counter()
        negatives[name] = []
        with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, strict=True):
                receptors.add(row["CDR3B"])
                epitopes.add(row["Epitope"])
                alleles.add(row["HLA"])
                if row["Label"] == "1":
                    counts[row["Epitope"]] += 1
                    positive_receptors[name][row["CDR3B"]] += 1
                else:
                    negatives[name].append((row["CDR3B"], Pmhc(row["Epitope"], row["HLA"])))
        positives = counts.total()
        n_negative = len(negatives[name])
        exports["cdr3b"][name] = receptors
        exports["epitope"][name] = epitopes
        splits[name] = {
            "positives": positives, "presumed_negatives": n_negative, "rows": positives + n_negative,
            "distinct_cdr3b": len(receptors), "distinct_epitopes": len(epitopes),
            "distinct_hla": len(alleles), "target_share": defaults.TARGET_RATIOS[name],
        }
        abundance[name] = _abundance(counts)
    total = sum(split["positives"] for split in splits.values())
    for split in splits.values():
        split["positive_share"] = split["positives"] / total if total else None
    return {"split_summary": {"total_positives": total, "splits": splits},
            "epitope_abundance": abundance, **sequence_statistics(exports, references),
            **donor_statistics(positive_receptors, negatives, user,
                               [table for _, table in references])}, exports
