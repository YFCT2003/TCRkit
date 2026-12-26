"""Exact overlap and directed nearest distances for the checked exports (figures 7–8)."""
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from tcrkit import defaults
from tcrkit.distance import cross_pairs
from tcrkit.readers import CsvInput


def nearest_distribution(queries: list[str], targets: list[str], *,
                         query_block: int = 256, target_block: int = 8192) -> dict:
    """Count one exact minimum per distinct query, given two deduplicated lists."""
    counts = Counter({0: 0, 1: 0})
    if targets:
        for i in range(0, len(queries), query_block):
            block = queries[i:i + query_block]
            best = np.full(len(block), np.iinfo(np.int32).max, dtype=np.int32)
            for j in range(0, len(targets), target_block):
                # A cutoff would collapse the tail. Reduce each tile immediately
                # and keep the best distance across *all* target tiles.
                minima = process.cdist(block, targets[j:j + target_block],
                                       scorer=Levenshtein.distance, dtype=np.int32).min(axis=1)
                np.minimum(best, minima, out=best)
            counts.update(best.tolist())
    total = counts.total()
    bins = {str(d): counts[d] for d in sorted(counts)}
    return {"denominator": total, "counts": bins,
            "fractions": {d: n / total if total else None for d, n in bins.items()}}


def _overlap(sets: dict[str, set[str]]) -> dict:
    matrix = {key: dict.fromkeys(sets, 0) for key in sets}
    pairs = []
    for key, sequences in sets.items():
        matrix[key][key] = len(sequences)
    for left, right in combinations(sets, 2):
        a, b = sets[left], sets[right]
        shared = len(a & b)
        matrix[left][right] = matrix[right][left] = shared
        # cross_pairs includes each identical sequence once. Keep the two
        # orientations of distinct strings if both occur on both sides.
        count = len(cross_pairs(a, b, k=2)) - shared
        pairs.append({"left": left, "right": right, "count": count})
    return {"intersection": matrix, "one_edit_pairs": pairs}


def sequence_statistics(exports: dict[str, dict[str, set[str]]],
                        references: list[tuple[CsvInput, pd.DataFrame]]) -> dict:
    """Keep each reference separate, including partial records and all labels."""
    files = {}
    overlap = {"references": files}
    nearest = {}
    for field, column in (("cdr3b", "cdr3_canon"), ("epitope", "epitope_canon")):
        sets = exports[field].copy()
        for i, (source, table) in enumerate(references, 1):
            key = f"reference_{i}"
            info = files.setdefault(key, {"filename": source.path.name, "rows": len(table),
                                          "non_comparable": {}})
            values = table[column]
            info["non_comparable"][field] = int(values.eq("").sum())
            sets[key] = set(values) - {""}
        overlap[field] = _overlap(sets)
        sequences = {name: sorted(values) for name, values in sets.items()}
        nearest[field] = {
            query: {target: nearest_distribution(sequences[query], sequences[target])
                    for target in ("train", *files)}
            for query in defaults.SPLITS[1:]
        }
    return {"sequence_overlap": overlap, "nearest_distance": nearest}
