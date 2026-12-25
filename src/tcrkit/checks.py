"""Independent sequence checks over normalized reference tables and split contents."""
from __future__ import annotations

import csv
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from tcrkit import defaults
from tcrkit.hla_sequences import resolve_sequences
from tcrkit.identity import STANDARD_AA

_BLOCK = 256


def _forbidden_pairs(left: set[str], right: set[str], k: int) -> list[tuple[str, str]]:
    """Every pair (x in `left`, y in `right`) at Levenshtein distance < k.

    Distance 0 is the identity of a sequence with itself and is taken by set intersection;
    the rest is a direct, blocked all-pairs comparison with an early-exit cutoff. Every pair
    the constraint covers is compared: no index narrows the candidates, no cluster
    representative stands in for its members and nothing is sampled.
    """
    found = [(s, s) for s in sorted(left & right)]
    radius = k - 1
    if radius < 1 or not left or not right:
        return found
    rows, columns = sorted(left), sorted(right)
    dtype = np.uint8 if radius < 255 else np.uint32
    for start in range(0, len(rows), _BLOCK):
        block = rows[start:start + _BLOCK]
        matrix = process.cdist(block, columns, scorer=Levenshtein.distance,
                               score_cutoff=radius, dtype=dtype, workers=-1)
        for i, j in zip(*np.nonzero(matrix <= radius)):
            x, y = block[i], columns[j]
            if x != y:
                found.append((x, y))
    return sorted(found)


def reference_overlaps(receptors: dict[str, set[str]], external_epitopes: set[str],
                       references: list[pd.DataFrame], *,
                       k_cdr3: int = defaults.MIN_CDR3_DISTANCE,
                       k_epitope: int = defaults.MIN_EPITOPE_DISTANCE) -> tuple[list[dict], list[dict]]:
    """Recompute forbidden pairs without the planner's index or group assignments.

    Each test receptor set includes positive, generated negative and donor sequences.
    Only external epitopes are constrained against the reference training tables.
    """
    ref_cdr3 = {seq for table in references for seq in table["cdr3_canon"] if seq}
    ref_epitopes = {seq for table in references for seq in table["epitope_canon"] if seq}
    exposed_receptors = [
        {"split": split, "cdr3": a, "reference_cdr3": b,
         "distance": int(Levenshtein.distance(a, b))}
        for split in ("internal_test", "external_test")
        for a, b in _forbidden_pairs(receptors[split], ref_cdr3, k_cdr3)
    ]
    exposed_epitopes = [
        {"split": "external_test", "epitope": a, "reference_epitope": b,
         "distance": int(Levenshtein.distance(a, b))}
        for a, b in _forbidden_pairs(external_epitopes, ref_epitopes, k_epitope)
    ]
    return exposed_receptors, exposed_epitopes


class CheckError(Exception):
    """The staged files cannot be published."""


def _read_split(path: Path, pool: set[str], known: set[tuple[str, str]],
                remaining: set[tuple[str, str, str]],
                sequences: dict[str, tuple[str, str]]) -> tuple[set[str], set[str], int]:
    """Account for each verified user triplet once and balance each two-field target."""
    positives, negatives = Counter(), Counter()
    seen = set()
    low, high = defaults.CDR3_LENGTH_RANGE
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["Epitope", "HLA", "HLA_pseudo", "HLA_full", "CDR3B", "Label"]:
            raise CheckError(f"{path.name}: invalid header")
        for line, row in enumerate(reader, 2):
            where = f"{path.name} line {line}"
            if len(row) != 6 or row[5] not in {"0", "1"}:
                raise CheckError(f"{where}: expected six fields and Label 0 or 1")
            epitope, hla, pseudo, full, cdr3, label = row
            if sequences.get(hla) != (pseudo, full):
                raise CheckError(f"{where}: incorrect HLA_pseudo or HLA_full for {hla}")
            if line % 2 == 0:
                paired_target = epitope, hla
                if label != "1":
                    raise CheckError(f"{where}: expected positive first in pair")
            elif label != "0" or (epitope, hla) != paired_target:
                raise CheckError(f"{where}: expected a paired negative for {paired_target}")
            if not low <= len(cdr3) <= high or len(epitope) != defaults.EPITOPE_LENGTH:
                raise CheckError(f"{where}: CDR3B or epitope length outside task range")
            if not cdr3.startswith("C") or set(cdr3 + epitope) - STANDARD_AA:
                raise CheckError(f"{where}: invalid or unnormalized sequence")
            triplet = (epitope, hla, cdr3)
            if triplet in seen:
                raise CheckError(f"{where}: repeated or conflicting triplet {triplet}")
            seen.add(triplet)
            if label == "1":
                if triplet not in remaining:
                    raise CheckError(f"{where}: unexpected positive or unverified HLA {triplet}")
                remaining.remove(triplet)
                positives[epitope, hla] += 1
            else:
                if (cdr3, epitope) in known:
                    raise CheckError(f"{where}: negative matches known positive {cdr3}, {epitope}")
                if cdr3 not in pool:
                    raise CheckError(f"{where}: {cdr3} is not an allocated donor for this split")
                negatives[epitope, hla] += 1
    if positives.total() < defaults.MIN_POSITIVES_PER_SPLIT:
        raise CheckError(f"{path.name}: too few positives")
    if positives != negatives:
        raise CheckError(f"{path.name}: expected 1:1 positives and negatives per epitope and HLA")
    return {e for e, _ in positives}, {c for _, _, c in seen}, positives.total()


def check_csvs(directory: Path, user: pd.DataFrame, references: list[pd.DataFrame],
               donors: pd.DataFrame) -> dict[str, int]:
    """Read the final files without using the planner's groups, hits or binder index."""
    if {p.name for p in directory.iterdir()} != {f"{s}.csv" for s in defaults.SPLITS}:
        raise CheckError("Expected exactly train.csv, internal_test.csv and external_test.csv")

    known = set()
    for table in (user, *references):
        positive = table["source_label"].eq("1")
        known.update(zip(table.loc[positive, "cdr3_canon"], table.loc[positive, "epitope_canon"]))

    # Only exact two-field targets confirmed during pinned allele validation can
    # serve as positives. Target counts below enforce the same HLA on negatives.
    eligible = user.loc[user["final_positive_eligible"]]
    for row in eligible.itertuples(index=False):
        expected = ":".join(row.hla_canon.split(":")[:2])
        if (row.source_label != "1" or not row.hla_confirmed or not row.hla_two_field
                or row.hla_two_field != expected):
            raise CheckError(f"Invalid positive label or HLA for {row.cdr3_canon}")
    remaining = set(zip(eligible["epitope_canon"], eligible["hla_two_field"],
                        eligible["cdr3_canon"]))
    allowed = set(user.loc[user["as_donor_eligible"] & user["source_label"].eq("1"), "cdr3_canon"])
    if (set(donors["cdr3_canon"]) != allowed or donors["cdr3_canon"].duplicated().any()
            or not donors["split"].isin(defaults.SPLITS).all()):
        raise CheckError("Each eligible user donor must be allocated exactly once")

    sequences = resolve_sequences(set(eligible["hla_two_field"]))
    receptors, epitopes, counts = {}, {}, {}
    for split in defaults.SPLITS:
        pool = set(donors.loc[donors["split"] == split, "cdr3_canon"])
        path = directory / f"{split}.csv"
        epitopes[split], used, counts[split] = _read_split(path, pool, known, remaining, sequences)
        # Include unused donors too: a chain of neighbours can link two used sequences.
        receptors[split] = pool | used
    # Recount distinct targets directly from the input pairs, independently
    # of the sampling index and the cleaning flags. Include unused donors.
    target_counts = Counter(c for c, e in known if c and e)
    for split, sequences in receptors.items():
        multi = sorted(c for c in sequences if target_counts[c] > 1)
        if multi:
            raise CheckError(f"{split}: multi-target receptor {multi[0]} cannot be used")
    if remaining:
        raise CheckError(f"Missing {len(remaining)} eligible user positives")
    if not epitopes["internal_test"] <= epitopes["train"]:
        raise CheckError("internal_test contains an epitope absent from train")
    kc, ke = defaults.MIN_CDR3_DISTANCE, defaults.MIN_EPITOPE_DISTANCE
    if _forbidden_pairs(epitopes["external_test"], epitopes["train"], ke):
        raise CheckError("external_test epitope overlaps train")
    for left, right in combinations(defaults.SPLITS, 2):
        hits = _forbidden_pairs(receptors[left], receptors[right], kc)
        if hits:
            raise CheckError(f"CDR3B overlap between {left} and {right}: {hits[0]}")
    hits, peptides = reference_overlaps(receptors, epitopes["external_test"], references,
                                        k_cdr3=kc, k_epitope=ke)
    if hits or peptides:
        raise CheckError(f"Reference overlap: {(hits or peptides)[0]}")
    return counts
