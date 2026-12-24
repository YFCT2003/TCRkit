"""Levenshtein distances for receptor grouping and reference exclusion.

One insertion, deletion or substitution costs one edit regardless of length.
Pairs at distance less than k are forbidden. Neighbour enumeration compares
distinct sequences, while cross_pairs also counts exact matches.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from itertools import combinations

from rapidfuzz.distance import Levenshtein

Pair = tuple[str, str]  # (a, b) with a < b


def distance(a: str, b: str) -> int:
    """Levenshtein distance between two sequences."""
    return Levenshtein.distance(a, b)


def neighbor_pairs(seqs: Iterable[str], k: int) -> set[Pair]:
    """Every unordered pair of distinct sequences at distance < k, each written (a, b), a < b.

    Two sequences within distance r = k-1 share a string reachable from each by at most r
    deletions (a substitution is a deletion on both sides, an indel a deletion on one), so
    indexing every sequence under all its deletion variants of up to r deletions yields a
    superset of the neighbours; each candidate is then confirmed by its exact distance.
    Sharing a key already bounds the length difference by r.
    """
    r = k - 1
    unique = sorted(set(seqs))
    index: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(unique):
        for key in _deletion_variants(s, r):
            index[key].append(i)  # ascending i, so every combination below has i < j
    candidates = {pair for ids in index.values() for pair in combinations(ids, 2)}
    return {
        (unique[i], unique[j])
        for i, j in candidates
        if Levenshtein.distance(unique[i], unique[j], score_cutoff=r) <= r
    }


def neighbor_pairs_bruteforce(seqs: Iterable[str], k: int) -> set[Pair]:
    """The oracle: compare every pair of distinct sequences."""
    return {(a, b) for a, b in combinations(sorted(set(seqs)), 2) if distance(a, b) < k}


def cross_pairs(a: set[str], b: set[str], k: int) -> set[tuple[str, str]]:
    """Every pair (x from `a`, y from `b`) at distance < k, exact overlap included.

    The enumerators above return pairs of *distinct* sequences, so a caller comparing two
    collections has to take distance 0 by set intersection; this does both at once, which is
    what every isolation check between two sets of sequences needs.
    """
    if k == 1:
        return {(s, s) for s in a & b}
    # Index only the smaller side. Reference-only pairs cannot block a user
    # candidate and can far outnumber the relevant cross-file pairs.
    if len(a) > len(b):
        return {(y, x) for x, y in cross_pairs(b, a, k)}
    radius = k - 1
    index = defaultdict(list)
    for seq in a:
        for key in _deletion_variants(seq, radius):
            index[key].append(seq)
    found = set()
    for seq in b:
        candidates = {c for key in _deletion_variants(seq, radius) for c in index.get(key, ())}
        found.update((c, seq) for c in candidates
                     if Levenshtein.distance(c, seq, score_cutoff=radius) <= radius)
    return found


def _deletion_variants(s: str, r: int) -> set[str]:
    """`s` and every string obtained from it by deleting up to r residues."""
    variants, level = {s}, {s}
    for _ in range(r):
        level = {v[:i] + v[i + 1:] for v in level for i in range(len(v))}
        variants |= level
    return variants
