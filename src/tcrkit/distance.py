"""Sequence distance and neighbour-pair enumeration (spec §5.2), shared by isolation,
Atomic Groups, near-sequence exposure and the audit.

The distance is plain Levenshtein: insertion, deletion and substitution each cost 1. It is
symmetric and not normalised by length, so a threshold means the same for a 10-mer and a
20-mer. There is deliberately no normalised distance, sequence identity, substitution
matrix, positional weighting or shared-k-mer measure (§1.2, §5.2).

`min_allowed_distance = k` forbids distances 0..k-1, so `k = 1` is exact-only (§5.2). The
input is a set of sequences: exact overlap is the identity of a sequence with itself, which
`distance` always reports as 0 whatever k is, and which callers comparing two collections
find by set intersection; the pair enumerators only return pairs of distinct sequences.

`neighbor_pairs` is the indexed enumeration and `neighbor_pairs_bruteforce` is its all-pairs
oracle; they must return the same set (§5.2, §10). Neither samples nor clusters. This
module makes no claim about running time, memory or manageable data size (§12 L13).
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
    found = {(s, s) for s in a & b}
    for x, y in neighbor_pairs(a | b, k):
        if x in a and y in b:
            found.add((x, y))
        if y in a and x in b:
            found.add((y, x))
    return found


def _deletion_variants(s: str, r: int) -> set[str]:
    """`s` and every string obtained from it by deleting up to r residues."""
    variants, level = {s}, {s}
    for _ in range(r):
        level = {v[:i] + v[i + 1:] for v in level for i in range(len(v))}
        variants |= level
    return variants
