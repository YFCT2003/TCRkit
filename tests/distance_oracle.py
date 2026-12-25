"""Exhaustive distance comparison for small test inputs only."""
from itertools import combinations

from rapidfuzz.distance.Levenshtein import distance


def neighbor_pairs_bruteforce(seqs, k):
    return {(a, b) for a, b in combinations(sorted(set(seqs)), 2) if distance(a, b) < k}
