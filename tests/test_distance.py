"""Levenshtein distance and neighbour-pair enumeration (spec §5.2, §9, §11 "Distance")."""
import random

import pytest

from tcrkit.distance import distance, neighbor_pairs, neighbor_pairs_bruteforce

pytestmark = pytest.mark.unit

FINDERS = [neighbor_pairs, neighbor_pairs_bruteforce]
L10, L20 = "CASSLGQAYF", "CASSLGQAYEQYFGPGTRLF"


def _pairs(*pairs):
    return {tuple(sorted(p)) for p in pairs}


# --- distance (§5.2) -------------------------------------------------------------------


@pytest.mark.parametrize("a, b, d", [
    ("GILGFVFTL", "GILGFVFTL", 0),   # exact overlap
    ("GILGFVFTL", "GILGFVFTV", 1),   # substitution
    ("CASSLF", "CASSF", 1),          # deletion
    ("CASSF", "CASSLF", 1),          # insertion
    ("GILGFVFTL", "NLVPMVATV", 7),
    ("CASSIRSSYEQYF", "CASSLGQAYEQYF", 4),
    ("A", "", 1),
])
def test_distance_is_standard_levenshtein(a, b, d):
    """§5.2: insertion, deletion and substitution each cost 1; identity costs 0."""
    assert distance(a, b) == d


def test_distance_is_symmetric():
    rng = random.Random(0)
    for _ in range(200):
        a = "".join(rng.choices("ACDE", k=rng.randint(1, 8)))
        b = "".join(rng.choices("ACDE", k=rng.randint(1, 8)))
        assert distance(a, b) == distance(b, a)


def test_distance_is_not_normalised_by_length():
    """§5.2: one substitution costs 1 in a 10-mer and in a 20-mer alike."""
    assert len(L10) == 10 and len(L20) == 20
    assert distance(L10, L10[:-2] + "W" + L10[-1]) == 1
    assert distance(L20, L20[:-2] + "W" + L20[-1]) == 1


# --- boundary semantics (§5.2) ---------------------------------------------------------

D0 = "GILGFVFTL"
D1 = "GILGFVFTV"  # distance 1 from D0
D2 = "GILGFVFAV"  # distance 2 from D0, 1 from D1
D3 = "GILGFVAAV"  # distance 3 from D0, 2 from D1, 1 from D2


@pytest.mark.parametrize("find", FINDERS)
def test_k1_is_exact_only(find):
    """§5.2: `k = 1` forbids distance 0 only, so distinct sequences are never neighbours."""
    assert find([D0, D1, D2, D3], 1) == set()


@pytest.mark.parametrize("find", FINDERS)
def test_k2_forbids_distance_one_only(find):
    """§5.2's own example: at k = 2, GILGFVFTL and GILGFVFTV (distance 1) are neighbours."""
    assert find([D0, D1, D2, D3], 2) == _pairs((D0, D1), (D1, D2), (D2, D3))


@pytest.mark.parametrize("find", FINDERS)
def test_k3_forbids_distance_zero_to_two(find):
    assert find([D0, D1, D2, D3], 3) == _pairs((D0, D1), (D1, D2), (D2, D3), (D0, D2), (D1, D3))


@pytest.mark.parametrize("find", FINDERS)
def test_length_difference_is_an_edit_like_any_other(find):
    """§5.2: an indel between sequences of different length counts 1, nothing more."""
    assert find(["CASSF", "CASSLF", "CASSLGF"], 2) == {("CASSF", "CASSLF"), ("CASSLF", "CASSLGF")}


@pytest.mark.parametrize("find", FINDERS)
def test_l10_and_l20_are_equally_strict(find):
    """§5.2 regression against the removed identity threshold: at the same k, a 10-mer and
    a 20-mer are neighbours of their one-substitution variant alike, and neither is a
    neighbour of its two-substitution variant (identity 0.9 vs 0.95 would differ)."""
    for s in (L10, L20):
        one = s[:2] + "W" + s[3:]
        two = s[:2] + "WW" + s[4:]
        assert find([s, one], 2) == _pairs((s, one))
        assert find([s, two], 2) == set()
        assert find([s, two], 3) == _pairs((s, two))


# --- the public contract: every pair below k, complete (§5.2) ---------------------------


@pytest.mark.parametrize("find", FINDERS)
def test_every_pair_is_returned_not_a_representative(find):
    """A chain A-B-C with d(A, C) = 2: at k = 2 both links are returned and A-C is not;
    at k = 3 all three pairs are. No clustering, no representative sequence."""
    chain = [D0, D1, D2]
    assert find(chain, 2) == _pairs((D0, D1), (D1, D2))
    assert find(chain, 3) == _pairs((D0, D1), (D1, D2), (D0, D2))


@pytest.mark.parametrize("find", FINDERS)
def test_pairs_are_unordered_and_written_in_sorted_order(find):
    for a, b in find([D3, D2, D1, D0], 3):
        assert a < b


@pytest.mark.parametrize("find", FINDERS)
def test_duplicates_in_input_are_one_sequence(find):
    """The input is a set of sequences: exact overlap (distance 0) is identity of the
    sequence itself, never a pair of distinct sequences."""
    assert find([D0, D0, D1], 2) == {(D0, D1)}
    assert find([D0, D0], 3) == set()


@pytest.mark.parametrize("find", FINDERS)
def test_empty_and_single_inputs(find):
    assert find([], 2) == set()
    assert find([D0], 2) == set()


# --- order independence (§9) -----------------------------------------------------------


def test_result_does_not_depend_on_input_order():
    rng = random.Random(1)
    seqs = ["".join(rng.choices("ACD", k=rng.randint(3, 7))) for _ in range(60)]
    expected = neighbor_pairs(seqs, 3)
    for _ in range(5):
        rng.shuffle(seqs)
        assert neighbor_pairs(seqs, 3) == expected
