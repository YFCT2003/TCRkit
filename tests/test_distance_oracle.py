"""The indexed neighbour enumeration against its all-pairs oracle."""
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rapidfuzz.distance.Levenshtein import distance

from distance_oracle import neighbor_pairs_bruteforce
from tcrkit.distance import cross_pairs, neighbor_pairs

pytestmark = pytest.mark.oracle


@settings(max_examples=300, deadline=None)
@given(
    seqs=st.lists(st.text(alphabet="ACDG", min_size=1, max_size=9), max_size=40),
    k=st.integers(min_value=1, max_value=5),
)
def test_index_equals_oracle_on_random_small_corpora(seqs, k):
    """The indexed enumeration and the all-pairs oracle agree pair for pair."""
    assert neighbor_pairs(seqs, k) == neighbor_pairs_bruteforce(seqs, k)


@pytest.mark.parametrize("seed", range(5))
def test_index_equals_oracle_on_cdr3_like_corpora(seed):
    """Sequences shaped like CDR3beta (C...F, 10-20 aa) over a small alphabet, so that
    many pairs fall below every tested k."""
    rng = random.Random(seed)
    seqs = ["C" + "".join(rng.choices("ASLGQ", k=rng.randint(8, 18))) + "F" for _ in range(150)]
    for k in (1, 2, 3, 4):
        assert neighbor_pairs(seqs, k) == neighbor_pairs_bruteforce(seqs, k)


@settings(max_examples=150, deadline=None)
@given(a=st.sets(st.text("ACDG", min_size=1, max_size=8), max_size=25),
       b=st.sets(st.text("ACDG", min_size=1, max_size=8), max_size=25),
       k=st.integers(min_value=1, max_value=4))
def test_cross_pairs_match_exhaustive_comparison(a, b, k):
    expected = {(x, y) for x in a for y in b if distance(x, y) < k}
    assert cross_pairs(a, b, k) == expected
    assert cross_pairs(b, a, k) == {(y, x) for x, y in expected}
