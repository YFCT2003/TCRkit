"""The indexed neighbour enumeration against its all-pairs oracle (spec §5.2, §10)."""
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tcrkit.distance import neighbor_pairs, neighbor_pairs_bruteforce

pytestmark = pytest.mark.oracle


@settings(max_examples=300, deadline=None)
@given(
    seqs=st.lists(st.text(alphabet="ACDG", min_size=1, max_size=9), max_size=40),
    k=st.integers(min_value=1, max_value=5),
)
def test_index_equals_oracle_on_random_small_corpora(seqs, k):
    """§5.2: the indexed enumeration and the all-pairs oracle agree pair for pair."""
    assert neighbor_pairs(seqs, k) == neighbor_pairs_bruteforce(seqs, k)


@pytest.mark.parametrize("seed", range(5))
def test_index_equals_oracle_on_cdr3_like_corpora(seed):
    """Sequences shaped like CDR3beta (C...F, 10-20 aa) over a small alphabet, so that
    many pairs fall below every tested k."""
    rng = random.Random(seed)
    seqs = ["C" + "".join(rng.choices("ASLGQ", k=rng.randint(8, 18))) + "F" for _ in range(150)]
    for k in (1, 2, 3, 4):
        assert neighbor_pairs(seqs, k) == neighbor_pairs_bruteforce(seqs, k)
