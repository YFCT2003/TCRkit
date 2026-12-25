"""Randomized checks on complete CSV builds and the distance relation."""
import csv
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rapidfuzz.distance.Levenshtein import distance

from tcrkit.cli import main
from tcrkit.defaults import SPLITS
from tcrkit.distance import neighbor_pairs


@pytest.mark.usefixtures("synthetic_hla")
@settings(max_examples=12, deadline=None)
@given(letters=st.lists(st.sampled_from(list("WMTYRVFNSC")), min_size=4, max_size=8,
                        unique=True), n=st.integers(2, 3))
def test_random_csv_builds(letters, n):
    from contextlib import chdir

    with TemporaryDirectory() as work, chdir(work), patch(
            "tcrkit.readers.load_pinned_alleles", return_value=frozenset({"A*02:01"})):
        peptides = ["GILGFVFTL", "NLVPMVATV", "LLWNGPMAV"]
        targets = {("CASS" + aa * 8 + "F", peptides[i % n]) for i, aa in enumerate(letters)}
        donors = {("CASS" + aa * 8 + "F", "NLVPMVATVK") for aa in "QKHGILEDPA"}
        Path("user.csv").write_text("cdr3b,peptide,mhc,label\n" + "".join(
            f"{c},{e},A*02:01,1\n" for c, e in sorted(targets | donors)), encoding="utf-8")
        Path("ref.csv").write_text("cdr3b,peptide,label\nCASSWWKKYYTTF,KLGGALQAK,0\n",
                                   encoding="utf-8")
        assert main(["build", "user.csv", "--cdr3b", "cdr3b", "--epitope", "peptide",
                     "--hla", "mhc", "--label", "label", "--ref", "ref.csv",
                     "--cdr3b", "cdr3b", "--epitope", "peptide", "--label", "label"]) == 0
        seen, receptors, positives = set(), [], set()
        for split in SPLITS:
            with Path(f"output/{split}.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            assert rows
            counts = {"0": Counter(), "1": Counter()}
            receptors.append({row["CDR3B"] for row in rows})
            for row in rows:
                c, e, h, y = (row[k] for k in ("CDR3B", "Epitope", "HLA", "Label"))
                assert (c, e, h) not in seen
                seen.add((c, e, h))
                counts[y][e, h] += 1
                if y == "1":
                    positives.add((c, e))
                else:
                    assert (c, e) not in targets | donors
            assert counts["1"] == counts["0"]
        assert positives == targets
        for a, b in combinations(receptors, 2):
            assert all(distance(x, y) >= 2 for x in a for y in b)


@settings(max_examples=200, deadline=None)
@given(seqs=st.lists(st.text(alphabet="ACDG", min_size=1, max_size=8), max_size=25),
       k=st.integers(min_value=1, max_value=4))
def test_the_neighbour_relation_is_symmetric_and_exactly_the_distance_bound(seqs, k):
    """A pair is a neighbour exactly when its Levenshtein distance is below `k`,
    the relation is symmetric, and no sequence is its own neighbour."""
    pairs = neighbor_pairs(seqs, k)
    unique = sorted(set(seqs))
    assert all(a < b for a, b in pairs)                 # one orientation per pair
    for a in unique:
        for b in unique:
            near = tuple(sorted((a, b))) in pairs
            assert near == (a != b and distance(a, b) < k), (a, b, k)
            assert distance(a, b) == distance(b, a)
