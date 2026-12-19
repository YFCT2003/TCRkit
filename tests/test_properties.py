"""Property-based invariants over random small corpora (spec §11 [E]).

§11 suggests property tests for the invariants that must hold of *every* legal run, not only
of the hand-written fixtures: global uniqueness, isolation, the distance relation the Atomic
Groups rest on, lineage closure and the 1:1 bijection. Each test below states one invariant
and lets Hypothesis choose the corpus; a corpus the pipeline finds infeasible is no
counterexample, so those runs assert the verdict carries its evidence and stop there
(§5.4.1, §7.2).

Nothing here asserts a running time or a corpus size: §12 L13 makes no such promise, and
these corpora are deliberately tiny.
"""
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from conftest import ACCEPTANCE_DONORS, acceptance_run, row
from tcrkit.distance import distance, neighbor_pairs
from tcrkit.split import SPLITS

pytestmark = pytest.mark.stage

# Receptors far enough apart to be Atomic Groups of their own, and task-length epitopes; the
# corpus a property draws is built from these so that most draws admit a legal split.
RECEPTORS = ["CASS" + letter * 8 + "F" for letter in "WMTYRVFNSC"]
EPITOPES = ["GILGFVFTL", "NLVPMVATV", "LLWNGPMAV", "KLGGALQAK"]
ANTIGENS = {"GILGFVFTL": "Influenza", "NLVPMVATV": "HHV", "LLWNGPMAV": "HHV",
            "KLGGALQAK": "Cancer"}

# One run of the whole pipeline per example, so the budget stays small on purpose.
PIPELINE = settings(max_examples=12, deadline=None,
                    suppress_health_check=[HealthCheck.function_scoped_fixture])


@st.composite
def corpora(draw):
    """A random small User Corpus: a few epitopes, a few receptors each, and the donors."""
    epitopes = draw(st.lists(st.sampled_from(EPITOPES), min_size=2, max_size=3, unique=True))
    receptors = draw(st.lists(st.sampled_from(RECEPTORS), min_size=4, max_size=8, unique=True))
    rows = [row(receptor, epitopes[i % len(epitopes)],
                antigen=ANTIGENS[epitopes[i % len(epitopes)]])
            for i, receptor in enumerate(receptors)]
    return [*rows, *ACCEPTANCE_DONORS]


def products(bundle):
    """The frozen Stage 2 / Stage 3 products and the exported sidecar of a certified run."""
    return (pd.read_parquet(bundle.path / "stage2" / "positive_split_plan.parquet"),
            pd.read_parquet(bundle.path / "stage3" / "negative_assignments.parquet"),
            pd.read_parquet(bundle.path / "datasets" / "metadata.parquet"))


def certified(mini, corpus):
    """Run the pipeline; return the bundle, or None when the corpus is infeasible."""
    bundle = acceptance_run(mini, corpus=corpus)
    if bundle.status == "infeasible":
        # not a counterexample: an infeasible corpus must say so with its evidence (§5.4.1)
        certificate = bundle.path / "reports" / "certificate.json"
        assert certificate.is_file() and not (bundle.path / "datasets").exists()
        return None
    assert bundle.status.startswith("certified"), bundle.message
    return bundle


@PIPELINE
@given(corpus=corpora())
def test_every_generated_negative_triplet_is_unique(mini, corpus):
    """§6.4 L4 [H]: no generated negative triplet occurs twice across the three splits, and
    no exported example identity occurs twice."""
    bundle = certified(mini, corpus)
    if bundle is None:
        return
    _, negatives, sidecar = products(bundle)
    triplets = list(zip(negatives["epitope_canon"], negatives["hla_canon"],
                        negatives["cdr3_canon"]))
    assert len(triplets) == len(set(triplets))
    assert sidecar["example_id"].is_unique


@PIPELINE
@given(corpus=corpora())
def test_no_receptor_is_closer_than_the_threshold_across_two_splits(mini, corpus):
    """§5.1, §5.2 [H]: every CDR3beta of a split - positives, negatives and allocated donors
    alike - is at least `min_allowed_distance` from every CDR3beta of another split."""
    bundle = certified(mini, corpus)
    if bundle is None:
        return
    positives, negatives, _ = products(bundle)
    donors = pd.read_parquet(bundle.path / "stage2" / "donor_allocation.parquet")
    by_split = {split: (set(positives.loc[positives["split"] == split, "cdr3_canon"])
                        | set(negatives.loc[negatives["split"] == split, "cdr3_canon"])
                        | set(donors.loc[donors["split"] == split, "cdr3_canon"]))
                for split in SPLITS}
    k = 2       # the fixture's configured isolation.cdr3.min_allowed_distance
    for left, right in (("train", "internal_test"), ("train", "external_test"),
                        ("internal_test", "external_test")):
        for a in sorted(by_split[left]):
            for b in sorted(by_split[right]):
                assert distance(a, b) >= k, (a, b, left, right)


@PIPELINE
@given(corpus=corpora())
def test_every_negative_closes_its_lineage_and_the_splits_are_one_to_one(mini, corpus):
    """§6.4 L6, §6.6 [H]: one negative per positive, as a bijection onto the frozen split,
    and every negative traces to a donor's own evidence, a tier and a phase."""
    bundle = certified(mini, corpus)
    if bundle is None:
        return
    positives, negatives, _ = products(bundle)
    evidence = pd.read_parquet(bundle.path / "stage1" / "evidence.parquet")
    cdr3_of = dict(zip(evidence["evidence_id"], evidence["cdr3_canon"]))

    for split in SPLITS:
        targets = positives.loc[positives["split"] == split, "entity_id"]
        used = negatives.loc[negatives["split"] == split, "target_id"]
        assert sorted(targets) == sorted(used)          # same multiset: a bijection
    for n in negatives.itertuples(index=False):
        assert n.tier in (1, 2, 3, 4) and n.phase in (1, 2)
        assert len(n.donor_evidence_ids) > 0
        assert all(cdr3_of[e] == n.cdr3_canon for e in n.donor_evidence_ids)


# --- the relation the Atomic Groups rest on (§5.2, §5.3) ---------------------------------


@settings(max_examples=200, deadline=None)
@given(seqs=st.lists(st.text(alphabet="ACDG", min_size=1, max_size=8), max_size=25),
       k=st.integers(min_value=1, max_value=4))
def test_the_neighbour_relation_is_symmetric_and_exactly_the_distance_bound(seqs, k):
    """§5.2 [H]: a pair is a neighbour exactly when its Levenshtein distance is below `k`,
    the relation is symmetric, and no sequence is its own neighbour."""
    pairs = neighbor_pairs(seqs, k)
    unique = sorted(set(seqs))
    assert all(a < b for a, b in pairs)                 # one orientation per pair
    for a in unique:
        for b in unique:
            near = tuple(sorted((a, b))) in pairs
            assert near == (a != b and distance(a, b) < k), (a, b, k)
            assert distance(a, b) == distance(b, a)
