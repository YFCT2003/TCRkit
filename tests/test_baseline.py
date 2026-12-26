"""Verify reproducibility and the exported CSV contract independently of the planner."""
import csv
import hashlib
from collections import Counter
from itertools import combinations

import pytest
from rapidfuzz.distance.Levenshtein import distance

from baseline_cases import write_case
from tcrkit.cli import main

SPLITS = ("train", "internal_test", "external_test")
HEADER = ["Epitope", "HLA", "HLA_pseudo", "HLA_full", "CDR3B", "Label"]


def input_digests(directory):
    return {p: hashlib.sha256(p.read_bytes()).digest() for p in directory.rglob("*.csv")}


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream, strict=True))


def assert_isolated(left, right):
    for a in left:
        for b in right:
            assert distance(a, b) >= 2, (a, b)


@pytest.mark.parametrize("case,counts,n_epitopes,n_receptors,unused", [
    ("many", (14, 2, 2), 16, 26, 12),
    ("two", (1, 1, 1), 2, 6, 1),
])
def test_build_baseline(tmp_path, case, counts, n_epitopes, n_receptors, unused):
    inputs = tmp_path / "inputs"
    args = write_case(inputs, case)
    before = input_digests(inputs)
    first, second = tmp_path / "first", tmp_path / "second"
    for out in (first, second):
        assert main([*args, "--out", str(out)]) == 0
        assert input_digests(inputs) == before
        assert {p.name for p in out.iterdir()} == {f"{s}.csv" for s in SPLITS}

    # All user rows in these two cases are normalized, single-target positives.
    # Only the 10-mers lack HLA and can donate without becoming output positives.
    user = read_rows(inputs / "user.csv")[1:]
    known = {c: e for c, e, _, _ in user}
    donor_only = {c for c, e, h, y in user if len(e) == 10 and not h and y == "1"}
    expected = Counter((e, "HLA-" + h, c) for c, e, h, y in user if len(e) == 9 and y == "1")
    observed = Counter()
    receptors, epitopes = {}, {}
    for split, count in zip(SPLITS, counts, strict=True):
        path = first / f"{split}.csv"
        assert path.read_bytes() == (second / path.name).read_bytes()
        header, *rows = read_rows(path)
        assert header == HEADER
        assert len(rows) == 2 * count
        pos, neg = Counter(), Counter()
        for positive, negative in zip(rows[::2], rows[1::2], strict=True):
            assert len(positive) == len(negative) == 6
            assert (positive[5], negative[5]) == ("1", "0")
            assert positive[:4] == negative[:4]
            assert known[negative[4]] != negative[0]
            pos[tuple(positive[:2])] += 1
            neg[tuple(negative[:2])] += 1
            observed[positive[0], positive[1], positive[4]] += 1
        assert pos == neg
        receptors[split] = {r[4] for r in rows}
        epitopes[split] = {r[0] for r in rows}

    assert observed == expected
    exported = set.union(*receptors.values())
    assert len(exported) == n_receptors
    assert len(donor_only - exported) == unused
    assert len(set.union(*epitopes.values())) == n_epitopes
    assert epitopes["internal_test"] == {"GILGFVFTL"} <= epitopes["train"]
    assert_isolated(epitopes["external_test"], epitopes["train"])
    for left, right in combinations(receptors.values(), 2):
        assert_isolated(left, right)
    for folder in ("a", "b"):
        # Both the unlabelled reference and the negative reference constrain tests.
        refs = read_rows(inputs / folder / "train.csv")[1:]
        assert_isolated(receptors["internal_test"] | receptors["external_test"],
                        {r[0] for r in refs})
        assert_isolated(epitopes["external_test"], {r[1] for r in refs})


@pytest.mark.parametrize("case,message", [
    ("blocked", "no eligible external_test epitope"),
    ("zero", "no eligible positives"),
])
def test_unbuildable_baseline(tmp_path, capsys, case, message):
    inputs = tmp_path / "inputs"
    args = write_case(inputs, case)
    before = input_digests(inputs)
    out = tmp_path / "output"
    assert main([*args, "--out", str(out)]) == 2
    assert message in capsys.readouterr().err
    assert not out.exists()
    assert input_digests(inputs) == before
