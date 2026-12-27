"""Independent, exhaustive checks of the sequence panels on small checked exports."""
import csv
from collections import Counter
from itertools import combinations, product
from xml.etree import ElementTree

import numpy as np
import pytest
from rapidfuzz import process
from rapidfuzz.distance.Levenshtein import distance

from baseline_cases import write_case
from test_build_report import read_report
from tcrkit.cli import main
from tcrkit.reporting.sequences import nearest_distribution, sequence_statistics


def test_nearest_across_partial_blocks(monkeypatch):
    # Minima in the first, middle and last target blocks, including both tails.
    queries = ["AAAA", "CCCC", "DDDD", "EEEE", "FFFF"]
    targets = ["AAAA", "GGGG", "CCCA", "HHHH", "FF"]
    calls = []
    cdist = process.cdist

    def measured(left, right, **kwargs):
        result = cdist(left, right, **kwargs)
        assert result.dtype == np.int32
        calls.append(result.shape)
        return result

    monkeypatch.setattr(process, "cdist", measured)
    actual = nearest_distribution(queries, targets, query_block=2, target_block=2)
    assert Counter(calls) == Counter(product([2, 2, 1], repeat=2))
    assert actual == {"denominator": 5, "counts": {"0": 1, "1": 1, "2": 1, "4": 2},
                      "fractions": {"0": .2, "1": .2, "2": .2, "4": .4}}


@pytest.mark.parametrize("queries,targets", [([], ["C"]), (["C"], []), ([], [])])
def test_no_distances_without_both_sides(queries, targets):
    assert nearest_distribution(queries, targets) == {
        "denominator": 0, "counts": {"0": 0, "1": 0}, "fractions": {"0": None, "1": None}}


def test_both_orientations_within_one_source_pair():
    # A→AC and AC→A are distinct combinations even though the source pair
    # itself should occur only once. Each query also has an exact match.
    sets = {"train": {"A", "AC"}, "internal_test": {"A", "AC"}, "external_test": {"TTT"}}
    stats = sequence_statistics({"cdr3b": sets, "epitope": sets}, [])
    pairs = stats["sequence_overlap"]["epitope"]["one_edit_pairs"]
    assert len(pairs) == 3
    assert pairs[0] == {"left": "train", "right": "internal_test", "count": 2}
    hist = stats["nearest_distance"]["epitope"]["internal_test"]["train"]
    assert hist["counts"] == {"0": 2, "1": 0}


def svg_text(out, name):
    root = ElementTree.parse(out / f"report/figures/{name}.svg")
    return {g.get("id").removeprefix(name + "-"): [t.text for t in g.findall(".//{*}text")]
            for g in root.findall(".//{*}g[@id]")}


def test_sequence_panels_from_checked_csv_and_separate_references(tmp_path):
    inputs, out = tmp_path / "inputs", tmp_path / "built"
    args = write_case(inputs, "two")
    with (inputs / "b/train.csv").open("a", encoding="utf-8") as stream:
        # Two one-edit targets for the shared internal peptide. The first appears twice.
        stream.write(",GILGFVFT,0\nXXX,GILGFVFT,\n,GILGFVFTLA,\n"
                     "assaaaaaaa,?,0\nCASSAAAAAAAAAF,,\nCASSLGEQYF,,0\n,SLYNTVATL,0\n")
    assert main([*args, "--report", "--out", str(out)]) == 0
    stats, page, labels = read_report(out)
    overlap, nearest = stats["sequence_overlap"], stats["nearest_distance"]
    assert overlap["references"] == {
        "reference_1": {"filename": "train.csv", "rows": 1, "non_comparable": {"cdr3b": 0, "epitope": 0}},
        "reference_2": {"filename": "train.csv", "rows": 8, "non_comparable": {"cdr3b": 4, "epitope": 3}},
    }
    for i in (1, 2):
        for name in ("sequence_overlap", "nearest_distance"):
            assert f"Ref {i} · train.csv" in labels[name]
    assert "<td>4 / 8 (50.00%)</td> <td>3 / 8 (37.50%)</td>" in " ".join(page.split())
    assert "unused donors" in page
    matrices = svg_text(out, "sequence_overlap")
    histograms = svg_text(out, "nearest_distance")
    rows = {}
    for name in ("train", "internal_test", "external_test"):
        with (out / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            rows[name] = list(csv.DictReader(stream))
        assert len({r["CDR3B"] for r in rows[name]}) == 2  # one negative-only donor

    for field, column, first, second in [
        ("cdr3b", "CDR3B", {"CASSAAAAAAAAF"}, {"CASSLGEQYF", "CASSAAAAAAAF", "CASSAAAAAAAAAF"}),
        ("epitope", "Epitope", {"GILGFVFTL"}, {"SLYNTVATL", "GILGFVFT", "GILGFVFTLA"}),
    ]:
        sets = {k: {r[column] for r in group} for k, group in rows.items()}
        sets.update(reference_1=first, reference_2=second)
        matrix = overlap[field]["intersection"]
        assert list(matrix) == list(sets)
        for left, a in sets.items():
            assert list(matrix[left]) == list(sets)
            for right, b in sets.items():
                n = len(a & b)
                assert matrix[left][right] == n
                assert matrices[f"{field}-{left}-{right}"] == [str(n)]
        pairs = []
        for left, right in combinations(sets, 2):
            count = sum(distance(x, y) == 1 for x in sets[left] for y in sets[right])
            pairs.append({"left": left, "right": right, "count": count})
            assert f'id="pairs-{field}-{left}-{right}">{count}</td>' in page
        assert overlap[field]["one_edit_pairs"] == pairs
        assert list(nearest[field]) == ["internal_test", "external_test"]
        for query, targets in nearest[field].items():
            assert list(targets) == ["train", "reference_1", "reference_2"]
            for target, hist in targets.items():
                counts = Counter({0: 0, 1: 0})
                counts.update(min(distance(x, y) for y in sets[target]) for x in sets[query])
                n = len(sets[query])
                assert hist["denominator"] == n
                assert list(hist["counts"].items()) == [(str(d), counts[d]) for d in sorted(counts)]
                assert hist["fractions"] == {str(d): v / n for d, v in counts.items()}
                if field == "cdr3b" or query == "external_test":
                    assert counts[0] == counts[1] == 0
                elif target == "train":
                    assert counts[0] == n
                for d, count in counts.items():
                    key = f"{field}-{query}-{target}-{d}"
                    assert histograms[key] == [str(count), f"{count / n:.2%}"]
                    assert f'id="distance-{key}">{count} / {n} ({count / n:.2%})</td>' in page

    assert {"left": "internal_test", "right": "reference_2", "count": 2} in (
        overlap["epitope"]["one_edit_pairs"])
    assert nearest["epitope"]["internal_test"]["reference_2"]["counts"] == {"0": 0, "1": 1}
