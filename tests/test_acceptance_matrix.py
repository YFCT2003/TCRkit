"""The §11 acceptance matrix itself (merge gate).

Two things live here: the "Distance" row, whose primitives have no run of their own to be
exercised in, and the check that the matrix is complete - every row of the §11 table is
claimed by at least one test the `acceptance` marker collects, so a row cannot be added to
the specification and quietly left untested.
"""
import ast
from pathlib import Path

import pytest

from tcrkit.distance import distance, neighbor_pairs, neighbor_pairs_bruteforce

pytestmark = pytest.mark.acceptance

# One marker per row of the §11 table, in the table's own order. A test claims a row by
# naming it in its docstring exactly as below.
SPEC_11_ROWS = (
    "§11 Source adapter:",
    "§11 Evidence policy:",
    "§11 CDR3beta:",
    '§11 "CDR3β 边界 (Rev 1.4)":',
    "§11 Epitope:",
    "§11 HLA:",
    "§11 PKB:",
    "§11 Cross-reactivity:",
    "§11 Exposure:",
    "§11 Development Exposure:",
    "§11 Distance:",
    "§11 Split:",
    "§11 Split 比例 (Rev 1.5):",
    "§11 Feasibility (Stage 3 subproblem):",
    "§11 Feasibility (Stage 2 global):",
    "§11 Refined AS tier:",
    "§11 Assignment:",
    "§11 Failure:",
    "§11 Audit:",
    "§11 Reproducibility:",
    "§11 End-to-end:",
)


def test_distance():
    """§11 Distance: the boundary semantics of k = 1, 2 and 3; symmetry; independence of
    length, so a 10-mer and a 20-mer are judged by the same threshold; and exact agreement
    with the all-pairs oracle (§5.2 [H], §10)."""
    d0, d1, d2, d3 = "GILGFVFTL", "GILGFVFTV", "GILGFVFAV", "GILGFVAAV"
    assert [distance(d0, s) for s in (d0, d1, d2, d3)] == [0, 1, 2, 3]
    assert all(distance(a, b) == distance(b, a) for a in (d0, d1, d2, d3)
               for b in (d0, d1, d2, d3))

    def pairs(*found):      # the enumerators write every pair in one orientation, a < b
        return {tuple(sorted(pair)) for pair in found}

    sequences = [d0, d1, d2, d3]
    assert neighbor_pairs(sequences, 1) == set()                    # k = 1 is exact-only
    assert neighbor_pairs(sequences, 2) == pairs((d0, d1), (d1, d2), (d2, d3))
    assert neighbor_pairs(sequences, 3) == pairs((d0, d1), (d0, d2), (d1, d2), (d1, d3),
                                                 (d2, d3))
    for k in (1, 2, 3, 4):
        assert neighbor_pairs(sequences, k) == neighbor_pairs_bruteforce(sequences, k)

    # length independence: one substitution costs 1 in a 10-mer and in a 20-mer alike
    short, long = "CASSLGQAYF", "CASSLGQAYEQYFGPGTRLF"
    for sequence in (short, long):
        altered = sequence[:-2] + "W" + sequence[-1]
        assert distance(sequence, altered) == 1
        assert neighbor_pairs([sequence, altered], 2) == pairs((sequence, altered))
        assert neighbor_pairs([sequence, altered], 1) == set()


def test_every_row_of_the_spec_11_table_is_claimed_by_an_acceptance_test():
    """§11 [H]: the merge gate is `pytest -m acceptance`, so every row of the §11 table must
    be claimed by a test that gate collects - and claimed by name, with the clause numbers
    the ticket asks each docstring to carry."""
    claims = "\n".join(docstring
                       for path in sorted(Path(__file__).parent.glob("test_acceptance_*.py"))
                       for docstring in _docstrings(path))
    unclaimed = [marker for marker in SPEC_11_ROWS if marker not in claims]
    assert unclaimed == [], f"§11 rows with no acceptance test: {unclaimed}"


def _docstrings(path: Path) -> list[str]:
    """The module docstring and every test function's docstring of one file.

    Only docstrings, so that the marker table above - which lists every row by definition -
    cannot satisfy the check itself and leave it unable to fail.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]
    return [ast.get_docstring(node) or "" for node in (tree, *functions)]
