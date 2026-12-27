"""Joint UMAP fits on the distinct sequences in the checked CSVs."""
import inspect
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from tcrkit import defaults
from tcrkit.identity import STANDARD_AA

AA = {aa: i for i, aa in enumerate(sorted(STANDARD_AA))}
# Random initialization avoids the spectral eigensolver's extra size constraint.
# UMAP requires at least two neighbors, with at most n - 1 available.
MINIMUM_SIZE = 3


@dataclass
class Projection:
    """Only the aggregate summary is serialized. Masks index the same rows as coordinates."""

    summary: dict
    members: dict[str, np.ndarray]
    shared: np.ndarray
    coordinates: np.ndarray | None


def features(field: str, sequences: list[str]) -> np.ndarray:
    """Encode checked sequences in input order, including identical feature rows."""
    if field == "cdr3b":
        matrix = np.zeros((len(sequences), 400), dtype=np.float32)
        for row, sequence in zip(matrix, sequences, strict=True):
            for left, right in pairwise(sequence):
                row[20 * AA[left] + AA[right]] += 1
            row /= len(sequence) - 1
    else:
        matrix = np.zeros((len(sequences), 20 * defaults.EPITOPE_LENGTH), dtype=np.float32)
        for row, sequence in zip(matrix, sequences, strict=True):
            for position, residue in enumerate(sequence):
                row[20 * position + AA[residue]] = 1
    return matrix


def project(field: str, groups: dict[str, set[str]]) -> Projection:
    """Fit all distinct strings once, retaining every split membership for rendering."""
    import umap

    ordered = sorted(set.union(*groups.values()))
    n = len(ordered)
    members = {name: np.array([seq in groups[name] for seq in ordered], dtype=bool)
               for name in defaults.SPLITS}
    shared = np.sum(list(members.values()), axis=0) > 1
    parameters = {
        "metric": "cosine" if field == "cdr3b" else "euclidean",
        "init": "random", "n_components": 2, "min_dist": .1,
        "n_neighbors": min(15, n - 1) if n >= MINIMUM_SIZE else None,
        "random_state": 42, "n_jobs": 1,
    }
    # Keep the 0.5.x layout when UMAP exposes the choice, even if its default changes.
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        parameters["compatibility_layout"] = True
    summary = {
        "version": umap.__version__, "parameters": parameters, "minimum_size": MINIMUM_SIZE,
        "encoding": "overlapping 2-mer frequencies" if field == "cdr3b" else "positional one-hot",
        "dimensions": 400 if field == "cdr3b" else 20 * defaults.EPITOPE_LENGTH,
        "union_size": n, "split_sizes": {name: len(group) for name, group in groups.items()},
        "shared": int(shared.sum()), "fitted": 0, "overview_points": 0, "reason": None,
    }
    if n < MINIMUM_SIZE:
        summary["reason"] = f"UMAP needs at least {MINIMUM_SIZE} distinct sequences for two neighbors. Found {n}."
        return Projection(summary, members, shared, None)

    matrix = features(field, ordered)
    try:
        xy = np.asarray(umap.UMAP(**parameters).fit_transform(matrix))
        if xy.shape != (n, 2) or xy.dtype.kind not in "fiu" or not np.isfinite(xy).all():
            raise ValueError(f"Expected {n} pairs of finite coordinates, got shape {xy.shape}.")
    except Exception as exc:
        raise RuntimeError(f"{field} UMAP failed: {exc}") from exc
    summary.update(fitted=len(matrix), overview_points=len(xy))
    return Projection(summary, members, shared, xy)
