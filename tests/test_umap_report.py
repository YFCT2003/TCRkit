"""Check UMAP inputs and actual plotted points independently of the report totals."""
import csv
import inspect
import random
from collections import Counter
from xml.etree import ElementTree

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from baseline_cases import write_case
from test_build_report import read_report
from tcrkit.cli import main
from tcrkit.reporting import embeddings, figures, report

AA = "ACDEFGHIKLMNPQRSTVWY"
SPLITS = ("train", "internal_test", "external_test")


def test_preflight_preserves_random_state_on_first_import(monkeypatch):
    original = report.import_module

    def load(name):
        if name == "umap":
            random.random()
            np.random.random()
        return original(name)

    monkeypatch.setattr(report, "import_module", load)
    py_state, np_state = random.getstate(), np.random.get_state()
    report.require_report_dependencies(build=True)
    assert random.getstate() == py_state
    np.testing.assert_equal(np.random.get_state(), np_state)


def test_feature_positions_and_identical_spectra():
    # CA, AA (twice), AC, CA, AD, DA, AA, AF. Swapping the two
    # excursions from A changes sequence identity but preserves every count.
    sequences = ["CAAACADAAF", "CAAADACAAF"]
    expected = np.zeros((2, 400))
    expected[:, [20, 0, 1, 2, 40, 4]] = np.array([2, 3, 1, 1, 1, 1]) / 9
    np.testing.assert_allclose(embeddings.features("cdr3b", sequences), expected)
    hot = np.zeros((1, 180))
    hot[0, [0, 21, 42, 63, 84, 105, 126, 147, 179]] = 1
    np.testing.assert_array_equal(embeddings.features("epitope", ["ACDEFGHIY"]), hot)


def test_minimum_real_fit_and_distinct_sequences_with_equal_vectors(recwarn):
    groups = dict(zip(SPLITS, [{"CAAACADAAF"}, {"CAAADACAAF"}, {"CYYYYYYYYF"}]))
    projection = embeddings.project("cdr3b", groups)
    assert not [w for w in recwarn if "compatibility_layout" in str(w.message)]
    assert projection.summary["parameters"]["n_neighbors"] == 2
    assert projection.summary["union_size"] == projection.summary["fitted"] == 3
    assert projection.coordinates.shape == (3, 2)
    assert np.isfinite(projection.coordinates).all()


def test_legacy_umap_without_layout_option(monkeypatch):
    import umap

    class LegacyUMAP:
        def __init__(self, *, n_components, n_neighbors, min_dist, random_state, n_jobs,
                     metric, init):
            assert init == "random"

        def fit_transform(self, matrix):
            return np.zeros((len(matrix), 2))

    monkeypatch.setattr(umap, "UMAP", LegacyUMAP)
    groups = dict(zip(SPLITS, [{"A" * 9}, {"C" * 9}, {"D" * 9}]))
    projection = embeddings.project("epitope", groups)
    assert "compatibility_layout" not in projection.summary["parameters"]
    assert projection.summary["fitted"] == 3


def expected_matrix(field, sequences):
    if field == "epitope":
        return [[int(c == aa) for c in seq for aa in AA] for seq in sequences]
    matrix = []
    for seq in sequences:
        pairs = Counter(zip(seq, seq[1:]))
        matrix.append([pairs[a, b] / (len(seq) - 1) for a in AA for b in AA])
    return matrix


@pytest.mark.parametrize("field", ["cdr3b", "epitope"])
def test_equal_units_and_visible_points(field):
    xy = np.array([[-12., 3.], [4., 2.], [18., 5.], [0., 4.]])
    if field == "epitope":
        xy = xy[:, ::-1]
    members = dict(zip(SPLITS, np.eye(3, 4, dtype=bool)))
    members["train"][3] = True
    members["internal_test"][3] = field == "epitope"
    shared = np.sum(list(members.values()), axis=0) > 1
    info = {"split_sizes": {k: int(v.sum()) for k, v in members.items()}, "shared": int(shared.sum())}
    fig = figures.umap_figure(field, embeddings.Projection(info, members, shared, xy.copy()))
    FigureCanvasAgg(fig).draw()
    assert len(fig.axes) == 4
    assert len({(ax.get_xlim(), ax.get_ylim()) for ax in fig.axes}) == 1
    for ax in fig.axes:
        origin, x, y = ax.transData.transform([(0, 0), (1, 0), (0, 1)])
        assert np.linalg.norm(x - origin) == pytest.approx(np.linalg.norm(y - origin), rel=1e-12)
        for artist in ax.collections:
            centers = ax.transData.transform(artist.get_offsets())
            marker = artist.get_paths()[0].get_extents()
            size = np.sqrt(artist.get_sizes()[0]) * fig.dpi / 72
            assert np.all(centers + marker.min * size >= ax.bbox.min)
            assert np.all(centers + marker.max * size <= ax.bbox.max)


def check_views(field, fig, groups, ordered, xy, svg):
    axes = fig.axes
    assert len(axes) == 4
    assert len({(ax.get_xlim(), ax.get_ylim()) for ax in axes}) == 1
    areas = {
        "cdr3b": dict(train=4.95, internal_test=10.35, external_test=11.25, background=4.2),
        "epitope": dict(train=2.25, internal_test=3.22, external_test=3.25, shared=2.1, background=1.75),
    }[field]
    scale = max(.18, min(2.5, (1000 / len(ordered)) ** .5))
    shared = {s for s in ordered if sum(s in group for group in groups.values()) > 1}
    overview = {name: group - shared for name, group in groups.items()}
    overview["shared"] = shared
    root = ElementTree.parse(svg)
    panels = [overview]
    for name, group in groups.items():
        panels.append({"background": set(ordered) - group, name: group})
    for ax, layers in zip(axes, panels, strict=True):
        layers = {key: values for key, values in layers.items() if values}
        assert [c.get_label() for c in ax.collections] == list(layers)
        for artist, members in zip(ax.collections, layers.values(), strict=True):
            np.testing.assert_allclose(artist.get_sizes(), [areas[artist.get_label()] * scale])
            idx = [i for i, s in enumerate(ordered) if s in members]
            np.testing.assert_array_equal(artist.get_offsets(), xy[idx])
            node = root.find(f".//{{*}}g[@id='{svg.stem}-{artist.get_gid()}']")
            assert len(node.findall(".//{*}use")) == len(idx)
    first = axes[0].collections[0]
    assert 0 < first.get_alpha() < 1


def test_joint_fits_and_plotted_memberships(tmp_path, monkeypatch):
    import umap

    args = write_case(tmp_path / "inputs", "many")
    encoded, fits, plots = [], [], []
    encode, fit, draw = embeddings.features, umap.UMAP.fit_transform, figures.umap_figure

    def record_features(field, sequences):
        encoded.append((field, list(sequences)))
        return encode(field, sequences)

    def record_fit(model, matrix):
        before = matrix.copy()
        xy = fit(model, matrix)
        fits.append((model, before, xy.copy()))
        return xy

    def record_plot(field, projection):
        fig = draw(field, projection)
        plots.append(fig)
        return fig

    monkeypatch.setattr(embeddings, "features", record_features)
    monkeypatch.setattr(umap.UMAP, "fit_transform", record_fit)
    monkeypatch.setattr(figures, "umap_figure", record_plot)
    py_state, np_state = random.getstate(), np.random.get_state()
    for run in range(2):
        out = tmp_path / str(run)
        assert main([*args, "--report", "--out", str(out)]) == 0
        stats, page, _ = read_report(out)
        assert "global order" in page and "leakage" in page
        rows = {}
        for split in SPLITS:
            with (out / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
                rows[split] = list(csv.DictReader(stream))
            assert (out / f"{split}.csv").read_bytes() == (tmp_path / "0" / f"{split}.csv").read_bytes()
        assert len(fits) == len(encoded) == len(plots) == 2 * (run + 1)
        for i, (field, column, metric, svg) in enumerate([
                ("cdr3b", "CDR3B", "cosine", "cdr3_umap"),
                ("epitope", "Epitope", "euclidean", "epitope_umap")]):
            groups = {k: {r[column] for r in group} for k, group in rows.items()}
            ordered = sorted(set.union(*groups.values()))
            if field == "cdr3b":
                assert set(ordered) - {r[column] for group in rows.values() for r in group
                                       if r["Label"] == "1"}
            else:
                assert groups["internal_test"] & groups["train"]
                assert sum(map(len, rows.values())) > len(ordered)
            index = 2 * run + i
            assert encoded[index] == (field, ordered)
            model, matrix, xy = fits[index]
            np.testing.assert_allclose(matrix, expected_matrix(field, ordered))
            if run:
                np.testing.assert_array_equal(xy, fits[i][2])
            info = stats["umap"][field]
            assert info["version"] == umap.__version__
            assert info["union_size"] == info["overview_points"] == info["fitted"] == len(ordered)
            assert info["split_sizes"] == {k: len(group) for k, group in groups.items()}
            assert info["shared"] == len(groups["train"] & groups["internal_test"])
            assert info["dimensions"] == matrix.shape[1]
            assert f'{info["shared"]} / {len(ordered)} ({info["shared"] / len(ordered):.2%})' in page
            params = dict(n_components=2, n_neighbors=min(15, len(ordered) - 1), min_dist=.1,
                          random_state=42, n_jobs=1, metric=metric, init="random")
            if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
                params["compatibility_layout"] = True
            assert info["parameters"] == params
            assert all(getattr(model, k) == v for k, v in params.items())
            check_views(field, plots[index], groups, ordered, xy, out / f"report/figures/{svg}.svg")
    assert random.getstate() == py_state
    np.testing.assert_equal(np.random.get_state(), np_state)


@pytest.mark.parametrize("fault", ["exception", "nonfinite", "dropped"])
def test_fit_failure_aborts_publication(tmp_path, monkeypatch, capsys, fault):
    import umap

    args = write_case(tmp_path / "inputs", "many")

    def broken(model, matrix):
        if fault == "exception":
            raise ValueError("injected fit failure")
        if fault == "nonfinite":
            return np.full((len(matrix), 2), np.nan)
        return np.zeros((len(matrix) - 1, 2))

    monkeypatch.setattr(umap.UMAP, "fit_transform", broken)
    assert main([*args, "--report", "--out", str(tmp_path / "out")]) == 3
    error = capsys.readouterr().err
    assert "UMAP" in error and "cdr3b" in error and "output not published" in error
    assert ("injected fit failure" if fault == "exception" else "coordinates") in error
    assert list(tmp_path.iterdir()) == [tmp_path / "inputs"]
