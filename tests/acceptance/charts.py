"""Match rendered labels, bar paths and scatter positions to source-derived values."""
import re
from collections import Counter
from xml.etree import ElementTree

import numpy as np
from matplotlib.colors import to_rgb

from .display import SECTIONS, metric, num, ratio
from .exports import LABELS, FIELDS
from .inputs import AA, STEPS


def match_labels(actual, expected):
    assert len(actual) == len(expected), f"expected {len(expected)} labels, got {len(actual)}"
    for index, (got, want) in enumerate(zip(actual, expected)):
        assert got == want, f"label {index}: expected {want!r}, got {got!r}"


def pixels(ax, xy):
    # Matplotlib uses display pixels from the bottom left. SVG uses points from the top left.
    data = ax.transData.transform(xy)
    data[:, 1] = ax.figure.bbox.height - data[:, 1]
    return data * (72 / ax.figure.dpi)


def bars(root, ax, expected, horizontal=False):
    patches = [bar for group in ax.containers for bar in group.patches]
    values = [bar.get_width() if horizontal else bar.get_height() for bar in patches]
    np.testing.assert_allclose(values, expected)
    paths = [node for node in root.findall(".//{*}path")
             if node.get("clip-path") and re.match(
                 "fill: #(?:88b7d4|155273|e6edf1|4477aa|228b83|aa6699)", node.get("style", ""))]
    for path, patch in zip(paths, patches, strict=True):
        xy = patch.get_bbox().get_points()
        points = np.array(re.findall(r"[ML] ([\d.-]+) ([\d.-]+)", path.get("d")), float)
        np.testing.assert_allclose(points[[0, 2]], pixels(ax, xy), atol=1e-5, rtol=0)


def input_chart(name, fig, root, labels, s):
    n = s["files"][0]["rows"]
    if name == "cdr3_length":
        data = s[name]
        first = "Human input rows with valid CDR3β" if s["species"]["mapped"] else "Valid input rows"
        series = [(first, data["valid_input"], "#88b7d4"),
                  ("Eligible positive triplets", data["eligible_positives"], "#155273")]
        lengths = sorted(data["valid_input"]["counts"], key=int)
        if not lengths:
            assert not fig.axes and "No available data" in labels
            return
        ax, = fig.axes
        assert "Share within group (%)" in labels and "Normalized CDR3β length (aa)" in labels
        assert any("10–20 aa" in label for label in labels)
        counts = data["valid_input"]["counts"]
        below = sum(counts[k] for k in lengths if int(k) < 10)
        above = sum(counts[k] for k in lengths if int(k) > 20)
        if below or above:
            assert any(f"Input rows below  {below:,}  ·  above  {above:,}" in label for label in labels)
        active = [(label, d, color) for label, d, color in series if d["denominator"]]
        assert len(ax.containers) == len(active)
        legend = [t.get_text() for t in ax.get_legend().get_texts()]
        assert legend == [f"{label} (n = {num(d['denominator'])})" if d["denominator"]
                          else f"{label}  ·  No available data" for label, d, _ in series]
        values, centers = [], []
        for container, (label, d, color) in zip(ax.containers, active, strict=True):
            assert f"{label} (n = {num(d['denominator'])})" in labels
            assert sum(d["counts"].values()) == d["denominator"]
            values.extend(100 * d["counts"][k] / d["denominator"] for k in lengths)
            centers.append([bar.get_x() + bar.get_width()/2 for bar in container])
            assert all(np.allclose(bar.get_facecolor()[:3], to_rgb(color)) for bar in container)
        bars(root, ax, values)
        np.testing.assert_allclose(np.mean(centers, axis=0), np.arange(len(lengths)), atol=1e-10)
        if len(active) == 2:
            assert np.all(np.array(centers[0]) < centers[1])
        ticks = [lengths[int(x)] for x in ax.get_xticks()]
        assert ticks and (len(lengths) > 32 or ticks == lengths)
        match_labels(labels[:len(ticks)], ticks)
        spans = [p.get_extents() for p in ax.patches if np.allclose(p.get_facecolor()[:3], to_rgb("#edf4f9"))]
        shaded = [any(span.contains(*ax.transData.transform((i, .5))) for span in spans)
                  for i in range(len(lengths))]
        assert shaded == [10 <= int(k) <= 20 for k in lengths]
        return
    if name == "epitope_length":
        data = s[name]
        match_labels(labels[-1:], [ratio(data["in_range"], data["valid_rows"])])
        if not data["valid_rows"]:
            assert not fig.axes
            return
        ax, = fig.axes
        lengths = sorted(data["counts"], key=int)
        values = [data["counts"][k] for k in lengths]
        assert sum(values) == data["valid_rows"] and "Input rows" in labels
        assert "Observed epitope length (aa)" in labels
        bars(root, ax, values)
        for k, bar in zip(lengths, ax.containers[0], strict=True):
            color = "#155273" if k == "9" else "#88b7d4"
            assert np.allclose(bar.get_facecolor()[:3], to_rgb(color))
        assert ("No 9-mers observed" in labels[-2]) == ("9" not in lengths)
        ticks = [lengths[int(x)] for x in ax.get_xticks()]
        if len(lengths) <= 24:
            assert ticks == lengths
        if "9" in lengths:
            assert "9" in ticks
        match_labels(labels[:len(ticks)], ticks)
        end = len(labels)-3
        if len(values) <= 10:
            printed = [num(k) for k in values if k]
            match_labels(labels[end-len(printed):end], printed)
        assert any(line.get_visible() for line in ax.get_ygridlines()) == (len(values) > 10)
        return
    if name == "hla_distribution":
        h = s["hla"]
        total = h["valid_rows"]
        rows = [(a["allele"], a["count"]) for a in h["top_15"]]
        if h["other"]:
            rows.append(("Other alleles", h["other"]))
        assert sum(count for _, count in rows) == total
        if not total:
            assert not fig.axes and labels[-2:] == [ratio(0, n), "No available data"]
            return
        assert labels[-3:] == [ratio(total, n), "Rows", "Of verified"]
        expected = [v for label, count in rows for v in (label, num(count), f"{count / total:.2%}")]
    else:
        total = n
        remaining = n
        rows = [("User input", n)]
        expected = ["User input", "–", num(n), "100.00%"]
        for step in s["cleaning"]["steps"]:
            remaining -= step["excluded"]
            label = STEPS[step["step"]]
            rows.append((label, remaining))
            expected.extend([label, num(step["excluded"]), num(remaining), f"{remaining / n:.2%}"])
        assert remaining == s["cleaning"]["positive_triplets"]
        assert labels[-4:] == [ratio(remaining, n), "First excluded", "Remaining", "Of input"]
    match_labels(labels[:len(expected)], expected)
    bars(root, fig.axes[0], [total] * len(rows) + [k for _, k in rows], True)


def check_charts(directory, s, result, groups):
    names = list(SECTIONS.values())[:13 if groups else 4]
    assert list(result.figures) == names
    for name in names:
        root = ElementTree.parse(directory / (name + ".svg"))
        labels = [node.text for node in root.findall(".//{*}text")]
        fig = result.figures[name]
        try:
            if name in names[:4]:
                input_chart(name, fig, root, labels, s)
            else:
                build_chart(name, fig, root, labels, s, result, groups)
        except (AssertionError, ValueError, KeyError) as exc:
            raise AssertionError(f"{name}.svg: {exc}") from exc


def points(ax, artist, node, xy):
    np.testing.assert_array_equal(artist.get_offsets(), xy)
    uses = node.findall(".//{*}use")
    assert len(uses) == len(xy)
    coords = np.array([(p.get("x"), p.get("y")) for p in uses], dtype=float)
    np.testing.assert_allclose(coords, pixels(ax, xy), atol=1e-5, rtol=0)


def check_fit(field, info, fig, root, labels, result, groups):
    if info["reason"]:
        assert field not in result.encoded and labels[-1] == info["reason"] and not fig.axes
        return
    ordered = sorted(set.union(*groups.values()))
    assert result.encoded[field] == ordered, f"{field} fit members"
    model, matrix, xy = result.fits[FIELDS.index(field)]
    for key, value in info["parameters"].items():
        assert getattr(model, key) == value, (field, key)
    n = len(ordered)
    assert matrix.shape == (n, info["dimensions"]) and xy.shape == (n, 2) and np.isfinite(xy).all()
    assert f"{n:,} distinct sequences" in labels
    # Reconstruct each feature row independently, keeping memory bounded for full exports.
    for start in range(0, n, 1024):
        block = matrix[start:start+1024]
        expected = np.zeros_like(block)
        for i, seq in enumerate(ordered[start:start+1024]):
            codes = np.array(list(map(AA.index, seq)))
            if field == "epitope":
                expected[i, np.arange(9)*20 + codes] = 1
            else:
                expected[i] = np.bincount(codes[:-1]*20 + codes[1:], minlength=400) / (len(seq)-1)
        np.testing.assert_array_equal(block, expected, err_msg=f"{field} fit starting at {start}")
    shared = {seq for seq in ordered if sum(seq in g for g in groups.values()) > 1}
    overview = {s: g - shared for s, g in groups.items()}
    panels = {"overview": dict(overview, shared=shared)}
    for key, group in groups.items():
        panels[key] = {"background": set(ordered) - group, key: group}
    assert len({(ax.get_xlim(), ax.get_ylim()) for ax in fig.axes}) == 1
    for ax, (view, layers) in zip(fig.axes, panels.items(), strict=True):
        origin, x, y = pixels(ax, [(0, 0), (1, 0), (0, 1)])
        np.testing.assert_allclose(x[0] - origin[0], origin[1] - y[1], rtol=1e-12)
        title = (f"Overview  ·  {n:,} points" if view == "overview"
                 else f"{LABELS[view]}  ·  {ratio(len(groups[view]), n)}")
        assert title in labels
        layers = {k: g for k, g in layers.items() if g}
        assert [artist.get_label() for artist in ax.collections] == list(layers), f"{field} {view} layers"
        for artist, (key, members) in zip(ax.collections, layers.items(), strict=True):
            idx = [i for i, seq in enumerate(ordered) if seq in members]
            node = root.find(f".//{{*}}g[@id='{field.removesuffix('b')}_umap-{field}-{view}-{key}']")
            assert node is not None, (field, view, key)
            points(ax, artist, node, xy[idx])


def label_lengths(name, stats, root, fig, labels):
    assert "Frequency (%)" in labels and "CDR3β length (aa)" in labels
    assert "Positive" in labels and "Presumed negative" in labels
    lengths = np.arange(10, 21)
    first = fig.axes[0]
    assert first.get_ylim()[0] == 0
    assert 0 in first.get_yticks() and len(first.get_yticks()) >= 3
    identical = []
    for ax, (split, title) in zip(fig.axes, LABELS.items(), strict=True):
        assert ax.get_title(loc="left") == title
        assert ax.get_ylim() == first.get_ylim()
        np.testing.assert_array_equal(ax.get_yticks(), first.get_yticks())
        np.testing.assert_array_equal(ax.get_xticks(), lengths)
        positive, negative = ax.lines
        dots, = ax.collections
        for side in ("left", "bottom"):
            spine = ax.spines[side]
            assert spine.get_visible() and spine.get_linewidth() == .6
            assert spine.get_zorder() < positive.get_zorder()
        assert not any(ax.spines[side].get_visible() for side in ("right", "top"))
        assert not negative.get_clip_on() and not dots.get_clip_on()
        for line, key, style, color in [(positive, "positive", "-", "#12658b"),
                                         (negative, "presumed_negative", "--", "#ca5a29")]:
            hist = stats[split][key]
            n = hist["denominator"]
            assert ax.get_title(loc="right") == f"Rows per label  ·  {n:,}"
            assert ax.get_title(loc="right") in labels
            counts = [hist["counts"].get(str(k), 0) for k in lengths]
            assert sum(counts) == n
            xy = np.column_stack((lengths, np.array(counts) * 100 / n))
            np.testing.assert_allclose(line.get_xydata(), xy)
            assert line.get_linestyle() == style
            node = root.find(f".//{{*}}g[@id='{name}-{split}-{key}']")
            path = node.find("{*}path")
            assert color in path.get("style") and ("stroke-dasharray" in path.get("style")) == (style == "--")
            vertices = np.array(re.findall(r"[ML] ([\d.-]+) ([\d.-]+)", path.get("d")), float)
            np.testing.assert_allclose(vertices, pixels(ax, xy), atol=1e-5, rtol=0)
            if key == "positive":
                node = root.find(f".//{{*}}g[@id='{name}-{split}-dots']")
            marks = node.findall(".//{*}use")
            coords = [(m.get("x"), m.get("y")) for m in marks]
            np.testing.assert_allclose(np.array(coords, float), pixels(ax, xy), atol=1e-5, rtol=0)
            fill = color if key == "positive" else "#ffffff"
            assert all(f"fill: {fill}" in m.get("style") and color in m.get("style") for m in marks)
        assert negative.get_marker() == "o" and negative.get_markerfacecolor() == "white"
        assert dots.get_zorder() > negative.get_zorder()
        assert 0 < np.sqrt(dots.get_sizes()[0]) < negative.get_markersize() - negative.get_markeredgewidth()
        if stats[split]["positive"] == stats[split]["presumed_negative"]:
            identical.append(title)
            np.testing.assert_array_equal(dots.get_offsets(), negative.get_xydata())
    notes = [s for s in labels if "identical counts" in s]
    assert notes == (["Both labels have identical counts at every length  ·  " + ", ".join(identical)]
                     if identical else [])


def heatmap(name, s, root, fig):
    labels = []
    shades = []

    def cells(hist, keys, fractions=False):
        total = hist["denominator"]
        for k in keys:
            count = hist["counts"].get(str(k), 0)
            shades.append(count / total)
            if fractions:
                labels.append(ratio(count, total))
            else:
                labels.extend([num(count), f"{count / total:.2%}"])

    if name in ("nearest_distance", "sequence_overlap"):
        refs = s["sequence_overlap"]["references"]
        sources = LABELS.copy()
        sources.update({k: f"Ref {i}" for i, k in enumerate(refs, 1)})
        for f, title in zip(FIELDS, ("a   CDR3β", "b   Epitope")):
            if name == "sequence_overlap":
                matrix = s[name][f]["intersection"]
                labels.extend(list(sources.values()) * 2)
                peak = max(matrix[a][a] for a in sources)
                for a in sources:
                    for b in sources:
                        labels.append(num(matrix[a][b]))
                        shades.append(np.log1p(matrix[a][b]) / np.log1p(peak))
                labels.append(f"{title}   ·   0–{peak:,}")
            else:
                histograms = s[name][f]
                keys = sorted({k for group in histograms.values() for h in group.values() for k in h["counts"]}, key=int)
                labels.extend(keys)
                for q, targets in histograms.items():
                    for t, hist in targets.items():
                        labels.extend([f"{sources[q]} → {sources[t]}", num(hist["denominator"])])
                        cells(hist, keys)
    else:
        reuse = name == "donor_reuse"
        groups = [g["distribution"] if reuse else g for g in s[name].values()]
        keys = sorted({int(k) for g in groups for k in g["counts"]})
        for k in keys:
            labels.append((f"{k:,} use" + ("s" if k != 1 else "")) if reuse else f"Tier {k}")
        for hist in groups:
            cells(hist, keys, True)
    if shades:
        # Check the actual SVG fills in cell order, including the two independent log scales.
        paths = [p for p in root.findall(".//{*}path") if p.get("clip-path")]
        cells = [t for ax in fig.axes for t in ax.texts if t.get_gid()]
        for path, share, cell in zip(paths, shades, cells, strict=True):
            points = np.array(re.findall(r"[ML] ([\d.-]+) ([\d.-]+)", path.get("d")), float)
            centre = pixels(cell.axes, [cell.get_position()])[0]
            np.testing.assert_allclose(points[[0, 2]].mean(axis=0), centre, atol=1e-5, rtol=0)
            rgb = re.search(r"fill: (#[0-9a-f]+)", path.get("style"))[1]
            expected = [np.interp(share, [0, .5, 1], channel)
                        for channel in zip((242, 246, 248), (129, 190, 208), (21, 82, 115))]
            np.testing.assert_allclose(np.array(to_rgb(rgb)) * 255, expected, atol=1.5)
    return labels


def build_chart(name, fig, root, labels, s, result, groups):
    if name.endswith("_umap"):
        f = "cdr3b" if name == "cdr3_umap" else "epitope"
        assert len(result.fits) == len(result.encoded) == sum(bool(v["fitted"]) for v in s["umap"].values())
        check_fit(f, s["umap"][f], fig, root, labels, result, groups[f])
    elif name == "split_summary":
        totals, shares, values = [], [], []
        ax, = fig.axes
        assert ax.get_xlim() == (0, 1)
        total = s[name]["total_positives"]
        for i, (key, g) in enumerate(s[name]["splits"].items()):
            totals.extend([LABELS[key], *(num(g[k]) for k in ("positives", "presumed_negatives", "rows",
                                                               "distinct_cdr3b", "distinct_epitopes", "distinct_hla"))])
            actual = g["positives"] / total
            target = g["target_share"]
            shares.extend([LABELS[key], num(g["positives"]), f"{actual:.2%}", f"{target:.2%}"])
            values.extend([1, actual])
            path = root.find(f".//{{*}}g[@id='split_summary-LineCollection_{i + 1}']/{{*}}path")
            assert path is not None
            mark = np.array(re.findall(r"[ML] ([\d.-]+) ([\d.-]+)", path.get("d")), float)
            # The vertical target must cross the centre of this split's bar.
            x, y = pixels(ax, [(target, i)])[0]
            np.testing.assert_allclose(mark[:, 0], x, atol=1e-5, rtol=0)
            assert mark[:, 1].min() < y < mark[:, 1].max()
        bars(root, ax, values, True)
        match_labels(labels[:len(shares)], shares)
        assert labels[len(shares) + 2:len(shares) + 5] == ["Positives", "Actual", "Target"]
        assert f"{total:,} positives" in labels[len(shares) + 1]
        assert f"Exported rows  ·  {sum(g['rows'] for g in s[name]['splits'].values()):,}" in labels
        match_labels(labels[-len(totals):], totals)
    elif name == "epitope_abundance":
        ax, = fig.axes
        assert ax.get_xscale() == ax.get_yscale() == "log"
        assert "Epitope rank within split (log scale)" in labels
        assert "Positive triplets per epitope (log scale)" in labels
        metrics = ["Top 1 / positives", "Top 10 / positives", "Singletons / epitopes"]
        assert len(ax.lines) == 3
        for line, (key, group), style, color in zip(
            ax.lines, s[name].items(), ["-", "--", ":"], ["#4477aa", "#228b83", "#aa6699"], strict=True
        ):
            metrics.extend([LABELS[key], *(metric(group[k]) for k in ("top_1", "top_10", "singletons"))])
            # The positive pairs have already been matched to the CSVs, including HLA.
            counts = Counter(e for split, _, e, _, _ in result.pairs if split == key)
            values = sorted(counts.values(), reverse=True)
            ranks = np.arange(1, group["distinct_epitopes"] + 1)
            assert sum(values) == group["positives"]
            np.testing.assert_array_equal(line.get_xdata(), ranks)
            np.testing.assert_array_equal(line.get_ydata(), values)
            assert line.get_drawstyle() == "steps-post" and line.get_linestyle() == style
            node = root.find(f".//{{*}}g[@id='{name}-{key}']")
            path = node.find("{*}path")
            assert color in path.get("style")
            vertices = np.array(re.findall(r"[ML] ([\d.-]+) ([\d.-]+)", path.get("d")), float)
            steps = np.column_stack((np.repeat(ranks, 2)[1:], np.repeat(values, 2)[:-1]))
            np.testing.assert_allclose(vertices, pixels(ax, steps), atol=1e-5, rtol=0)
            ends = steps[[0, -1]] if len(ranks) > 1 else steps
            marks = [(p.get("x"), p.get("y")) for p in node.findall(".//{*}use")]
            np.testing.assert_allclose(np.array(marks, float), pixels(ax, ends), atol=1e-5, rtol=0)
            assert all(ax.bbox.contains(*ax.transData.transform(point)) for point in ends)
        match_labels(labels[-len(metrics):], metrics)
    elif name == "positive_negative_cdr3_length":
        label_lengths(name, s[name], root, fig, labels)
    else:
        expected = heatmap(name, s, root, fig)
        match_labels(labels[:len(expected)], expected)
        scale = "log(1 + count)" if name == "sequence_overlap" else "0–100%"
        assert scale in labels[len(expected) + 1]
        rest = labels[len(expected)+2:]
        if name.startswith("donor"):
            tail = []
            for key, group in s[name].items():
                tail.append(LABELS[key])
                if name == "donor_reuse":
                    tail.extend([num(group["max_uses"]), metric(group["positive_overlap"])])
            match_labels(rest[:len(tail)], tail)
            if name == "donor_reuse":
                assert rest[len(tail):] == ["Maximum uses", "Also positive in split"]
        if name in ("nearest_distance", "sequence_overlap"):
            if name == "nearest_distance":
                for title in ("a   CDR3β", "b   Epitope"):
                    assert title in rest
                for label in ("Query → Target", "n", "Minimum edits"):
                    assert rest.count(label) == 2
            for i, ref in enumerate(s["files"][1:], 1):
                assert f"Ref {i} · {ref['filename']}" in "".join(rest)
