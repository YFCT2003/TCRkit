"""The portable HTML, standalone figures and machine-readable report agree."""
import base64
import json
import random
import re
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

import matplotlib as mpl
import numpy as np
import pytest

from acceptance.display import SECTIONS
from baseline_cases import write_case
from tcrkit.cli import main


class Page(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.elements = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))

    def tags(self, name):
        return [attrs for tag, attrs in self.elements if tag == name]


def check_svg(svg, ids):
    root = ElementTree.fromstring(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    width, height = (float(root.get(k).removesuffix("pt")) for k in ("width", "height"))
    assert 180 <= width * 25.4 / 72 <= 183.01 and 0 < height < float("inf")
    assert list(map(float, root.get("viewBox").split())) == pytest.approx([0, 0, width, height])
    texts = root.findall(".//{*}text")
    assert any(t.text for t in texts)
    sizes = set()
    for t in texts:
        style = t.get("style")
        assert 0 <= style.find("Arial") < style.find("DejaVu Sans")
        # Matplotlib's SVG viewBox is in points at the exported physical size.
        size = re.search(r"([\d.]+)px\b", style)
        assert size and 6.5 <= float(size[1]) <= 11, (t.text, style)
        sizes.add(float(size[1]))
    assert {8, 11} <= sizes
    local, links = [], set()
    for element in root.iter():
        if "id" in element.attrib:
            local.append(element.get("id"))
        for key, value in element.items():
            if key.split("}")[-1] == "href":
                assert value.startswith("#")
                links.add(value[1:])
            for ref in re.findall(r"url\((.*?)\)", value):
                assert ref.startswith("#")
                links.add(ref[1:])
    assert local and len(local) == len(set(local))
    assert links.issubset(local)
    assert ids.isdisjoint(local)
    ids.update(local)
    return root


def check_split_colors(figures):
    summary = figures["split_summary.svg"]
    bars = [p for p in summary.findall(".//{*}path") if p.get("clip-path") and "fill: #" in p.get("style", "")]
    umap = figures["cdr3_umap.svg"]
    markers = set()
    for i, (key, label, color) in enumerate([
        ("train", "Train", "#4477aa"),
        ("internal_test", "Internal", "#228b83"),
        ("external_test", "External", "#aa6699"),
    ]):
        assert color in bars[2*i + 1].get("style")
        for name in ("split_summary", "epitope_abundance", "sequence_overlap",
                     "donor_distribution", "donor_reuse", "positive_negative_cdr3_length"):
            labels = [t for t in figures[name + ".svg"].findall(".//{*}text") if t.text == label]
            assert labels and all(color in t.get("style") for t in labels)
        layer = umap.find(f".//{{*}}g[@id='cdr3_umap-cdr3b-{key}-{key}']")
        point = layer.find(".//{*}use")
        assert color in point.get("style")
        marker_id = point.get("{http://www.w3.org/1999/xlink}href")[1:]
        path = umap.find(f".//{{*}}path[@id='{marker_id}']").get("d")
        markers.add(re.sub(r"[^A-Za-z]", "", path))
    assert len(markers) == 3


@pytest.mark.parametrize("mode", ["inspect", "build"])
def test_portable_report(tmp_path, mode):
    building = mode == "build"
    args = write_case(tmp_path / "private-inputs", "two" if building else "zero")
    name = "O'Brien & $x$" + "long" * 24 + ".csv"
    column = "<script>unsafe()</script> & 'header'"
    source = Path(args[1])
    user = source.with_name(name)
    user.write_text(source.read_text(encoding="utf-8").replace("cdr3b", column), encoding="utf-8")
    args[1], args[3] = str(user), column
    if building:
        ref = args.index("--ref") + 1
        args[ref] = str(Path(args[ref]).rename(Path(args[ref]).with_name(name)))
        args.append("--report")
    else:
        args = ["inspect", *args[1:args.index("--ref")]]
    out = tmp_path / "result"
    with mpl.rc_context({"font.family": "serif", "font.size": 17, "svg.fonttype": "path"}):
        before = mpl.rcParams.copy()
        py_state, np_state = random.getstate(), np.random.get_state()
        assert main([*args, "--out", str(out)]) == 0
        assert mpl.rcParams.copy() == before
        assert random.getstate() == py_state
        np.testing.assert_equal(np.random.get_state(), np_state)
    report = out / "report" if building else out
    html = (report / "report.html").read_text(encoding="utf-8")
    page = Page(html)
    stats = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    assert stats["mode"] == mode and stats["version"] and stats["hla_release"]
    assert stats["files"][0]["filename"] == name
    assert stats["files"][0]["columns"]["cdr3b"] == column
    assert stats["cdr3_length"]["task_range"] == [10, 20]
    assert stats["epitope_length"]["task_length"] == 9
    assert "O&#39;Brien &amp;" in html and "&lt;script&gt;unsafe" in html
    assert column not in html
    if building:
        assert stats["seed"] == 42 and stats["checks"] == "passed"
        assert stats["min_cdr3_distance"] == stats["min_epitope_distance"] == 2
        assert stats["umap"]["epitope"]["reason"] in html
        assert stats["umap"]["cdr3b"]["fitted"] > 0
    else:
        assert stats["seed"] is None and stats["checks"] == "not_run"
        assert not stats["cleaning"]["positive_triplets"] and "No eligible positives" in html
    ids = [a["id"] for _, a in page.elements if "id" in a]
    assert len(ids) == len(set(ids))
    assert len(page.tags("thead")) == len(page.tags("table"))
    keys = list(SECTIONS)[:13 if building else 4]
    assert [section["id"] for section in page.tags("section")] == keys
    nav = html.split("<nav ")[1].split("</nav>")[0]
    links = re.findall(r'<a href="#(\w+)"><span>(\d+)</span>([^<]+)</a>', nav)
    assert [(key, n) for key, n, _ in links] == [(key, f"{i:02}") for i, key in enumerate(keys, 1)]
    for key, number, title in links:
        section = html.split(f'<section id="{key}">')[1].split("</section>")[0]
        assert f"<span>{number}</span>{title}</h" in section
    parts = ["Part I · Input Data Quality", "Part II · Dataset Composition and Isolation",
             "Part III · Negative Sampling Analysis", "Part IV · UMAP Visualization"] if building else []
    assert re.findall(r'<div class="partlink">([^<]+)</div>', nav) == parts
    assert re.findall(r'<div class="part"><h2>([^<]+)</h2><p>[^<]+</p>', html) == parts
    for title, first in zip(parts, ("cdr3", "splits", "donors", "cdr3_umap")):
        assert nav.split(title)[1].split('href="#')[1].startswith(first + '"')
        assert html.split(f"<h2>{title}</h2>")[1].split('<section id="')[1].startswith(first + '"')
    assert ("Part I ·" in html) == building
    assert ("Total exported samples" in html) == building
    assert "Phase 2" not in html and "prototype" not in html
    ids = set(ids)
    for _, attrs in page.elements:
        if "src" in attrs:
            assert attrs["src"].startswith("data:image/svg+xml;base64,")
        if "href" in attrs:
            assert attrs["href"].startswith("#") and attrs["href"][1:] in ids
    figures = {path.name: path.read_bytes() for path in (report / "figures").iterdir()}
    assert len(page.tags("img")) == len(figures) == (13 if building else 4)
    embedded = [base64.b64decode(a["src"].split(",")[1], validate=True) for a in page.tags("img")]
    downloads = [a["download"] for a in page.tags("a") if "download" in a]
    assert set(downloads) == figures.keys()
    roots = {}
    for name, svg in zip(downloads, embedded, strict=True):
        assert svg == figures[name]
        roots[name] = check_svg(svg, ids)
    if building:
        check_split_colors(roots)
    # The report layout keeps the original Ticket 02 aspect ratio and title hierarchy.
    for name in ("cdr3_length.svg", "epitope_length.svg"):
        view = list(map(float, roots[name].get("viewBox").split()))
        assert view[3] / view[2] == pytest.approx(3.6 / 9)
    artifacts = [html.encode(), json.dumps(stats, ensure_ascii=False).encode(), *figures.values()]
    for private in ("private-inputs", "CASSAAAAAAAAF", "CASSYYYYYYYYF", "NLVPMVATV",
                    "GILGFVFTL", "CASSLGEQYF", "KLGGALQAKK", str(tmp_path)):
        assert all(private.encode() not in data for data in artifacts)
    assert len(page.tags("script")) == 1 and page.tags("style") and page.tags("details")
    assert "window.print()" in html and "@media print" in html
    assert {a["data-split"] for _, a in page.elements if "data-split" in a} == (
        {"train", "internal_test", "external_test"} if building else set())


@pytest.mark.parametrize("mode", ["build", "inspect"])
def test_report_help(mode, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([mode, "--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    for term in ("[report]", "report.html", "summary.json", "figures/", "tcrkit " + mode):
        assert term in help_text
