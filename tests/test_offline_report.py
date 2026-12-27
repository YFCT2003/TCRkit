"""The portable HTML, standalone figures and machine-readable report agree."""
import base64
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

import pytest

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


@pytest.mark.parametrize("mode", ["inspect", "build"])
def test_portable_report(tmp_path, mode):
    building = mode == "build"
    args = write_case(tmp_path / "private-inputs", "two" if building else "zero")
    name = "O'Brien & $x$.csv"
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
    assert main([*args, "--out", str(out)]) == 0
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
    for name, svg in zip(downloads, embedded, strict=True):
        assert svg == figures[name]
        check_svg(svg, ids)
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
