"""Input-only CLI, including the numbers actually displayed offline."""
import base64
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from xml.etree import ElementTree

import pytest

from tcrkit import pipeline
from tcrkit.cli import main

HEADER = "CDR3,pep,mhc,y,chain,host\n"
GOOD = "ASSLGQET,GILGFVFTL,A0201,1,TRB,human\n"
OPTIONS = ["--cdr3b", "CDR3", "--epitope", "pep", "--hla", "mhc", "--label", "y",
           "--chain", "chain"]
FIGURES = ["cdr3_length", "epitope_length", "hla_distribution", "cleaning_flow"]


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "user.csv"
    path.write_text(HEADER + GOOD, encoding="utf-8")
    return path


def read_report(directory):
    assert {f.relative_to(directory).as_posix() for f in directory.rglob("*") if f.is_file()} == {
        "report.html", "summary.json", *(f"figures/{name}.svg" for name in FIGURES)}
    page = (directory / "report.html").read_text(encoding="utf-8")
    stats = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    assert stats["mode"] == "inspect" and stats["checks"] == "not_run"
    assert "No reference" in page and "Leakage checks were not run" in page
    assert "checks passed" not in page.lower()
    assert not re.search(r'(?:src|href)="(?!#|data:)', page)
    embedded = re.findall(r'data:image/svg\+xml;base64,([^"]+)', page)
    assert len(embedded) == 4
    figures = {}
    for name, data in zip(FIGURES, embedded, strict=True):
        svg = (directory / "figures" / f"{name}.svg").read_bytes()
        assert base64.b64decode(data) == svg
        root = ElementTree.fromstring(svg)
        figures[name] = [node.text for node in root.findall(".//{*}text")]
    return stats, page, figures


def test_offline_report_cli_values_and_privacy(user):
    user.write_text(HEADER + GOOD + "CASSLGQETF,GILGFVFTL,A0201,1,TRB,\n"
                    "CASSWWWWWWF,AAAA,,1,TRB,human\nXXX,XX,B0702,0,TRB,mouse\n",
                    encoding="utf-8")
    before = user.read_bytes()
    result = subprocess.run(
        [sys.executable, "-m", "tcrkit.cli", "inspect", str(user), *OPTIONS, "--species", "host"],
        capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"})
    assert result.returncode == 0, result.stderr
    assert user.read_bytes() == before
    stats, page, figures = read_report(Path("inspect"))
    config = Path(__file__).resolve().parents[1] / "pyproject.toml"
    assert stats["version"] == tomllib.loads(config.read_text(encoding="utf-8"))["project"]["version"]
    assert stats["files"][0]["columns"]["species"] == "host"
    assert stats["cdr3_length"]["valid_input"]["counts"] == {"10": 1, "11": 1}
    assert stats["cdr3_length"]["eligible_positives"]["counts"] == {"10": 1, "11": 0}
    assert "Human input rows with valid CDR3β (n = 2)" in figures["cdr3_length"]
    assert "Eligible positive triplets (n = 1)" in figures["cdr3_length"]
    assert "3 / 3 (100.00%)" in page
    assert stats["epitope_length"]["counts"] == {"4": 1, "9": 2}
    assert stats["hla"]["loci"]["counts"] == {"A": 2, "B": 1, "C": 0}
    flow = stats["cleaning"]
    assert (flow["positive_triplets"], flow["donor_rows"], flow["distinct_donors"]) == (1, 2, 2)
    for name, value in zip(FIGURES[1:], ["2 / 3 (66.67%)",
                                     "3 / 4 (75.00%)", "1 / 4 (25.00%)"], strict=True):
        assert any(value in text for text in figures[name])
        assert value in page
    assert "HLA-A*02:01" in figures["hla_distribution"]
    assert "66.67%" in figures["hla_distribution"]
    assert "Duplicate triplet" in figures["cleaning_flow"]
    for term in ("cdr3_unresolved_residue", "epitope_nonstandard_residue", "hla_missing",
                 "leading C", "Missing species", "All hits", "Distinct donors"):
        assert term in page
    for private in ("GILGFVFTL", "ASSLGQET", user.parent.name):
        assert private not in page + json.dumps(stats)


@pytest.mark.parametrize("row, mapped, inputs, positives", [
    (GOOD.replace("human", " "), True, 0, 1),
    (GOOD.replace(",1,", ",0,"), True, 1, 0),
    (GOOD.replace("human", "mouse"), True, 0, 0),
    (GOOD.replace("human", "mouse"), False, 1, 1),
])
def test_length_comparison_empty_groups_and_species(user, row, mapped, inputs, positives):
    user.write_text(HEADER + row, encoding="utf-8")
    species = ["--species", "host"] if mapped else []
    assert main(["inspect", str(user), *OPTIONS, *species]) == 0
    stats, page, figures = read_report(Path("inspect"))
    c = stats["cdr3_length"]
    assert c["valid_input"]["denominator"] == inputs
    assert c["eligible_positives"]["denominator"] == positives
    section = page.split('<section id="cdr3">')[1].split("</section>")[0]
    labels = figures["cdr3_length"]
    assert ("Human input rows" if mapped else "Valid input rows") in section
    assert ("Eligible triplets whose retained record lacks species information" in section) == (mapped and positives > 0)
    if inputs or positives:
        assert "Share within group (%)" in labels and "10" in labels
        assert section.count("No available data") == (inputs + positives == 1)
        assert "1 / 1 (100.00%)" in section
        for key, total in [("valid_input", inputs), ("eligible_positives", positives)]:
            assert c[key]["fractions"]["10"] == (1 if total else None)
    else:
        assert "No available data" in labels and "No available data" in section
        assert "Share within group (%)" not in labels


@pytest.mark.parametrize("blank_first", [True, False])
def test_missing_species_describes_retained_row(user, blank_first):
    blank = GOOD.replace("human", "")
    user.write_text(HEADER + (blank + GOOD if blank_first else GOOD + blank), encoding="utf-8")
    assert main(["inspect", str(user), *OPTIONS, "--species", "host"]) == 0
    stats, page, _ = read_report(Path("inspect"))
    c = stats["cdr3_length"]
    assert c["valid_input"]["denominator"] == c["eligible_positives"]["denominator"] == 1
    assert c["valid_missing_species"] == 1
    assert c["eligible_missing_species"] == int(blank_first)
    assert ("Eligible triplets whose retained record lacks species information · 1" in page) == blank_first


@pytest.mark.parametrize("row, expected, donors", [
    (GOOD, 1, 1),  # impossible to split
    (GOOD.replace(",1,", ",0,"), 0, 0),
    (GOOD.replace("GILGFVFTL", "AAAA"), 0, 1),
    (GOOD.replace("A0201", ""), 0, 1),
    ("XXX,XX,,1,TRB,human\n", 0, 0),
])
def test_inspect_without_build_or_umap(user, row, expected, donors, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("inspect must not run a build stage")

    for name in ("plan_csv_split", "sample_csv_negatives", "check_csvs", "resolve_sequences"):
        monkeypatch.setattr(pipeline, name, forbidden)
    monkeypatch.setitem(sys.modules, "umap", None)
    user.write_text(HEADER + row, encoding="utf-8")
    assert main(["inspect", str(user), *OPTIONS, "--out", "nested/result"]) == 0
    stats, page, figures = read_report(Path("nested/result"))
    assert stats["cleaning"]["positive_triplets"] == expected
    assert stats["cleaning"]["distinct_donors"] == donors
    assert "Species was not mapped" in page
    assert ("No eligible positives" in page) == (expected == 0)
    if expected == 0:
        first = next(step for step in stats["cleaning"]["steps"] if not step["remaining"])
        target = "exclude-" + first["step"]
        assert f'href="#{target}"' in page and page.count(f'id="{target}"') == 1
    if row.startswith("XXX"):
        assert "No available data" in page
        for name in FIGURES[:3]:
            assert "No available data" in figures[name]
    assert not Path("inspect").exists()


def test_reference_changes_inspected_eligibility(user, capsys):
    assert main(["inspect", str(user), *OPTIONS]) == 0
    stats, _, _ = read_report(Path("inspect"))
    assert stats["cleaning"]["positive_triplets"] == 1
    Path("ref.csv").write_text("r,e,y\nCASSLGQETF,AAAA,1\n", encoding="utf-8")
    assert main(["build", str(user), *OPTIONS, "--ref", "ref.csv", "--cdr3b", "r",
                 "--epitope", "e", "--label", "y"]) == 2
    assert "positives=0" in capsys.readouterr().out


def test_column_names_are_escaped_in_offline_html(user):
    user.write_text(HEADER.replace("host", "<script>alert(1)</script>") + GOOD, encoding="utf-8")
    assert main(["inspect", str(user), *OPTIONS, "--species", "<script>alert(1)</script>"]) == 0
    stats, page, _ = read_report(Path("inspect"))
    assert stats["files"][0]["columns"]["species"] == "<script>alert(1)</script>"
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_build_does_not_load_report_dependencies(user):
    # Start a fresh interpreter so earlier rendering tests cannot mask eager imports.
    program = """
import sys
from tcrkit.cli import main
assert main(sys.argv[1:]) == 2
assert not {'matplotlib', 'jinja2', 'umap'}.intersection(sys.modules)
"""
    run = subprocess.run([sys.executable, "-c", program, "build", str(user), *OPTIONS,
                          "--ref", str(user), *OPTIONS], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("data, reason", [
    ("", "Header"),
    (HEADER, "no data rows"),
    (HEADER.replace("mhc", "wrong") + GOOD, "--hla"),
    (HEADER + GOOD.replace(",1,", ",yes,"), "unknown Label"),
    (HEADER + GOOD.replace("TRB", "TRA"), "beta chain"),
])
def test_input_errors(user, data, reason, capsys):
    user.write_text(data, encoding="utf-8")
    before = user.read_bytes()
    assert main(["inspect", str(user), *OPTIONS]) == 4
    error = capsys.readouterr().err
    assert "inspect" in error and str(user) in error and reason in error
    assert list(user.parent.iterdir()) == [user] and user.read_bytes() == before


def test_reference_argument_is_build_only(user, capsys):
    for args in (["inspect", str(user), *OPTIONS, "--ref", "other.csv"],
                 ["build", str(user), *OPTIONS]):
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 4 and "--ref" in capsys.readouterr().err
    assert list(user.parent.iterdir()) == [user]


@pytest.mark.parametrize("package", ["matplotlib", "jinja2"])
def test_optional_dependencies(user, monkeypatch, capsys, package):
    monkeypatch.setitem(sys.modules, package, None)
    assert main(["inspect", str(user), *OPTIONS]) == 4
    message = capsys.readouterr().err.lower()
    assert package in message and "pip install" in message
    assert list(user.parent.iterdir()) == [user]


def test_no_partial_or_overwritten_report(user, monkeypatch, capsys):
    original = Path.write_text
    before = user.read_bytes()

    def fail_last(path, *args, **kwargs):
        if path.name == "report.html":
            assert len(list((path.parent / "figures").glob("*.svg"))) == 4
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_last)
    assert main(["inspect", str(user), *OPTIONS]) == 3
    assert "disk full" in capsys.readouterr().err
    assert list(user.parent.iterdir()) == [user] and user.read_bytes() == before
    Path("inspect").mkdir()
    sentinel = Path("inspect/existing")
    sentinel.write_bytes(b"original")
    assert main(["inspect", str(user), *OPTIONS]) == 4
    assert "already exists" in capsys.readouterr().err
    assert list(Path("inspect").iterdir()) == [sentinel] and sentinel.read_bytes() == b"original"
