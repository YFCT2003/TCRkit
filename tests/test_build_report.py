"""Check the optional build report against exported rows and the v0.2.0 baseline."""
import base64
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import pytest

from acceptance import run, verify_build
from baseline_cases import write_case
from tcrkit import pipeline
from tcrkit.checks import CheckError
from tcrkit.cli import main
from tcrkit.reporting import figures, report, splits

TARGETS = {"train": .8, "internal_test": .1, "external_test": .1}
CSVS = {f"{name}.csv" for name in TARGETS}
FIGURES = ["cdr3_length", "epitope_length", "hla_distribution", "cleaning_flow",
           "split_summary", "epitope_abundance", "sequence_overlap", "nearest_distance",
           "donor_distribution", "donor_reuse", "positive_negative_cdr3_length",
           "cdr3_umap", "epitope_umap"]
# SHA-256 of the original synthetic exports in split order, independent of local files.
BASELINE = {
    "many": (
        "9646bf6696495e44c389e8cda0b525212930391584b55f43c78b51e2a9b8fc56",
        "182ad48ec657a6a2f62de189fce85bf18f1a2c124dbcd875fdb283e056c9df3d",
        "e5eb3fca835f17b286de02a6eaa2d58e703719ccf06a0159cb1d8ac55909722b"),
    "two": (
        "6ba26110f7dfad4cf046bb63a3b9c8566d73c4c8544ce091922be3111cd14882",
        "8f0a140105e55816bfb9be1c5b6e4af5d604b54e2933d73905b4decdbcfd1a7c",
        "822feb9e24302d5f8c2b1b67be5fc1ca8203a91ab20addd9a3d72ffabbb9b62f"),
}


def read_report(out):
    directory = out / "report"
    assert {p.name for p in directory.iterdir()} == {"report.html", "summary.json", "figures"}
    assert {p.name for p in (directory / "figures").iterdir()} == {f"{n}.svg" for n in FIGURES}
    stats = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    page = (directory / "report.html").read_text(encoding="utf-8")
    assert stats["mode"] == "build" and stats["seed"] == 42 and stats["checks"] == "passed"
    assert "Independent checks passed" in page and "User input only" not in page
    assert "No reference evidence" not in page and "were not run" not in page
    assert not re.search(r'(?:src|href)="(?!#|data:)', page)
    images = re.findall(r'data:image/svg\+xml;base64,([^"]+)', page)
    labels = {}
    for name, data in zip(FIGURES, images, strict=True):
        svg = (directory / "figures" / f"{name}.svg").read_bytes()
        assert base64.b64decode(data) == svg
        labels[name] = [t.text for t in ElementTree.fromstring(svg).findall(".//{*}text")]
    for private in ("GILGFVFTL", "CASSAAAAAAAAF", out.parent.name):
        assert private not in page + json.dumps(stats) + str(labels)
    return stats, page, labels


def assert_statistics(out):
    stats, page, labels = read_report(out)
    rows = {}
    for split in TARGETS:
        with (out / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            rows[split] = list(csv.DictReader(stream))
    total = sum(r["Label"] == "1" for group in rows.values() for r in group)
    exported = sum(map(len, rows.values()))
    assert f'Total exported samples<strong>{exported:,}</strong>' in page
    assert f"Exported rows  ·  {exported:,}" in labels["split_summary"]
    assert stats["cleaning"]["steps"][-1]["remaining"] == total
    assert stats["cleaning"]["positive_triplets"] == stats["split_summary"]["total_positives"] == total
    # Logarithmic ticks still represent whole ranks and triplet counts.
    assert not any(re.fullmatch(r"\d+\.\d+", text or "") for text in labels["epitope_abundance"])
    for split, group in rows.items():
        counts = Counter(r["Epitope"] for r in group if r["Label"] == "1")
        n = counts.total()
        k = len(counts)
        summary = stats["split_summary"]["splits"][split]
        assert summary["positives"] == n
        assert summary["presumed_negatives"] == sum(r["Label"] == "0" for r in group)
        assert summary["rows"] == len(group)
        for column, key in (("CDR3B", "distinct_cdr3b"), ("Epitope", "distinct_epitopes"),
                            ("HLA", "distinct_hla")):
            assert summary[key] == len({r[column] for r in group})
        assert summary["positive_share"] == n / total and summary["target_share"] == TARGETS[split]
        share = f"{n:,} / {total:,} ({n / total:.2%})"
        assert f"{n / total:.2%}" in labels["split_summary"] and share in page
        assert f"{TARGETS[split]:.2%}" in labels["split_summary"]
        for key in ("positives", "presumed_negatives", "rows", "distinct_cdr3b",
                    "distinct_epitopes", "distinct_hla"):
            assert f"{summary[key]:,}" in labels["split_summary"]
        abundance = stats["epitope_abundance"][split]
        assert abundance["positives"] == n and abundance["distinct_epitopes"] == k
        hist = Counter(counts.values())
        assert list(abundance["distribution"].items()) == [(str(i), hist[i]) for i in sorted(hist)]
        for size, count in hist.items():
            assert f"<td>{size:,}</td><td>{count:,} / {k:,} ({count / k:.2%})</td>" in page
        ranked = sorted(counts.values(), reverse=True)
        for key, value, denominator in (("top_1", ranked[0], n), ("top_10", sum(ranked[:10]), n),
                                        ("singletons", hist[1], k)):
            assert abundance[key] == {"count": value, "denominator": denominator,
                                      "fraction": value / denominator}
            text = f"{value:,} / {denominator:,} ({value / denominator:.2%})"
            assert text in labels["epitope_abundance"] and text in page
    return stats, page


@pytest.mark.parametrize("case", ["many", "two"])
def test_report_switch_and_checked_statistics(tmp_path, case):
    args = write_case(tmp_path / "inputs", case)
    plain, out = tmp_path / "plain", tmp_path / "with report"
    program = """
import sys
from tcrkit.cli import main
assert main(sys.argv[1:]) == 0
assert not {'matplotlib', 'jinja2', 'umap', 'tcrkit.reporting'}.intersection(sys.modules)
"""
    run = subprocess.run([sys.executable, "-c", program, *args, "--out", str(plain)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert main([*args, "--out", str(out), "--report"]) == 0
    assert {p.name for p in plain.iterdir()} == CSVS
    assert {p.name for p in out.iterdir()} == CSVS | {"report"}
    for name, digest in zip(TARGETS, BASELINE[case], strict=True):
        data = (plain / f"{name}.csv").read_bytes()
        assert data == (out / f"{name}.csv").read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
    stats, page = assert_statistics(out)
    assert stats["epitope_abundance"]["external_test"]["singletons"]["count"] > 0
    assert "A single positive limits per-epitope evaluation." in page
    for field in ("cdr3b", "epitope"):
        projection = stats["umap"][field]
        n = projection["union_size"]
        assert projection["version"] in page and projection["minimum_size"] == 3
        if case == "two" and field == "epitope":
            assert n == 2 and projection["parameters"]["n_neighbors"] is None
            assert projection["fitted"] == projection["overview_points"] == 0
            reason = projection["reason"]
            assert "at least 3" in reason and reason in page
            assert reason in (out / "report/figures/epitope_umap.svg").read_text(encoding="utf-8")
        else:
            assert n == projection["fitted"] == projection["overview_points"] > 0
            assert projection["reason"] is None
    _, first, second = stats["files"]
    assert first["filename"] == second["filename"] == "train.csv"
    assert first["columns"] == {"cdr3b": "CDR3_beta", "epitope": "MT_pep"}
    assert second["columns"] == {"cdr3b": "TRB_CDR3", "epitope": "Epitope", "label": "binding"}
    assert "Reference 1" in page and "Reference 2" in page
    if case == "many":
        # Both internal positives share a peptide across two different alleles.
        assert stats["split_summary"]["splits"]["internal_test"]["distinct_hla"] == 2
        assert stats["epitope_abundance"]["internal_test"]["distribution"] == {"2": 1}
        assert stats["epitope_abundance"]["train"]["top_10"]["count"] == 10


def test_no_singleton_warning_when_external_epitopes_have_multiple_positives(tmp_path):
    args = write_case(tmp_path / "inputs", "two")
    with Path(args[1]).open("a", encoding="utf-8") as stream:
        stream.write("CASSWWWWWWWWF,NLVPMVATV,A*01:01,1\n")
    out = tmp_path / "out"
    assert main([*args, "--out", str(out), "--report"]) == 0
    stats, page = assert_statistics(out)
    assert stats["epitope_abundance"]["external_test"]["distribution"] == {"2": 1}
    assert "External singletons · <b>0 / 1 (0.00%)</b>" in page
    assert "per-epitope evaluation" not in page


def test_abundance_preserves_long_ties_and_visible_ticks():
    # Even when all minima exceed one, the log axis needs a visible reference.
    stats = {key: splits._abundance(Counter({str(i): n for i in range(80)}))
             for key, n in zip(TARGETS, (6, 7, 8))}
    fig = figures._abundance(stats)
    ax, = fig.axes
    low, high = ax.get_ylim()
    assert any(low <= tick <= high for tick in ax.get_yticks())
    svg = BytesIO()
    fig.savefig(svg, format="svg")
    root = ElementTree.fromstring(svg.getvalue())
    for key in TARGETS:
        path = root.find(f".//{{*}}g[@id='{key}']/{{*}}path")
        assert path.get("d").count("L ") == 2 * (80 - 1)


def test_short_external_bar_retains_its_true_share(tmp_path):
    args = write_case(tmp_path / "inputs", "two")
    # Only the singleton peptide can go to external testing. Additional
    # positives share the training peptide across nine verified alleles.
    with Path(args[1]).open("a", encoding="utf-8") as stream:
        for aa in "DEFGHIKLMNPQRSTVW":
            for hla in "A0101 A0201 A0301 A1101 A2402 A3201 B0702 B0801 C0702".split():
                stream.write(f"CASS{aa * 8}F,GILGFVFTL,{hla},1\n")
        # Each receptor group carries its own donor-only neighbour.
        for aa in "ACDEFGHIKLMNPQRSTVWY":
            stream.write(f"CASR{aa * 8}F,KLGGALQAKK,,1\n")
    plain = run(args, tmp_path / "plain")
    result = run([*args, "--report"], tmp_path / "reported")
    summary = verify_build(args, plain, result)["split_summary"]
    external = summary["splits"]["external_test"]
    assert external["positive_share"] == 1 / 156 and external["target_share"] == .1
    assert "1 / 156 (0.64%)" in (result.out / "report/report.html").read_text(encoding="utf-8")


def test_reference_evidence_and_publish_order(tmp_path, monkeypatch):
    args = write_case(tmp_path / "inputs", "many")
    with (tmp_path / "inputs/b/train.csv").open("a", encoding="utf-8") as stream:
        stream.write("CASSVVVVVVVVF,SLYNTVATL,1\n")
    out = tmp_path / "result"
    events = []
    check, write, rename = pipeline.check_csvs, report.write_report, Path.rename

    def checked(directory, *args):
        assert {p.name for p in directory.iterdir()} == CSVS
        counts = check(directory, *args)
        events.append("checked")
        return counts

    def rendered(directory, summary, **kwargs):
        assert not out.exists()
        write(directory, summary, **kwargs)
        events.append("rendered")

    def published(path, target):
        if target == out:
            assert (path / "report/report.html").is_file()
            events.append("published")
        return rename(path, target)

    monkeypatch.setattr(pipeline, "check_csvs", checked)
    monkeypatch.setattr(report, "write_report", rendered)
    monkeypatch.setattr(Path, "rename", published)
    args.insert(args.index("--ref") + 2, "--report")
    assert main([*args, "--out", str(out)]) == 0
    assert events == ["checked", "rendered", "published"]
    stats, _ = assert_statistics(out)
    assert stats["cleaning"]["positive_triplets"] == 17
    assert next(s for s in stats["cleaning"]["steps"] if s["step"] == "multi_target")["excluded"] == 1


@pytest.mark.parametrize("failure", ["check", "summary.json", "epitope_abundance.svg",
                                     "donor_reuse.svg", "epitope_umap.svg", "report.html"])
def test_atomic_failure(tmp_path, monkeypatch, capsys, failure):
    args = write_case(tmp_path / "inputs", "two")
    old = tmp_path / "existing"
    old.mkdir()
    (old / "train.csv").write_bytes(b"original")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.csv")}
    out = tmp_path / "output"
    if failure == "check":
        def reject(*args):
            raise CheckError("injected check")

        monkeypatch.setattr(pipeline, "check_csvs", reject)
        monkeypatch.setattr(report, "write_report", lambda *_: pytest.fail("unchecked report"))
    else:
        method = "write_bytes" if failure.endswith(".svg") else "write_text"
        original = getattr(Path, method)

        def fail(path, *args, **kwargs):
            if path.name == failure:
                raise OSError("injected " + failure)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, method, fail)
    assert main([*args, "--report", "--out", str(out)]) == 3
    assert "injected " + failure in capsys.readouterr().err
    assert main([*args, "--report", "--out", str(old)]) == 4
    assert "already exists" in capsys.readouterr().err
    assert {p.name for p in tmp_path.iterdir()} == {"inputs", "existing"}
    assert list(old.iterdir()) == [old / "train.csv"]
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*.csv")}


@pytest.mark.parametrize("package", ["matplotlib", "jinja2", "umap"])
def test_build_preflight(tmp_path, monkeypatch, capsys, package):
    args = write_case(tmp_path / "inputs", "two")
    monkeypatch.setattr(pipeline, "read_inputs", lambda *_: pytest.fail("read before preflight"))
    monkeypatch.setitem(sys.modules, package, None)
    assert main([*args, "--report", "--out", str(tmp_path / "result")]) == 4
    error = capsys.readouterr().err.lower()
    assert package in error and "pip install" in error
    assert list(tmp_path.iterdir()) == [tmp_path / "inputs"]


@pytest.mark.parametrize("case", ["blocked", "zero"])
def test_infeasible_build_keeps_original_error(tmp_path, monkeypatch, capsys, case):
    args = write_case(tmp_path / "inputs", case)
    monkeypatch.setattr(report, "write_report", lambda *_: pytest.fail("infeasible report"))
    args.extend(["--out", str(tmp_path / "output")])
    assert main(args) == 2
    error = capsys.readouterr().err
    assert main([*args, "--report"]) == 2
    assert capsys.readouterr().err == error
    assert list(tmp_path.iterdir()) == [tmp_path / "inputs"]
