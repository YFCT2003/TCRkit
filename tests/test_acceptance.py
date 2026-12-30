"""Run from the checkout with python -m pytest tests/test_acceptance.py -q."""
import csv
from pathlib import Path

import pytest
from rapidfuzz.distance.Levenshtein import distance

from acceptance import run, verify_build, verify_inspect
from acceptance.exports import distances
from baseline_cases import write_case
from test_donor_report import donor_case
from tcrkit import pipeline
from tcrkit.cli import main


@pytest.mark.parametrize("case", ["many", "two", "reuse", "zero"])
def test_independent_acceptance(tmp_path, case):
    args = donor_case(tmp_path, True) if case == "reuse" else write_case(tmp_path / "inputs", case)
    inspect = ["inspect", *args[1:args.index("--ref")]]
    if case == "many":
        # Add overlapping exclusions, a padded duplicate and reference-only evidence.
        user = Path(args[1])
        rows = [line + ",human,TRB" for line in user.read_text().splitlines()[1:]]
        rows += ["assaaaaaaaa,gil gfvftl,A0201,1,9606,B", "XXX,aAa,A*02,0,mouse,TRB",
                 "CASSWWWWWWWWF,SLYNTVATL,A*02:01,1,,B", "CASSLLLLLLF,AAAAAAAAC,,0,,B",
                 "CASSLLLLLLF,AAAAAAAAC,A*01:01,1,,B", "CAAA,AAA,,1,mouse,TRA"]
        user.write_text("cdr3b,peptide,mhc,label,host,type\n" + "\n".join(rows) + "\n")
        with (user.parent / "b/train.csv").open("a") as ref:
            ref.write("CASSWWWWWWWWF,AAAAAAAAA,1\nXXX,GILGFVFTA,0\nCASSAAAAAAACF,,\n")
        inspect.extend(["--species", "host", "--chain", "type"])
        args = ["build", *inspect[1:], *args[args.index("--ref"):]]
    inspection = run(inspect, tmp_path / "inspect")
    inspected = verify_inspect(inspect, inspection)
    if case == "zero":
        assert inspected["cleaning"]["positive_triplets"] == 0
        return
    plain = run(args, tmp_path / "plain")
    reported = run([*args, "--report"], tmp_path / "reported")
    expected = verify_build(args, plain, reported)
    if case == "many":
        assert all(g["positive"] == g["presumed_negative"]
                   for g in expected["positive_negative_cdr3_length"].values())
        assert expected["cleaning"]["positive_triplets"] == inspected["cleaning"]["positive_triplets"] - 1
        assert expected["cdr3_length"]["valid_input"] == inspected["cdr3_length"]["valid_input"]
        assert inspected["cdr3_length"]["eligible_missing_species"] == 1
        assert expected["cdr3_length"]["eligible_missing_species"] == 0
        assert expected["umap"]["epitope"]["shared"] > 0
        assert all(u["fitted"] for u in expected["umap"].values())
        assert len(reported.donors) > expected["umap"]["cdr3b"]["union_size"]
    if case == "reuse":
        assert expected["donor_reuse"]["train"]["max_uses"] > 1


def test_epitope_ranks_across_hla(tmp_path):
    args = write_case(tmp_path / "inputs", "two")
    # Pin the additional receptors to training. Only the original shared
    # peptide can supply the internal test, leaving no training singletons.
    alleles = "A0201 A0101 A0301 A1101 A2402 A3201 B0702 B0801 C0702".split()
    with Path(args[1]).open("a") as user, Path(args[args.index("--ref") + 1]).open("a") as ref:
        user.write("CASSAAAAAAACF,GILGFVFTL,A0201,1\n")
        for hla in alleles[1:]:
            user.write(f"CASSAAAAAAAAF,GILGFVFTL,{hla},1\n")
        for aa, count in zip("DEFG", [4, 3, 2, 2]):
            ref.write(f"CASS{aa * 8}F,{aa * 9}\n")
            for hla in alleles[:count]:
                user.write(f"CASS{aa * 8}F,{aa * 9},{hla},1\n")
        for aa in "ACY":
            user.write(f"CASR{aa * 8}F,KLGGALQAKK,,1\n")
    plain = run(args, tmp_path / "plain")
    reported = run([*args, "--report"], tmp_path / "reported")
    stats = verify_build(args, plain, reported)["epitope_abundance"]["train"]
    assert stats["distribution"] == {"2": 2, "3": 1, "4": 1, "10": 1}
    assert stats["top_1"]["count"] == 10 and stats["positives"] == 21
    assert stats["singletons"]["fraction"] == 0


@pytest.mark.parametrize("case", ["empty", "ranked", "missing", "mixed", "no_nine"])
def test_inspect_denominators_and_release(tmp_path, case):
    if case == "empty":
        rows = ["XXX,?,,1", ",,A*02,0"]
    elif case == "no_nine":
        rows = ["CASSLGQETF,AAAA,,1"] * 2
    elif case == "missing":
        rows = ["ASSLGQET,GILGFVFTL,A0201,1,"]
    elif case == "mixed":
        rows = ["ASSLGQET,GILGFVFTL,A0201,1,human", "CASSLGQETF,GILGFVFTL,A0201,1,9606",
                "CASSRRRRRRF,GILGFVFTL,A0201,1,", "CASS,AAAA,,0,human"]
    else:
        rows = [f"C{'A' * i},AAAAAAAAA,A*02:{i:02d},1" for i in range(1, 40)]
        rows.extend(f"CASSAAAAAF,{'A' * i},,0" for i in [*range(7, 26), 27])
        rows += ["CASSAAAAAF,AAAAAAAAA,DRB1*01:01,1", "CASSAAAAAF,AAAAAAAAA,A*02:01/B*07:02,1",
                 "CASSAAAAAF,AAAAAAAAA,DRB1*01:01/DRA*01:01,1", "CASSAAAAAF,AAAAAAAAA,A*02:99:99N,1"]
    source = tmp_path / "user.csv"
    mapped = case in ("missing", "mixed")
    header = "c,e,h,y,host" if mapped else "c,e,h,y"
    source.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    args = ["inspect", str(source), "--cdr3b", "c", "--epitope", "e", "--hla", "h", "--label", "y"]
    if mapped:
        args.extend(["--species", "host"])
    summary = verify_inspect(args, run(args, tmp_path / "inspect"))
    if case == "empty":
        assert all(summary[k]["valid_rows"] == 0 for k in ("hla", "epitope_length", "cdr3_length"))
    elif case == "ranked":
        assert summary["hla"]["other"] > 0
        assert summary["hla"]["invalid_reasons"]["hla_allele_not_in_release"] >= 2


def test_distance_tiles_against_all_pairs():
    # The last row and last target both change answers across a partial tile.
    for n, m in [(513, 201), (7, 16385)]:
        left = [str(i) for i in range(n)]
        right = [str(50000 + i) for i in range(m - 1)] + [left[-1]]
        rows = [[distance(a, b) for b in right] for a in left]
        ones = sum(row.count(1) for row in rows)
        assert distances(left, right, True) == (ones, list(map(min, rows)))
        assert distances(left, right) == (ones, [])


def test_detect_corruption(tmp_path, monkeypatch):
    args = write_case(tmp_path / "inputs", "many")
    plain = run(args, tmp_path / "plain")
    result = run([*args, "--report"], tmp_path / "result")
    expected = verify_build(args, plain, result)
    report = result.out / "report"

    def reject(path, old, new, error):
        original = path.read_bytes()
        assert old in original
        path.write_bytes(original.replace(old, new, 1))
        try:
            with pytest.raises(AssertionError, match=error):
                verify_build(args, plain, result)
        finally:
            path.write_bytes(original)

    n = expected["files"][0]["rows"]
    reject(report / "summary.json", f'"denominator": {n}'.encode(), b'"denominator": 999',
           r"files.0.cdr3.denominator")
    reject(report / "report.html", b"Eligible positive triplets</th>", b"Input rows</th>", "HTML cdr3")
    bar = result.figures["cdr3_length"].axes[0].containers[0].patches[0]
    with monkeypatch.context() as patch:
        patch.setattr(bar, "get_height", lambda: 101)
        with pytest.raises(AssertionError, match="cdr3_length"):
            verify_build(args, plain, result)
    reject(report / "report.html", b"100.00%", b"99.99%", "HTML")
    reject(report / "report.html", b"Total exported samples<strong>", b"Total exported samples<strong>9", "HTML metrics")
    reject(report / "report.html", b'#flow">Eligible positive', b'#cdr3">Eligible positive', "HTML metrics")
    reject(report / "figures/cleaning_flow.svg", b"100.00%", b"99.99%", r"cleaning_flow.svg: label 3.*99.99%")
    reject(report / "report.html", b"<th>All hits</th>", b"<th>Removed</th>", "All hits")
    svg = report / "figures/split_summary.svg"
    marker = svg.read_bytes().split(b'id="split_summary-LineCollection_1"')[1].split(b'/>')[0]
    reject(svg, marker, marker.replace(b'M ', b'M 9', 1), "split_summary")
    reject(report / "report.html", b"Distinct epitopes / split epitopes", b"Positives", "HTML abundance")
    svg = report / "figures/epitope_abundance.svg"
    curve = svg.read_bytes().split(b'id="epitope_abundance-train"')[1].split(b'/>')[0]
    reject(svg, curve, curve.replace(b'M ', b'M 9', 1), "epitope_abundance.svg")
    reject(report / "report.html", b"One-edit pairs</th>", b"Queries</th>", "HTML overlap")
    reject(report / "report.html", b"Distinct donors / donors used", b"Rows / donors used", "HTML reuse")
    reject(report / "figures/sequence_overlap.svg", b"fill: #155273", b"fill: #f2f6f8", "sequence_overlap.svg")
    reject(report / "figures/nearest_distance.svg", b"0.00%", b"9.99%", "nearest_distance.svg")
    reject(report / "report.html", b'positive-train-10">0 /', b'positive-train-10">1 /', "HTML lengths")
    svg = report / "figures/positive_negative_cdr3_length.svg"
    reject(svg, b"stroke-dasharray", b"no-dashes", "positive_negative_cdr3_length.svg")
    dots = result.figures["positive_negative_cdr3_length"].axes[0].collections[0]
    with monkeypatch.context() as patch:
        patch.setattr(dots, "get_zorder", lambda: 0)
        with pytest.raises(AssertionError, match="positive_negative_cdr3_length.svg"):
            verify_build(args, plain, result)
    reject(report / "report.html", b"base64,P", b"base64,Q", "embedded")
    used = {c for _, c, _, _, _ in result.pairs} | {p[-1] for p in result.pairs}
    unused = next(d for d in result.donors if d[0] not in used)
    with monkeypatch.context() as patch:
        for trace in (plain, result):
            patch.setattr(trace, "donors", trace.donors + [unused])
        with pytest.raises(AssertionError, match="donor allocation"):
            verify_build(args, plain, result)
    with monkeypatch.context() as patch:
        members = result.encoded["cdr3b"]
        patch.setitem(result.encoded, "cdr3b", [members[-1], *members[1:]])
        with pytest.raises(AssertionError, match="cdr3b.*members"):
            verify_build(args, plain, result)
    model, matrix, xy = result.fits[1]
    changed = matrix.copy()
    changed[0] = changed[-1]
    with monkeypatch.context() as patch:
        patch.setattr(result, "fits", [result.fits[0], (model, changed, xy)])
        with pytest.raises(AssertionError, match="epitope fit"):
            verify_build(args, plain, result)
    shared = result.figures["epitope_umap"].axes[0].collections[-1]
    assert shared.get_label() == "shared"
    shared.set_label("train")
    with pytest.raises(AssertionError, match="epitope.*overview"):
        verify_build(args, plain, result)


@pytest.mark.parametrize("report", [False, True])
@pytest.mark.parametrize("fault,reason", [
    ("near", "CDR3B overlap between train and internal_test"),
    ("reference", "Reference overlap"),
    ("unused", "CDR3B overlap between train and internal_test"),
    ("known", "negative matches known positive"),
    ("zero", "no eligible positives"),
    ("exhausted", "A valid split may still exist"),
    ("write", "injected write failure"),
])
def test_reject_before_publication(tmp_path, monkeypatch, capsys, report, fault, reason):
    args = write_case(tmp_path / "inputs", "zero" if fault == "zero" else "two")
    user = Path(args[1])
    if fault in ("near", "unused"):
        # Pin the train group by changing the first A. The injected neighbour
        # changes the last A, so it remains two edits from the reference.
        ref = Path(args[args.index("--ref") + 1])
        ref.write_text(ref.read_text().replace("CASSAAAAAAAAF", "CASSTAAAAAAAF"))
    if fault == "exhausted":
        user.write_text("\n".join(user.read_text().splitlines()[:4]) + "\n")
    if fault == "unused":
        with user.open("a") as stream:
            for aa in "DEGH":
                stream.write(f"CASSAAAAAAA{aa}F,KLGGALQAKK,,1\n")
    if fault == "known":
        # A second train binder of the same peptide, with a different verified HLA.
        with user.open("a") as stream:
            stream.write("CASSAAAAAAACF,GILGFVFTL,A*01:01,1\n")
    original = pipeline.check_csvs

    def inject(staged, cleaned, refs, donors):
        path = staged / ("train.csv" if fault in ("known", "unused") else "internal_test.csv")
        with path.open(newline="") as stream:
            rows = list(csv.reader(stream))
        current = rows[1][4]
        if fault == "reference":
            refs[1].loc[0, "cdr3_canon"] = current[:-1] + "Y"
        elif fault == "near":
            # Keep the positive, allocation and file consistent with each other.
            rows[1][4] = "CASSAAAAAAACF"
            for table in [cleaned, donors]:
                table.loc[table.cdr3_canon == current, "cdr3_canon"] = rows[1][4]
        elif fault == "unused":
            used = {row[4] for row in rows}
            unused = next(c for c in donors.cdr3_canon if c.startswith("CASSAAAAAAA") and c not in used)
            donors.loc[donors.cdr3_canon == unused, "split"] = "internal_test"
        elif fault == "known":
            assert rows[1][0] == rows[3][0] and rows[1][1] != rows[3][1]
            rows[2][4] = rows[3][4]
        if fault in ("near", "unused"):
            leaked = rows[1][4] if fault == "near" else unused
            assert distance(leaked, "CASSAAAAAAAAF") == 1
            assert all(distance(leaked, c) >= 2 for ref in refs for c in ref.cdr3_canon)
        if fault in ("known", "near"):
            with path.open("w", newline="") as stream:
                csv.writer(stream).writerows(rows)
        return original(staged, cleaned, refs, donors)

    monkeypatch.setattr(pipeline, "check_csvs", inject)
    if report:
        args.append("--report")
    if fault == "write":
        write = Path.write_text

        def fail(path, *a, **kw):
            if path.name == "summary.json":
                raise OSError(reason)
            return write(path, *a, **kw)

        monkeypatch.setattr(Path, "write_text", fail)
    old = tmp_path / "existing"
    old.mkdir()
    (old / "train.csv").write_bytes(b"keep")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    out = tmp_path / "new"
    code = main([*args, "--out", str(out)])
    error = capsys.readouterr().err
    if fault == "write" and not report:
        assert code == 0
    else:
        assert code == (2 if fault in ("zero", "exhausted") else 3), error
        assert reason in error
        assert not out.exists()
    assert main([*args, "--out", str(old)]) == 4
    assert "already exists" in capsys.readouterr().err
    assert not list(tmp_path.glob(".tcrkit-*"))
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and out not in p.parents} == before
