"""Reconcile the donor report with raw evidence and the actual CSV pairings."""
import csv
import json
from collections import Counter
from xml.etree import ElementTree

import pytest

from test_build_report import read_report
from tcrkit import negatives, pipeline
from tcrkit.cli import main


def donor_case(directory, extra_positive):
    # Six training binders each need a replacement for two HLA alleles.
    # Exactly six other receptors can serve them, including one SLY positive.
    binders = ["CASS" + aa * 8 + "F" for aa in "ACDEFG"]
    donors = ["CAT" + aa * i + "QF" for i, aa in enumerate("HIKLM", 5)]
    rows = [f"{c},GILGFVFTL,{hla},1" for c in binders for hla in ("A*02:01", "A*01:01")]
    rows += ["CASSNNNNNNNNF,SLYNTVATL,B*07:02,1",
             "CASSPPPPPPPPF,GILGFVFTL,A*02:01,1",
             "CASSQQQQQQQQF,NLVPMVATV,A*01:01,1",
             "CATRRRRRRQF,KLGGALQAKK,,1", "CATSSSSSSQF,KLGGALQAKK,,1"]
    restrictions = ["DRB1*01:01", "A*01:01:01", "DRB1*01:01", "B*07:02", ""]
    rows += [f"{c},KLGGALQAKK,{hla},1" for c, hla in zip(donors, restrictions, strict=True)]
    # Both references constrain placement regardless of label. Only the extra
    # positives (valid receptor, invalid peptide) change ranking evidence.
    label = "1" if extra_positive else "0"
    first = [f"{c},GILGFVFTL,,0" for c in binders]
    first += ["CASSNNNNNNNNF,SLYNTVATL,,0", f"{donors[0]},?,A*02:01,0",
              f"{donors[1]},?,DRB1*01:01,", f"{donors[2]},?,B*07:02,{label}"]
    second = [f"{donors[3]},?,B*07,{label}", f"{donors[4]},KLGGALQAKK,,0"]
    args = ["build"]
    for name, data in [("user", rows), ("first", first), ("second", second)]:
        path = directory / f"{name}.csv"
        path.write_text("c,e,h,y\n" + "\n".join(data) + "\n", encoding="utf-8")
        if name != "user":
            args.append("--ref")
        args.extend([str(path), "--cdr3b", "c", "--epitope", "e", "--hla", "h", "--label", "y"])
    return args


@pytest.mark.parametrize("extra_positive", [False, True])
def test_tiers_by_target_and_all_positive_evidence(tmp_path, extra_positive):
    args = donor_case(tmp_path, extra_positive)
    out = tmp_path / "out"
    assert main([*args, "--report", "--out", str(out)]) == 0
    stats = json.loads((out / "report/summary.json").read_text(encoding="utf-8"))
    with (out / "train.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["Label"] == "0"]
    assert Counter(r["HLA"] for r in rows) == {"HLA-A*01:01": 6, "HLA-A*02:01": 6, "HLA-B*07:02": 1}
    # H: II twice. I: one match and one different. M: unknown twice.
    # N and the SLY replacement: three different alleles. K and L add
    # two II and two different uses until mixed/incomplete evidence arrives.
    expected = {"1": 2, "2": 4, "4": 7} if extra_positive else {"1": 4, "2": 6, "4": 3}
    assert stats["donor_distribution"]["train"] == {
        "denominator": 13, "counts": expected, "fractions": {k: n / 13 for k, n in expected.items()}}


def test_used_donors_and_labels_from_the_checked_pairs(tmp_path, monkeypatch):
    args = donor_case(tmp_path, True)
    plain, out = tmp_path / "plain", tmp_path / "out"
    assert main([*args, "--out", str(plain)]) == 0
    original = pipeline.sample_csv_negatives
    pairs = {}

    def capture(plan, *args):
        assert not pairs, "sampling ran twice"
        replacements = original(plan, *args)
        for row in plan.positives.itertuples():
            pairs.setdefault(row.split, []).append(
                (row.epitope_canon, row.hla_canon, row.cdr3_canon, replacements[row.entity_id]))
        monkeypatch.setattr(negatives, "pair_split", lambda *_: pytest.fail("repeated pairing"))
        return replacements

    monkeypatch.setattr(pipeline, "sample_csv_negatives", capture)
    monkeypatch.setattr(negatives, "sample_csv_negatives", capture)
    assert main([*args, "--report", "--out", str(out)]) == 0
    stats = json.loads((out / "report/summary.json").read_text(encoding="utf-8"))
    used = set()
    for split in ("train", "internal_test", "external_test"):
        path = out / f"{split}.csv"
        assert path.read_bytes() == (plain / path.name).read_bytes()
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [(p["Epitope"], p["HLA"], p["CDR3B"], n["CDR3B"])
                for p, n in zip(rows[::2], rows[1::2], strict=True)] == pairs[split]
        positive = [r["CDR3B"] for r in rows if r["Label"] == "1"]
        negative = [r["CDR3B"] for r in rows if r["Label"] == "0"]
        uses = Counter(negative)
        used.update(uses)
        overlap = len(uses.keys() & set(positive))
        reuse = stats["donor_reuse"][split]
        assert reuse["distinct_donors"] == len(uses)
        assert reuse["max_uses"] == max(uses.values())
        assert reuse["positive_overlap"] == {
            "count": overlap, "denominator": len(uses), "fraction": overlap / len(uses)}
        lengths = stats["positive_negative_cdr3_length"][split]
        for actual, values in [(reuse["distribution"], list(uses.values())),
                               (lengths["positive"], list(map(len, positive))),
                               (lengths["presumed_negative"], list(map(len, negative)))]:
            assert actual["denominator"] == len(values)
            assert actual["counts"] == Counter(map(str, values))
            assert actual["fractions"] == {str(v): values.count(v) / len(values) for v in set(values)}
        assert sum(int(k) * v for k, v in reuse["distribution"]["counts"].items()) == len(negative)
        tiers = stats["donor_distribution"][split]
        assert tiers["denominator"] == sum(tiers["counts"].values()) == len(negative)
        assert stats["donor_checks"][split] == {
            "checked_pairs": len(negative), "pmhc_balance": "passed",
            "known_positive_exclusion_across_hla": "passed",
            "cross_split_isolation_including_unused": "passed",
            "reference_isolation_including_unused": "not_required" if split == "train" else "passed"}
    assert stats["donor_reuse"]["train"]["distribution"]["counts"] == {"1": 1, "2": 6}
    assert stats["donor_reuse"]["train"]["positive_overlap"]["count"] == 2
    assert len(used) == 9 < stats["cleaning"]["distinct_donors"]


def test_donor_figures_and_page_by_split(tmp_path):
    out = tmp_path / "out"
    assert main([*donor_case(tmp_path, True), "--report", "--out", str(out)]) == 0
    stats, page, labels = read_report(out)
    for name in ("donor_distribution", "donor_reuse"):
        assert any("0–100%" in line for line in labels[name])
    assert "Also positive in split" in labels["donor_reuse"]
    assert "eligible donors" in page.split('<section id="reuse">')[1].split("</section>")[0]
    cells = {}
    for name in ("donor_distribution", "donor_reuse"):
        svg = ElementTree.parse(out / f"report/figures/{name}.svg")
        cells.update({g.get("id").removeprefix(name + "-"): [t.text for t in g.findall(".//{*}text")]
                      for g in svg.findall(".//{*}g[@id]")})
    for split, label, pairs in [("train", "Train", 13), ("internal_test", "Internal", 1),
                                ("external_test", "External", 1)]:
        group = stats["donor_reuse"][split]
        for prefix, hist in [("tier", stats["donor_distribution"][split]),
                             ("uses", group["distribution"])]:
            n = hist["denominator"]
            for k, count in hist["counts"].items():
                key = f"{prefix}-{split}-{k}"
                value = f"{count} / {n} ({count / n:.2%})"
                assert cells[key] == [value]
                assert f'id="{key}">{value}</td>' in page
        overlap = group["positive_overlap"]
        value = f'{overlap["count"]} / {overlap["denominator"]} ({overlap["fraction"]:.2%})'
        assert cells[f"overlap-{split}"] == [value]
        assert cells[f"max-{split}"] == [str(group["max_uses"])]
        assert value in page
        reference = "Not required" if split == "train" else "Passed"
        assert (f"<td>{label}</td><td>{pairs}</td><td>Passed</td>"
                f"<td>Passed</td><td>Passed</td><td>{reference}</td>") in page
    donor_page = page.split('<section id="donors">')[1]
    assert "unused donors" in donor_page and "binding prevalence" in donor_page
    assert "biological nonbinding" in donor_page and "User negatives" in donor_page


def test_label_lengths_count_every_exported_row(tmp_path):
    out = tmp_path / "out"
    assert main([*donor_case(tmp_path, True), "--report", "--out", str(out)]) == 0
    stats, page, _ = read_report(out)
    section = page.split('<section id="lengths">')[1].split("</section>")[0]
    for split in ("train", "internal_test", "external_test"):
        with (out / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for label, key in [("1", "positive"), ("0", "presumed_negative")]:
            sequences = [r["CDR3B"] for r in rows if r["Label"] == label]
            counts = Counter(map(len, sequences))
            n = len(sequences)
            hist = stats["positive_negative_cdr3_length"][split][key]
            assert n == hist["denominator"] == sum(counts[k] for k in range(10, 21))
            if split == "train" and label == "0":
                assert len(set(sequences)) == 7 < n
                assert counts == {10: 2, 11: 2, 12: 2, 13: 5, 14: 2}
            for k in range(10, 21):
                assert hist["counts"].get(str(k), 0) == counts[k]
                value = f"{counts[k]} / {n} ({counts[k] / n:.2%})"
                assert f'id="{key}-{split}-{k}">{value}</td>' in section
