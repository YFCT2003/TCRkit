"""Check the delivered HTML and SVGs against independently derived data."""
import base64
import re
from html import unescape

from .exports import LABELS, FIELDS
from .inputs import STEPS

SECTIONS = dict(cdr3="cdr3_length", epitope="epitope_length", hla="hla_distribution",
                flow="cleaning_flow", splits="split_summary", abundance="epitope_abundance",
                overlap="sequence_overlap", distance="nearest_distance", donors="donor_distribution",
                reuse="donor_reuse", lengths="positive_negative_cdr3_length",
                cdr3_umap="cdr3_umap", epitope_umap="epitope_umap")


def num(n):
    return f"{n:,}"


def ratio(n, total):
    return f"{n:,} / {total:,} ({n / total:.2%})" if total else "No available data"


def metric(m):
    return ratio(m["count"], m["denominator"])


def text(html):
    return " ".join(unescape(re.sub("<[^>]*>", "", html)).split())


def check_html(page, sections, s):
    build = s["mode"] == "build"
    files, flow = s["files"], s["cleaning"]
    user = files[0]
    n = user["rows"]
    header = page.split("<main>")[1].split("</header>")[0]
    metrics = [("cdr3", "Input rows", num(n))]
    if build:
        splits = s["split_summary"]["splits"].values()
        metrics.append(("splits", "Total exported samples", num(sum(g["rows"] for g in splits))))
        assert sum(g["positives"] for g in splits) == flow["positive_triplets"]
    metrics.append(("flow", "Eligible positive triplets", num(flow["positive_triplets"])))
    block = header.split('<div class="metrics">')[1].split("</div>")[0]
    assert re.findall(r'<a href="#(\w+)">([^<]+)<strong>([\d,]+)</strong></a>', block) == metrics, "HTML metrics"
    assert block.count("<a ") == len(metrics)
    assert "Eligible donor rows" not in header and "Distinct donors" not in header
    assert "Eligible donor rows" in sections["flow"] and "Distinct donors" in sections["flow"]
    names = [f"{'Reference ' + str(i) if i else 'User'} · {f['filename']}" if build else f["filename"]
             for i, f in enumerate(files)]
    mapping = []
    for name, file in zip(names, files):
        if build:
            mapping.append(name)
        mapping.extend(f"--{k} → {v}" for k, v in file["columns"].items())
    assert [text(p) for p in re.findall("<p>(.*?)</p>", header.split("<details>")[-1])] == mapping, "HTML mapping"
    head = text(header)
    assert "9-mer epitopes · CDR3β 10–20 aa" in head
    assert f"TCRkit {s['version']} · IPD-IMGT/HLA 3.66.0" in page
    if not flow["positive_triplets"]:
        stop = next(k for k in flow["steps"] if not k["remaining"])
        assert f'href="#exclude-{stop["step"]}"' in header
        assert sections["flow"].count(f'id="exclude-{stop["step"]}"') == 1
        assert f"{STEPS[stop['step']]} step removed the last {num(stop['excluded'])} row" in head
    if build:
        assert f"Reference files supplied · {len(files)-1}. Seed · 42." in head and "Independent checks passed" in head
    else:
        assert "Total exported samples" not in page
        assert "No splits or presumed negatives were generated" in head
        assert "Leakage checks were not run" in head and "Independent checks passed" not in head
    sp = s["species"]
    if sp["mapped"]:
        assert f"Human {sp['human']:,} · Other {sp['other']:,} · Missing species {sp['missing']:,}." in head
    else:
        assert "Species was not mapped" in head

    rows = {key: [] for key in sections}

    def histogram(section, counts, total):
        if counts:
            rows[section].append([f"Rows / {total:,} rows"])
        rows[section].extend([k, ratio(v, total)] for k, v in counts.items())

    def prose(section, *values):
        # Keep counts, denominators and rounded percentages in reading order.
        paragraphs = re.findall(r"<p\b[^>]*>(.*?)</p>", sections[section], re.S)
        def numbers(value):
            return re.findall(r"(?<![a-zA-Z])\d[\d,]*(?:\.\d+)*%?", value)
        actual = numbers(" ".join(text(p) for p in paragraphs))
        wanted = numbers(" ".join(map(str, values)))
        assert actual == wanted, f"HTML {section} interpretation: expected {wanted}, got {actual}"

    c, e, h = s["cdr3_length"], s["epitope_length"], s["hla"]
    a, b = c["valid_input"], c["eligible_positives"]
    assert b["denominator"] == flow["positive_triplets"]
    input_label = "Human input rows with valid CDR3β" if sp["mapped"] else "Valid input rows"
    assert input_label in sections["cdr3"] and 'alt="Normalized CDR3β length' in sections["cdr3"]
    assert list(a["counts"]) == list(b["counts"]) == sorted(a["counts"], key=int)
    if a["counts"]:
        assert f"<th>{input_label}</th><th>Eligible positive triplets</th>" in sections["cdr3"], "HTML cdr3"
        rows["cdr3"].extend([k, ratio(a["counts"][k], a["denominator"]),
                             ratio(b["counts"][k], b["denominator"])] for k in a["counts"])
    for name, file in zip(names, files):
        rows["cdr3"].append([name, *(ratio(k, file["rows"]) for k in file["cdr3"]["counts"].values())])
    for file in files:
        histogram("cdr3", file["cdr3_invalid_reasons"], file["rows"])
    histogram("epitope", e["invalid_reasons"], n)
    histogram("epitope", e["counts"], e["valid_rows"])
    assert 'alt="Input rows by epitope length' in sections["epitope"]
    assert 'alt="HLA coverage across all input rows' in sections["hla"]
    assert "<th>First exclusions</th><th>Remaining</th><th>All hits</th>" in sections["flow"], "HTML All hits"
    assert 'alt="First exclusions and remaining rows' in sections["flow"]
    if h["valid_rows"]:
        rows["hla"].append([ratio(k, h["valid_rows"]) for k in h["loci"]["counts"].values()])
    histogram("hla", h["invalid_reasons"], n)
    for step in flow["steps"]:
        rows["flow"].append([STEPS[step["step"]], num(step["excluded"]), num(step["remaining"]), num(step["all_hits"])])
    histogram("flow", flow["reason_counts"], n)
    prose("cdr3", num(a["denominator"]), num(b["denominator"]),
          num(c["valid_missing_species"]) if sp["mapped"] else "",
          num(c["eligible_missing_species"]) if c["eligible_missing_species"] else "",
          ratio(c["in_range"], c["valid_rows"]))
    prose("epitope", 9, ratio(e["in_range"], e["valid_rows"]), ratio(e["in_range"], n) if e["valid_rows"] != n else "")
    prose("hla", ratio(h["valid_rows"], n), 15 if h["other"] else "")
    prose("flow", ratio(flow["positive_triplets"], n), ratio(flow["donor_rows"], n), num(flow["distinct_donors"]))
    if build:
        build_page(rows, s, prose, sections)
    for key, section in sections.items():
        actual = []
        for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", section, re.S):
            cells = re.findall(r"<td\b[^>]*>(.*?)</td>", tr, re.S)
            if cells:
                actual.append(list(map(text, cells)))
            elif "Rows / " in tr and " rows</th>" in tr:
                actual.append([text(tr.split("<th>")[-1])])
        assert len(actual) == len(rows[key]), f"HTML {key} table size {len(actual)} vs {len(rows[key])}"
        for i, (got, want) in enumerate(zip(actual, rows[key])):
            assert got == want, f"HTML {key} row {i}: expected {want}, got {got}"


def build_page(rows, s, prose, sections):
    total = s["split_summary"]["total_positives"]
    a, ov, near = s["epitope_abundance"], s["sequence_overlap"], s["nearest_distance"]
    names = LABELS.copy()
    for key, file in ov["references"].items():
        names[key] = key.replace("_", " ").capitalize() + " · " + file["filename"]
        rows["overlap"].append([names[key], *(ratio(file["non_comparable"][f], file["rows"]) for f in FIELDS)])
    for name, label in LABELS.items():
        u = s["donor_reuse"][name]
        rows["reuse"].append([label, num(u["distinct_donors"]), num(u["max_uses"]), metric(u["positive_overlap"])])
    for name, label in LABELS.items():
        g = s["split_summary"]["splits"][name]
        rows["splits"].append([label, ratio(g["positives"], total), f"{g['target_share']:.2%}",
                               num(g["presumed_negatives"]), num(g["rows"])])
        rows["abundance"].append([label, *(metric(a[name][k]) for k in ("top_1", "top_10", "singletons"))])
        u = s["donor_reuse"][name]
        for key, hist in [("donors", s["donor_distribution"][name]), ("reuse", u["distribution"])]:
            rows[key].extend([label, k, ratio(v, hist["denominator"])] for k, v in hist["counts"].items())
        lengths = s["positive_negative_cdr3_length"][name]
        for k in range(10, 21):
            rows["lengths"].append([label, str(k), *(
                ratio(hist["counts"].get(str(k), 0), hist["denominator"])
                for hist in (lengths["positive"], lengths["presumed_negative"]))])
    for name, label in LABELS.items():
        g = s["split_summary"]["splits"][name]
        rows["splits"].append([label, num(g["distinct_cdr3b"]), num(g["distinct_epitopes"]), num(g["distinct_hla"])])
        n = a[name]["distinct_epitopes"]
        assert f"{label} · {n:,} distinct epitopes" in sections["abundance"]
        rows["abundance"].extend([num(int(k)), ratio(v, n)] for k, v in a[name]["distribution"].items())
        rows["donors"].append([label, num(g["positives"]), "Passed", "Passed", "Passed",
                               "Not required" if name == "train" else "Passed"])
    for f, section in zip(FIELDS, ("cdr3_umap", "epitope_umap")):
        for pair in ov[f]["one_edit_pairs"]:
            x, y = pair["left"], pair["right"]
            rows["overlap"].append([names[x], names[y], num(ov[f]["intersection"][x][y]), num(pair["count"])])
        for q, targets in near[f].items():
            for t, hist in targets.items():
                rows["distance"].extend([names[q], names[t], k, ratio(v, hist["denominator"])]
                                        for k, v in hist["counts"].items())
        info = s["umap"][f]
        n, params = info["union_size"], info["parameters"]
        rows[section] = [["Fitted", ratio(info["fitted"], n)], ["Overview points", ratio(info["overview_points"], n)]]
        rows[section].extend([LABELS[k], ratio(v, n)] for k, v in info["split_sizes"].items())
        prose(section, "2 400" if f == "cdr3b" else "9 20", num(n), info["reason"] or ratio(info["shared"], n),
              info["version"], info["encoding"], info["dimensions"], 3,
              "" if info["reason"] else f"2 {params['n_neighbors']} 0.1 42 1")
    assert 'alt="Actual and target shares of all positives' in sections["splits"]
    assert 'alt="Positive triplets per epitope by within-split rank' in sections["abundance"]
    assert "Both axes use logarithmic scales" in sections["abundance"]
    assert sections["abundance"].count("<th>Distinct epitopes / split epitopes</th>") == 3, "HTML abundance"
    assert 'alt="Distinct shared sequences' in sections["overlap"]
    assert 'alt="Minimum edits from each distinct test sequence' in sections["distance"]
    assert sections["overlap"].count("<th>Shared sequences</th><th>One-edit pairs</th>") == 2, "HTML overlap"
    assert sections["distance"].count("<th>Target</th><th>Edits</th><th>Queries / available queries</th>") == 2
    assert "<th>Rows / presumed negatives</th>" in sections["donors"]
    assert "<th>Distinct donors / donors used</th>" in sections["reuse"], "HTML reuse"
    assert "<th>Also positive / donors used</th>" in sections["reuse"]
    assert 'alt="Two lines per split' in sections["lengths"]
    columns = "<th>Positive rows / positives</th><th>Presumed negative rows / presumed negatives</th>"
    assert columns in sections["lengths"], "HTML lengths"
    for key in ("overlap", "distance"):
        assert "data-split=" not in sections[key]
    prose("splits", num(sum(g["rows"] for g in s["split_summary"]["splits"].values())), num(total))
    prose("abundance", 1, 10, 10, metric(a["train"]["top_1"]), metric(a["external_test"]["singletons"]))
    train = ov["epitope"]["intersection"]["train"]
    prose("overlap", num(train["internal_test"]), num(train["external_test"]), 7, 8, 2, 2)
    i, x = near["epitope"]["internal_test"]["train"], near["cdr3b"]["external_test"]["train"]
    prose("distance", ratio(i["counts"]["0"], i["denominator"]), 2, ratio(x["counts"].get("2", 0), x["denominator"]))
    tiers = s["donor_distribution"]["train"]
    prose("donors", 0, 4, ratio(tiers["counts"]["4"], tiers["denominator"]), 1, 2, 4, 2, 1, 1)
    prose("reuse", "04", "09", metric(s["donor_reuse"]["external_test"]["positive_overlap"]))
    prose("lengths", *(len(h["counts"]) for h in s["positive_negative_cdr3_length"]["train"].values()))


def verify_display(directory, expected, result, groups):
    page = (directory / "report.html").read_text(encoding="utf-8")
    sections = dict(re.findall(r'<section id="(\w+)">(.*?)</section>', page, re.S))
    mapping = list(SECTIONS.items())[:13 if groups else 4]
    assert list(sections) == [k for k, _ in mapping], "HTML sections"
    check_html(page, sections, expected)
    assert {p.name for p in (directory / "figures").iterdir()} == {name + ".svg" for _, name in mapping}
    from .charts import check_charts
    check_charts(directory / "figures", expected, result, groups)
    for key, name in mapping:
        image, = re.findall(r'src="data:image/svg\+xml;base64,([^"]+)"', sections[key])
        assert base64.b64decode(image, validate=True) == (directory / f"figures/{name}.svg").read_bytes(), f"embedded {name}"
