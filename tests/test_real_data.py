"""Optional local CSV regression. Read the original evidence independently of TCRkit."""
import csv
import os
import re
import subprocess
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "example_data"
USER = DATA / "self_model/training.csv"
PISTE = DATA / "PISTE/train_data.csv"
EPI = DATA / "epiTCR/train.csv"
AA = "ACDEFGHIKLMNPQRSTVWY"
SPLITS = ("train", "internal_test", "external_test")


def reference_copy(path, directory):
    # The local PISTE training schema uses CDR3 for beta. In epiTCR, MHC
    # holds a sequence and HLA holds the allele. Only clarify these headers.
    old, new = (b"CDR3,", b"CDR3beta,") if path == PISTE else (b",MHC,", b",MHC_sequence,")
    head, data = path.read_bytes().split(b"\n", 1)
    assert head.count(old) == 1
    copy = directory / (path.parent.name + ".csv")
    copy.write_bytes(head.replace(old, new) + b"\n" + data)
    assert copy.read_bytes().split(b"\n", 1)[1] == data
    return copy


def read_source(path):
    c, e, label = {
        USER: ("cdr3b", "peptide", "label"),
        PISTE: ("CDR3", "MT_pep", "Label"),
        EPI: ("CDR3b", "epitope", "binder"),
    }[path]
    counts, receptors, epitopes, positive = Counter(), set(), set(), set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        rows.fieldnames = [name.strip() for name in rows.fieldnames]
        for row in rows:
            if path == EPI:
                assert re.fullmatch(f"[{AA}]+", row["MHC"])
            seq = "".join(row[c].split()).upper()
            peptide = "".join(row[e].split())
            y = row[label].strip()
            assert y in {"0", "1"}
            counts[y] += 1
            if not seq or set(seq) - set(AA):
                seq = ""
                counts["invalid"] += 1
            elif not seq.startswith("C"):
                seq = "C" + seq + "F"
                counts["padded"] += 1
            else:
                counts["kept"] += 1
            if seq:
                receptors.add(seq)
            if not peptide or set(peptide) - set(AA):
                counts["invalid_epitope"] += 1
                continue
            epitopes.add(peptide)
            if seq and y == "1":
                positive.add((seq, peptide))
    return receptors, epitopes, positive, counts


def assert_isolated(left, right):
    """Exhaust all substitutions, insertions and deletions from the smaller side."""
    if len(left) > len(right):
        left, right = right, left
    assert left.isdisjoint(right)
    for seq in left:
        for i in range(len(seq) + 1):
            before, after = seq[:i], seq[i:]
            if after:
                assert before + after[1:] not in right
                assert all(before + aa + after[1:] not in right for aa in AA if aa != after[0])
            assert all(before + aa + after not in right for aa in AA)


@pytest.fixture(scope="module")
def sources():
    if not any(p.exists() for p in (USER, PISTE, EPI)):
        pytest.skip("local example_data CSVs are not distributed")
    return {p: read_source(p) for p in (USER, PISTE, EPI)}


@pytest.mark.parametrize("refs", [(PISTE,), (EPI,), (PISTE, EPI)], ids=["PISTE", "epiTCR", "both"])
def test_real_build(tmp_path, refs, sources):
    copies = [reference_copy(p, tmp_path) for p in refs]
    # Reuse a verified local release for offline checkouts. A clean install
    # uses the ordinary user cache or the automatic download.
    release = Path("ipd_imgt_hla/3.66.0/Allelelist.txt")
    local = ROOT / "resources" / release
    if local.is_file():
        resource = tmp_path / "resources" / release
        resource.parent.mkdir(parents=True)
        resource.write_bytes(local.read_bytes())
    else:
        resource = Path.home() / ".cache/tcrkit" / release
    cmd = [sys.executable, "-m", "tcrkit.cli", "build", USER, "--ref", *copies]
    run = subprocess.run(cmd, cwd=tmp_path, text=True, capture_output=True,
                         encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    print(run.stdout)
    assert run.returncode == 0, run.stderr
    for path, actual in zip([USER, *refs], [USER, *copies], strict=True):
        counts = sources[path][3]
        summary = (f"{actual}: CDR3beta kept={counts['kept']} padded={counts['padded']} "
                   f"invalid={counts['invalid']}")
        assert summary in run.stdout
        assert counts["invalid_epitope"] == 0
        print(path.name, counts, f"padding {counts['padded'] / (counts['1'] + counts['0']):.4%}")
    alleles = {"HLA-" + name for name in re.findall(
        r",([ABC]\*\d+:\d+)(?=[:,\s]|$)", resource.read_text(encoding="utf-8"))}
    known = set().union(*(sources[p][2] for p in (USER, *refs)))
    users = {c for c, _ in sources[USER][2]}
    out = tmp_path / "output"
    assert {p.name for p in out.iterdir()} == {s + ".csv" for s in SPLITS}
    receptors, epitopes = {}, {}
    for split in SPLITS:
        receptors[split], epitopes[split] = set(), set()
        pos, neg, seen = Counter(), Counter(), set()
        with (out / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            rows = csv.reader(stream)
            assert next(rows) == ["Epitope", "HLA", "CDR3beta", "Label"]
            for e, h, c, y in rows:
                assert c.startswith("C") and 10 <= len(c) <= 20 and c in users
                assert len(e) == 9 and h in alleles and y in {"0", "1"}
                assert (e, h, c) not in seen
                seen.add((e, h, c))
                if y == "1":
                    assert (c, e) in sources[USER][2]
                    pos[e, h] += 1
                else:
                    assert (c, e) not in known
                    neg[e, h] += 1
                receptors[split].add(c)
                epitopes[split].add(e)
        assert pos and pos == neg
        print(split, pos.total(), "positives,", len(epitopes[split]), "epitopes")
    assert epitopes["internal_test"] <= epitopes["train"]
    assert epitopes["external_test"].isdisjoint(epitopes["train"])
    for left, right in combinations(SPLITS, 2):
        assert_isolated(receptors[left], receptors[right])
    for path in refs:
        ref_c, ref_e, _, _ = sources[path]
        assert epitopes["external_test"].isdisjoint(ref_e)
        for split in SPLITS[1:]:
            assert_isolated(receptors[split], ref_c)
