"""Optional local CSV regression. Read the original evidence independently of TCRkit."""
import csv
import hashlib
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


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def read_source(path):
    c, e, label = {
        USER: ("cdr3b", "peptide", "label"),
        PISTE: ("CDR3", "MT_pep", "Label"),
        EPI: ("CDR3b", "epitope", "binder"),
    }[path]
    counts, receptors, epitopes, positive = Counter(), set(), set(), set()
    pseudos = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        rows.fieldnames = [name.strip() for name in rows.fieldnames]
        for row in rows:
            if path == EPI:
                assert re.fullmatch(f"[{AA}]+", row["MHC"])
            if path != USER:
                allele, field = ("HLA_type", "HLA_sequence") if path == PISTE else ("HLA", "MHC")
                match = re.match(r"(?:HLA-)?([ABC])\*?(\d+:\d+)", row[allele].strip())
                if match:
                    key = "HLA-" + "*".join(match.groups())
                    pseudo = row[field].strip()
                    assert pseudos.setdefault(key, pseudo) == pseudo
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
    return receptors, epitopes, positive, counts, pseudos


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
    before = {p: digest(p) for p in (USER, *refs)}
    # The CLI runs outside the checkout and must find its own project resources.
    resource = ROOT / "resources/ipd_imgt_hla/3.66.0/Allelelist.txt"
    cmd = [sys.executable, "-m", "tcrkit.cli", "build", USER,
           "--cdr3b", "cdr3b", "--epitope", "peptide", "--hla", "mhc", "--label", "label",
           "--species", "TCR_SPECIES"]
    for ref in refs:
        if ref == PISTE:
            cmd.extend(["--ref", ref, "--cdr3b", "CDR3", "--epitope", "MT_pep",
                        "--hla", "HLA_type", "--label", "Label"])
        else:
            cmd.extend(["--ref", ref, "--cdr3b", "CDR3b", "--epitope", "epitope",
                        "--hla", "HLA", "--label", "binder"])
    out = tmp_path / "output"
    if len(refs) > 1:
        out = tmp_path / "runs" / "combined"
        cmd.extend(["--out", out])
    run = subprocess.run(cmd, cwd=tmp_path, text=True, capture_output=True,
                         encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    print(run.stdout)
    assert run.returncode == 0, run.stderr
    assert {p: digest(p) for p in before} == before
    for path in before:
        counts = sources[path][3]
        summary = (f"{path}: CDR3B kept={counts['kept']} padded={counts['padded']} "
                   f"invalid={counts['invalid']}")
        assert summary in run.stdout
        assert counts["invalid_epitope"] == 0
        print(path.name, counts, f"padding {counts['padded'] / (counts['1'] + counts['0']):.4%}")
    alleles = {"HLA-" + name for name in re.findall(
        r",([ABC]\*\d+:\d+)(?=[:,\s]|$)", resource.read_text(encoding="utf-8"))}
    known = set().union(*(sources[p][2] for p in (USER, *refs)))
    users = {c for c, _ in sources[USER][2]}
    assert {p.name for p in out.iterdir()} == {s + ".csv" for s in SPLITS}
    receptors, epitopes = {}, {}
    sequences = {}
    for split in SPLITS:
        receptors[split], epitopes[split] = set(), set()
        pos, neg, seen = Counter(), Counter(), set()
        with (out / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            rows = csv.reader(stream)
            assert next(rows) == ["Epitope", "HLA", "HLA_pseudo", "HLA_full", "CDR3B", "Label"]
            for index, (e, h, pseudo, full, c, y) in enumerate(rows):
                assert y == ("1" if index % 2 == 0 else "0")
                if y == "1":
                    target = e, h, pseudo, full
                else:
                    assert target == (e, h, pseudo, full)
                if h not in sequences:
                    assert len(pseudo) == 34 and not set(pseudo) - set(AA)
                    assert full.startswith("M") and len(full) > 300 and not set(full) - set(AA)
                    for ref in refs:
                        if h in sources[ref][4]:
                            assert pseudo == sources[ref][4][h]
                    sequences[h] = pseudo, full
                assert sequences[h] == (pseudo, full)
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
        per_epitope = Counter()
        for (e, h), n in pos.items():
            per_epitope[e] += n
        singletons = sum(n == 1 for n in per_epitope.values())
        assert f"epitopes={len(per_epitope)} singleton_epitopes={singletons}" in run.stdout
        print(split, pos.total(), "positives,", len(epitopes[split]), "epitopes")
    assert epitopes["internal_test"] <= epitopes["train"]
    assert_isolated(epitopes["external_test"], epitopes["train"])
    for left, right in combinations(SPLITS, 2):
        assert_isolated(receptors[left], receptors[right])
    for path in refs:
        ref_c, ref_e, *_ = sources[path]
        assert_isolated(epitopes["external_test"], ref_e)
        for split in SPLITS[1:]:
            assert_isolated(receptors[split], ref_c)
