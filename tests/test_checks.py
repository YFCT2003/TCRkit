"""Corrupt the staged CSVs or the evidence, independently of planning."""
import csv

import pandas as pd
import pytest

from tcrkit import checks, readers
from tcrkit.cleaning import clean_user
from tcrkit.reference import build_reference


@pytest.fixture
def staged(tmp_path, monkeypatch, synthetic_hla):
    monkeypatch.setattr(readers, "load_pinned_alleles",
                        lambda: frozenset({"A*02:01", "B*07:02"}))
    user, ref = tmp_path / "mine.csv", tmp_path / "ref.csv"
    user.write_text("cdr3b,peptide,HLA,label\n"
                    "CASSAAAAAAAAF,GILGFVFTL,A*02:01,1\n"
                    "CASSWWWWWWWWF,GILGFVFTL,B*07:02,1\n"
                    "CASSYYYYYYYYV,NLVPMVATV,A*02:01:01:01,1\n"
                    "ASSQQQQQQQQ,KLGGALQAKK,,1\n"
                    "CASSKKKKKKKKF,KLGGALQAKK,,1\n"
                    "CASSHHHHHHHHF,KLGGALQAKK,,1\n", encoding="utf-8")
    ref.write_text("cdr3b,peptide,HLA,label\nCASSLGEQYF,GILGFVFTL,,0\n", encoding="utf-8")
    columns = dict(cdr3b="cdr3b", epitope="peptide", hla="HLA", label="label")
    mine, refs = readers.read_inputs(readers.CsvInput(user, columns), [readers.CsvInput(ref, columns)])
    out = tmp_path / "staged"
    out.mkdir()
    splits = ["train", "internal_test", "external_test"]
    donors = pd.DataFrame({"cdr3_canon": mine.cdr3_canon, "split": splits * 2})
    for i, split in enumerate(splits):
        row = mine.iloc[i]
        with (out / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("Epitope", "HLA", "HLA_pseudo", "HLA_full", "CDR3B", "Label"))
            aa = "G" if i == 1 else "A"
            target = row.epitope_canon, row.hla_two_field, aa * 34, "M" + aa * 364
            writer.writerow((*target, row.cdr3_canon, 1))
            writer.writerow((*target, mine.iloc[i + 3].cdr3_canon, 0))
    return out, clean_user(mine, build_reference(mine, refs).binders), refs, donors


def test_valid_files(staged):
    checks.check_csvs(*staged)


@pytest.mark.parametrize("cdr3", ["CASSAAAAAAAAF", "CASSQQQQQQQQF"])
def test_recompute_multi_target_for_train_positives_and_donors(staged, cdr3):
    staged[2].append(pd.DataFrame([dict(cdr3_canon=cdr3, epitope_canon="GLCTLVAML",
                                       source_label="1")]))
    with pytest.raises(checks.CheckError, match="multi-target"):
        checks.check_csvs(*staged)


@pytest.mark.parametrize("seq,epitope,issue", [
    ("CASSKKKKKKKKF", "", "internal_test"),
    ("CASSHHHHHHHAF", "", "external_test"),
    ("CASSWWWWWWWWF", "", "internal_test"),
    ("", "NLVPMVATV", "external_test"),
    ("", "NLVPMVATA", "external_test"),
    ("", "NLVPMVAT", "external_test"),
    ("", "NLVPMVATVA", "external_test"),
])
def test_reference_leaks_including_donors(staged, seq, epitope, issue):
    refs = staged[2]
    refs.append(pd.DataFrame([dict(cdr3_canon=seq, epitope_canon=epitope, source_label="")]))
    with pytest.raises(checks.CheckError, match=issue):
        checks.check_csvs(*staged)


@pytest.mark.parametrize("hla", ["HLA-B*07:02", ""])
def test_rebuild_known_positives_from_reference_labels(staged, hla):
    staged[2].append(pd.DataFrame([dict(cdr3_canon="CASSQQQQQQQQF",
                                       epitope_canon="GILGFVFTL",
                                       hla_two_field=hla, source_label="1")]))
    with pytest.raises(checks.CheckError, match="known positive"):
        checks.check_csvs(*staged)


def test_cross_split_near_neighbor_even_if_donor_assignment_agrees(staged):
    out, mine, _, donors = staged
    path = out / "internal_test.csv"
    near = "CASSQQQQQQQAF"
    path.write_text(path.read_text().replace("CASSKKKKKKKKF", near), encoding="utf-8")
    mine.loc[4, "cdr3_canon"] = donors.loc[4, "cdr3_canon"] = near
    with pytest.raises(checks.CheckError, match="between"):
        checks.check_csvs(*staged)


def test_negative_length_is_checked_even_if_eligibility_was_wrong(staged):
    out, mine, _, donors = staged
    path = out / "internal_test.csv"
    path.write_text(path.read_text().replace("CASSKKKKKKKKF", "CAS"), encoding="utf-8")
    mine.loc[4, "cdr3_canon"] = donors.loc[4, "cdr3_canon"] = "CAS"
    with pytest.raises(checks.CheckError, match="length"):
        checks.check_csvs(*staged)


@pytest.mark.parametrize("split,index,old,new", [
    ("internal_test", 1, "GILGFVFTL", "GLCTLVAML"),
    ("external_test", 2, "NLVPMVATV", "GILGFVFTL"),
    ("external_test", 2, "NLVPMVATV", "GILGFVFTA"),
])
def test_epitope_constraints_even_when_positive_evidence_matches(staged, split, index, old, new):
    out, mine, _, _ = staged
    path = out / f"{split}.csv"
    path.write_text(path.read_text().replace(old, new), encoding="utf-8")
    mine.loc[index, "epitope_canon"] = new
    with pytest.raises(checks.CheckError, match=split):
        checks.check_csvs(*staged)


def test_excluded_user_evidence_still_blocks_negatives(staged):
    _, mine, _, _ = staged
    mine.loc[3, "epitope_canon"] = "GILGFVFTL"
    assert not mine.loc[3, "final_positive_eligible"]
    with pytest.raises(checks.CheckError, match="known positive"):
        checks.check_csvs(*staged)


@pytest.mark.parametrize("old,new", [
    ("CASSKKKKKKKKF", "CASSHHHHHHHHF"),
    ("CASSKKKKKKKKF", "CASSNNNNNNNNF"),
    ("CASSWWWWWWWWF", "CASSNNNNNNNNF"),
    ("HLA-B*07:02", "HLA-B*07:02:01"),
    (",0", ",2"), (",0", ",1"), ("Label", "binding"), ("CDR3B", "CDR3beta"),
])
def test_tampered_csv(staged, old, new):
    path = staged[0] / "internal_test.csv"
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new), encoding="utf-8")
    with pytest.raises(checks.CheckError):
        checks.check_csvs(*staged)


@pytest.mark.parametrize("column,value", [(0, "NLVPMVATV"), (1, "HLA-A*02:01"),
                                          (2, "A" * 34), (3, "M" + "A" * 364)])
@pytest.mark.parametrize("row", [1, 2])
def test_tampered_target(staged, column, value, row):
    path = staged[0] / "internal_test.csv"
    rows = list(csv.reader(path.read_text().splitlines()))
    assert rows[row][column] != value
    rows[row][column] = value
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    with pytest.raises(checks.CheckError):
        checks.check_csvs(*staged)
