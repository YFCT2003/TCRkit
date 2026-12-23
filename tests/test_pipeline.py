"""The CSV build contract. The three-file assertion is due in refactoring task 3."""
import csv

from tcrkit import readers
from tcrkit.cli import main


def test_build_two_train_files_to_three_csvs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readers, "load_pinned_alleles", lambda: frozenset({"A*02:01"}))
    # Train and internal share GILGFVFTL. External can take NLVPMVATV.
    # Three independent 10-mer donors cover the three negatives.
    rows = ["cdr3b,peptide,mhc,label"]
    for peptide, letters in [("GILGFVFTL", "AW"), ("NLVPMVATV", "Y"),
                             ("KLGGALQAKK", "QKH")]:
        rows.extend(f"CASS{aa * 8}F,{peptide},A*02:01,1" for aa in letters)
    (tmp_path / "my_data.csv").write_text("\n".join(rows), encoding="utf-8")
    for folder, text in [
        ("a", "CDR3_beta,MT_pep\nCASSWQWQWQFF,SLYNTVATL\n"),
        ("b", "TRB_CDR3,Epitope,binding\nASSLGEQY,GLCTLVAML,0\n"),
    ]:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "train.csv").write_text(text, encoding="utf-8")

    assert main(["build", "my_data.csv", "--ref", "a/train.csv", "b/train.csv"]) == 0
    output = tmp_path / "output"
    assert {p.name for p in output.iterdir()} == {
        "train.csv", "internal_test.csv", "external_test.csv",
    }
    for path in output.iterdir():
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == ["Epitope", "HLA", "CDR3beta", "Label"]
            assert {row["Label"] for row in reader} == {"0", "1"}
