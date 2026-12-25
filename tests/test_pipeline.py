"""The CSV build contract, exercised through the public command."""
import csv
import io
import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest
from rapidfuzz.distance import Levenshtein

from tcrkit import readers
from tcrkit.cli import main

pytestmark = pytest.mark.usefixtures("synthetic_hla")

USER_COLUMNS = ["--cdr3b", "cdr3b", "--epitope", "peptide", "--hla", "mhc", "--label", "label"]


@pytest.mark.parametrize("allele", ["A*02:01", "HLA-A*0201", "A*2:1"])
def test_build_two_train_files_to_three_csvs(tmp_path, monkeypatch, allele):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readers, "load_pinned_alleles", lambda: frozenset({"A*02:01"}))
    # Train and internal share GILGFVFTL. External can take NLVPMVATV.
    # Three independent 10-mer donors cover the three negatives.
    rows = ["cdr3b,peptide,mhc,label"]
    for peptide, letters in [("GILGFVFTL", "AW"), ("NLVPMVATV", "Y"),
                             ("KLGGALQAKK", "QKH")]:
        rows.extend(f"CASS{aa * 8}F,{peptide},{allele},1" for aa in letters)
    (tmp_path / "my_data.csv").write_text("\n".join(rows), encoding="utf-8")
    for folder, text in [
        ("a", "CDR3_beta,MT_pep\nCASSWQWQWQFF,SLYNTVATL\n"),
        ("b", "TRB_CDR3,Epitope,binding\nASSLGEQY,GLCTLVAML,0\n"),
    ]:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "train.csv").write_text(text, encoding="utf-8")

    assert main(["build", "my_data.csv", *USER_COLUMNS,
                 "--ref", "a/train.csv", "--cdr3b", "CDR3_beta", "--epitope", "MT_pep",
                 "--ref", "b/train.csv", "--cdr3b", "TRB_CDR3", "--epitope", "Epitope",
                 "--label", "binding"]) == 0
    output = tmp_path / "output"
    assert {p.name for p in output.iterdir()} == {
        "train.csv", "internal_test.csv", "external_test.csv",
    }
    for path in output.iterdir():
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == ["Epitope", "HLA", "HLA_pseudo", "HLA_full", "CDR3B", "Label"]
            assert {(row["HLA"], row["Label"]) for row in reader} == {
                ("HLA-A*02:01", "0"), ("HLA-A*02:01", "1")}


def receptor(letter):
    return f"CASS{letter * 8}V"


@pytest.fixture
def build_args(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readers, "load_pinned_alleles",
                        lambda: frozenset({"A*02:01", "B*07:02"}))
    # Nine shared-epitope positives, one external and ten usable donor-only
    # receptors. Two more donors bind the train epitope in reference data.
    rows = ["cdr3b,peptide,mhc,label"]
    rows.extend(f"{receptor(aa)},GILGFVFTL,A*02:01:01:01,1" for aa in "ACDEFGHIK")
    rows.append(f"{receptor('Y')},NLVPMVATV,B*07:02:01,1")
    rows.extend(f"{receptor(aa)},KLGGALQAKK,,1" for aa in "LMNPQRSTVW")
    rows.extend(["ASSLGQETQY,KLGGALQAKK,B*07:02,1", "ASSLGEQY,KLGGALQAKK,,1",
                 "CASSNNWWNNWWF,NLVPMVATV,B*07:02,0"])
    Path("mine.csv").write_text("\n".join(rows), encoding="utf-8")
    Path("a.csv").write_text("CDR3beta,Epitope,HLA,Label\n"
                             "CASSLGQETQYF,GILGFVFTL,B*07:02,1\n", encoding="utf-8")
    Path("b.csv").write_text("TRB_CDR3,MT_pep,binding\nASSLGEQY,GILGFVFTL,1\n",
                             encoding="utf-8")
    return ["build", "mine.csv", *USER_COLUMNS,
            "--ref", "a.csv", "--cdr3b", "CDR3beta", "--epitope", "Epitope",
            "--hla", "HLA", "--label", "Label",
            "--ref", "b.csv", "--cdr3b", "TRB_CDR3", "--epitope", "MT_pep", "--label", "binding"]


@pytest.mark.parametrize("group,flag", [
    ("mine.csv", "--cdr3b"), ("mine.csv", "--epitope"), ("mine.csv", "--hla"),
    ("mine.csv", "--label"), ("a.csv", "--cdr3b"), ("b.csv", "--epitope"),
])
def test_missing_column_never_inherits_or_guesses(build_args, capsys, group, flag):
    i = build_args.index(flag, build_args.index(group))
    del build_args[i:i + 2]
    assert main(build_args) == 4
    message = capsys.readouterr().err
    assert group in message and flag in message
    assert not Path("output").exists()


def test_duplicate_option_in_one_group_is_rejected(build_args, capsys):
    assert main([*build_args, "--label", "other"]) == 4
    message = capsys.readouterr().err
    assert "b.csv" in message and "--label" in message
    assert not Path("output").exists()


def test_reference_optional_columns_do_not_carry_over(build_args, capsys):
    # b.csv has a binding column but it contributes no positives unless selected.
    assert build_args[-2:] == ["--label", "binding"]
    assert main(build_args[:-2]) == 0
    log = capsys.readouterr()
    assert "Warning: b.csv: no --label" in log.err
    assert "Warning: a.csv" not in log.err
    assert "cross_reactivity_strict_exclusion=1" in log.out


def test_same_file_can_have_distinct_column_groups(build_args, capsys):
    Path("other.csv").write_text("first,second,peptide\nCASSLGEQYF,CASSLGQETQYF,GILGFVFTL\n",
                                 encoding="utf-8")
    assert main([*build_args, "--ref", "other.csv", "--cdr3b", "first", "--epitope", "peptide",
                 "--ref", "other.csv", "--cdr3b", "second", "--epitope", "peptide"]) == 0
    log = capsys.readouterr().out
    assert "other.csv: CDR3B='first'" in log and "other.csv: CDR3B='second'" in log


def test_ratios_isolation_two_field_targets_and_repeatability(build_args, capsys):
    originals = {p: p.read_bytes() for p in Path.cwd().glob("*.csv")}
    assert main(build_args) == 0
    log = capsys.readouterr()
    assert "checks passed" in log.out.lower() and "presumed negatives" in log.out.lower()
    receptors = {}
    for split, n in [("train", 8), ("internal_test", 1), ("external_test", 1)]:
        assert f"{split}: positives={n} negatives={n}" in log.out
        if split != "train":
            assert f"warning: {split}" in (log.out + log.err).lower()
        with Path(f"output/{split}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        target = (("NLVPMVATV", "HLA-B*07:02") if split == "external_test"
                  else ("GILGFVFTL", "HLA-A*02:01"))
        assert Counter((r["Epitope"], r["HLA"], r["Label"]) for r in rows) == {
            (*target, "1"): n, (*target, "0"): n,
        }
        receptors[split] = {r["CDR3B"] for r in rows}
        assert len(receptors[split]) == 2 * n
        assert all(c.startswith("C") and c.endswith("V") for c in receptors[split])
        if split != "train":
            assert all(Levenshtein.distance(c, ref) >= 2 for c in receptors[split]
                       for ref in ("CASSLGQETQYF", "CASSLGEQYF"))
    for left, right in combinations(receptors.values(), 2):
        assert all(Levenshtein.distance(a, b) >= 2 for a in left for b in right)
    assert set.union(*receptors.values()) == {receptor(aa) for aa in "ACDEFGHIKLMNPQRSTVWY"}
    Path("output").rename("first")
    assert main(build_args) == 0
    assert {p.name: p.read_bytes() for p in Path("output").iterdir()} == {
        p.name: p.read_bytes() for p in Path("first").iterdir()}
    assert all(p.read_bytes() == data for p, data in originals.items())


@pytest.mark.parametrize("peptide,code", [("NLVPMVATA", 2), ("NLVPMVAAA", 0)])
def test_external_epitope_distance_to_second_reference(build_args, peptide, code):
    # The only possible external peptide is NLVPMVATV. Negative rows also count.
    with Path("b.csv").open("a", encoding="utf-8") as stream:
        stream.write(f"CASSTTQQTTQQF,{peptide},0\n")
    assert main(build_args) == code
    assert Path("output").exists() == (code == 0)


@pytest.mark.parametrize("flag", ["--config", "--resources", "--cdr3beta", "--manifest"])
def test_obsolete_options_cannot_start_a_build(build_args, capsys, flag):
    with pytest.raises(SystemExit) as error:
        main([*build_args, flag, "unused"])
    assert error.value.code == 4
    assert flag in capsys.readouterr().err
    assert not Path("output").exists()


def test_off_task_donors_and_repeated_targets_survive_input_reordering(build_args):
    path = Path("mine.csv")
    header, *rows = path.read_text().splitlines()
    # A duplicate at lower HLA resolution must not change the split or pairing.
    assert main([*build_args, "--out", "first"]) == 0
    duplicate = rows[0].replace("A*02:01:01:01", "A0201")
    path.write_text("\n".join([header, duplicate, *reversed(rows)]))
    assert main([*build_args, "--out", "second"]) == 0
    for name in ("train.csv", "internal_test.csv", "external_test.csv"):
        assert (Path("first") / name).read_bytes() == (Path("second") / name).read_bytes()


def test_no_local_donors_explains_search_limit(build_args, capsys):
    path = Path("mine.csv")
    path.write_text("\n".join(line for line in path.read_text().splitlines()
                              if "KLGGALQAKK" not in line), encoding="utf-8")
    assert main(build_args) == 2
    error = capsys.readouterr().err
    assert "donor" in error and "GILGFVFTL" in error
    assert "may still exist" in error
    assert not Path("output").exists()


def test_refuse_to_overwrite_before_reading_or_planning(build_args, capsys, monkeypatch):
    from tcrkit import pipeline

    monkeypatch.setattr(pipeline, "read_inputs", lambda *_: pytest.fail("should stop before I/O"))
    Path("output").mkdir()
    Path("output/train.csv").write_bytes(b"previous")
    assert main(build_args) == 4
    assert "output" in capsys.readouterr().err
    assert [p.read_bytes() for p in Path("output").iterdir()] == [b"previous"]


@pytest.mark.parametrize("alias", ["Label", "binding", "binder"])
def test_reference_positive_removes_both_target_and_donor(build_args, capsys, alias):
    # One fewer shared-epitope target and one fewer usable donor.
    ref = Path("third.csv")
    ref.write_text(f"cdr3b,peptide,{alias}\n{receptor('A')},SLYNTVATL,1\n"
                   f"{receptor('L')},GILGFVFTL,1\n", encoding="utf-8")
    assert main([*build_args, "--ref", str(ref), "--cdr3b", "cdr3b",
                 "--epitope", "peptide", "--label", alias]) == 0
    assert "cross_reactivity_strict_exclusion=4" in capsys.readouterr().out
    rows = []
    for path in Path("output").glob("*.csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            rows.extend(csv.DictReader(stream))
    assert len(rows) == 18
    assert not {receptor("A"), receptor("L")} & {r["CDR3B"] for r in rows}


def test_original_headers_and_custom_output(build_args, capsys):
    assert main(build_args) == 0
    expected = {p.name: p.read_bytes() for p in Path("output").iterdir()}
    Path("mine.csv").write_text(Path("mine.csv").read_text().replace(
        "cdr3b,peptide,mhc", "beta sequence,antigen,allele"), encoding="utf-8")
    Path("a.csv").write_text(Path("a.csv").read_text().replace("CDR3beta", "CDR3"),
                             encoding="utf-8")
    Path("b.csv").write_text("CDR3b,epitope,HLA,MHC,binder\nASSLGEQY,GILGFVFTL,"
                             "A*02:01,YYSEYRNIYAQTDESNLYLSYDYYTWAERAYEWY,1\n", encoding="utf-8")
    inputs = {p: p.read_bytes() for p in Path.cwd().glob("*.csv")}
    out = Path("runs/first run")
    cmd = ["build", "mine.csv", "--cdr3b", "beta sequence", "--epitope", "antigen",
           "--hla", "allele", "--label", "label",
           "--ref", "a.csv", "--cdr3b", "CDR3", "--epitope", "Epitope",
           "--hla", "HLA", "--label", "Label",
           "--ref", "b.csv", "--cdr3b", "CDR3b", "--epitope", "epitope",
           "--hla", "HLA", "--label", "binder", "--out", str(out)]
    capsys.readouterr()
    assert main(cmd) == 0
    log = capsys.readouterr().out
    assert "CDR3B='CDR3'" in log and "HLA='HLA'" in log
    assert "external_test: positives=1 negatives=1" in log
    assert "share=10.000% target=10% epitopes=1 singleton_epitopes=1" in log
    assert "share=80.000% target=80% epitopes=1 singleton_epitopes=0" in log
    assert main(cmd) == 4
    assert str(out) in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == expected
    assert all(p.read_bytes() == data for p, data in inputs.items())


def test_same_basename_independent_column_groups(build_args, capsys):
    for folder, source, name in [("one", "a.csv", "one peptide"), ("two", "b.csv", "ligand")]:
        Path(folder).mkdir()
        content = Path(source).read_text().replace("Epitope", name).replace("MT_pep", name)
        Path(folder, "train.csv").write_text(content, encoding="utf-8")
    assert main(["build", "mine.csv", *USER_COLUMNS,
                 "--ref", "one/train.csv", "--cdr3b", "CDR3beta", "--epitope", "one peptide",
                 "--hla", "HLA", "--label", "Label",
                 "--ref", "two/train.csv", "--cdr3b", "TRB_CDR3", "--epitope", "ligand",
                 "--label", "binding"]) == 0
    log = capsys.readouterr().out
    assert "Epitope='one peptide'" in log and "Epitope='ligand'" in log


def test_output_directory_in_limited_console(build_args, monkeypatch):
    out = io.TextIOWrapper(io.BytesIO(), encoding="ascii", write_through=True)
    monkeypatch.setattr(sys, "stdout", out)
    assert main([*build_args, "--out", "结果"]) == 0
    assert len(list(Path("结果").glob("*.csv"))) == 3


def test_allow_more_than_one_external_unit_when_donors_require_it(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readers, "load_pinned_alleles", lambda: frozenset({"A*02:01"}))
    # Eight independent positives, two per epitope, no donor-only receptors.
    # Taking just one external epitope leaves it with zero legal donors.
    rows = [f"{receptor(c)},{e * 9},A*02:01,1" for c, e in zip("ACDEFGHI", "KKLLMMNN")]
    Path("mine.csv").write_text("cdr3b,peptide,mhc,label\n" + "\n".join(rows), encoding="utf-8")
    Path("ref.csv").write_text("cdr3b,peptide\nCASSWWWWWWWWF,YYYYYYYYY\n", encoding="utf-8")
    assert main(["build", "mine.csv", *USER_COLUMNS, "--ref", "ref.csv",
                 "--cdr3b", "cdr3b", "--epitope", "peptide"]) == 0
    log = capsys.readouterr().out
    assert "share=50.000% target=10% epitopes=2 singleton_epitopes=0" in log
    assert "Warning: external_test share" in log
    epitopes = {}
    for split, size in [("train", 2), ("internal_test", 2), ("external_test", 4)]:
        with Path(f"output/{split}.csv").open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        assert Counter(r["Label"] for r in records) == {"0": size, "1": size}
        epitopes[split] = {r["Epitope"] for r in records}
        assert len(epitopes[split]) == 2
    assert epitopes["train"] == epitopes["internal_test"]
    assert epitopes["train"].isdisjoint(epitopes["external_test"])


def test_large_external_split_can_still_be_one_donor_short(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readers, "load_pinned_alleles", lambda: frozenset({"A*02:01"}))
    rng = random.Random(1000)

    def sequence(length):
        return "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(length))

    epitopes = [sequence(9) for _ in range(25)]
    pairs = [("CAS" + sequence(rng.randint(7, 11)) + "F", rng.choice(epitopes))
             for _ in range(1000)]
    # Greedy takes 49 + 48, leaving the first epitope one donor short.
    assert [n for _, n in Counter(e for _, e in pairs).most_common(2)] == [49, 48]
    Path("mine.csv").write_text("cdr3b,peptide,mhc,label\n" + "".join(
        f"{c},{e},A*02:01,1\n" for c, e in pairs), encoding="utf-8")
    Path("ref.csv").write_text("cdr3b,peptide\nCASSWWWWWWWWF,YYYYYYYYY\n", encoding="utf-8")
    assert main(["build", "mine.csv", *USER_COLUMNS, "--ref", "ref.csv",
                 "--cdr3b", "cdr3b", "--epitope", "peptide"]) == 0
    seen = []
    for path in Path("output").glob("*.csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        pos = [(r["CDR3B"], r["Epitope"]) for r in rows if r["Label"] == "1"]
        neg = [(r["CDR3B"], r["Epitope"]) for r in rows if r["Label"] == "0"]
        assert len(pos) == len(set(neg)) == len(neg) > 0
        assert not set(neg).intersection(pairs)
        seen.extend(pos)
    assert Counter(seen) == Counter(pairs)


def test_non_utf8_console_can_display_column_mapping_and_label_warning(build_args, monkeypatch):
    Path("unlabelled.csv").write_text("CDR3β,Epitope,结果\nCASSWWWWWWWWF,YYYYYYYYY,1\n",
                                      encoding="utf-8")
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
    err = io.TextIOWrapper(io.BytesIO(), encoding="ascii", write_through=True)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    assert main([*build_args, "--ref", "unlabelled.csv", "--cdr3b", "CDR3β",
                 "--epitope", "Epitope"]) == 0
    assert b"CDR3B=" in out.buffer.getvalue()
    assert b"Warning: unlabelled.csv" in err.buffer.getvalue()


def test_second_write_failure_publishes_nothing(build_args, monkeypatch, capsys):
    from tcrkit import pipeline

    original = pipeline._write_csv

    def fail(path, rows):
        if path.name == "internal_test.csv":
            raise OSError("disk full")
        original(path, rows)

    monkeypatch.setattr(pipeline, "_write_csv", fail)
    before = set(Path.cwd().iterdir())
    assert main(build_args) == 3
    assert "disk full" in capsys.readouterr().err
    assert set(Path.cwd().iterdir()) == before


def test_check_rejects_known_binder_before_publication(build_args, monkeypatch, capsys):
    from tcrkit import pipeline

    original = pipeline._write_csv

    def inject(path, rows):
        rows = list(rows)
        if path.name == "train.csv":
            e, h, pseudo, full, _, label = rows[1]
            rows[1] = (e, h, pseudo, full, "CASSLGEQYF", label)
        original(path, rows)

    monkeypatch.setattr(pipeline, "_write_csv", inject)
    before = set(Path.cwd().iterdir())
    assert main(build_args) == 3
    assert "known positive" in capsys.readouterr().err
    assert set(Path.cwd().iterdir()) == before


def test_missing_binder_index_fails_closed(build_args, monkeypatch, capsys):
    from tcrkit import pipeline

    original = pipeline.plan_csv_split

    def drop_index(cleaned, index):
        plan = original(cleaned, index)
        del index.binders["GILGFVFTL"]
        return plan

    monkeypatch.setattr(pipeline, "plan_csv_split", drop_index)
    assert main(build_args) == 3
    assert "GILGFVFTL" in capsys.readouterr().err
    assert not Path("output").exists()


def test_different_hlas_for_one_epitope_keep_their_own_negatives(build_args):
    path = Path("mine.csv")
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{receptor('A')},GILGFVFTL,B*07:02,1\n")
    assert main(build_args) == 0
    targets = Counter()
    for path in Path("output").glob("*.csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for positive, negative in zip(rows[::2], rows[1::2], strict=True):
            assert (positive["Label"], negative["Label"]) == ("1", "0")
            assert positive["Epitope"] == negative["Epitope"]
            assert positive["HLA"] == negative["HLA"]
            assert positive["CDR3B"] != negative["CDR3B"]
            aa = "A" if positive["HLA"] == "HLA-A*02:01" else "G"
            assert positive["HLA_pseudo"] == negative["HLA_pseudo"] == aa * 34
            assert positive["HLA_full"] == negative["HLA_full"] == "M" + aa * 364
            targets[positive["Epitope"], positive["HLA"]] += 1
    assert targets == {("GILGFVFTL", "HLA-A*02:01"): 9,
                       ("GILGFVFTL", "HLA-B*07:02"): 1,
                       ("NLVPMVATV", "HLA-B*07:02"): 1}


def test_short_receptor_cannot_fill_a_negative_slot(build_args, capsys):
    # All ten valid donors are needed. Replacing one by a three-residue
    # receptor must not introduce a length seen only among negatives.
    path = Path("mine.csv")
    path.write_text(path.read_text().replace(receptor("L"), "CAS"), encoding="utf-8")
    assert main(build_args) == 2
    assert "donor" in capsys.readouterr().err
    assert not Path("output").exists()


def test_unresolved_target_stops_publication(build_args, synthetic_hla, capsys):
    (synthetic_hla / "B_nuc.fasta").write_text(">HLA:1 B*07:02:01:01\nATGGGT\n")
    assert main(build_args) == 4
    error = capsys.readouterr().err
    assert "mine.csv" in error and "HLA-B*07:02" in error
    assert not Path("output").exists()
