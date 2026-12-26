"""Only synthetic CSVs and a small offline allele list are needed here."""
import hashlib
from io import BytesIO
from pathlib import Path

import pytest

from tcrkit import readers
from tcrkit.cli import main
from tcrkit.identity import canon_cdr3, canon_hla
from tcrkit.readers import CsvInput, InputError

ALLELES = b"# version: IPD-IMGT/HLA 3.66.0\nAlleleID,Allele\nHLA:1,A*02:01:01\n"


@pytest.fixture
def project_file(tmp_path, monkeypatch):
    resources = tmp_path / "project" / "resources"
    monkeypatch.setattr(readers, "RESOURCE_ROOT", resources)
    monkeypatch.setattr(readers, "SHA256", hashlib.sha256(ALLELES).hexdigest())
    monkeypatch.setattr(Path, "home", staticmethod(lambda: pytest.fail("unexpected home lookup")))
    monkeypatch.chdir(tmp_path)
    return resources / readers.ALLELE_FILE


def test_project_download_then_offline_hit_from_another_directory(project_file, monkeypatch):
    calls = []

    def download(url, timeout):
        calls.append(url)
        return BytesIO(ALLELES)

    monkeypatch.setattr(readers, "urlopen", download)
    assert readers.load_pinned_alleles() == {"A*02:01"}
    monkeypatch.chdir(project_file.parent)
    assert readers.load_pinned_alleles() == {"A*02:01"}
    assert calls == [(readers.BASE_URL + "Allelelist.txt")]
    assert project_file.read_bytes() == ALLELES


@pytest.mark.parametrize("failure", [b"incomplete", OSError("offline")])
def test_download_failure_leaves_no_bad_resource(project_file, monkeypatch, failure):
    def download(url, timeout):
        if isinstance(failure, OSError):
            raise failure
        return BytesIO(failure)

    monkeypatch.setattr(readers, "urlopen", download)
    with pytest.raises(InputError) as error:
        readers.load_pinned_alleles()
    assert str(project_file) in str(error.value)
    assert readers.BASE_URL + "Allelelist.txt" in str(error.value)
    assert not project_file.exists()


def test_corrupt_project_file_is_rejected(project_file):
    project_file.parent.mkdir(parents=True)
    project_file.write_bytes(ALLELES + b"truncated")
    with pytest.raises(InputError, match="SHA-256"):
        readers.load_pinned_alleles()


def test_existing_project_resource_does_not_require_network_or_home(project_file, monkeypatch):
    project_file.parent.mkdir(parents=True)
    project_file.write_bytes(ALLELES)
    monkeypatch.setattr(readers, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    assert readers.load_pinned_alleles() == {"A*02:01"}


@pytest.mark.parametrize("name", ["msf/A_prot.msf", "fasta/A_nuc.fasta"])
def test_sequence_resources_share_project_directory(project_file, monkeypatch, name):
    data = b"test reference file"
    monkeypatch.setattr(readers, "urlopen", lambda *a, **kw: BytesIO(data))
    path = readers.pinned_resource(Path(name), hashlib.sha256(data).hexdigest())
    assert path == project_file.parent / name
    assert path.read_bytes() == data


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readers, "load_pinned_alleles", lambda: frozenset({"A*02:01"}))
    user = tmp_path / "mine.csv"
    user.write_text("cdr3b,peptide,mhc,label\nCASSLGQETQYV,GILGFVFTL,A*02:01,1\n",
                    encoding="utf-8")
    ref = tmp_path / "train.csv"
    ref.write_text("CDR3beta,Epitope\nCASSGTSYGYT,GLCTLVAML\n", encoding="utf-8")
    return user, ref


USER = dict(cdr3b="cdr3b", epitope="peptide", hla="mhc", label="label")
REF = dict(cdr3b="CDR3beta", epitope="Epitope")
USER_ARGS = ["--cdr3b", "cdr3b", "--epitope", "peptide", "--hla", "mhc", "--label", "label"]


def test_same_filename_independent_mapping_optional_fields_and_partial_rows(inputs, capsys):
    user, ref = inputs
    other = ref.parent / "other" / ref.name
    other.parent.mkdir()
    other.write_text("CDR3alpha, TRB-CDR3 ,MT_pep,HLA_type,binding\n"
                     "AAA,ASSLGQETQF,,A02:01,0\nCCC,*,GILGFVFTL,,\n", encoding="utf-8-sig")
    mine, (first, second) = readers.read_inputs(CsvInput(user, USER), [
        CsvInput(ref, REF), CsvInput(other, dict(cdr3b="TRB-CDR3", epitope="MT_pep",
                                                hla="HLA_type", label="binding"))])
    assert mine["hla_two_field"].tolist() == ["HLA-A*02:01"]
    assert first["source_label"].tolist() == first["source_hla"].tolist() == [""]
    assert not first["reliable_positive"].any()
    assert first["cdr3_canon"].tolist() == ["CASSGTSYGYT"]
    assert second["cdr3_canon"].tolist() == ["CASSLGQETQFF", ""]
    assert second["epitope_canon"].tolist() == ["", "GILGFVFTL"]
    assert not second["reliable_positive"].any()
    log = capsys.readouterr().out
    for item in (str(user), str(ref), str(other), "TRB-CDR3", "cdr3_internal_stop=1",
                 "epitope_missing=1", "kept=0", "padded=1", "invalid=1"):
        assert item in log
    assert set(user.parent.rglob("*.*")) == {user, ref, other}


@pytest.mark.parametrize("header,row,issue", [
    ("cdr3a,peptide,mhc,label", "CAS,GIL,A,1", "--cdr3b"),
    ("CDR3b,peptide,mhc,label", "CAS,GIL,A,1", "capitalization"),
    ("cdr3b,peptide, peptide ,mhc,label", "CAS,GIL,GIL,A,1", "duplicate"),
    ("cdr3b,peptide,mhc", "CAS,GIL,A", "Label=1"),
    ("cdr3b,peptide,label", "CAS,GIL,1", "--hla"),
    ("cdr3b,peptide,mhc,label", "CAS,GIL,A,?", "?"),
    ("cdr3b,peptide,mhc,label", "CAS,GIL,A,", "Label"),
    ("cdr3b,peptide,mhc,label", "CAS,GIL,A,1,0", "fields"),
    ("cdr3b,peptide_length,mhc,label", "CAS,9,A,1", "--epitope"),
])
def test_invalid_csv_explains_file_header_and_fix(inputs, header, row, issue):
    user, ref = inputs
    user.write_text(f"{header}\n{row}\n", encoding="utf-8")
    with pytest.raises(InputError) as error:
        readers.read_inputs(CsvInput(user, USER), [CsvInput(ref, REF)])
    message = str(error.value)
    assert str(user) in message and issue in message
    assert all(name in message for name in header.split(","))


def test_generic_cdr3_only_used_on_explicit_beta_rows(inputs):
    user, ref = inputs
    ref.write_text("CDR3,chain,Epitope\nASSL,TRB,GIL\nASSM,TRA,AAA\nASSD,,DDD\n",
                   encoding="utf-8")
    _, (table,) = readers.read_inputs(CsvInput(user, USER), [
        CsvInput(ref, dict(cdr3b="CDR3", chain="chain", epitope="Epitope"))])
    assert table["cdr3_canon"].tolist() == ["CASSLF", "", ""]
    assert table["epitope_canon"].tolist() == ["GIL", "AAA", "DDD"]


def test_reference_labels_are_optional_per_row_without_losing_sequences(inputs):
    user, ref = inputs
    ref.write_text("CDR3β,peptide,binding\nASSL,GIL,1\nASSM,AAA,0\nASSD,DDD,\n",
                   encoding="utf-8")
    _, (table,) = readers.read_inputs(CsvInput(user, USER), [
        CsvInput(ref, dict(cdr3b="CDR3β", epitope="peptide", label="binding"))])
    assert table["reliable_positive"].tolist() == [True, False, False]
    assert table["cdr3_canon"].tolist() == ["CASSLF", "CASSMF", "CASSDF"]
    assert table["epitope_canon"].tolist() == ["GIL", "AAA", "DDD"]
    assert table["hla_two_field"].tolist() == ["", "", ""]


@pytest.mark.parametrize("header", ["Label", "binding", "binder", " Bin-der "])
def test_explicit_reference_label_names(inputs, header):
    user, ref = inputs
    ref.write_text(f"cdr3b,peptide,{header}\nCAS,GIL,1\nCAT,AAA,0\n", encoding="utf-8")
    _, (table,) = readers.read_inputs(CsvInput(user, USER), [
        CsvInput(ref, dict(cdr3b="cdr3b", epitope="peptide", label=header.strip()))])
    assert table["source_label"].tolist() == ["1", "0"]
    assert table["reliable_positive"].tolist() == [True, False]


@pytest.mark.parametrize("tail", ["", ",response,study", ",Label"])
def test_reference_without_usable_labels_warns_and_preserves_sequences(inputs, capsys, tail):
    user, ref = inputs
    values = {"": "", ",response,study": ",1,X", ",Label": ","}
    ref.write_text(f"cdr3b,peptide{tail}\nCAS,GIL{values[tail]}\n", encoding="utf-8")
    cols = dict(cdr3b="cdr3b", epitope="peptide")
    if tail == ",Label":
        cols["label"] = "Label"
    _, (table,) = readers.read_inputs(CsvInput(user, USER), [CsvInput(ref, cols)])
    assert table.loc[0, "cdr3_canon"] == "CAS" and not table.loc[0, "reliable_positive"]
    log = capsys.readouterr()
    message = log.out + log.err
    assert "warning" in message.lower() and str(ref) in message and "label" in message.lower()
    assert "known positive" in message
    if "response" in tail:
        assert "response" in message and "study" in message


@pytest.mark.parametrize("header,row", [("binder,binder", "1,0"), ("binder", "maybe")])
def test_reference_binder_ambiguity_is_an_input_error(inputs, header, row):
    user, ref = inputs
    ref.write_text(f"cdr3b,peptide,{header}\nCAS,GIL,{row}\n", encoding="utf-8")
    with pytest.raises(InputError) as exc:
        readers.read_inputs(CsvInput(user, USER), [
            CsvInput(ref, dict(cdr3b="cdr3b", epitope="peptide", label="binder"))])
    assert all(s in str(exc.value) for s in (str(ref), "binder", "Header"))


def test_hla_examples_on_user_and_two_references(inputs, monkeypatch):
    user, ref = inputs
    other = ref.parent / "second.csv"
    alleles = frozenset({"A*02:01", "B*07:02", "C*07:01"})
    monkeypatch.setattr(readers, "load_pinned_alleles", lambda: alleles)
    raw = ["A*02:01", "A02:01", "HLA-A02:01", "HLA-A*02:01", "HLA-A*02:01:01:01",
           "HLA-B*07:02:01", "C*07:01", "A*02", "", "A*02:01/B*07:02", "A*99:99"]
    raw += ["A0201", "HLA-B*0702", "C*7:1", "HLA-A:02:01", "H-2-Db"]
    expected = ["HLA-A*02:01"] * 5 + ["HLA-B*07:02", "HLA-C*07:01"] + [""] * 4
    expected += ["HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:01", "HLA-A*02:01", ""]
    for path, field in [(user, "HLA"), (ref, "mhc_allele"), (other, "HLA_type")]:
        path.write_text(f"cdr3b,Epitope,{field},Label\n" + "".join(
            f"ASSLGQETQY,GILGFVFTL,{h},1\n" for h in raw), encoding="utf-8")

    def source(path, hla):
        return CsvInput(path, dict(cdr3b="cdr3b", epitope="Epitope", hla=hla, label="Label"))

    mine, refs = readers.read_inputs(source(user, "HLA"),
                                     [source(ref, "mhc_allele"), source(other, "HLA_type")])
    assert len(refs) == 2
    for table in (mine, *refs):
        assert table["source_hla"].tolist() == raw
        assert table["hla_canon"].iloc[4:6].tolist() == raw[4:6]
        assert table["hla_two_field"].tolist() == expected
        assert [canon_hla(h, alleles).two_field for h in table["hla_two_field"]] == expected
        assert table["cdr3_canon"].eq("CASSLGQETQYF").all()
        assert table["epitope_canon"].eq("GILGFVFTL").all()
        assert table["reliable_positive"].all()


def test_ignore_only_entirely_blank_rows(inputs):
    user, ref = inputs
    user.write_text("cdr3b,peptide,HLA,Label\n,,,\n  \nCASSLGQETQYF,GILGFVFTL,A*02:01,1\n"
                    '  , ,\t," "\n', encoding="utf-8")
    ref.write_text("cdr3b,peptide\n,\n  \nCASS,\n,GIL\n", encoding="utf-8")
    mine, (table,) = readers.read_inputs(CsvInput(user, dict(USER, hla="HLA", label="Label")),
                                         [CsvInput(ref, dict(cdr3b="cdr3b", epitope="peptide"))])
    assert mine["source_label"].tolist() == ["1"]
    assert table["cdr3_canon"].tolist() == ["CASS", ""]
    assert table["epitope_canon"].tolist() == ["", "GIL"]


@pytest.mark.parametrize("args,issue", [
    ([], "--ref"),
    (["--ref", "a.csv", "b.csv"], "b.csv"),
    (["--ref", "a.csv", "--cdr3beta", "cdr3b"], "--cdr3beta"),
    (["--ref", "a.csv", "--cdr3", "cdr3b"], "--cdr3"),
    (["--ref", "ref.csv", "--out"], "--out"),
    (["--ref", "ref.csv", "--resources", "local"], "--resources"),
])
def test_csv_build_explains_each_invalid_option(capsys, args, issue):
    with pytest.raises(SystemExit) as exc:
        main(["build", "mine.csv", *args])
    assert exc.value.code == 4
    assert issue in capsys.readouterr().err


def test_positive_filter_summary_excludes_negatives(inputs, capsys):
    user, ref = inputs
    user.write_text("cdr3b,peptide,HLA,Label,species\n"
                    "CAS,GILGFVFTL,A*02:01,1,Homo_sapiens\n"
                    "CAT,GILGFVFTL,A*02:01,0,mouse\n"
                    "CASSLGQETQYF,GILGFVFTL,A*02:01,1,mouse\n", encoding="utf-8")
    assert main(["build", str(user), "--cdr3b", "cdr3b", "--epitope", "peptide",
                 "--hla", "HLA", "--label", "Label", "--species", "species",
                 "--ref", str(ref), "--cdr3b", "CDR3beta", "--epitope", "Epitope"]) == 2
    out = capsys.readouterr().out
    assert "label_not_reliable_positive" not in out
    assert "cdr3_length_out_of_task_range=1" in out
    assert "species_not_human=1" in out


def test_no_valid_user_positive_reports_filter_and_does_not_publish(inputs, capsys):
    user, ref = inputs
    user.write_text("CDR3beta,peptide,mhc,Label\nCAS,GILGFVFTL,A02:01,1\n", encoding="utf-8")
    assert main(["build", str(user), "--cdr3b", "CDR3beta", "--epitope", "peptide",
                 "--hla", "mhc", "--label", "Label", "--ref", str(ref),
                 "--cdr3b", "CDR3beta", "--epitope", "Epitope"]) == 2
    log = capsys.readouterr()
    assert str(user) in log.err and "no eligible positives" in log.err
    assert "cdr3_length_out_of_task_range=1" in log.out
    assert not (user.parent / "output").exists()


@pytest.mark.parametrize("row,issue", [("*,GIL,", "CDR3B"), ("CASS,?,", "Epitope"),
                                       ("", "rows"), ("CASS,GIL,maybe", "Label")])
def test_unusable_reference_fails_at_cli(inputs, capsys, row, issue):
    user, ref = inputs
    ref.write_text(f"cdr3b,peptide,Label\n{row}\n", encoding="utf-8")
    assert main(["build", str(user), *USER_ARGS, "--ref", str(ref),
                 "--cdr3b", "cdr3b", "--epitope", "peptide", "--label", "Label"]) == 4
    message = capsys.readouterr().err
    assert str(ref) in message and issue in message
    assert not (ref.parent / "output").exists()


def test_all_plan_examples_and_invalid_sequences_on_both_sides(inputs, capsys):
    user, ref = inputs
    examples = [
        ("CASSLGQETQYF", "CASSLGQETQYF"), ("CASSLGQETQYV", "CASSLGQETQYV"),
        ("CASSLGQETQY", "CASSLGQETQY"), ("CCASSLGQETQYF", "CCASSLGQETQYF"),
        ("CASSLGQETQFF", "CASSLGQETQFF"), ("ASSLGQETQY", "CASSLGQETQYF"),
        ("ASSLGQETQF", "CASSLGQETQFF"), (" as slgqetqy ", "CASSLGQETQYF"),
        ("", ""), ("  ", ""), ("AXX", ""), ("AS*F", ""),
    ]
    for path in inputs:
        path.write_text(" cDr3_Beta ,Epitope,MHC.allele,Label\n" + "".join(
            f"{raw},GILGFVFTL,A*02:01,1\n" for raw, _ in examples), encoding="utf-8")
    cols = dict(cdr3b="cDr3_Beta", epitope="Epitope", hla="MHC.allele", label="Label")
    mine, (reference,) = readers.read_inputs(CsvInput(user, cols), [CsvInput(ref, cols)])
    for frame in (mine, reference):
        assert frame["cdr3_canon"].tolist() == [expected for _, expected in examples]
        for value in frame["cdr3_canon"]:
            assert canon_cdr3(value).canon == value
    assert capsys.readouterr().out.count("kept=5 padded=3 invalid=4") == 2


def test_build_and_inspect_cli(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    help_text = capsys.readouterr().out
    assert "build" in help_text and "inspect" in help_text
    for legacy in ("validate", "sample", "audit"):
        assert legacy not in help_text.lower()
    with pytest.raises(SystemExit) as e:
        main(["build", "--help"])
    help_text = capsys.readouterr().out
    assert "--ref" in help_text
    for option in ("--out", "--epitope", "--hla", "--cdr3b", "--label", "--chain", "--species"):
        assert option in help_text
    for legacy in ("--config", "--resources", "--cdr3beta"):
        assert legacy not in help_text


def test_unselected_columns_are_ignored_even_for_standard_names(inputs, capsys):
    user, ref = inputs
    ref.write_text("CDR3B,Epitope,HLA,MHC,Label,binder\nCASS,GIL,A*02:01,AAAA,1,0\n",
                   encoding="utf-8")
    selection = dict(cdr3b="CDR3B", epitope="Epitope")
    _, (first, second) = readers.read_inputs(CsvInput(user, USER), [
        CsvInput(ref, selection), CsvInput(ref, dict(selection, hla="HLA", label="binder"))])
    assert first.loc[0, "source_hla"] == first.loc[0, "source_label"] == ""
    assert not first.loc[0, "reliable_positive"]
    assert second.loc[0, "hla_two_field"] == "HLA-A*02:01"
    assert second.loc[0, "source_label"] == "0"
    assert "--label" in capsys.readouterr().err


@pytest.mark.parametrize("beta,peptide,issue", [
    ("CDR3alpha", "Epitope", "alpha"), ("CDR3α", "Epitope", "alpha"),
    ("CDR3 alpha", "Epitope", "alpha"), ("CDR3B", "missing", "missing"),
    ("CDR3B", "custom", "exactly one"), ("CDR3B", "CDR3B", "twice"),
])
def test_invalid_cli_selection(inputs, capsys, beta, peptide, issue):
    user, ref = inputs
    ref.write_text("CDR3alpha,CDR3α,CDR3 alpha,CDR3B,Epitope,custom,custom\n"
                   "CAA,CAA,CAA,CASS,GIL,A,A\n", encoding="utf-8")
    assert main(["build", str(user), *USER_ARGS, "--ref", str(ref),
                 "--cdr3b", beta, "--epitope", peptide]) == 4
    message = capsys.readouterr().err
    assert issue in message and str(ref) in message and "Header" in message
    assert not Path("output").exists()


def test_chain_option_scoped_to_reference(inputs, capsys):
    user, ref = inputs
    ref.write_text("CDR3,chain,Epitope\nCAS,TRA,GIL\n", encoding="utf-8")
    assert main(["build", str(user), *USER_ARGS, "--ref", str(ref),
                 "--cdr3b", "CDR3", "--epitope", "Epitope", "--chain", "chain"]) == 4
    assert "TRB" in capsys.readouterr().err


def test_padding_fraction_is_per_file(inputs, capsys):
    user, ref = inputs
    ref.write_text("cdr3b,epitope,binder\nASSL,GIL,1\n*,GIL,0\n", encoding="utf-8")
    cols = dict(cdr3b="cdr3b", epitope="epitope", label="binder")
    readers.read_inputs(CsvInput(user, USER), [CsvInput(ref, cols)])
    log = capsys.readouterr().out
    assert "padded_fraction=50.0000%" in log and "padded_fraction=0.0000%" in log
