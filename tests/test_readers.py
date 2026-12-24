"""Only synthetic CSVs and a small offline allele list are needed here."""
import hashlib
import runpy
from io import BytesIO
from pathlib import Path

import pytest

from tcrkit import readers
from tcrkit.cli import main
from tcrkit.identity import canon_cdr3, canon_hla
from tcrkit.readers import InputError

ALLELES = b"# version: IPD-IMGT/HLA 3.66.0\nAlleleID,Allele\nHLA:1,A*02:01:01\n"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setattr(readers, "SHA256", hashlib.sha256(ALLELES).hexdigest())
    return tmp_path / ".cache" / "tcrkit" / readers.ALLELE_FILE


def test_cache_miss_then_offline_hit(cache, monkeypatch):
    calls = []

    def download(url, timeout):
        calls.append(url)
        return BytesIO(ALLELES)

    monkeypatch.setattr(readers, "urlopen", download)
    for _ in range(2):
        assert readers.load_pinned_alleles() == {"A*02:01"}
    assert calls == [readers.URL]
    assert cache.read_bytes() == ALLELES


@pytest.mark.parametrize("failure", [b"incomplete", OSError("offline")])
def test_download_failure_leaves_no_bad_cache(cache, monkeypatch, failure):
    def download(url, timeout):
        if isinstance(failure, OSError):
            raise failure
        return BytesIO(failure)

    monkeypatch.setattr(readers, "urlopen", download)
    with pytest.raises(InputError) as error:
        readers.load_pinned_alleles()
    assert str(cache) in str(error.value) and readers.URL in str(error.value)
    assert not cache.exists()


def test_corrupt_cache_is_rejected(cache):
    cache.parent.mkdir(parents=True)
    cache.write_bytes(ALLELES + b"truncated")
    with pytest.raises(InputError, match="SHA-256"):
        readers.load_pinned_alleles()


def test_existing_project_resource_does_not_require_network_or_cache(cache, monkeypatch):
    path = Path("resources") / readers.ALLELE_FILE
    path.parent.mkdir(parents=True)
    path.write_bytes(ALLELES)
    monkeypatch.setattr(readers, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    assert readers.load_pinned_alleles() == {"A*02:01"}
    assert not cache.exists()


def test_home_only_needed_for_cache(tmp_path, monkeypatch):
    def no_home():
        raise RuntimeError("no home directory")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", staticmethod(no_home))
    runpy.run_path(readers.__file__)
    path = Path("resources") / readers.ALLELE_FILE
    with pytest.raises(InputError, match="no home directory") as error:
        readers.load_pinned_alleles()
    assert str(path) in str(error.value)
    path.parent.mkdir(parents=True)
    path.write_bytes(ALLELES)
    monkeypatch.setattr(readers, "SHA256", hashlib.sha256(ALLELES).hexdigest())
    assert readers.load_pinned_alleles() == {"A*02:01"}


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


def test_same_filename_independent_mapping_optional_fields_and_partial_rows(inputs, capsys):
    user, ref = inputs
    other = ref.parent / "other" / ref.name
    other.parent.mkdir()
    other.write_text("CDR3alpha, TRB-CDR3 ,MT_pep,HLA_type,binding\n"
                     "AAA,ASSLGQETQF,,A02:01,0\nCCC,*,GILGFVFTL,,\n", encoding="utf-8-sig")
    mine, (first, second) = readers.read_inputs(user, [ref, other])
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
    ("CDR3alpha,Epitope,HLA,Label", "CAS,GIL,A,1", "CDR3beta"),
    ("CDR3,Epitope,HLA,Label", "CAS,GIL,A,1", "chain"),
    ("CDR3,chain,Epitope,HLA,Label", "CAS,TRA,GIL,A,1", "TRB"),
    ("CDR3,chain,cdr3b,peptide,HLA,Label", "CAS,TRB,CAT,GIL,A,1", "multiple"),
    ("cdr3b,CDR3beta,Epitope,HLA,Label", "CAS,CAS,GIL,A,1", "CDR3beta"),
    ("cdr3b,Epitope,Epitope,HLA,Label", "CAS,GIL,GIL,A,1", "Epitope"),
    ("cdr3b,peptide,mhc,HLA,Label", "CAS,GIL,A,A,1", "HLA"),
    ("cdr3b,peptide,HLA", "CAS,GIL,A", "Label=1"),
    ("cdr3b,peptide,Label", "CAS,GIL,1", "missing HLA"),
    ("cdr3b,peptide,HLA,Label", "CAS,GIL,A,?", "?"),
    ("cdr3b,peptide,HLA,Label", "CAS,GIL,A,", "Label"),
    ("cdr3b,peptide,HLA,Label", "CAS,GIL,A,1,0", "fields"),
    ("cdr3b,peptide_length,HLA,Label", "CAS,9,A,1", "Epitope"),
])
def test_invalid_csv_explains_file_header_and_fix(inputs, header, row, issue):
    user, ref = inputs
    user.write_text(f"{header}\n{row}\n", encoding="utf-8")
    with pytest.raises(InputError) as error:
        readers.read_inputs(user, [ref])
    message = str(error.value)
    assert str(user) in message and issue in message and "CDR3beta" in message
    assert all(name in message for name in header.split(","))


def test_generic_cdr3_only_used_on_explicit_beta_rows(inputs):
    user, ref = inputs
    ref.write_text("CDR3,chain,Epitope\nASSL,TRB,GIL\nASSM,TRA,AAA\nASSD,,DDD\n",
                   encoding="utf-8")
    _, (table,) = readers.read_inputs(user, [ref])
    assert table["cdr3_canon"].tolist() == ["CASSLF", "", ""]
    assert table["epitope_canon"].tolist() == ["GIL", "AAA", "DDD"]


def test_reference_labels_are_optional_per_row_without_losing_sequences(inputs):
    user, ref = inputs
    ref.write_text("CDR3β,peptide,binding\nASSL,GIL,1\nASSM,AAA,0\nASSD,DDD,\n",
                   encoding="utf-8")
    _, (table,) = readers.read_inputs(user, [ref])
    assert table["reliable_positive"].tolist() == [True, False, False]
    assert table["cdr3_canon"].tolist() == ["CASSLF", "CASSMF", "CASSDF"]
    assert table["epitope_canon"].tolist() == ["GIL", "AAA", "DDD"]
    assert table["hla_two_field"].tolist() == ["", "", ""]


@pytest.mark.parametrize("header", ["Label", "binding", "binder", " Bin-der "])
def test_reference_label_aliases_are_equivalent(inputs, header):
    user, ref = inputs
    ref.write_text(f"cdr3b,peptide,{header}\nCAS,GIL,1\nCAT,AAA,0\n", encoding="utf-8")
    _, (table,) = readers.read_inputs(user, [ref])
    assert table["source_label"].tolist() == ["1", "0"]
    assert table["reliable_positive"].tolist() == [True, False]


@pytest.mark.parametrize("tail", ["", ",response,study", ",Label"])
def test_reference_without_usable_labels_warns_and_preserves_sequences(inputs, capsys, tail):
    user, ref = inputs
    values = {"": "", ",response,study": ",1,X", ",Label": ","}
    ref.write_text(f"cdr3b,peptide{tail}\nCAS,GIL{values[tail]}\n", encoding="utf-8")
    _, (table,) = readers.read_inputs(user, [ref])
    assert table.loc[0, "cdr3_canon"] == "CAS" and not table.loc[0, "reliable_positive"]
    log = capsys.readouterr()
    message = log.out + log.err
    assert "warning" in message.lower() and str(ref) in message and "Label" in message
    assert "known positive" in message
    if "response" in tail:
        assert "response" in message and "study" in message


@pytest.mark.parametrize("header,row", [("Label,binder", "1,0"), ("binder", "maybe")])
def test_reference_binder_ambiguity_is_an_input_error(inputs, header, row):
    user, ref = inputs
    ref.write_text(f"cdr3b,peptide,{header}\nCAS,GIL,{row}\n", encoding="utf-8")
    with pytest.raises(InputError) as exc:
        readers.read_inputs(user, [ref])
    assert all(s in str(exc.value) for s in (str(ref), "binder", "Label", "rename"))


def test_hla_examples_on_user_and_two_references(inputs, monkeypatch):
    user, ref = inputs
    other = ref.parent / "second.csv"
    alleles = frozenset({"A*02:01", "B*07:02", "C*07:01"})
    monkeypatch.setattr(readers, "load_pinned_alleles", lambda: alleles)
    raw = ["A*02:01", "A02:01", "HLA-A02:01", "HLA-A*02:01", "HLA-A*02:01:01:01",
           "HLA-B*07:02:01", "C*07:01", "A*02", "", "A*02:01/B*07:02", "A*99:99"]
    expected = ["HLA-A*02:01"] * 5 + ["HLA-B*07:02", "HLA-C*07:01"] + [""] * 4
    for path, field in [(user, "HLA"), (ref, "mhc_allele"), (other, "HLA_type")]:
        path.write_text(f"cdr3b,Epitope,{field},Label\n" + "".join(
            f"ASSLGQETQY,GILGFVFTL,{h},1\n" for h in raw), encoding="utf-8")
    mine, refs = readers.read_inputs(user, [ref, other])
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
    mine, (table,) = readers.read_inputs(user, [ref])
    assert mine["source_label"].tolist() == ["1"]
    assert table["cdr3_canon"].tolist() == ["CASS", ""]
    assert table["epitope_canon"].tolist() == ["", "GIL"]


@pytest.mark.parametrize("args,issue", [
    ([], "--ref"),
    (["--ref", "ref.csv", "--out", "out"], "--out"),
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
    assert main(["build", str(user), "--ref", str(ref)]) == 2
    out = capsys.readouterr().out
    assert "label_not_reliable_positive" not in out
    assert "cdr3_length_out_of_task_range=1" in out
    assert "species_not_human=1" in out


def test_no_valid_user_positive_reports_filter_and_does_not_publish(inputs, capsys):
    user, ref = inputs
    user.write_text("CDR3beta,peptide,mhc,Label\nCAS,GILGFVFTL,A02:01,1\n", encoding="utf-8")
    assert main(["build", str(user), "--ref", str(ref)]) != 0
    log = capsys.readouterr()
    assert str(user) in log.err and "no eligible positives" in log.err
    assert "cdr3_length_out_of_task_range=1" in log.out
    assert not (user.parent / "output").exists()


@pytest.mark.parametrize("row,issue", [("*,GIL,", "CDR3beta"), ("CASS,?,", "Epitope"),
                                       ("", "rows"), ("CASS,GIL,maybe", "Label")])
def test_unusable_reference_fails_at_cli(inputs, capsys, row, issue):
    user, ref = inputs
    ref.write_text(f"cdr3b,peptide,Label\n{row}\n", encoding="utf-8")
    assert main(["build", str(user), "--ref", str(ref)]) == 4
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
    mine, (reference,) = readers.read_inputs(user, [ref])
    for frame in (mine, reference):
        assert frame["cdr3_canon"].tolist() == [expected for _, expected in examples]
        for value in frame["cdr3_canon"]:
            assert canon_cdr3(value).canon == value
    assert capsys.readouterr().out.count("kept=5 padded=3 invalid=4") == 2


def test_build_only_cli(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    help_text = capsys.readouterr().out
    assert "build" in help_text
    for legacy in ("validate", "sample", "audit"):
        assert legacy not in help_text.lower()
    with pytest.raises(SystemExit) as e:
        main(["build", "--help"])
    help_text = capsys.readouterr().out
    assert "--ref" in help_text
    for legacy in ("--config", "--resources", "--out"):
        assert legacy not in help_text


@pytest.mark.parametrize("header,row,reason", [
    ("CDR3,MT_pep,HLA_type,Label,HLA_sequence,peplen", "CASS,GIL,A02:01,1,AAA,3", "chain"),
    ("CDR3b,epitope,HLA,MHC,binder", "CASS,GIL,A*02:01,AAA,0", "multiple"),
])
def test_ambiguous_reference_headers_need_clarification(inputs, header, row, reason):
    _, ref = inputs
    ref.write_text(f"{header}\n{row}\n", encoding="utf-8")
    with pytest.raises(InputError, match=reason):
        readers.read_csv(ref, reference=True)


def test_padding_fraction_is_per_file(inputs, capsys):
    user, ref = inputs
    ref.write_text("cdr3b,epitope,binder\nASSL,GIL,1\n*,GIL,0\n", encoding="utf-8")
    readers.read_inputs(user, [ref])
    log = capsys.readouterr().out
    assert "padded_fraction=50.0000%" in log and "padded_fraction=0.0000%" in log


@pytest.mark.parametrize("header,example", [
    ("CDR3b,epitope,HLA,MHC,binder", "MHC_sequence"),
    ("CDR3b,epitope,peptide", "extra_epitope"),
    ("cdr3b,CDR3beta,epitope", "extra_cdr3b"),
    ("CDR3,chain,cdr3b,epitope", "extra_cdr3b"),
    ("cdr3b,epitope,Label,binder", "extra_label"),
])
def test_ambiguous_cli_reports_file_header_and_rename_example(inputs, capsys, header, example):
    user, ref = inputs
    ref.write_text(header + "\n", encoding="utf-8")
    assert main(["build", str(user), "--ref", str(ref)]) == 4
    message = capsys.readouterr().err
    assert str(ref) in message and repr(header.split(",")) in message
    assert example in message
    assert not (ref.parent / "output").exists()
