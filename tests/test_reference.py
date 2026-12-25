"""CSV reference constraints from normalized input through positive and donor placement."""
import pytest

from tcrkit import readers
from tcrkit.checks import reference_overlaps
from tcrkit.cleaning import clean_user
from tcrkit.cli import main
from tcrkit.reference import build_reference
from tcrkit.split import Infeasible, plan_csv_split


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readers, "load_pinned_alleles",
                        lambda: frozenset({"A*02:01", "B*07:02"}))
    user = tmp_path / "mine.csv"
    rows = [
        "cdr3b,peptide,mhc,label",
        "CASSLGQETQFF,GILGFVFTL,A*02:01,1",
        "CASSLGQETQYF,GILGFVFTL,A*02:01,1",
        "CASSWWWWWWWWF,GILGFVFTL,A*02:01:01:01,1",
        "CASSYYYYYYYYF,NLVPMVATV,A*02:01,1",
        "CASSMMMMMMMMF,GLCTLVAML,A*02:01,1",
    ]
    rows.extend(f"CASS{aa * 8}F,KLGGALQAKK,A*02:01,1" for aa in "QKHIVR")
    user.write_text("\n".join(rows), encoding="utf-8")
    a, b = [tmp_path / folder / "train.csv" for folder in ("a", "b")]
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text("CDR3_beta,MT_pep\nCASSNNNNNNNNF,GILGFVFTL\n"
                 "*,GLCTLVAML\nCASSQQQQQQQF,?\n", encoding="utf-8")
    b.write_text("TRB_CDR3,Epitope,binding\nASSLGQETQF,SLYNTVATL,0\n"
                 "CASSKKKKKKKKF,GILGFVFTL,1\n*,?,1\n", encoding="utf-8")
    return user, [a, b]


def read_tables(user, refs, *extra):
    return readers.read_inputs(
        readers.CsvInput(user, dict(cdr3b="cdr3b", epitope="peptide", hla="mhc", label="label")),
        [readers.CsvInput(refs[0], dict(cdr3b="CDR3_beta", epitope="MT_pep")),
         readers.CsvInput(refs[1], dict(cdr3b="TRB_CDR3", epitope="Epitope", label="binding")),
         *extra],
    )


def test_union_constrains_positives_and_donor_only_neighbors(inputs):
    user, refs = read_tables(*inputs)
    index = build_reference(user, refs)
    assert refs[1].iloc[0].cdr3_canon == user.iloc[0].cdr3_canon == "CASSLGQETQFF"
    assert index.cdr3 == {"CASSNNNNNNNNF", "CASSQQQQQQQF", "CASSLGQETQFF", "CASSKKKKKKKKF"}
    assert index.epitopes == {"GILGFVFTL", "GLCTLVAML", "SLYNTVATL"}
    assert index == build_reference(user, [*reversed(refs), refs[0]])
    blocked = index.blocked_candidates(set(user.cdr3_canon), set(user.epitope_canon), 2, 1)
    assert blocked["cdr3"] == {
        "CASSLGQETQFF", "CASSLGQETQYF", "CASSQQQQQQQQF", "CASSKKKKKKKKF",
    }
    assert blocked["epitope"] == {"GILGFVFTL", "GLCTLVAML"}
    plan = plan_csv_split(clean_user(user, index.binders), index)
    placed = plan.positives.set_index("cdr3_canon")["split"].to_dict()
    assert placed == {
        "CASSLGQETQFF": "train", "CASSLGQETQYF": "train",
        "CASSWWWWWWWWF": "internal_test", "CASSMMMMMMMMF": "train",
        "CASSYYYYYYYYF": "external_test",
    }
    assert set(plan.positives.hla_canon) == {"HLA-A*02:01"}
    donors = plan.donors.set_index("cdr3_canon")
    # K binds a second epitope in the reference, so it cannot donate at all.
    assert set(donors.index) == set(user.cdr3_canon) - {"CASSKKKKKKKKF"}
    assert donors.loc["CASSQQQQQQQQF", "donor_only"]
    assert donors.loc["CASSQQQQQQQQF", "split"] == "train"
    tests = {s: set(donors.index[donors.split == s]) for s in ("internal_test", "external_test")}
    external = plan.positives[plan.positives.split == "external_test"]
    assert reference_overlaps(tests, set(external.epitope_canon), refs) == ([], [])
    # The two train positives are still in the pool but cannot donate here.
    counts = plan.feasibility["negative_sampling_precheck"]["per_pmhc"]
    train = next(r for r in counts if r["split"] == "train" and r["epitope"] == "GILGFVFTL")
    assert train["legal_donors"] == train["donor_pool"] - 2


def test_multi_target_uses_distinct_positive_epitopes_from_all_sources(inputs):
    user, refs = inputs
    extra = user.parent / "extra.csv"
    extra.write_text("CDR3beta,Epitope,HLA,binder\n"
                     "ASSLGQETQF,GILGFVFTL,B*07:02,1\n"
                     "CASSWWWWWWWWF,SLYNTVATL,,1\n"
                     "CASSKKKKKKKKF,GILGFVFTL,B*07:02,1\n"
                     "CASSKKKKKKKKF,SLYNTVATL,?,1\n"
                     "CASSMMMMMMMMF,SLYNTVATL,,0\n"
                     "CASSYYYYYYYYF,?,,1\n", encoding="utf-8")
    mine, tables = read_tables(user, refs, readers.CsvInput(
        extra, dict(cdr3b="CDR3beta", epitope="Epitope", hla="HLA", label="binder")))
    index = build_reference(mine, tables)
    cleaned = clean_user(mine, index.binders).set_index("cdr3_canon")
    assert cleaned.loc["CASSKKKKKKKKF", "distinct_epitopes"] == 3
    for c in ("CASSKKKKKKKKF", "CASSWWWWWWWWF"):
        assert cleaned.loc[c, "multi_target"]
        assert not cleaned.loc[c, "final_positive_eligible"]
        assert not cleaned.loc[c, "as_donor_eligible"]
        assert c in index.binders["SLYNTVATL"]
    for c in ("CASSLGQETQFF", "CASSMMMMMMMMF", "CASSYYYYYYYYF"):
        assert cleaned.loc[c, "distinct_epitopes"] == 1
        assert cleaned.loc[c, "final_positive_eligible"]


def test_independent_check_rejects_injected_leaks(inputs):
    _, refs = read_tables(*inputs)
    hits, peptides = reference_overlaps(
        {"internal_test": {"CASSLGQETQFF", "CASSQQQQQQQQF"},
         "external_test": {"CASSLGQETQYF", "CASSLGQETYYF"}},
        {"GLCTLVAML", "NLVPMVATV"}, refs,
    )
    assert {(h["split"], h["cdr3"], h["distance"]) for h in hits} == {
        ("internal_test", "CASSLGQETQFF", 0), ("internal_test", "CASSQQQQQQQQF", 1),
        ("external_test", "CASSLGQETQYF", 1),
    }
    assert [h["epitope"] for h in peptides] == ["GLCTLVAML"]


def test_only_reliable_pairs_enter_binders_before_user_filtering(inputs):
    user, refs = inputs
    with user.open("a", encoding="utf-8") as stream:
        stream.write("\nCASSIRSSYEQYF,LLWNGPMAV,,1\nCASSIRSSYEQYF,LLWNGPMAV,,0\n")
    third = user.parent / "other.csv"
    third.write_text("cdr3b,peptide,HLA,Label\nCASSIIIIIIIIF,GILGFVFTL,B*07:02,1\n"
                     "CASSVVVVVVVVF,GILGFVFTL,?,1\nCASSRRRRRRRRF,?,A*02:01,1\n",
                     encoding="utf-8")
    mine, tables = read_tables(user, refs, readers.CsvInput(
        third, dict(cdr3b="cdr3b", epitope="peptide", hla="HLA", label="Label")))
    index = build_reference(mine, tables)
    assert index.binders["GILGFVFTL"] == {
        "CASSLGQETQFF", "CASSLGQETQYF", "CASSWWWWWWWWF",
        "CASSKKKKKKKKF", "CASSIIIIIIIIF", "CASSVVVVVVVVF",
    }
    assert index.binders["LLWNGPMAV"] == {"CASSIRSSYEQYF"}
    assert "SLYNTVATL" not in index.binders and "" not in index.binders
    assert "CASSIRSSYEQYF" not in index.cdr3
    assert clean_user(mine, index.binders).iloc[-2:].conflict_isolated.all()


def test_all_external_epitopes_excluded_at_cli(inputs, capsys):
    user, refs = inputs
    with refs[0].open("a", encoding="utf-8") as stream:
        stream.write("*,NLVPMVATV\n")
    mine, tables = read_tables(user, refs)
    with pytest.raises(Infeasible) as error:
        index = build_reference(mine, tables)
        plan_csv_split(clean_user(mine, index.binders), index)
    assert "N1" in {c["id"] for c in error.value.evidence["falsified_conditions"]}
    assert main(["build", str(user), "--cdr3b", "cdr3b", "--epitope", "peptide",
                 "--hla", "mhc", "--label", "label",
                 "--ref", str(refs[0]), "--cdr3b", "CDR3_beta", "--epitope", "MT_pep",
                 "--ref", str(refs[1]), "--cdr3b", "TRB_CDR3", "--epitope", "Epitope",
                 "--label", "binding"]) == 2
    assert "external_test" in capsys.readouterr().err
    assert not (user.parent / "output").exists()
