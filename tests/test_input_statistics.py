"""Hand-counted CSV examples for the input report, before any split."""
import json

import pandas as pd
import pytest

from tcrkit.cleaning import clean_user
from tcrkit.readers import CsvInput, read_inputs
from tcrkit.reference import build_reference
from tcrkit.reporting import input_statistics


def user_csv(directory, *rows, species=True):
    path = directory / "user.csv"
    path.write_text("beta,pep,mhc,y,chain,host\n" + "\n".join(rows), encoding="utf-8")
    columns = dict(cdr3b="beta", epitope="pep", hla="mhc", label="y", chain="chain")
    if species:
        columns["species"] = "host"
    return CsvInput(path, columns)


def report(user, *refs):
    mine, references = read_inputs(user, refs)
    cleaned = clean_user(mine, build_reference(mine, references).binders)
    tables = [cleaned, *references]
    before = [table.copy(deep=True) for table in tables]
    result = input_statistics(user, cleaned, list(zip(refs, references, strict=True)))
    for original, table in zip(before, tables, strict=True):
        pd.testing.assert_frame_equal(table, original, check_exact=True)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


def test_first_exclusions_and_overlapping_hits_on_all_rows(tmp_path):
    user = user_csv(
        tmp_path,
        "ASSLGQETQY,GILGFVFTL,A0201,1,,human",
        "CASSLGQETQYF,GILGFVFTL,HLA-A*02:01:01:01,1,,human",  # duplicate
        "CASSRRRRRRF,GILGFVFTL,A0201,1,,",
        "CASSRRRRRRF,GILGFVFTL,,0,,",  # isolates both labels
        "XXX,XX,,1,,mouse",  # two invalid sequences, neither a length failure
        "CASSYYYYYYF,,,1,,",
        "CASSWWWWWWF,GILGFVFTL,A0201,1,,human",
        "CASSWWWWWWF,AAAA,,1,,mouse",  # multi-target before species and length
        "CASSTTTTTTF,GILGFVFTL,A0201,1,,mouse",
        "CASS,AAAA,,1,,",
        "CASSPPPPPPF,AAAA,,1,,",  # donor only
        "CASSKKKKKKF,GILGFVFTL,A*02,1,,",  # donor only
    )
    flow = report(user)["cleaning"]
    assert flow["input_rows"] == 12
    assert [(s["step"], s["excluded"], s["remaining"], s["all_hits"])
            for s in flow["steps"]] == [
        ("label", 1, 11, 1),
        ("cdr3_invalid", 1, 10, 1),
        ("epitope_invalid", 1, 9, 2),
        ("multi_target", 2, 7, 2),
        ("species", 1, 6, 3),
        ("cdr3_length", 1, 5, 1),
        ("epitope_length", 1, 4, 3),
        ("hla", 1, 3, 7),
        ("conflict", 1, 2, 2),
        ("duplicate_triplet", 1, 1, 1),
    ]
    remaining = flow["input_rows"]
    for step in flow["steps"]:
        remaining -= step["excluded"]
        assert step["remaining"] == remaining
    assert remaining == flow["positive_triplets"] == 1
    assert flow["donor_rows"] == flow["distinct_donors"] == 3
    assert flow["reason_counts"] == {
        "label_not_reliable_positive": 1, "cdr3_unresolved_residue": 1,
        "epitope_nonstandard_residue": 1, "epitope_missing": 1,
        "cross_reactivity_strict_exclusion": 2, "species_not_human": 3,
        "cdr3_length_out_of_task_range": 1, "epitope_length_out_of_task": 3,
        "hla_missing": 6, "hla_low_resolution": 1,
        "evidence_conflict_isolated": 2, "duplicate_triplet": 1,
    }


@pytest.mark.parametrize("label", [None, "0", "", "1"])
def test_only_a_second_positive_target_removes_both_roles(tmp_path, label):
    user = user_csv(tmp_path, "CASSLGQETQYF,GILGFVFTL,A0201,1,,",
                    "ASSLGQETQY,GILGFVFTL,B0702,1,,")
    refs = []
    if label is not None:
        path = tmp_path / "ref.csv"
        path.write_text(f"r,e,y\nCASSLGQETQYF,AAAA,{label}\n", encoding="utf-8")
        refs.append(CsvInput(path, dict(cdr3b="r", epitope="e", label="y")))
    flow = report(user, *refs)["cleaning"]
    assert (flow["positive_triplets"], flow["donor_rows"], flow["distinct_donors"]) == (
        (0, 0, 0) if label == "1" else (2, 2, 1)
    )
    assert flow["steps"][3]["excluded"] == (2 if label == "1" else 0)
    assert "used_donors" not in flow


def test_file_order_and_distinct_cdr3_and_epitope_populations(tmp_path):
    user = user_csv(
        tmp_path,
        " as sl gqet ,GIL GFVFTL,A0201,1,TRB,Homo_sapiens",
        "casslgqetf,gil gfvftl,B0702,0,TRB,9606",
        "CASS,AAAA,A0201,1,TRB,mouse",
        "XXX,AAAA,A0201,1,,   ",
        "CASSLGQETQYF,GILgFVFTL,A0201,1,TRA,human",
        ",XX,A0201,1,,",
        "CAS*,,A0201,1,,unknown",
    )
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    first = CsvInput(b / "train.csv", {"cdr3b": "r", "epitope": "p"})
    second = CsvInput(a / "train.csv", {"cdr3b": "s", "epitope": "q"})
    first.path.write_text("p,r\nAAAA,XXX\nAAAA,ASSLGQET\n", encoding="utf-8")
    second.path.write_text("s,q\nCASSLGQETF,AAAA\n", encoding="utf-8")
    stats = report(user, first, second)
    assert tmp_path.name not in json.dumps(stats)
    assert "CASSLGQETF" not in json.dumps(stats)
    assert [(f["role"], f["filename"], f["columns"], f["rows"])
            for f in stats["files"]] == [
        ("user", "user.csv", user.columns, 7),
        ("reference", "train.csv", first.columns, 2),
        ("reference", "train.csv", second.columns, 1),
    ]
    assert [f["cdr3"]["counts"] for f in stats["files"]] == [
        {"kept": 2, "padded": 1, "invalid": 4},
        {"kept": 0, "padded": 1, "invalid": 1},
        {"kept": 1, "padded": 0, "invalid": 0},
    ]
    assert stats["files"][0]["cdr3"]["fractions"] == {
        "kept": 2/7, "padded": 1/7, "invalid": 4/7,
    }
    assert stats["files"][1]["cdr3"]["fractions"]["padded"] == 0.5
    assert stats["files"][0]["cdr3_invalid_reasons"] == {
        "cdr3_chain_conflict": 1, "cdr3_missing": 1,
        "cdr3_internal_stop": 1, "cdr3_unresolved_residue": 1,
    }
    assert stats["cdr3_length"] == {
        "valid_rows": 3, "task_range": [10, 20], "in_range": 2,
        "valid_input": {"denominator": 2, "counts": {"10": 2}, "fractions": {"10": 1.0}},
        "eligible_positives": {"denominator": 1, "counts": {"10": 1}, "fractions": {"10": 1.0}},
        "valid_missing_species": 0, "eligible_missing_species": 0,
    }
    assert stats["epitope_length"] == {
        "valid_rows": 4, "counts": {"4": 2, "9": 2}, "task_length": 9, "in_range": 2,
        "invalid_reasons": {"epitope_missing": 1, "epitope_mixed_case": 1,
                            "epitope_nonstandard_residue": 1},
    }
    assert stats["species"] == {"mapped": True, "human": 3, "other": 2, "missing": 2}


def test_normalized_lengths_union_and_independent_denominators(tmp_path):
    stats = report(user_csv(
        tmp_path,
        "ASSLGQET,GILGFVFTL,A0201,1,,human",
        "CASSLGQETF,GILGFVFTL,A0201,1,,Homo sapiens",
        "CASSLGQETF,GILGFVFTL,B0702,1,,9606",
        "CASS,AAAA,,0,,human",
        "C" + "A" * 20 + ",AAAA,,0,,human",
        "CASSRRRRRRF,GILGFVFTL,A0201,1,,  ",
        "CASSYYYYYYF,GILGFVFTL,A0201,1,,mouse",
        "XXX,GILGFVFTL,A0201,1,,",
    ))
    c = stats["cdr3_length"]
    assert c["valid_rows"] == 7 and c["in_range"] == 5
    assert c["valid_missing_species"] == c["eligible_missing_species"] == 1
    assert c["valid_input"] == dict(denominator=5, counts={"4": 1, "10": 3, "11": 0, "21": 1},
                                     fractions={"4": 1/5, "10": 3/5, "11": 0, "21": 1/5})
    assert c["eligible_positives"] == dict(denominator=3, counts={"4": 0, "10": 2, "11": 1, "21": 0},
                                            fractions={"4": 0, "10": 2/3, "11": 1/3, "21": 0})
    assert stats["cleaning"]["positive_triplets"] == 3
    # Repeated, non-human and invalid-receptor rows still contribute peptides.
    assert stats["epitope_length"] == {
        "valid_rows": 8, "counts": {"4": 2, "9": 6}, "task_length": 9, "in_range": 6,
        "invalid_reasons": {},
    }


def test_hla_top_15_breaks_ties_by_two_field_name_and_keeps_other_loci(tmp_path):
    # Input order is deliberately reversed within tied alleles. All 17
    # verified rows count, including the negative and a higher-resolution alias.
    names = [
        "C*07:02", "B*58:01", "B*44:02", "B*40:01", "B*35:01", "B*27:05",
        "B*15:01", "B*08:01", "B*07:02", "A*68:01", "A*32:01", "A*24:02",
        "A*11:01", "A*03:01", "A*02:01", "A*01:01",
    ]
    invalid = ["", "A*02", "A0201/B0702", "A*99:99", "DRB1*11:01",
               "DQA1*01:02/DQB1*06:02", "E*01:01", "H-2-Db"]
    user = user_csv(tmp_path, *(f"CASSLGQETF,GILGFVFTL,{h},1,," for h in names + invalid),
                    "XXX,,HLA-A*02:01:01:01,0,,")
    hla = report(user)["hla"]
    assert hla["input_rows"] == 25
    assert hla["valid_rows"] == 17
    assert hla["top_15"] == [
        {"allele": "HLA-A*02:01", "count": 2},
        *[{"allele": "HLA-" + name, "count": 1}
          for name in [names[-1], *reversed(names[1:-2])]],
    ]
    assert hla["other"] == 1
    assert sum(a["count"] for a in hla["top_15"]) + hla["other"] == hla["valid_rows"]
    assert hla["loci"] == {
        "denominator": 17, "counts": {"A": 8, "B": 8, "C": 1},
        "fractions": {"A": 8/17, "B": 8/17, "C": 1/17},
    }
    assert hla["invalid_reasons"] == {
        "hla_missing": 1, "hla_low_resolution": 1, "hla_ambiguous_multiple": 1,
        "hla_allele_not_in_release": 1, "hla_class_ii": 1, "hla_class_ii_pair": 1,
        "hla_locus_unsupported": 1, "hla_non_human": 1,
    }


def test_no_valid_values_and_unmapped_species(tmp_path):
    stats = report(user_csv(tmp_path, "XXX,XX,,0,,human", species=False))
    assert stats["species"] == {"mapped": False}
    assert stats["cdr3_length"]["valid_rows"] == stats["epitope_length"]["valid_rows"] == 0
    c = stats["cdr3_length"]
    assert c["valid_input"] == c["eligible_positives"] == dict(denominator=0, counts={}, fractions={})
    assert c["valid_missing_species"] is c["eligible_missing_species"] is None
    assert stats["epitope_length"]["counts"] == {}
    assert stats["hla"]["top_15"] == []
    assert stats["hla"]["other"] == 0
    assert stats["hla"]["loci"] == {
        "denominator": 0, "counts": {"A": 0, "B": 0, "C": 0},
        "fractions": {"A": None, "B": None, "C": None},
    }
    assert stats["cleaning"]["steps"][-1]["remaining"] == 0
    assert stats["cleaning"]["reason_counts"] == {
        "label_not_reliable_positive": 1, "cdr3_unresolved_residue": 1,
        "epitope_nonstandard_residue": 1, "hla_missing": 1,
    }
