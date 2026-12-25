"""User eligibility is decided after normalization, without discarding evidence."""
import pytest

from tcrkit.cleaning import clean_user, normalize
from tcrkit.readers import CsvInput, read_csv
from tcrkit.reference import build_reference


def clean(tmp_path, *rows):
    path = tmp_path / "samples.csv"
    path.write_text("CDR3beta,Epitope,HLA,Label,chain,tcr_species\n" + "\n".join(rows),
                    encoding="utf-8")
    source = CsvInput(path, dict(cdr3b="CDR3beta", epitope="Epitope", hla="HLA", label="Label",
                                 chain="chain", species="tcr_species"))
    mine = normalize(read_csv(source), frozenset({"A*02:01", "B*07:02"}))
    return clean_user(mine, build_reference(mine, []).binders)


def test_length_filter_uses_canonical_sequence_and_invalid_rows_are_never_donors(tmp_path):
    table = clean(tmp_path, *(f"{seq},GILGFVFTL,A*02:01,1,{chain},human" for seq, chain in [
        ("A" * 7, ""), ("A" * 8, ""), ("D" * 18, ""), ("E" * 19, ""),
        ("", ""), ("AXX", ""), ("CAAAAAAAAF", "TRA"),
    ]))
    assert table["cdr3_length"].tolist() == [9, 10, 20, 21, 0, 0, 0]
    assert table["final_positive_eligible"].tolist() == [False, True, True, False] + [False] * 3
    assert table["as_donor_eligible"].tolist() == [False, True, True, False] + [False] * 3
    assert table["as_donor_rejections"].iloc[0] == ("cdr3_length_out_of_task_range",)
    assert table["reliable_positive"].all()


def test_deduplicate_normalized_triplets_and_isolate_conflicts(tmp_path):
    table = clean(tmp_path,
                  "ASSLGQETQY,GILGFVFTL,A02:01,1,TRB,human",
                  "CASSLGQETQYF,GILGFVFTL,HLA-A*02:01,1,,",
                  "CASSLGQETQYF,GILGFVFTL,B*07:02,0,,",
                  "CASSWWWWWWF,GILGFVFTL,A*02:01,1,,",
                  "ASSWWWWWW,GILGFVFTL,,0,,",
                  "CASSRRRRRRF,GILGFVFTL,A*02:01,1,,",
                  "ASSRRRRRR,GILGFVFTL,A*02:01,0,,")
    assert table["final_positive_eligible"].sum() == 1
    assert table["as_donor_eligible"].sum() == 1
    assert table["conflict_isolated"].tolist() == [False] * 3 + [True] * 4
    assert table["reliable_positive"].sum() == 4


def test_keep_positive_evidence_before_task_filters(tmp_path):
    table = clean(tmp_path,
                  "CASSWWWWWWF,GILGFVFTL,A*02:01,1,,mouse",
                  "CASSRRRRRRF,GILGFVFTL,,1,,human",
                  "CASSYYYYYYF,GILGFVFTL,A*99:99,1,,",
                  "CASSTTTTTTF,GILGFVFTL,A*02:01,1,,",
                  "CASSTTTTTTF,NLVPMVATVK,A*02:01,1,,")
    assert table["reliable_positive"].all()
    assert not table["final_positive_eligible"].any()
    assert table["as_donor_eligible"].tolist() == [False, True, True, False, False]


def test_same_two_field_hla_deduplicates_without_losing_resolution(tmp_path):
    table = clean(tmp_path,
                  "CASSLGQETQYF,GILGFVFTL,A*02:01,1,,",
                  "CASSLGQETQYF,GILGFVFTL,HLA-A*02:01:01:01,1,,",
                  "CASSLGQETQYF,GILGFVFTL,B*07:02,1,,")
    assert table["reliable_positive"].all()
    assert table["hla_canon"].tolist() == ["HLA-A*02:01", "HLA-A*02:01:01:01", "HLA-B*07:02"]
    for prefix in ("final_positive", "as_donor"):
        assert table[f"{prefix}_eligible"].tolist() == [True, False, True]
        assert table[f"{prefix}_rejections"].iloc[1] == ("duplicate_triplet",)


def test_hla_normalization_keeps_tcr_species_and_mhc_species_separate(tmp_path):
    table = clean(tmp_path,
                  "CASSLGQETQYF,GILGFVFTL,A0201,1,,mouse",
                  "CASSWWWWWWF,GILGFVFTL,H-2-Db,1,,human",
                  "CASSRRRRRRF,GILGFVFTL,HLA-A*0201,1,,human",
                  "CASSRRRRRRF,GILGFVFTL,A*2:1,1,,human")
    assert table["hla_two_field"].tolist() == ["HLA-A*02:01", "", "HLA-A*02:01", "HLA-A*02:01"]
    assert table["final_positive_eligible"].tolist() == [False, False, True, False]
    assert table["as_donor_eligible"].tolist() == [False, True, True, False]
    assert table["reliable_positive"].all()


@pytest.mark.parametrize("negative,isolated", [
    ("A0201", [True, True, False]),
    ("B*7:2", [False, True, True]),
    ("HLA-A*02:01:01:01", [True, True, False]),
    ("B*07:02", [False, True, True]),
    ("", [True, True, True]),
    ("A*02", [True, True, True]),
    ("A*99:99", [True, True, True]),
])
def test_conflict_isolation_respects_two_field_restriction(tmp_path, negative, isolated):
    table = clean(tmp_path,
                  "CASSLGQETQYF,GILGFVFTL,A*02:01,1,,",
                  f"CASSLGQETQYF,GILGFVFTL,{negative},0,,",
                  "CASSLGQETQYF,GILGFVFTL,B*07:02,1,,")
    assert table["conflict_isolated"].tolist() == isolated
    for flag in ("final_positive_eligible", "as_donor_eligible"):
        assert table[flag].tolist() == [not value for value in isolated]


@pytest.mark.parametrize("species", [
    "human", "Homo sapiens", "HomoSapiens", "Homo_sapiens", " HOMO-SAPIENS ", "9606",
])
def test_human_species_spellings_keep_positives_and_donors(tmp_path, species):
    table = clean(tmp_path, f"CASSLGQETQYF,GILGFVFTL,A*02:01,1,,{species}")
    assert table["final_positive_eligible"].all()
    assert table["as_donor_eligible"].all()
