"""Canonical triplet identity and stable identifiers."""
from pathlib import Path

import pytest

from tcrkit.identity import (
    canon_cdr3,
    canon_epitope,
    canon_hla,
    complete_hla_spelling,
    entity_id,
    load_alleles,
)

pytestmark = pytest.mark.unit

ALLELES = frozenset({
    "A*02:01", "A*03:01", "B*07:02", "B*58:01", "C*07:02", "A*24:02",
    # existence is checked at every locus, not only the ones the task targets
    "E*01:01", "DRA*01:01", "DRB1*11:01", "DQA1*01:02", "DQB1*06:02",
})


# CDR3beta


@pytest.mark.parametrize("raw,expected,padded", [
    (" cassirssyeqyf ", "CASSIRSSYEQYF", False),
    ("CASSLGQAYEQYV", "CASSLGQAYEQYV", False),
    ("CATSSTGTGGGETQY", "CATSSTGTGGGETQY", False),
    ("ASSIRSSYEQY", "CASSIRSSYEQYF", True),
    ("ASSIRSSYEQYF", "CASSIRSSYEQYFF", True),
])
def test_first_c_is_the_only_boundary_test(raw, expected, padded):
    result = canon_cdr3(raw)
    assert (result.canon, result.padded, result.reason) == (expected, padded, "")
    assert canon_cdr3(result.canon).canon == expected


@pytest.mark.parametrize(
    "raw, reason",
    [
        ("", "cdr3_missing"),
        ("   ", "cdr3_missing"),
        ("CASS*YEQYF", "cdr3_internal_stop"),
        ("CASSXXXEQYF", "cdr3_unresolved_residue"),
        ("CASS-IRSSYEQYF", "cdr3_unresolved_residue"),
    ],
)
def test_sequences_excluded_from_the_strict_task(raw, reason):
    c = canon_cdr3(raw)
    assert (c.canon, c.reason) == ("", reason)


def test_declared_chain_other_than_trb_is_a_conflict():
    assert canon_cdr3("CAVDIETSGSRLTF", chain="TRA").reason == "cdr3_chain_conflict"
    assert canon_cdr3("CASSIRSSYEQYF", chain="TRB").canon == "CASSIRSSYEQYF"


# Epitope


def test_epitope_case_and_whitespace_normalised():
    assert canon_epitope(" gilgfvftl ").canon == "GILGFVFTL"
    assert canon_epitope("GIL GFV FTL").canon == "GILGFVFTL"


@pytest.mark.parametrize(
    "raw, reason",
    [
        ("", "epitope_missing"),
        ("GILGFVFTX", "epitope_nonstandard_residue"),
        ("GILGFVFTL+P", "epitope_nonstandard_residue"),
        ("NLVPMVATV(2)", "epitope_nonstandard_residue"),
    ],
)
def test_ligands_outside_the_strict_task(raw, reason):
    e = canon_epitope(raw)
    assert (e.canon, e.reason) == ("", reason)


def test_mixed_case_is_not_de_modified_into_the_plain_peptide():
    """A modified ligand must not be stripped of its modification and treated as the
    same peptide; mixed case may encode one, so it is kept out of the strict task."""
    modified = canon_epitope("GILGpFVFTL")
    assert (modified.canon, modified.reason) == ("", "epitope_mixed_case")
    assert canon_epitope("GILGFVFTL").canon != modified.canon


# HLA


@pytest.mark.parametrize(
    "raw, repair",
    [
        ("HLA-A02:01", "inserted * separator"),
        ("A*02:01", "added HLA- prefix"),
        ("DQA1*01:02", "added HLA- prefix"),
        ("HLA-A*02:01", ""),
    ],
)
def test_incomplete_spellings_are_completed_deterministically_with_a_basis(raw, repair):
    value, basis = complete_hla_spelling(raw)
    assert value.startswith("HLA-") and "*" in value
    assert basis == repair


def test_both_incomplete_spellings_resolve_to_the_same_allele():
    assert canon_hla("HLA-A02:01", ALLELES).two_field == canon_hla("A*02:01", ALLELES).two_field == "HLA-A*02:01"
    assert canon_hla("HLA-A02:01", ALLELES).basis == "inserted * separator"


@pytest.mark.parametrize("raw", [
    "A0201", "A*0201", "HLA-A0201", "HLA-A*0201", "A:02:01",
    "hla-a:02:01", "A*2:1", "HLA-A*02:1", " a*02 : 01 ",
])
def test_alternate_hla_spellings(raw):
    h = canon_hla(raw, ALLELES)
    assert h.canon == h.two_field == "HLA-A*02:01"
    assert h.confirmed and h.reason == ""


def test_compact_high_resolution_and_three_digit_fields_are_preserved():
    h = canon_hla("A02010101", ALLELES)
    assert (h.canon, h.two_field) == ("HLA-A*02:01:01:01", "HLA-A*02:01")
    assert canon_hla("A*02:101", {"A*02:101"}).two_field == "HLA-A*02:101"


@pytest.mark.parametrize("raw", [
    "A2", "A*02", "A0201/B0702", "A0201,B0702", "A*02:01(K66A)",
    "Mamu-A*02:01", "A*02:01Z", "A*0201N", "A*0201P", "A*02:01:XX",
    "A*08:01", "A*02:15", "A*02:01;B*07:02", "A*02:01+ B*07:02",
    "HLA", "H2", "DR", "MHC-I", "HLA-A", "HLA-DQ2.5", "A02",
])
def test_no_implicit_alleles_for_unresolved_or_modified_names(raw):
    h = canon_hla(raw, ALLELES)
    assert not h.two_field and not h.confirmed and h.reason


def test_nonhuman_haplotype_and_compact_class_ii_do_not_become_targets():
    assert canon_hla("H-2-IAb", ALLELES).reason == "hla_non_human"
    h = canon_hla("DRB1*1101", ALLELES)
    assert (h.reason, h.mhc_class, h.confirmed) == ("hla_class_ii", "II", True)


def test_two_field_class_i_allele_is_final_positive_eligible():
    h = canon_hla("HLA-B*07:02", ALLELES)
    assert (h.two_field, h.mhc_class, h.reason) == ("HLA-B*07:02", "I", "")


def test_high_resolution_information_is_kept():
    """Keep the source resolution alongside the two-field output."""
    h = canon_hla("HLA-A*02:01:01:01", ALLELES)
    assert (h.canon, h.two_field) == ("HLA-A*02:01:01:01", "HLA-A*02:01")


def test_syntactically_valid_allele_absent_from_the_release_is_invalid():
    """A well-formed name must still exist in the pinned release."""
    h = canon_hla("HLA-A*02:999", ALLELES)
    assert (h.two_field, h.reason) == ("", "hla_allele_not_in_release")
    assert h.canon == "HLA-A*02:999"  # preserve the input spelling


@pytest.mark.parametrize(
    "raw, reason, mhc_class",
    [
        ("", "hla_missing", ""),
        ("H-2-Db", "hla_non_human", ""),
        ("H2-Kb", "hla_non_human", ""),
        ("CASSIRSSYEQYF", "hla_unparsable", ""),
        ("HLA-A2", "hla_low_resolution", "I"),
        ("HLA-A*02", "hla_low_resolution", "I"),
        ("HLA-A*02:01P", "hla_group_designation", "I"),
        ("HLA-A*02:01:01G", "hla_group_designation", "I"),
        ("HLA-A*24:02:01:02L", "hla_abnormal_expression", "I"),
        ("HLA-E*01:01", "hla_locus_unsupported", "I"),
        ("DRB1*11:01", "hla_class_ii", "II"),
        ("DQA1*01:02/DQB1*06:02", "hla_class_ii_pair", "II"),
        ("DRA*01:01/DRB1*11:01", "hla_class_ii_pair", "II"),
        ("HLA-A*02:01/HLA-B*07:02", "hla_ambiguous_multiple", ""),
        ("DQB1*99:99", "hla_allele_not_in_release", "II"),
    ],
)
def test_restrictions_without_final_positive_eligibility(raw, reason, mhc_class):
    h = canon_hla(raw, ALLELES)
    assert (h.two_field, h.reason, h.mhc_class) == ("", reason, mhc_class)


def test_class_ii_pair_keeps_an_identity_for_matching():
    assert canon_hla("DQA1*01:02/DQB1*06:02", ALLELES).canon == "HLA-DQA1*01:02/HLA-DQB1*06:02"


@pytest.mark.parametrize(
    "raw, confirmed",
    [
        ("HLA-A*02:01", True),            # a unique, valid, two-field restriction
        ("HLA-A*02:01:01:01", True),      # the same restriction at higher resolution
        ("DRB1*11:01", True),             # known restriction, outside the loci of the task
        ("DQA1*01:02/DQB1*06:02", True),  # one alpha/beta pair is one restriction
        ("", False),
        ("HLA-A*02", False),              # not fully specified
        ("HLA-A*02:01P", False),          # a group, not an allele
        ("HLA-A*24:02:01:02L", False),    # not normally expressed
        ("HLA-A*02:999", False),          # not in the release
        ("HLA-A*02:01/HLA-B*07:02", False),  # alternatives, i.e. an ambiguity
        ("H-2-Db", False),
    ],
)
def test_confirmed_marks_a_restriction_the_release_knows(raw, confirmed):
    """Only fully specified, verified restrictions are confirmed."""
    assert canon_hla(raw, ALLELES).confirmed is confirmed


# Pinned release and identifiers


def test_load_alleles_reads_the_pinned_release():
    mini = Path(__file__).parent / "fixtures/mini"
    alleles = load_alleles(mini / "resources" / "ipd_imgt_hla" / "3.66.0" / "Allelelist.txt")
    assert "A*02:01" in alleles
    assert "A*02:999" not in alleles


def test_load_alleles_rejects_an_empty_list(tmp_path):
    empty = tmp_path / "Allelelist.txt"
    empty.write_text("# version: IPD-IMGT/HLA 3.66.0\nAlleleID,Allele\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no allele names"):
        load_alleles(empty)


def test_entity_id_is_a_function_of_the_canonical_triplet_only():
    a = entity_id("CASSIRSSYEQYF", "GILGFVFTL", "HLA-A*02:01")
    assert a == entity_id("CASSIRSSYEQYF", "GILGFVFTL", "HLA-A*02:01")
    assert a != entity_id("CASSIRSSYEQYF", "GILGFVFTL", "")
    assert a != entity_id("CASSIRSSYEQYF", "NLVPMVATV", "HLA-A*02:01")
