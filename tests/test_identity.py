"""Canonical triplet identity and stable identifiers (spec §4.2, §4.3, §4.4, §3.2)."""
import pytest

from tcrkit.identity import (
    ANCHOR_INCLUSIVE,
    ANCHOR_TRIMMED,
    ANCHOR_TRIMMED_CF,
    FORMAT_ASSUMED,
    SOURCE_DECLARED,
    UNDECLARED,
    UNRESOLVED,
    canon_cdr3,
    canon_epitope,
    canon_hla,
    complete_hla_spelling,
    entity_id,
    evidence_id,
    load_alleles,
)

pytestmark = pytest.mark.unit

ALLELES = frozenset({
    "A*02:01", "A*03:01", "B*07:02", "B*58:01", "C*07:02", "A*24:02",
    # existence is checked at every locus, not only the ones the task targets
    "E*01:01", "DRA*01:01", "DRB1*11:01", "DQA1*01:02", "DQB1*06:02",
})


# --- CDR3beta (§4.2) -------------------------------------------------------------------


def test_undeclared_anchor_inclusive_sequence_is_taken_under_the_named_assumption():
    """§4.2.3 B4: accepted as it stands, but the assumption it rests on is recorded."""
    c = canon_cdr3("CASSIRSSYEQYF")
    assert (c.canon, c.reason, c.convention) == ("CASSIRSSYEQYF", "", UNDECLARED)
    assert c.identity_basis == FORMAT_ASSUMED
    assert "default_anchor_inclusive_cf" in c.basis
    assert "not source evidence" in c.basis


def test_declared_anchor_inclusive_sequence_rests_on_the_declaration():
    """§4.2.3 B1: the same sequence, but its identity now has a source declaration behind it."""
    c = canon_cdr3("CASSIRSSYEQYF", ANCHOR_INCLUSIVE)
    assert (c.canon, c.identity_basis, c.atypical_anchor) == (
        "CASSIRSSYEQYF", SOURCE_DECLARED, "")


def test_case_and_whitespace_are_normalised():
    assert canon_cdr3(" cassirssyeqyf ").canon == "CASSIRSSYEQYF"


@pytest.mark.parametrize("raw", ["CATSSTGTGGGETQY", "CASSGTSYGYT", "ASSIRSSYEQYF", "ASSIRSSYEQY",
                                 "CASSLGQAYEQYV"])
def test_undeclared_convention_never_adds_or_removes_anchor_residues(raw):
    """Ruling 7 and §4.2.3 B5: a differing terminal residue is not evidence of a convention.

    `C...YV` is included deliberately: it may be a real TRBJ2-7*02 junction, but with no
    source declaration it is indistinguishable from a trimmed or truncated writing, so V1
    does not release it (final ruling, §4.2.3 B5).
    """
    c = canon_cdr3(raw, UNDECLARED)
    assert (c.canon, c.reason, c.identity_basis) == ("", "cdr3_boundary_unknown", UNRESOLVED)


def test_declared_anchor_trimmed_cf_is_restored_with_its_basis():
    """§4.2.3 B3a: the source states the omitted residues, so restoring them is determinate."""
    c = canon_cdr3("ASSIRSSYEQY", ANCHOR_TRIMMED_CF)
    assert (c.canon, c.convention, c.identity_basis) == (
        "CASSIRSSYEQYF", ANCHOR_TRIMMED_CF, SOURCE_DECLARED)
    assert "the omitted residues are C and F" in c.basis


def test_declared_anchor_trimmed_without_the_residues_is_unresolved():
    """§4.2.3 B3b (final ruling 1): declaring only that the anchors were omitted does not say
    which they were, so no restoration is determinate and nothing is guessed."""
    c = canon_cdr3("ASSIRSSYEQY", ANCHOR_TRIMMED)
    assert (c.canon, c.reason, c.identity_basis) == (
        "", "cdr3_anchor_residues_undeclared", UNRESOLVED)


@pytest.mark.parametrize(
    "raw, end",
    [
        ("CASSLGQAYEQYV", "j_anchor"),   # the TRBJ2-7*02 case: J-PHE 118 replaced by Val
        ("ASSIRSSYEQYF", "c_anchor"),
        ("ASSIRSSYEQYV", "both"),
    ],
)
def test_declared_anchor_inclusive_keeps_an_atypical_anchor_verbatim(raw, end):
    """§4.2.3 B2: under that declaration the terminal residue is real, not a defect. It is
    kept as it stands, flagged, and its eligibility is unaffected."""
    c = canon_cdr3(raw, ANCHOR_INCLUSIVE)
    assert (c.canon, c.reason) == (raw, "")
    assert (c.identity_basis, c.atypical_anchor) == (SOURCE_DECLARED, end)
    assert "not rewritten" in c.basis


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


def test_unknown_convention_is_a_programming_error():
    with pytest.raises(ValueError, match="convention"):
        canon_cdr3("CASSIRSSYEQYF", "anchor_guessed")


# --- Epitope (§4.3) --------------------------------------------------------------------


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
    """§4.3: a modified ligand must not be stripped of its modification and treated as the
    same peptide; mixed case may encode one, so it is kept out of the strict task."""
    modified = canon_epitope("GILGpFVFTL")
    assert (modified.canon, modified.reason) == ("", "epitope_mixed_case")
    assert canon_epitope("GILGFVFTL").canon != modified.canon


# --- HLA (§4.4) ------------------------------------------------------------------------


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


def test_two_field_class_i_allele_is_final_positive_eligible():
    h = canon_hla("HLA-B*07:02", ALLELES)
    assert (h.two_field, h.mhc_class, h.reason) == ("HLA-B*07:02", "I", "")


def test_high_resolution_information_is_kept():
    """§4.4: the two-field allele is the Final Positive requirement; the source's own
    resolution is not thrown away."""
    h = canon_hla("HLA-A*02:01:01:01", ALLELES)
    assert (h.canon, h.two_field) == ("HLA-A*02:01:01:01", "HLA-A*02:01")


def test_syntactically_valid_allele_absent_from_the_release_is_invalid():
    """§4.4: a regular expression is not the only validation; existence comes from the
    pinned IPD-IMGT/HLA release. A renamed or deleted allele lands here too: V1 pins
    Allelelist.txt alone and resolves no historical alias, deferred by §4.4 (Rev 1.3) and
    declared as §12 L15. It is reported, never resolved and never silently accepted."""
    h = canon_hla("HLA-A*02:999", ALLELES)
    assert (h.two_field, h.reason) == ("", "hla_allele_not_in_release")
    assert h.canon == "HLA-A*02:999"  # identity kept for exposure matching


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
    """Section 4.5: Full needs a known restriction; missing, ambiguous or not fully
    specified makes the positive relation Partial instead."""
    assert canon_hla(raw, ALLELES).confirmed is confirmed


# --- Pinned release and identifiers (§3.2, §9) ------------------------------------------


def test_load_alleles_reads_the_pinned_release(mini):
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


def test_evidence_id_separates_assets_and_identical_rows():
    row = ("CASSIRSSYEQYF", "GILGFVFTL", "HLA-A*02:01", "1")
    assert evidence_id("a", row, 0) != evidence_id("b", row, 0)
    assert evidence_id("a", row, 0) != evidence_id("a", row, 1)
    assert evidence_id("a", row, 0) == evidence_id("a", row, 0)


def test_evidence_and_entity_ids_differ_for_the_same_record():
    """§3.2: evidence, canonical entity and sample identifiers need not be the same."""
    row = ("CASSIRSSYEQYF", "GILGFVFTL", "HLA-A*02:01", "1")
    assert evidence_id("a", row, 0) != entity_id("CASSIRSSYEQYF", "GILGFVFTL", "HLA-A*02:01")
