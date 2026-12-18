"""Canonical triplet identity (spec §4.2-§4.4) and stable identifiers (§3.2).

Nothing here guesses. A source value is only rewritten when the rewrite is deterministic
and its basis can be named: a declared writing convention, or a purely syntactic spelling
repair. Anything else keeps its raw value together with a reason code, so that a record
rejected from the strict task still carries whatever canonical identity could be derived
(§4.2: strict-task eligibility and exposure-matching eligibility are separate).

In particular, an anchor convention is never inferred from a terminal residue
(`.scratch/tcrkit-v1/spec.md` ruling 7): a CDR3beta that is not already anchor-inclusive
and whose source declares no convention is `cdr3_boundary_unknown`, not repaired.

CDR3beta boundaries follow the exhaustive table of spec §4.2.3 (Rev 1.4). `C...F` is V1's
default operational compatibility format, not the only biologically legitimate junction
end: IMGT classifies human TRBJ2-7*02 as ORF with J-PHE 118 replaced by Val, so `C...YV`
can be a real junction. What a record's canonical identity rests on is therefore recorded
explicitly in `Cdr3.identity_basis` (§4.2.2), and kept apart from both the retention of the
source record and the benchmark task eligibility of §4.6.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")  # the 20 standard L-amino acids (§4.3)

# Source-declared CDR3beta writing conventions (§4.2.3). A declaration must itself have a
# traceable source basis and must never be made to raise the retention rate (§4.2.3 B2).
ANCHOR_INCLUSIVE = "anchor_inclusive"      # the source publishes anchor-inclusive junctions
ANCHOR_TRIMMED_CF = "anchor_trimmed_cf"    # ... and declares the omitted residues to be C and F
ANCHOR_TRIMMED = "anchor_trimmed"          # ... omitted, but the source does not say which residues
UNDECLARED = "undeclared"
CONVENTIONS = (ANCHOR_INCLUSIVE, ANCHOR_TRIMMED_CF, ANCHOR_TRIMMED, UNDECLARED)

# How a canonical junction was arrived at (§4.2.2). Three states, never omitted.
SOURCE_DECLARED = "source_declared"  # a declared convention, and the conversion is determinate
FORMAT_ASSUMED = "format_assumed"    # undeclared, reads C...F, taken under the default assumption
UNRESOLVED = "unresolved"            # no canonical identity could be established
IDENTITY_BASES = (SOURCE_DECLARED, FORMAT_ASSUMED, UNRESOLVED)

# The one named compatibility assumption V1 still relies on (§4.2.2, §12 L16a). It is an
# assumption about writing format, not source evidence, and is disclosed per record.
DEFAULT_ANCHOR_ASSUMPTION = "default_anchor_inclusive_cf"

# HLA loci. Final Positive Eligibility is restricted to the classical class I loci (§4.4);
# the other loci are still recognised, so that their class is known for donor evidence.
CLASS_I_LOCI = frozenset({"A", "B", "C", "E", "F", "G"})
CLASS_II_LOCI = frozenset(
    {"DRA", "DRB1", "DRB3", "DRB4", "DRB5", "DQA1", "DQA2", "DQB1", "DQB2",
     "DPA1", "DPA2", "DPB1", "DPB2", "DMA", "DMB", "DOA", "DOB"}
)
FINAL_POSITIVE_LOCI = frozenset({"A", "B", "C"})
_LOCI_BY_LENGTH = sorted(CLASS_I_LOCI | CLASS_II_LOCI, key=len, reverse=True)

# Mouse MHC nomenclature, recognised only to report it as such instead of as unparsable.
_NON_HUMAN_MHC = re.compile(r"^(H-?2|RT1|BOLA|SLA|MAMU|PATR|GOGO)[-*]", re.IGNORECASE)
_ALLELE = re.compile(r"^HLA-(?P<locus>[A-Z]+[0-9]?)\*(?P<fields>[0-9]+(?::[0-9]+)*)(?P<suffix>[A-Z])?$")
_GROUP_SUFFIX = frozenset("PG")        # P / G group designations (§4.4)
_EXPRESSION_SUFFIX = frozenset("NQLSCA")  # not normally expressed (§4.4)

# Every reason code this module can emit, with the text reports use (§8.2 data_retention).
REASONS: dict[str, str] = {
    "cdr3_missing": "no CDR3beta value in the source record",
    "cdr3_chain_conflict": "source declares a chain other than TRB for this sequence",
    "cdr3_internal_stop": "stop codon inside the sequence (non-productive)",
    "cdr3_unresolved_residue": "residue outside the 20 standard L-amino acids",
    "cdr3_boundary_unknown": "not anchor-inclusive and the source declares no convention",
    "cdr3_anchor_residues_undeclared": "source declares the anchor residues omitted but not "
                                       "which they are, so their restoration is not determinate "
                                       "(§4.2.3 B3b)",
    "epitope_missing": "no epitope value in the source record",
    "epitope_mixed_case": "mixed case may encode a modification or stereochemistry",
    "epitope_nonstandard_residue": "residue outside the 20 standard L-amino acids",
    "hla_missing": "no HLA value in the source record",
    "hla_non_human": "non-human MHC nomenclature",
    "hla_unparsable": "does not parse as an HLA allele designation",
    "hla_ambiguous_multiple": "several alleles and the ambiguity cannot be resolved",
    "hla_class_ii": "MHC class II allele; V1 defines no strict class II eligibility",
    "hla_class_ii_pair": "MHC class II alpha/beta pair; V1 defines no strict class II eligibility",
    "hla_locus_unsupported": "locus outside HLA-A/B/C",
    "hla_low_resolution": "fewer than two fields (serological group or one-field type)",
    "hla_group_designation": "P or G group designation, not a single allele",
    "hla_abnormal_expression": "expression suffix: not a normally expressed allele",
    "hla_allele_not_in_release": "syntactically valid but absent from the pinned IPD-IMGT/HLA "
                                 "release; V1 resolves no historical alias (§12 L15)",
}


@dataclass(frozen=True, slots=True)
class Cdr3:
    canon: str        # anchor-inclusive junction, '' when none could be derived
    reason: str       # '' when canon is set
    convention: str   # the convention the source declared, as declared
    basis: str        # why canon reads as it does; '' when there is no canonical form
    # What the canonical identity rests on (§4.2.2). `source_declared` means the boundary
    # writing has a source declaration behind it - never that the sequence has been verified
    # biologically, record by record.
    identity_basis: str = UNRESOLVED
    # Which end departs from the C...F compatibility format, for a junction kept as declared
    # (§4.2.3 B2): '', 'c_anchor', 'j_anchor' or 'both'. Does not change eligibility.
    atypical_anchor: str = ""


@dataclass(frozen=True, slots=True)
class Epitope:
    canon: str
    reason: str


@dataclass(frozen=True, slots=True)
class Hla:
    canon: str       # normalised spelling at the source's own resolution, for identity matching
    two_field: str   # two-field classical class I allele, '' unless Final-Positive eligible (§4.4)
    mhc_class: str   # 'I' | 'II' | '' (unknown)
    reason: str      # '' when two_field is set
    basis: str       # spelling repairs applied; '' when the source spelling was already canonical
    # One unambiguous restriction, confirmed allele by allele against the pinned release.
    # False whenever the restriction is missing, ambiguous, below two fields, a group
    # designation or absent from the release - the "HLA 缺失或不完全明确" of §4.5, which makes
    # a positive relation Partial rather than Full.
    confirmed: bool = False


def canon_cdr3(raw: str, convention: str = UNDECLARED, chain: str = "") -> Cdr3:
    """Canonical CDR3beta: the anchor-inclusive TRB junction of §4.2.1 (IMGT 104-118).

    `convention` is what the source declares about its own boundaries; `chain` is the
    source-declared chain, if any. Neither is inferred from the sequence. The five cases of
    §4.2.3 are exhaustive; anything else is `unresolved`.
    """
    if convention not in CONVENTIONS:
        raise ValueError(f"unknown CDR3beta convention {convention!r}; known: {CONVENTIONS}")

    def unresolved(reason: str) -> Cdr3:
        return Cdr3("", reason, convention, "", UNRESOLVED, "")

    seq = "".join(raw.split()).upper()
    if not seq:
        return unresolved("cdr3_missing")
    if chain and chain.upper() not in {"TRB", "B", "BETA", "TCRB"}:
        return unresolved("cdr3_chain_conflict")
    if "*" in seq:
        return unresolved("cdr3_internal_stop")
    if set(seq) - STANDARD_AA:
        return unresolved("cdr3_unresolved_residue")

    starts_c, ends_f = seq.startswith("C"), seq.endswith("F")
    anchor_inclusive = starts_c and ends_f

    if convention == ANCHOR_INCLUSIVE:
        if anchor_inclusive:                                                        # B1
            return Cdr3(seq, "", convention,
                        "source declares anchor_inclusive and the sequence reads C...F",
                        SOURCE_DECLARED, "")
        # B2: the declaration is source evidence about the boundary, so a terminal residue
        # that departs from C...F is an observed residue, not a defect to repair. It is kept
        # verbatim, flagged, and eligibility is unaffected - C...F is only V1's default
        # compatibility format (§4.2.1), and TRBJ2-7*02 shows it is not the only real one.
        if not starts_c and not ends_f:
            end = "both"
        elif not starts_c:
            end = "c_anchor"
        else:
            end = "j_anchor"
        return Cdr3(seq, "", convention,
                    "kept as declared: source declares anchor_inclusive, so the atypical "
                    f"anchor ({end}) is a real residue and is not rewritten",
                    SOURCE_DECLARED, end)

    if convention == ANCHOR_TRIMMED_CF:                                             # B3a
        # The source states which residues it omitted, so restoring them is determinate.
        # A sequence that already reads C...F is the one case where declaration and data
        # could disagree: the declaration is still followed (ruling 7 cuts both ways), and
        # the basis says so, so an auditor can find every such row.
        note = " (the source sequence already read C...F)" if anchor_inclusive else ""
        return Cdr3(f"C{seq}F", "", convention,
                    "anchor residues restored: source declares anchor_trimmed_cf, i.e. that "
                    f"the omitted residues are C and F{note}",
                    SOURCE_DECLARED, "")

    if convention == ANCHOR_TRIMMED:                                                # B3b
        # Declaring only that the anchors were omitted does not say which they were, so no
        # restoration is determinate. V1 does not fall back on "human functional TRBJ always
        # ends in F": TRBJ2-7*02 (ORF) does not, and V1 infers no V/J (§4.2.3 B3).
        return unresolved("cdr3_anchor_residues_undeclared")

    if anchor_inclusive:                                                            # B4
        return Cdr3(seq, "", convention,
                    "no convention declared; the sequence reads C...F and is taken as an "
                    f"anchor-inclusive junction under the {DEFAULT_ANCHOR_ASSUMPTION} "
                    "compatibility assumption, which is not source evidence",
                    FORMAT_ASSUMED, "")
    # B5: ruling 7 - a differing terminal residue is not evidence of a trimmed convention,
    # and an undeclared C...YV is indistinguishable from a trimmed or truncated writing.
    return unresolved("cdr3_boundary_unknown")


def canon_epitope(raw: str) -> Epitope:
    """Canonical epitope: an unmodified linear peptide over the 20 standard residues (§4.3).

    Case and whitespace are normalised deterministically. Mixed case is not normalised
    away: it may encode a modification or stereochemistry, and a modified ligand must not
    be de-modified into the same identity as the plain peptide.
    """
    seq = "".join(raw.split())
    if not seq:
        return Epitope("", "epitope_missing")
    if seq != seq.upper() and seq != seq.lower():
        return Epitope("", "epitope_mixed_case")
    seq = seq.upper()
    if set(seq) - STANDARD_AA:
        return Epitope("", "epitope_nonstandard_residue")
    return Epitope(seq, "")


def complete_hla_spelling(raw: str) -> tuple[str, str]:
    """Repair the two incomplete HLA spellings found in real sources: a missing `HLA-`
    prefix and a missing `*` separator (§4.4). Both repairs are syntactic and the locus
    is matched against the known locus list, so neither invents resolution; the returned
    basis records what was changed. Validation against the pinned release happens after.
    """
    value = "".join(raw.split()).upper()
    repairs = []
    if not value.startswith("HLA-") and any(
        value.startswith(locus) and value[len(locus):len(locus) + 1] in {"*", *"0123456789"}
        for locus in _LOCI_BY_LENGTH
    ):
        value = f"HLA-{value}"
        repairs.append("added HLA- prefix")
    if value.startswith("HLA-") and "*" not in value:
        body = value[4:]
        for locus in _LOCI_BY_LENGTH:
            if body.startswith(locus) and body[len(locus):len(locus) + 1].isdigit():
                value = f"HLA-{locus}*{body[len(locus):]}"
                repairs.append("inserted * separator")
                break
    return value, "; ".join(repairs)


def _canon_one_hla(raw: str, alleles: frozenset[str]) -> Hla:
    value, basis = complete_hla_spelling(raw)
    m = _ALLELE.match(value)
    if m is None:
        reason = "hla_non_human" if _NON_HUMAN_MHC.match(raw.strip()) else "hla_unparsable"
        return Hla("", "", "", reason, basis)

    locus, fields, suffix = m["locus"], m["fields"].split(":"), m["suffix"] or ""
    mhc_class = "I" if locus in CLASS_I_LOCI else "II" if locus in CLASS_II_LOCI else ""
    # Existence is checked at every locus, not only the ones the task targets: it decides
    # whether the restriction is known (§4.5 Full) and is independent of eligibility (§4.4).
    two_field = f"{locus}*{fields[0]}:{fields[1]}" if len(fields) >= 2 else ""
    confirmed = not suffix and two_field in alleles

    if suffix in _GROUP_SUFFIX:
        reason = "hla_group_designation"
    elif suffix in _EXPRESSION_SUFFIX:
        reason = "hla_abnormal_expression"
    elif not two_field:
        reason = "hla_low_resolution"
    elif not confirmed:
        reason = "hla_allele_not_in_release"
    elif locus not in FINAL_POSITIVE_LOCI:
        reason = "hla_class_ii" if mhc_class == "II" else "hla_locus_unsupported"
    else:
        return Hla(value, f"HLA-{two_field}", mhc_class, "", basis, True)
    return Hla(value, "", mhc_class, reason, basis, confirmed)


def canon_hla(raw: str, alleles: frozenset[str]) -> Hla:
    """Resolve an HLA restriction against the pinned IPD-IMGT/HLA release (§4.4).

    A regular expression only decides syntax; existence is decided by `alleles`, the
    two-field allele set of the pinned release. `two_field` is set only for a unique,
    valid, normally expressed two-field HLA-A/B/C allele - the Final Positive requirement.
    `canon` keeps the source's own resolution so that a record which is not Final-Positive
    eligible still has an HLA identity for exposure matching.

    V1 pins `Allelelist.txt` alone and resolves no historical alias, so an allele that was
    renamed or deleted is reported as absent from the release rather than resolved: the
    record is kept with a locatable reason and loses Final Positive Eligibility. Deferred
    to a later version by §4.4 (Rev 1.3) and declared as §12 L15.
    """
    if not "".join(raw.split()):
        return Hla("", "", "", "hla_missing", "")
    parts = [p for p in re.split(r"[/,]", raw) if "".join(p.split())]
    if len(parts) == 1:
        return _canon_one_hla(parts[0], alleles)

    resolved = [_canon_one_hla(p, alleles) for p in parts]
    canon = "/".join(h.canon or "".join(p.split()).upper() for h, p in zip(resolved, parts))
    basis = "; ".join(dict.fromkeys(h.basis for h in resolved if h.basis))
    classes = {h.mhc_class for h in resolved}
    if classes == {"II"}:
        # An alpha/beta pair is one restriction and reliable evidence of class II, even
        # though V1 defines no strict class II eligibility rules (§4.4). Several class I
        # alleles instead are alternatives, i.e. an ambiguity, and never a known restriction.
        return Hla(canon, "", "II", "hla_class_ii_pair", basis, all(h.confirmed for h in resolved))
    return Hla(canon, "", "", "hla_ambiguous_multiple", basis)


def load_alleles(allelelist: Path) -> frozenset[str]:
    """Two-field allele names of a pinned IPD-IMGT/HLA release, from its Allelelist.txt."""
    names = set()
    with open(allelelist, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or line.startswith("AlleleID"):
                continue
            allele = line.strip().split(",")[-1]
            locus, _, fields = allele.partition("*")
            field = fields.split(":")
            if locus and len(field) >= 2:
                names.add(f"{locus}*{field[0]}:{field[1]}")
    if not names:
        raise ValueError(f"{allelelist}: no allele names found")
    return frozenset(names)


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def entity_id(cdr3_canon: str, epitope_canon: str, hla_canon: str) -> str:
    """Identity of a Canonical Entity: a function of the canonical triplet alone, so it is
    stable across runs and input orderings and never a CSV row number (§3.2)."""
    return _digest("entity", cdr3_canon, epitope_canon, hla_canon)


def example_id(split: str, label: int, cdr3_canon: str, epitope_canon: str,
               hla_canon: str) -> str:
    """Identity of a Benchmark Example: its split, its label and its canonical triplet. A
    function of content alone, so it is never a CSV row number (§3.2, §8.2)."""
    return _digest("example", split, str(label), cdr3_canon, epitope_canon, hla_canon)


def atomic_group_id(sequences: Iterable[str]) -> str:
    """Identity of an Atomic Group: a function of its member sequences alone, so the same
    component gets the same id across runs and input orderings (§3.2, §5.3)."""
    return _digest("atomic_group", *sorted(set(sequences)))


def evidence_id(asset_id: str, source_values: tuple[str, ...], occurrence: int) -> str:
    """Identity of an Evidence Record: its source asset and its raw values. `occurrence`
    distinguishes rows of one asset whose source values are identical in every column,
    which are interchangeable, so the set of ids does not depend on input order (§3.2)."""
    return _digest("evidence", asset_id, *source_values, str(occurrence))
