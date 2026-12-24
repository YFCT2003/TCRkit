"""Canonical CDR3beta, epitope and HLA identities and stable identifiers."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")  # the 20 standard L-amino acids

BETA_CHAINS = {"TRB", "B", "BETA", "TCRB", "\u0392"}


# Targets require classical class I loci. Other loci still inform donor ranking.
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
_GROUP_SUFFIX = frozenset("PG")        # P / G group designations
_EXPRESSION_SUFFIX = frozenset("NQLSCA")  # not normally expressed


@dataclass(frozen=True, slots=True)
class Cdr3:
    canon: str
    reason: str = ""
    padded: bool = False


@dataclass(frozen=True, slots=True)
class Epitope:
    canon: str
    reason: str


@dataclass(frozen=True, slots=True)
class Hla:
    canon: str       # normalised spelling at the source's own resolution, for identity matching
    two_field: str   # verified classical class I allele, empty for ineligible targets
    mhc_class: str   # 'I' | 'II' | '' (unknown)
    reason: str      # '' when two_field is set
    basis: str       # spelling repairs applied; '' when the source spelling was already canonical
    # Missing, ambiguous or unverified restrictions cannot rule out label conflicts
    # with a different HLA for the same receptor and peptide.
    confirmed: bool = False


def canon_cdr3(raw: str, *, chain: str = "") -> Cdr3:
    """Use the leading C heuristic on valid beta sequences only.

    Trimmed sequences still starting with C may miss padding, and complete
    non-C sequences may be padded twice. The last residue is never a test.
    """
    seq = "".join(raw.split()).upper()
    if not seq:
        return Cdr3("", "cdr3_missing")
    if chain.strip() and chain.strip().upper() not in BETA_CHAINS:
        return Cdr3("", "cdr3_chain_conflict")
    if "*" in seq:
        return Cdr3("", "cdr3_internal_stop")
    if set(seq) - STANDARD_AA:
        return Cdr3("", "cdr3_unresolved_residue")
    if not seq.startswith("C"):
        return Cdr3(f"C{seq}F", padded=True)
    return Cdr3(seq)


def canon_epitope(raw: str) -> Epitope:
    """Canonical epitope: an unmodified linear peptide over the 20 standard residues.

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
    prefix and a missing `*` separator. Both repairs are syntactic and the locus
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
    # Check identity at every locus, including those ineligible as targets.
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
    """Check the two-field allele against the pinned IPD-IMGT/HLA release.

    Preserve the source resolution in canon. Only an unambiguous, eligible
    HLA-A/B/C allele receives a two_field value. The pinned list does not
    supply historical aliases for renamed or deleted alleles.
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
        # though V1 defines no strict class II eligibility rules. Several class I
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
    """Identify a normalized triplet independently of row order."""
    return _digest("entity", cdr3_canon, epitope_canon, hla_canon)


def atomic_group_id(sequences: Iterable[str]) -> str:
    """Derive a stable group ID from its members."""
    return _digest("atomic_group", *sorted(set(sequences)))
