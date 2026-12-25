"""Resolve exported two-field HLA targets against pinned IPD-IMGT/HLA data."""
from __future__ import annotations

from collections import defaultdict
from itertools import product
from pathlib import Path

from tcrkit import readers
from tcrkit.identity import STANDARD_AA

_DIGESTS = {
    "msf/A_prot.msf": "de9fab278060efd66780589b8b4b831b3ec8f96c2fb34ef724650ef922b10cf9",
    "msf/B_prot.msf": "888a7bfa4ab7cb8fe5aeb7e8cb78d88d77895bf19bbb69be59bb7369628af838",
    "msf/C_prot.msf": "da7b9081a30d4f7d01944f61957d2fae9d0882017d2fdd49800aa5ed69006247",
    "fasta/A_nuc.fasta": "b9a35a67a5dc68e9333cf86779b6bd954b1ea3a2765cbc930dab7801f7c47e58",
    "fasta/B_nuc.fasta": "50034affbde69c6be2a88180fbbc24b47e43906fa55cbf588b74dd0855abfa7a",
    "fasta/C_nuc.fasta": "70f70b208f7d61b601169c318a5eaf82a3cde4a7e7fb799c1ec73be669f8f18a",
}
_REFERENCE = {"A": "A*01:01:01:01", "B": "B*07:02:01:01", "C": "C*01:02:01:01"}
# One-based NetMHCpan positions on the mature chain (PMCID: PMC11540059).
_POSITIONS = (7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80, 81,
              84, 95, 97, 99, 114, 116, 118, 143, 147, 150, 152, 156, 158, 159,
              163, 167, 171)
_LEADER = 24  # residues in each of the three alignment references
_CODE = dict(zip(
    ("".join(bases) for bases in product("TCAG", repeat=3)),
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    strict=True,
))


def _resource(name: str) -> Path:
    return readers.pinned_resource(Path(name), _DIGESTS[name])


def _two_field(name: str) -> str:
    return "HLA-" + ":".join(name.split(":")[:2])


def _aligned_proteins(locus: str, targets: set[str]) -> tuple[dict[str, str], list[int]]:
    """Use reference columns so insertions in an allele cannot shift downstream sites."""
    reference = _REFERENCE[locus]
    parts = defaultdict(list)
    with _resource(f"msf/{locus}_prot.msf").open(encoding="ascii") as stream:
        for line in stream:
            if line.strip() == "//":
                break
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            name = fields[0]
            if name == reference or (name[-1].isdigit() and _two_field(name) in targets):
                parts[name].extend(fields[1:])
    proteins = {name: "".join(pieces) for name, pieces in parts.items()}
    indices = [i for i, aa in enumerate(proteins[reference]) if aa != "."]
    return proteins, [indices[_LEADER + pos - 1] for pos in _POSITIONS]


def _coding_sequences(path: Path):
    with path.open(encoding="ascii") as stream:
        name, parts = None, []
        for line in stream:
            if line.startswith(">"):
                if name:
                    yield name, "".join(parts)
                name, parts = line.split()[1], []
            else:
                parts.append(line.strip())
        if name:
            yield name, "".join(parts)


def _matches_complete_cds(dna: str, protein: str) -> bool:
    # A protein record alone can be only a fragment. Require a matching complete
    # translation for the very same higher-resolution allele, including its stop.
    if (not dna.startswith("ATG") or len(dna) != 3 * (len(protein) + 1)
            or _CODE.get(dna[-3:]) != "*" or set(protein) - STANDARD_AA):
        return False
    return all(_CODE.get(dna[i:i + 3]) == protein[i // 3] for i in range(0, len(dna) - 3, 3))


def resolve_sequences(targets: set[str]) -> dict[str, tuple[str, str]]:
    """Return (pseudo, precursor) only when all complete candidates agree."""
    candidates = defaultdict(set)
    for locus in sorted({key[4] for key in targets}):
        proteins, columns = _aligned_proteins(locus, targets)
        for name, dna in _coding_sequences(_resource(f"fasta/{locus}_nuc.fasta")):
            if name not in proteins or _two_field(name) not in targets:
                continue
            aligned = proteins[name]
            full = aligned.replace(".", "")
            if _matches_complete_cds(dna, full):
                pseudo = "".join(aligned[i] for i in columns)
                candidates[_two_field(name)].add((pseudo, full))

    result, issues = {}, []
    for key in sorted(targets):
        pairs = candidates[key]
        if not pairs:
            issues.append(f"{key} (no complete protein)")
        elif len(pairs) > 1:
            issues.append(f"{key} (ambiguous complete proteins)")
        else:
            pseudo, full = next(iter(pairs))
            if set(pseudo) - STANDARD_AA:
                issues.append(f"{key} (missing pseudo-sequence position)")
            else:
                result[key] = pseudo, full
    if issues:
        raise readers.InputError(
            f"IPD-IMGT/HLA {readers.RELEASE} cannot resolve HLA_pseudo and HLA_full for "
            + ", ".join(issues) + ". Check the user --hla allele column. Each exported "
            "two-field allele must identify one complete protein with all 34 positions."
        )
    return result
