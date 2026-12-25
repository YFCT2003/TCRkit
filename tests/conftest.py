"""Tiny offline HLA alignments and matched coding sequences for CSV tests."""
import pytest

from tcrkit import readers


@pytest.fixture
def synthetic_hla(tmp_path, monkeypatch):
    for locus, ref, name, aa, codon in [
        ("A", "A*01:01:01:01", "A*02:01:01", "A", "GCT"),
        ("B", "B*07:02:01:01", "B*07:02:01:01", "G", "GGT"),
    ]:
        protein = "M" + aa * 364
        aligned = {ref: protein, name: protein}
        (tmp_path / f"{locus}_prot.msf").write_text(
            "//\n" + "".join(f"{k} {v}\n" for k, v in aligned.items()), encoding="ascii")
        (tmp_path / f"{locus}_nuc.fasta").write_text(
            f">HLA:1 {name}\nATG{codon * 364}TAA\n", encoding="ascii")
    monkeypatch.setattr(readers, "pinned_resource", lambda name, digest: tmp_path / name.name)
    return tmp_path
