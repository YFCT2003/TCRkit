"""Check gap handling and the distinction between allele and protein identity."""
import pytest

from tcrkit import readers
from tcrkit.hla_sequences import resolve_sequences

HLA = "HLA-A*02:01"


def test_bundled_hla_resources_work_offline(monkeypatch):
    def reject_download(url, **kwargs):
        pytest.fail(f"Unexpected HLA download: {url}")

    monkeypatch.setattr(readers, "urlopen", reject_download)
    alleles = {"A*02:01", "B*07:02", "C*01:02"}
    assert alleles <= readers.load_pinned_alleles()
    targets = {"HLA-" + allele for allele in alleles}
    sequences = resolve_sequences(targets)
    assert sequences.keys() == targets
    for pseudo, full in sequences.values():
        assert len(pseudo) == 34
        assert len(full) > len(pseudo)


def test_mature_positions_follow_alignment_not_raw_offsets(synthetic_hla):
    # Insert G before mature position 7, with W at 7 and Y at 171.
    ref = "M" + "A" * 29 + "." + "A" * 335
    seq = "M" + "A" * 29 + "GW" + "A" * 163 + "Y" + "A" * 170
    dna = "ATG" + "GCT" * 29 + "GGTTGG" + "GCT" * 163 + "TAT" + "GCT" * 170 + "TAG"
    names = ["A*02:01:01", "A*02:01:02"]
    with (synthetic_hla / "A_prot.msf").open("w") as stream:
        stream.write("//\n")
        for start in range(0, len(ref), 50):
            stream.write(f"A*01:01:01:01 {ref[start:start+50]}\n")
            for name in names:
                stream.write(f"{name} {seq[start:start+50]}\n")
            stream.write("\n")
    (synthetic_hla / "A_nuc.fasta").write_text(
        "".join(f">HLA:1 {name}\n{dna[:60]}\n{dna[60:]}\n" for name in names))
    assert resolve_sequences({HLA}) == {HLA: ("W" + "A" * 32 + "Y", seq)}


@pytest.mark.parametrize("dna", ["ATGGCT", "ATGGCCTAA", "ATG" + "GGT" * 364 + "TAA",
                                 "ATG" + "GCT" * 364, "GCT" * 365 + "TGA"])
def test_incomplete_or_discordant_sequence(synthetic_hla, dna):
    (synthetic_hla / "A_nuc.fasta").write_text(f">HLA:1 A*02:01:01\n{dna}\n")
    with pytest.raises(readers.InputError, match=r"HLA-A\*02:01"):
        resolve_sequences({HLA})


def test_exclude_suffixes_and_fail_on_distinct_proteins(synthetic_hla):
    for suffix in ["02N", "03"]:
        with (synthetic_hla / "A_prot.msf").open("a") as stream:
            stream.write(f"A*02:01:{suffix} M{'G' * 364}\n")
        with (synthetic_hla / "A_nuc.fasta").open("a") as stream:
            stream.write(f">HLA:2 A*02:01:{suffix}\nATG{'GGT' * 364}TAA\n")
        if suffix == "02N":
            assert resolve_sequences({HLA})[HLA][0] == "A" * 34
        else:
            with pytest.raises(readers.InputError, match="ambiguous"):
                resolve_sequences({HLA})


def test_missing_contact_site_cannot_shift_to_the_next_residue(synthetic_hla):
    sequence = "M" + "A" * 29 + "." + "A" * 334
    path = synthetic_hla / "A_prot.msf"
    path.write_text(f"//\nA*01:01:01:01 M{'A' * 364}\nA*02:01:01 {sequence}\n")
    (synthetic_hla / "A_nuc.fasta").write_text(f">HLA:1 A*02:01:01\nATG{'GCT' * 363}TAA\n")
    with pytest.raises(readers.InputError, match="missing pseudo-sequence position"):
        resolve_sequences({HLA})


def test_corrupt_local_alignment_rejected_before_use(tmp_path, monkeypatch):
    monkeypatch.setattr(readers, "RESOURCE_ROOT", tmp_path / "resources")
    path = tmp_path / "resources" / readers.ALLELE_FILE.parent / "msf/A_prot.msf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"truncated")
    with pytest.raises(readers.InputError, match=r"A_prot.msf.*SHA-256"):
        resolve_sequences({HLA})
