import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
import yaml

from tcrkit.io import sha256_file
from tcrkit.run import run

FIXTURES = Path(__file__).parent / "fixtures"

# Writing a corpus or a reference history over the mini fixture: the input files and the
# checksums and counts their manifest declares have to stay in step, or `validate` rejects
# them, so these keep the two together.
CORPUS_HEADER = ("cdr3_beta,peptide,mhc,label,study,chain,tcr_species,upstream_id,"
                 "publication,note,antigen")
REFERENCE_HEADER = "CDR3,MT_pep,HLA_type,Label,HLA_sequence,peplen"
A2 = "HLA-A*02:01"


@pytest.fixture
def mini(tmp_path):
    """A writable copy of tests/fixtures/mini; returns its directory."""
    dst = tmp_path / "mini"
    shutil.copytree(FIXTURES / "mini", dst)
    return dst


def edit_yaml(path, fn):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def edit_json(path, fn):
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def row(cdr3, epitope, hla=A2, label=1, study="s1", antigen=""):
    """One corpus row in the mini fixture's `generic_table` schema.

    `antigen` is the source's own antigen-category declaration for this epitope; empty means
    the source declares none, which §6.3 reads as no category evidence.
    """
    return f"{cdr3},{epitope},{hla},{label},{study},,,,,row,{antigen}"


def ref_row(cdr3, epitope, hla="HLA-A02:01", label=1):
    """One reference-history row in the `piste` schema."""
    return f"{cdr3},{epitope},{hla},{label},SEQ,9.0"


def _counts(rows):
    return {"row_count": len(rows), "accepted_count": len(rows),
            "label_counts": dict(Counter(r.split(",")[3] for r in rows))}


def write_corpus(mini, rows):
    """Replace the fixture's corpus with these rows, manifest kept honest."""
    path = mini / "corpus.csv"
    path.write_text("\n".join([CORPUS_HEADER, *rows]) + "\n", encoding="utf-8", newline="\n")
    edit_json(mini / "corpus_manifest.json", lambda m: m["inputs"][0].update(
        sha256=sha256_file(path), expected_counts=_counts(rows)))
    return list(rows)


def write_reference(mini, train=(), validation=(), test=(), coverage="declared_complete"):
    """Replace the fixture's three reference assets, manifest kept honest."""
    assets = (("ref_train.csv", list(train)), ("ref_val.csv", list(validation)),
              ("ref_test.csv", list(test)))
    for name, rows in assets:
        (mini / name).write_text("\n".join([REFERENCE_HEADER, *rows]) + "\n",
                                 encoding="utf-8", newline="\n")

    def update(manifest):
        manifest["reference_model"]["coverage_status"] = coverage
        for entry, (name, rows) in zip(manifest["inputs"], assets):
            entry["sha256"] = sha256_file(mini / name)
            entry["expected_counts"] = _counts(rows)

    edit_json(mini / "reference_manifest.json", update)


# --- the end-to-end acceptance corpus (Ticket 08) ---------------------------------------
#
# The mini fixture's own corpus has no legal split: §3.1 [H] lets only the User Corpus
# furnish AS donors, and Training alone would need more non-binders of GILGFVFTL than the
# fixture holds (the same reason test_split.py writes its own corpus). The fixture's rows
# are the Stage 1 branch catalogue and the counts several tests read off them, so they stay
# as they are; the end-to-end runs write this corpus over them instead, keeping the
# fixture's reference history, pinned resources and configuration.
#
# What it adds over the fixture: enough donor-only receptors for every split (§5.4.2), one
# epitope in several Atomic Groups so Internal can be seen in Training, a second epitope for
# External, and the two Rev 1.4 boundary shapes - an undeclared `C...YV` and an
# anchor-trimmed form - whose end-to-end handling flips with the source's declaration.

# Reliable positives for a 10-mer: the task's epitope length keeps them out of the final
# positives while they stay AS Donor eligible (§4.6), and they bind none of the task
# epitopes, so they are the legal donors §5.4.2 counts. Their epitope is what carries the
# antigen category (§6.3 resolves it at the canonical epitope), so one donor epitope
# declares one and the other declares none: the first gives Tier 3 negatives against the
# task's Influenza and HHV targets, the second Tier 4, since Unknown is not Different (§6.2).
ACCEPTANCE_DONORS = [
    row("CASS" + letter * 8 + "F", epitope, antigen=antigen)
    for letter, epitope, antigen in zip("QKHGILEDPA",
                                        ["NLVPMVATVK"] * 5 + ["KLGGALQAKK"] * 5,
                                        ["HIV"] * 5 + [""] * 5)
]

ACCEPTANCE_CORPUS = [
    row("CASSLAPGATNEKLFF", "GILGFVFTL", antigen="Influenza"),
    row("CASSWWWWWWWWF", "GILGFVFTL", antigen="Influenza"),
    row("CASSMMMMMMMMF", "GILGFVFTL", antigen="Influenza"),
    row("CASSTTTTTTTTF", "GILGFVFTL", antigen="Influenza"),
    row("CASSYYYYYYYYF", "NLVPMVATV", antigen="HHV"),
    row("CASSRRRRRRRRF", "NLVPMVATV", antigen="HHV"),
    # §4.2.3 B5 / B2: an atypical J anchor. Undeclared it establishes no canonical identity;
    # under a declared `anchor_inclusive` convention the V is a real residue.
    row("CASSLGQAYEQYV", "GILGFVFTL", antigen="Influenza"),
    # §4.2.3 B3a / B3b: an anchor-trimmed form. Only `anchor_trimmed_cf` says which residues
    # were omitted, and only then may they be restored.
    row("ASSLWEKLAKNIQY", "GILGFVFTL", antigen="Influenza"),
    *ACCEPTANCE_DONORS,
]

# A reference record that constrains nothing: an artificial negative (so no PKB relation,
# §4.1.6) in the `test` split (so no Development Exposure, §4.8), on an epitope of its own.
NEUTRAL_REFERENCE = ref_row("CASSNNNNNNNNF", "AAAAAAAAA", label=0)


def acceptance_run(mini, corpus=ACCEPTANCE_CORPUS, out="runs", **reference):
    """Write the acceptance corpus and a reference history, then run Stages 1-4."""
    write_corpus(mini, corpus)
    write_reference(mini, **(reference or {"test": [NEUTRAL_REFERENCE]}))
    return run(mini / "config.yaml", mini.parent / out, mini / "resources")
