import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
import yaml

from tcrkit.io import sha256_file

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
