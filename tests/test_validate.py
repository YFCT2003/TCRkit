"""Input manifests and pinned resources, checked before any scientific processing (spec §3.1, §4.8, §9)."""
import pytest

from conftest import edit_json, edit_yaml
from tcrkit.config import ConfigError
from tcrkit.io import InputError, sha256_file
from tcrkit.run import validate

pytestmark = pytest.mark.unit


def run_validate(mini):
    return validate(mini / "config.yaml", mini / "resources")


def test_fixture_validates(mini):
    v = run_validate(mini)
    assert v.ipd_dir == mini / "resources" / "ipd_imgt_hla" / "3.66.0"
    assert [a["asset_id"] for a in v.assets] == [
        "mini.corpus",
        "mini_ref.train",
        "mini_ref.validation",
        "mini_ref.test",
    ]
    assert sum(a["row_count"] for a in v.assets) == 38


def test_source_record_fields(mini):
    """§3.1: name, version, acquisition date, URL, checksum, parsed count, column mapping,
    label semantics and known coverage gaps are recorded for every source."""
    corpus, train = run_validate(mini).assets[:2]
    assert corpus["source"] == "mini_corpus"
    assert corpus["dataset_version"] == "2026-12-12"
    assert corpus["acquisition_date"] == "2026-12-12"
    assert corpus["source_url"] is None
    assert corpus["sha256"].startswith("457047a0")
    assert corpus["accepted_count"] == 26
    assert corpus["column_mapping"]["cdr3b"] == "cdr3_beta"
    assert corpus["column_mapping"]["upstream_record_id"] == "upstream_id"
    assert corpus["label_semantics"]["1"] == "experimental_positive"
    assert corpus["known_coverage_gaps"] == ["hand-written test fixture"]

    # piste adapter supplies its own mapping; undeclared metadata stays unknown (None), not
    # invented -- in particular unknown coverage gaps are not reported as "no gaps" ([])
    assert train["column_mapping"]["cdr3b"] == "CDR3"
    assert train["acquisition_date"] is None
    assert train["known_coverage_gaps"] is None
    assert train["model_id"] == "mini_ref"
    assert train["model_version"] is None
    assert train["split"] == "train"


def test_declared_empty_coverage_gaps_kept_distinct_from_unknown(mini):
    edit_json(mini / "reference_manifest.json", lambda m: m["reference_model"].update(known_coverage_gaps=[]))
    assert run_validate(mini).assets[1]["known_coverage_gaps"] == []


def test_checkpoint_is_not_manifest_metadata(mini):
    """Spec §3.1 (Rev 1.1): TCRkit does not record model checkpoints or weights."""
    edit_json(mini / "reference_manifest.json", lambda m: m["reference_model"].update(checkpoint="x.pt"))
    with pytest.raises(InputError, match="checkpoint"):
        run_validate(mini)


@pytest.mark.parametrize("status", ["verified_complete", "declared_complete", "partial", "unavailable"])
def test_coverage_status_preserved(mini, status):
    """§4.8: coverage_status is read and kept as declared; no downgrade here."""
    edit_json(mini / "reference_manifest.json", lambda m: m["reference_model"].update(coverage_status=status))
    v = run_validate(mini)
    assert {a["coverage_status"] for a in v.assets if a["role"] == "reference_model"} == {status}


def test_unknown_coverage_status_rejected(mini):
    edit_json(mini / "reference_manifest.json", lambda m: m["reference_model"].update(coverage_status="complete"))
    with pytest.raises(InputError, match="coverage_status"):
        run_validate(mini)


@pytest.mark.parametrize("split", ["dev", "val", "Train", "", None])
def test_reference_split_must_be_train_validation_test(mini, split):
    edit_json(mini / "reference_manifest.json", lambda m: m["inputs"][1].update(split=split))
    with pytest.raises(InputError, match="split"):
        run_validate(mini)


@pytest.mark.parametrize("split", ["train", "test", None])
def test_corpus_inputs_must_not_carry_split(mini, split):
    """§3.1: split is a reference model's historical role; a user corpus has none."""
    edit_json(mini / "corpus_manifest.json", lambda m: m["inputs"][0].update(split=split))
    with pytest.raises(InputError, match="split"):
        run_validate(mini)


def test_sha256_mismatch_names_file(mini):
    with open(mini / "ref_val.csv", "a", encoding="utf-8") as f:
        f.write("CASSX,AAAAAAAAA,HLA-A02:01,1,X,9.0\n")
    with pytest.raises(InputError, match=r"ref_val\.csv.*sha256"):
        run_validate(mini)


@pytest.mark.parametrize(
    "counts, expected",
    [
        ({"row_count": 4}, r"row_count: expected 4, found 7"),
        ({"accepted_count": 2}, r"accepted_count: expected 2, found 7"),
        ({"label_counts": {"0": 2, "1": 1}}, r"label_counts: expected \{'0': 2, '1': 1\}, found \{'0': 2, '1': 5\}"),
    ],
)
def test_expected_counts_mismatch_names_file_and_difference(mini, counts, expected):
    edit_json(mini / "reference_manifest.json", lambda m: m["inputs"][0]["expected_counts"].update(counts))
    with pytest.raises(InputError, match=r"ref_train\.csv.*" + expected):
        run_validate(mini)


def test_zero_count_label_in_manifest_matches(mini):
    edit_json(mini / "corpus_manifest.json", lambda m: m["inputs"][0]["expected_counts"]["label_counts"].update({"2": 0}))
    edit_json(mini / "corpus_manifest.json", lambda m: m["corpus"]["label_semantics"].update({"2": "not_measured"}))
    run_validate(mini)


def test_undeclared_label_is_an_input_error(mini):
    """§3.1: a label value with no declared meaning makes the file uninterpretable; it is not
    silently dropped (which would mix label mapping into row acceptance)."""
    edit_json(mini / "corpus_manifest.json", lambda m: m["corpus"]["label_semantics"].pop("0"))
    with pytest.raises(InputError, match=r"corpus\.csv.*\['0'\].*no declared meaning"):
        run_validate(mini)


def test_rows_with_missing_fields_are_still_source_records(mini):
    """Quality curation is Stage 1's job: a row with an empty HLA is still read and counted."""
    corpus = run_validate(mini).assets[0]
    assert corpus["row_count"] == corpus["accepted_count"] == 26  # one fixture row has no HLA


def test_malformed_file_is_an_input_error(mini):
    with open(mini / "ref_val.csv", "a", encoding="utf-8") as f:
        f.write("A,B,C,1,D,9.0,EXTRA,FIELDS\n")
    digest = sha256_file(mini / "ref_val.csv")
    edit_json(mini / "reference_manifest.json", lambda m: m["inputs"][1].update(sha256=digest))
    with pytest.raises(InputError, match=r"ref_val\.csv.*Expected 6 fields"):
        run_validate(mini)


def test_missing_file(mini):
    (mini / "ref_test.csv").unlink()
    with pytest.raises(InputError, match=r"ref_test\.csv"):
        run_validate(mini)


def test_unknown_manifest_key_rejected(mini):
    edit_json(mini / "reference_manifest.json", lambda m: m["inputs"][0].update(sha265="x"))
    with pytest.raises(InputError, match="sha265"):
        run_validate(mini)


def test_unknown_adapter(mini):
    edit_json(mini / "reference_manifest.json", lambda m: m["inputs"][0].update(adapter="nope"))
    with pytest.raises(InputError, match="adapter 'nope'"):
        run_validate(mini)


def test_generic_table_requires_mapped_columns(mini):
    edit_json(mini / "corpus_manifest.json", lambda m: m["inputs"][0]["column_mapping"].update(cdr3b="cdr3"))
    with pytest.raises(InputError, match=r"corpus\.csv.*'cdr3'"):
        run_validate(mini)


def test_generic_table_requires_column_mapping(mini):
    edit_json(mini / "corpus_manifest.json", lambda m: m["inputs"][0].pop("column_mapping"))
    with pytest.raises(InputError, match="column_mapping"):
        run_validate(mini)


def test_reference_data_not_accepted_as_corpus(mini):
    """§3.1: reference history is never silently mixed into the user corpus."""
    edit_yaml(mini / "config.yaml", lambda d: d["inputs"].update(corpus_manifest="reference_manifest.json"))
    with pytest.raises(InputError, match="corpus"):
        run_validate(mini)


def test_duplicate_asset_id_rejected(mini):
    edit_json(mini / "reference_manifest.json", lambda m: m["inputs"][1].update(asset_id="mini_ref.train"))
    with pytest.raises(InputError, match="mini_ref.train"):
        run_validate(mini)


def test_config_errors_come_first(mini):
    edit_yaml(mini / "config.yaml", lambda d: d.update(surprise=1))
    with pytest.raises(ConfigError):
        run_validate(mini)


def test_ipd_release_not_present(mini):
    """§9: the configured IPD-IMGT/HLA release must be the one actually on disk."""
    edit_yaml(mini / "config.yaml", lambda d: d["resources"].update(ipd_imgt_hla_release="3.67.0"))
    with pytest.raises(InputError, match=r"3\.67\.0.*available: 3\.66\.0"):
        run_validate(mini)


def test_ipd_release_content_mismatch(mini):
    """§9: a directory named for one release holding another release's data is never used."""
    allelelist = mini / "resources" / "ipd_imgt_hla" / "3.66.0" / "Allelelist.txt"
    allelelist.write_text(
        allelelist.read_text(encoding="utf-8").replace("IPD-IMGT/HLA 3.66.0", "IPD-IMGT/HLA 3.65.0"),
        encoding="utf-8",
    )
    with pytest.raises(InputError, match=r"3\.65\.0"):
        run_validate(mini)
