"""Spec §11 "Reproducibility" row: the determinism gate (merge gate).

What §9 [H] promises is content, not bytes-with-timestamps: the same inputs, configuration,
resource versions, software version and seeds give equivalent **content** artefacts, and the
declared non-deterministic metadata - the run id and its timestamp, the bundle path, and the
checksums that follow from them - is handled apart. `content()` below is that definition,
and every test in this file is written against it.

The row's four clauses, plus the ticket's §9 items: a repeated run is equivalent, permuting
the input rows changes nothing in the three CSVs, a seed moves only `[P]` choices, the
`[P]` ratios move no hard verdict, `split.minimum_sizes` defaults to 100 / null and is
echoed, added evidence never flips a label, and the minimal fixture's content hashes are
frozen as golden.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from conftest import (
    ACCEPTANCE_CORPUS,
    NEUTRAL_REFERENCE,
    acceptance_run,
    edit_yaml,
    row,
    write_corpus,
    write_reference,
)
from tcrkit.run import run
from tcrkit.split import SPLITS

pytestmark = pytest.mark.acceptance

GOLDEN = Path(__file__).parent / "golden" / "mini_acceptance.json"
PASS = "certified_pass_with_warnings"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def content(bundle) -> dict[str, str]:
    """The content identity of a run: the three CSVs, the sidecar and the §8.2 sections.

    The run id and its timestamp, the bundle directory and the manifest checksums of files
    holding them are declared non-deterministic metadata and are deliberately outside this
    (§9); everything a user consumes is inside it.
    """
    digests = {f"datasets/{split}.csv":
               _digest((bundle.path / "datasets" / f"{split}.csv").read_text(encoding="utf-8"))
               for split in SPLITS}
    sidecar = pd.read_parquet(bundle.path / "datasets" / "metadata.parquet")
    digests["datasets/metadata.parquet"] = _digest(
        sidecar.sort_values("example_id").to_csv(index=False, lineterminator="\n"))
    report = read(bundle.path / "reports" / "report.json")
    for section in [*report["report_sections"], "feasibility"]:
        digests[f"report.json:{section}"] = _digest(
            json.dumps(report[section], sort_keys=True, ensure_ascii=False, default=str))
    return digests


def labels_of(bundle) -> dict[tuple, int]:
    """Every exported triplet and the label it carries, across the three CSVs."""
    found = {}
    for split in SPLITS:
        table = pd.read_csv(bundle.path / "datasets" / f"{split}.csv")
        for r in table.itertuples(index=False):
            found[(r.Epitope, r.HLA, r.CDR3beta)] = int(r.Label)
    return found


def one_to_one(bundle) -> None:
    for split in SPLITS:
        table = pd.read_csv(bundle.path / "datasets" / f"{split}.csv")
        assert int((table["Label"] == 1).sum()) == int((table["Label"] == 0).sum()) > 0


# --- the four clauses of the §11 row (§9 [H]) --------------------------------------------


def test_the_same_inputs_and_seeds_give_the_same_content(mini):
    """§11 Reproducibility: a repeated run under the same configuration.
    §9 [H]: same inputs, configuration, resource versions, software version and seeds ->
    equivalent content artefacts; the run id and its timestamp differ and are not content."""
    first = acceptance_run(mini, out="first")
    second = acceptance_run(mini, out="second")
    assert (first.status, second.status) == (PASS, PASS), first.message
    assert content(first) == content(second)
    assert first.run_id.split("-")[-1] == second.run_id.split("-")[-1]   # same input digest
    assert str(first.path) != str(second.path)


def test_permuting_the_input_rows_changes_nothing(mini):
    """§9 [H]: the order of the input records changes neither a canonical identity nor the
    certified content. The three CSVs must match row for row, not merely as sets - which is
    what comparing the files themselves asserts."""
    straight = acceptance_run(mini, out="straight")
    reversed_rows = acceptance_run(mini, corpus=list(reversed(ACCEPTANCE_CORPUS)),
                                   out="reversed")
    assert (straight.status, reversed_rows.status) == (PASS, PASS), straight.message
    for split in SPLITS:
        assert (straight.path / "datasets" / f"{split}.csv").read_text(encoding="utf-8") == \
               (reversed_rows.path / "datasets" / f"{split}.csv").read_text(encoding="utf-8")
    assert content(straight) == content(reversed_rows)


def test_a_different_seed_moves_no_hard_conclusion(mini):
    """§9 [H]: a seed may move only `[P]` choices. Resampling with another sampling seed
    keeps the frozen split and every hard constraint; another split seed may place the
    positives differently, but the eligible positives, the 1:1 ratio and every audited hard
    condition stay exactly as they were.

    The two seeds are also stratified, not one stream: §9 [H] has splitting and negative
    sampling draw from independent RNGs, so that Stage 3 can be rerun on a fixed Stage 2.
    Changing the sampling seed therefore leaves Stage 1 and Stage 2 untouched, and changing
    the split seed leaves Stage 1 untouched. A stage draws from a sub-seed derived from its
    own root seed (§9 [E]), which Stage 3 records alongside it.
    """
    baseline = acceptance_run(mini, out="baseline")
    assert baseline.status == PASS, baseline.message
    triplets = {t for t, label in labels_of(baseline).items() if label == 1}
    untouched = {"sampling_seed": ("stage1", "stage2"), "split_seed": ("stage1",)}
    sub_seeds = {}

    for key, stages in untouched.items():
        edit_yaml(mini / "config.yaml", lambda d, k=key: d["random"].update({k: 7}))
        result = run(mini / "config.yaml", mini.parent / key, mini / "resources")
        edit_yaml(mini / "config.yaml", lambda d, k=key: d["random"].update({k: 42}))
        assert result.status == baseline.status, (key, result.message)
        assert {t for t, label in labels_of(result).items() if label == 1} == triplets, key
        one_to_one(result)
        sub_seeds[key] = read(result.path / "stage3" / "negative_sampling.json")["seed"]
        for stage in stages:
            for product in sorted((baseline.path / stage).iterdir()):
                assert product.read_bytes() == \
                       (result.path / stage / product.name).read_bytes(), (key, product.name)

    # Stage 3 draws from a sub-seed of `sampling_seed` alone: it is not the root seed itself,
    # it moves when that root moves, and the other root does not reach it (§9).
    root = read(baseline.path / "stage3" / "negative_sampling.json")["seed"]
    moved = sub_seeds["sampling_seed"]
    assert root["sampling_seed"] == 42 and root["sub_seed"] != str(root["sampling_seed"])
    assert moved["sampling_seed"] == 7 and moved["sub_seed"] != root["sub_seed"]
    assert sub_seeds["split_seed"] == root


def test_the_golden_content_hashes_of_the_minimal_fixture(mini):
    """§11: the content hashes of the three CSVs, the sidecar and the §8.2 report sections of
    the minimal fixture are frozen, so that any change to what the pipeline produces has to
    be a deliberate one. A failure here is either a regression or a golden file to update:
    rerun with `-vv` to see which artefact moved, and update `tests/golden/` only once the
    change is understood and intended."""
    bundle = acceptance_run(mini)
    assert bundle.status == PASS, bundle.message
    assert content(bundle) == read(GOLDEN)


# --- the ticket's further §9 items ---------------------------------------------------------


def test_only_changing_the_target_ratios_moves_no_verdict(mini):
    """§5.3 / §8.2 (Rev 1.5): `split.target_ratios` is a `[P]` preference. Changing nothing
    else must leave the terminal status and every hard conclusion as they are, and what was
    actually achieved is disclosed against what was asked for."""
    achieved = {}
    for ratios in ((0.8, 0.1, 0.1), (0.6, 0.2, 0.2), (0.34, 0.33, 0.33)):
        edit_yaml(mini / "config.yaml", lambda d, r=ratios: d["split"].update(
            target_ratios=dict(zip(SPLITS, r))))
        result = acceptance_run(mini, out=f"ratios{ratios[0]}")
        assert result.status == PASS, (ratios, result.message)
        one_to_one(result)
        disclosed = read(result.path / "reports" / "report.json")[
            "split_composition"]["ratios"]
        assert disclosed["target"] == dict(zip(SPLITS, ratios))
        assert set(disclosed["achieved"]) == set(SPLITS)
        assert sum(disclosed["achieved"].values()) == pytest.approx(1.0, abs=5e-4)
        achieved[ratios] = tuple(sorted(disclosed["achieved"].items()))
    # the preference is honoured where it can be, so the answers are not all identical
    assert len(set(achieved.values())) > 1


def test_the_minimum_sizes_default_is_applied_and_echoed(mini):
    """§9 [H] (Rev 1.5): `split.minimum_sizes` is the one `[H]` configuration item with
    defaults - 100 positives per split and no epitope lower bound. The default is echoed in
    `resolved_config.yaml`, it is really in force, and a run that states the same value
    explicitly is indistinguishable from one that leaves it out."""
    default = {"min_positives_per_split": 100, "min_distinct_epitopes_per_split": None}

    edit_yaml(mini / "config.yaml", lambda d: d["split"].pop("minimum_sizes"))
    omitted = acceptance_run(mini, out="omitted")
    edit_yaml(mini / "config.yaml", lambda d: d["split"].update(minimum_sizes=dict(default)))
    explicit = acceptance_run(mini, out="explicit")

    for result in (omitted, explicit):
        echoed = yaml.safe_load(
            (result.path / "resolved_config.yaml").read_text(encoding="utf-8"))
        assert echoed["split"]["minimum_sizes"] == default
        # in force, not merely echoed: the acceptance corpus holds far fewer than 100
        assert result.status == "infeasible", result.message
        infeasibility = read(result.path / "reports" / "certificate.json")["infeasibility"]
        (n3,) = [c for c in infeasibility["evidence"]["falsified_conditions"]
                 if c["id"] == "N3"]
        assert n3["evidence"]["required"] == 100 * len(SPLITS)
    assert read(omitted.path / "reports" / "report.json")["feasibility"] == \
           read(explicit.path / "reports" / "report.json")["feasibility"]


def test_added_evidence_removes_records_with_a_reason_and_flips_no_label(mini):
    """§9 [H] non-monotonicity: new reliable positive evidence may cost a record its Final
    Positive or AS Donor eligibility, so the datasets are not guaranteed to grow - but no
    existing record's label may flip, and every removal is counted with a locatable reason
    (§4.7, §8.2)."""
    before = acceptance_run(mini, out="before")
    assert before.status == PASS, before.message

    # a second epitope for a Training receptor makes it multi-target, which `strict_exclusion`
    # removes from the final positives and from the donor pool (§4.6, §4.7)
    after = acceptance_run(mini, corpus=[*ACCEPTANCE_CORPUS,
                                         row("CASSMMMMMMMMF", "NLVPMVATV", antigen="HHV")],
                           out="after")
    assert after.status == PASS, after.message

    was, now = labels_of(before), labels_of(after)
    assert not [t for t in set(was) & set(now) if was[t] != now[t]]      # nothing flipped
    assert "CASSMMMMMMMMF" not in {cdr3 for _, _, cdr3 in now}          # and it is gone
    retention = read(after.path / "reports" / "report.json")["data_retention"]
    assert retention["final_positive_lost_to_multi_target"] >= 1
    assert retention["as_donor_lost_to_multi_target"] >= 1
    evidence = pd.read_parquet(after.path / "stage1" / "evidence.parquet")
    lost = evidence[evidence["final_positive_lost_to_multi_target"]]
    assert set(lost["cdr3_canon"]) == {"CASSMMMMMMMMF"}
    assert all("cross_reactivity_strict_exclusion" in tuple(r)
               for r in lost["final_positive_rejections"])


def test_the_run_id_digest_is_a_function_of_the_inputs_and_the_configuration(mini):
    """§9: the timestamp in a run id is declared non-deterministic metadata, while its digest
    is a function of the resolved configuration and the input checksums - so two runs over
    the same inputs are recognisable as such and a changed input is a different identity."""
    first = acceptance_run(mini, out="first")
    changed = acceptance_run(
        mini, corpus=[*ACCEPTANCE_CORPUS, row("CASSVVVVVVVVF", "NLVPMVATVK")], out="changed")
    assert first.run_id.split("-")[-1] != changed.run_id.split("-")[-1]
    write_corpus(mini, ACCEPTANCE_CORPUS)
    write_reference(mini, test=[NEUTRAL_REFERENCE])
    again = run(mini / "config.yaml", mini.parent / "again", mini / "resources")
    assert again.run_id.split("-")[-1] == first.run_id.split("-")[-1]
