"""Spec §11 acceptance rows that Stage 2 answers (merge gate).

One test per §11 row: "Split" and "Feasibility (Stage 2 global)". The clauses of those rows
that only later stages can show - a donor actually appearing in a generated negative - assert
what Stage 2 can show and name the ticket that closes them.
"""
import pytest

from conftest import A2, edit_yaml, ref_row, row, write_reference
from test_split import DONOR_ROWS, NEUTRAL_REFERENCE, falsified, infeasible, planned, write_corpus
from tcrkit.curation import curate
from tcrkit.run import validate
from tcrkit.split import (
    PROVEN_INFEASIBLE,
    SEARCH_EXHAUSTED,
    SPLITS,
    plan_split,
)

pytestmark = pytest.mark.acceptance


def test_split(mini):
    """§11 Split: Internal must be seen; External is isolated from the current Training and
    from a `verified_complete` model's Development Exposure (`train` + `validation`);
    Internal's CDR3beta is isolated from that same Development Exposure while its epitopes
    may be exposed (Rev 1.5); donor-only receptors do not leak; an oversized component is
    reported and never cut.

    Ticket 06 consumes the frozen allocation when it generates the negatives.
    """
    chain = ["CASSLRGNEQFF", "CASSLRGNEQYF", "CASSLRGNEQYYF"]   # one indivisible component
    write_corpus(mini, [
        *[row(seq, "GILGFVFTL") for seq in chain],
        row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSYYYYYYYYF", "NLVPMVATV"), row("CASSTTTTTTTTF", "NLVPMVATV"),
        row("CASSFFFFFFFFF", "LLWNGPMAV"), row("CASSEEEEEEEEF", "LLWNGPMAV"),
    ])
    # the model trained on one receptor and validated on another: both bar External (§3.1)
    write_reference(mini,
                    train=[ref_row("CASSYYYYYYYYF", "NLVPMVATV")],
                    validation=[ref_row("CASSFFFFFFFFF", "LLWNGPMAV")],
                    test=[NEUTRAL_REFERENCE],
                    coverage="verified_complete")
    val = validate(mini / "config.yaml", mini / "resources")
    cur = curate(val)
    assert cur.exposure_report["verified_complete_models"] == ["mini_ref"]
    sp = plan_split(val.config, cur)

    positives = sp.positives
    assert set(positives["split"]) == set(SPLITS)
    train = positives[positives["split"] == "train"]
    internal = positives[positives["split"] == "internal_test"]
    external = positives[positives["split"] == "external_test"]

    # Internal: every epitope appears exactly in Training
    assert set(internal["epitope_canon"]) <= set(train["epitope_canon"])
    # External: no epitope of Training, and none the verified model developed on
    assert not set(external["epitope_canon"]) & set(train["epitope_canon"])
    assert not set(external["epitope_canon"]) & {"NLVPMVATV", "LLWNGPMAV"}
    assert not set(external["cdr3_canon"]) & {"CASSYYYYYYYYF", "CASSFFFFFFFFF"}
    # Internal (Rev 1.5): the receptor axis is just as strict, so the two receptors the model
    # developed on are confined to Training, while an exposed *epitope* may still be Internal
    assert not set(internal["cdr3_canon"]) & {"CASSYYYYYYYYF", "CASSFFFFFFFFF"}
    exposed_receptors = positives[positives["cdr3_canon"].isin(
        {"CASSYYYYYYYYF", "CASSFFFFFFFFF"})]
    assert len(exposed_receptors) == 2 and set(exposed_receptors["split"]) == {"train"}

    # donor-only receptors are allocated and do not leak across splits
    donor_only = sp.donors[sp.donors["donor_only"]]
    assert len(donor_only) == len(DONOR_ROWS)
    assert donor_only["split"].isin(SPLITS).all()
    assert sp.donors.groupby("atomic_group_id")["split"].nunique().eq(1).all()
    for split in ("internal_test", "external_test"):
        assert not set(sp.donors.loc[sp.donors["split"] == split, "cdr3_canon"]) \
            & {"CASSYYYYYYYYF", "CASSFFFFFFFFF"}

    # the oversized component is reported as it is, in one split, with nothing dropped
    groups = sp.isolation_report["atomic_groups"]
    assert groups["largest"]["size"] == len(chain)
    assert groups["largest"]["epitopes"] == ["GILGFVFTL"] and groups["largest"]["hla"] == [A2]
    assert set(sp.groups["cdr3_canon"]) >= set(chain)
    assert sp.groups[sp.groups["cdr3_canon"].isin(chain)]["atomic_group_id"].nunique() == 1
    assert positives[positives["cdr3_canon"].isin(chain)]["split"].nunique() == 1

    # no pair the enabled thresholds forbid, in either sequence kind
    for kind in ("cdr3", "epitope"):
        assert sp.isolation_report["nearest_cross_split_distance"][kind][
            "violating_pairs"] == []
    # and the split that was committed satisfies §5.4.2
    assert sp.feasibility["negative_sampling_precheck"]["satisfied"]


def test_split_ratios(mini):
    """§11 Split 比例 (Rev 1.5): changing only `target_ratios` does not change any
    feasibility conclusion. The same corpus is split legally under every ratio, an oversized
    indivisible unit is never forced in to reach one, and what was achieved is disclosed."""
    # The stock reference covers all three peptides and would rule out External.
    write_reference(mini, train=[NEUTRAL_REFERENCE])
    write_corpus(mini, [
        row("CASSLAPGATNEKLFF", "GILGFVFTL"), row("CASSWWWWWWWWF", "GILGFVFTL"),
        row("CASSPDRGEQYF", "GILGFVFTL"), row("CASSYYYYYYYYF", "NLVPMVATV"),
        row("CASSTTTTTTTTF", "NLVPMVATV"), row("CASSFFFFFFFFF", "LLWNGPMAV"),
    ])
    achieved = {}
    for ratios in ((0.6, 0.2, 0.2), (0.3, 0.3, 0.4), (0.8, 0.1, 0.1), (0.9, 0.1, 0.1)):
        edit_yaml(mini / "config.yaml", lambda d, r=ratios: d["split"].update(
            target_ratios=dict(zip(SPLITS, r))))
        sp = planned(mini)
        counts = sp.positives["split"].value_counts()
        assert all(counts.get(split, 0) >= 1 for split in SPLITS), ratios
        assert sp.feasibility["negative_sampling_precheck"]["satisfied"]
        report = sp.isolation_report["ratios"]
        assert set(report["target"]) == set(SPLITS) and set(report["achieved"]) == set(SPLITS)
        assert sum(report["achieved"].values()) == pytest.approx(1.0, abs=5e-4)
        achieved[ratios] = report["achieved"]
    # a [P] preference still has an effect: the ratios are not all answered identically
    assert len({tuple(sorted(a.items())) for a in achieved.values()}) > 1


def test_feasibility_stage2_global(mini):
    """§11 Feasibility (Stage 2 global): a falsified necessary condition gives
    `split_proven_infeasible` with its evidence; a search that merely ran out gives
    `split_search_exhausted`, whose diagnosis contains no claim of proven infeasibility.
    Rev 1.5: both verdicts carry the §5.3 component diagnostics."""
    # proven: each epitope sits in one Atomic Group, so none can be seen in Training and
    # appear in Internal at once (N2)
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "NLVPMVATV"),
                        row("CASSYYYYYYYYF", "LLWNGPMAV")])
    proven = infeasible(mini)
    assert proven.code == PROVEN_INFEASIBLE
    assert "N2" in falsified(proven)
    assert all(condition["evidence"] for condition in proven.evidence["falsified_conditions"])
    assert proven.evidence["guarantee"].startswith("proven")

    # not proven: nothing is falsified, the search simply found no legal split
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "GILGFVFTL"),
                        row("CASSYYYYYYYYF", "NLVPMVATV")], donors=False)
    write_reference(mini, test=[NEUTRAL_REFERENCE])
    unproven = infeasible(mini)
    assert unproven.code == SEARCH_EXHAUSTED
    assert not any(c["falsified"] for c in unproven.evidence["necessary_conditions"])
    assert unproven.evidence["attempts"] >= 1 and unproven.evidence["stop_reason"]
    assert unproven.evidence["closest_attempt"]["violated_constraints"]

    text = " ".join(str(value) for value in unproven.evidence.values()).lower()
    for forbidden in ("proven infeasible", "proved infeasible", "no feasible split exists",
                      "no legal split exists", "impossible", "cannot be split"):
        assert forbidden not in text
    assert "not a result about whether a legal split exists" in unproven.evidence["summary"]

    # Rev 1.5: the §5.3 diagnostics are owed by both verdicts, not only the proven one
    for error in (proven, unproven):
        assert error.evidence["atomic_groups"]["size_distribution"]
        assert error.evidence["atomic_groups"]["largest"]["size"] > 0
        assert error.evidence["placement_units"]["count"] > 0
        assert "atomic_groups_confined_to_training" in error.evidence


def test_a_feasible_run_reports_all_six_necessary_conditions(mini):
    """§5.4.1 [H], §8.2: the six conditions are reported whether or not any is falsified, so
    a reader of a passing run can see what was checked."""
    write_reference(mini, train=[NEUTRAL_REFERENCE])
    write_corpus(mini, [row("CASSLAPGATNEKLFF", "GILGFVFTL"),
                        row("CASSWWWWWWWWF", "GILGFVFTL"),
                        row("CASSYYYYYYYYF", "NLVPMVATV")])
    feasibility = planned(mini).feasibility
    assert [c["id"] for c in feasibility["necessary_conditions"]] == ["N1", "N2", "N3",
                                                                      "N4", "N5", "N6"]
    assert not any(c["falsified"] for c in feasibility["necessary_conditions"])
    assert feasibility["status"] == "feasible"
    assert feasibility["search"]["stop_reason"]
