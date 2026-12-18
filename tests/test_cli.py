"""`tcrkit` command line: subcommands and exit codes (architecture §6)."""
import pytest

from conftest import edit_json, edit_yaml, write_reference
from test_audit import CORPUS
from test_split import NEUTRAL_REFERENCE, write_corpus
from tcrkit.cli import main

pytestmark = pytest.mark.unit


def run(*argv):
    try:
        return main(list(argv))
    except SystemExit as e:  # argparse --help / usage errors
        return e.code


def test_the_cli_has_exactly_four_subcommands(capsys):
    """Ruling 2 of `.scratch/tcrkit-v1/spec.md`: no per-stage subcommand, no `--stop-after`."""
    from tcrkit.cli import build_parser
    (subparsers,) = [a for a in build_parser()._actions if hasattr(a, "choices")
                     and a.dest == "command"]
    assert sorted(subparsers.choices) == ["audit", "build", "sample", "validate"]
    assert run("--help") == 0
    out = capsys.readouterr().out
    for cmd in ("validate", "build", "sample", "audit"):
        assert cmd in out
    assert "--stop-after" not in out


def test_validate_ok_reports_sources_records_versions(mini, capsys):
    assert run("validate", "--config", str(mini / "config.yaml"), "--resources", str(mini / "resources")) == 0
    out = capsys.readouterr().out
    assert "IPD-IMGT/HLA release: 3.66.0" in out
    assert "sources: 2, input files: 4, records: 39" in out
    assert "parser_version 1" in out
    assert "coverage_status declared_complete" in out


def test_validate_config_error_exit_4(mini, capsys):
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(target_mhc_class="II"))
    assert run("validate", "--config", str(mini / "config.yaml"), "--resources", str(mini / "resources")) == 4
    assert "task.target_mhc_class" in capsys.readouterr().err


def test_validate_input_error_exit_4(mini, capsys):
    edit_json(mini / "corpus_manifest.json", lambda m: m["inputs"][0]["expected_counts"].update(row_count=6))
    assert run("validate", "--config", str(mini / "config.yaml"), "--resources", str(mini / "resources")) == 4
    assert "corpus.csv" in capsys.readouterr().err


def test_validate_default_resources_is_cwd(mini, monkeypatch):
    monkeypatch.chdir(mini)
    assert run("validate", "--config", "config.yaml") == 0


def test_usage_error_exit_4():
    assert run("validate") == 4
    assert run("frobnicate") == 4


def test_build_runs_the_pipeline_and_reports_every_audit_check(mini, capsys):
    """Exit code 0 for a certified run, with the §7.1 checks and their independence shown."""
    write_corpus(mini, CORPUS)
    write_reference(mini, test=[NEUTRAL_REFERENCE])
    assert run("build", "--config", str(mini / "config.yaml"), "--out", str(mini / "runs"),
               "--resources", str(mini / "resources")) == 0
    out = capsys.readouterr().out
    assert "certified_pass_with_warnings" in out
    assert "ok   near_sequence (independent_impl)" in out
    assert "warning: reference_source_without_a_verified_complete_history" in out


def test_an_infeasible_build_exits_two_and_says_it_is_not_certified(mini, capsys):
    assert run("build", "--config", str(mini / "config.yaml"), "--out", str(mini / "runs"),
               "--resources", str(mini / "resources")) == 2
    err = capsys.readouterr().err
    assert "infeasible" in err and "NOT certified" in err


def test_build_with_a_bad_configuration_exits_four(mini, capsys):
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(target_mhc_class="II"))
    assert run("build", "--config", str(mini / "config.yaml"), "--out", str(mini / "runs"),
               "--resources", str(mini / "resources")) == 4
    assert "task.target_mhc_class" in capsys.readouterr().err


def test_audit_of_a_missing_run_exits_four(mini, capsys):
    assert run("audit", "--run", str(mini / "nowhere")) == 4
    assert "no Stage 3 product" in capsys.readouterr().err
