"""`tcrkit` command line: subcommands and exit codes (architecture §6)."""
import pytest

from conftest import edit_json, edit_yaml
from tcrkit.cli import main

pytestmark = pytest.mark.unit


def run(*argv):
    try:
        return main(list(argv))
    except SystemExit as e:  # argparse --help / usage errors
        return e.code


def test_help_lists_four_subcommands(capsys):
    assert run("--help") == 0
    out = capsys.readouterr().out
    for cmd in ("validate", "build", "sample", "audit"):
        assert cmd in out


def test_validate_ok_reports_sources_records_versions(mini, capsys):
    assert run("validate", "--config", str(mini / "config.yaml"), "--resources", str(mini / "resources")) == 0
    out = capsys.readouterr().out
    assert "IPD-IMGT/HLA release: 3.66.0" in out
    assert "sources: 2, input files: 4, records: 33" in out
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


@pytest.mark.parametrize(
    "argv",
    [
        ["build", "--config", "c.yaml", "--out", "runs"],
        ["sample", "--config", "c.yaml", "--reuse", "runs/x", "--out", "runs"],
        ["audit", "--run", "runs/x"],
    ],
)
def test_unimplemented_subcommands_fail_explicitly(argv, capsys):
    assert run(*argv) == 1
    assert "not implemented" in capsys.readouterr().err
