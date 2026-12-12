"""Configuration schema: closed key set, fixed semantic constants, resolved echo (spec §9)."""
from pathlib import Path

import pytest
import yaml

from conftest import edit_yaml
from tcrkit.config import FIXED_CONSTANTS, ConfigError, load_config, resolved_config

pytestmark = pytest.mark.unit


def test_example_config_is_schema_valid():
    load_config(Path(__file__).parents[1] / "configs" / "example.yaml")


def test_fixture_config_loads(mini):
    cfg = load_config(mini / "config.yaml")
    assert cfg.resources.ipd_imgt_hla_release == "3.55.0"
    assert cfg.isolation.cdr3.min_allowed_distance == 2


@pytest.mark.parametrize(
    "dotted", ["surprise", "task.surprise", "isolation.cdr3.method", "split.minimum_sizes.extra"]
)
def test_unknown_key_rejected(mini, dotted):
    """§9: the key set is closed; an unknown key is a configuration error."""
    *parents, leaf = dotted.split(".")

    def add(d):
        for p in parents:
            d = d[p]
        d[leaf] = 1

    edit_yaml(mini / "config.yaml", add)
    with pytest.raises(ConfigError, match=dotted.replace(".", r"\.")):
        load_config(mini / "config.yaml")


def test_eight_fixed_constants_listed():
    assert len(FIXED_CONSTANTS) == 8
    assert FIXED_CONSTANTS["task.target_mhc_class"] == "I"


@pytest.mark.parametrize("dotted", sorted(FIXED_CONSTANTS))
def test_fixed_constant_key_rejected(mini, dotted):
    """§9: a V1 fixed semantic constant in the user config is an error, never silently ignored."""
    section, *rest = dotted.split(".")

    def add(d):
        node = d.setdefault(section, {})
        for p in rest[:-1]:
            node = node.setdefault(p, {})
        node[rest[-1]] = FIXED_CONSTANTS[dotted]

    edit_yaml(mini / "config.yaml", add)
    with pytest.raises(ConfigError, match="fixed semantic constant"):
        load_config(mini / "config.yaml")


@pytest.mark.parametrize("value", ["I", "II", "i", 1])
def test_target_mhc_class_not_configurable(mini, value):
    """§9: target_mhc_class is fixed to I; it is not a user key, whatever its value."""
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(target_mhc_class=value))
    with pytest.raises(ConfigError, match=r"task\.target_mhc_class"):
        load_config(mini / "config.yaml")


@pytest.mark.parametrize(
    "path",
    [
        ("task", "cdr3_length_range"),
        ("isolation", "cdr3", "min_allowed_distance"),
        ("split", "target_ratios"),
        ("split", "minimum_sizes", "min_distinct_epitopes_per_split"),
        ("resources", "ipd_imgt_hla_release"),
    ],
)
def test_user_defined_key_has_no_default(mini, path):
    """§9: <user-defined> items must be given explicitly; the tool supplies no default."""

    def drop(d):
        for p in path[:-1]:
            d = d[p]
        d.pop(path[-1])

    edit_yaml(mini / "config.yaml", drop)
    with pytest.raises(ConfigError, match=r"\.".join(path)):
        load_config(mini / "config.yaml")


def test_null_cdr3_length_range_means_no_filter(mini):
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(cdr3_length_range=None))
    assert load_config(mini / "config.yaml").task.cdr3_length_range is None


@pytest.mark.parametrize("value", [[20, 10], [0, 5], [10], "10-20"])
def test_bad_cdr3_length_range(mini, value):
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(cdr3_length_range=value))
    with pytest.raises(ConfigError, match="cdr3_length_range"):
        load_config(mini / "config.yaml")


@pytest.mark.parametrize("value", [0, -1, "2", 1.5, True])
def test_bad_min_allowed_distance(mini, value):
    edit_yaml(mini / "config.yaml", lambda d: d["isolation"]["cdr3"].update(min_allowed_distance=value))
    with pytest.raises(ConfigError, match="min_allowed_distance"):
        load_config(mini / "config.yaml")


def test_wrong_schema_version(mini):
    edit_yaml(mini / "config.yaml", lambda d: d.update(schema_version="1"))
    with pytest.raises(ConfigError, match="schema_version"):
        load_config(mini / "config.yaml")


def test_unparseable_yaml(mini):
    (mini / "config.yaml").write_text("task: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(mini / "config.yaml")


def test_resolved_config_echoes_user_config_and_all_constants(mini, tmp_path):
    cfg = load_config(mini / "config.yaml")
    resolved = resolved_config(cfg)

    assert resolved["task"]["cdr3_length_range"] == [10, 20]
    assert resolved["split"]["target_ratios"] == {"train": 0.8, "internal_test": 0.1, "external_test": 0.1}
    for dotted, value in FIXED_CONSTANTS.items():
        node = resolved
        for part in dotted.split("."):
            node = node[part]
        assert node == value, dotted

    out = tmp_path / "resolved_config.yaml"
    out.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    assert yaml.safe_load(out.read_text(encoding="utf-8")) == resolved
