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
    assert cfg.resources.ipd_imgt_hla_release == "3.66.0"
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


@pytest.mark.parametrize("drop", ["minimum_sizes", "min_positives_per_split",
                                  "min_distinct_epitopes_per_split"])
def test_minimum_sizes_is_optional_with_the_declared_defaults(mini, drop):
    """§9 (Rev 1.5): `split.minimum_sizes` is the one [H] item with defaults - 100 positives
    per split and no epitope lower bound. A whole section or a single key may be omitted."""
    if drop == "minimum_sizes":
        edit_yaml(mini / "config.yaml", lambda d: d["split"].pop("minimum_sizes"))
    else:
        edit_yaml(mini / "config.yaml", lambda d: d["split"]["minimum_sizes"].pop(drop))
    minimums = load_config(mini / "config.yaml").split.minimum_sizes
    if drop == "min_positives_per_split":
        assert minimums.min_positives_per_split == 100
    elif drop == "min_distinct_epitopes_per_split":
        assert minimums.min_distinct_epitopes_per_split is None
    else:
        assert (minimums.min_positives_per_split,
                minimums.min_distinct_epitopes_per_split) == (100, None)


def test_an_explicit_minimum_is_indistinguishable_from_the_default(mini, tmp_path):
    """§9 [H] (Rev 1.5): the default must relax nothing - a resolved config in which the
    section was omitted echoes exactly what writing the same values by hand produces."""
    edit_yaml(mini / "config.yaml", lambda d: d["split"].pop("minimum_sizes"))
    omitted = resolved_config(load_config(mini / "config.yaml"))
    edit_yaml(mini / "config.yaml", lambda d: d["split"].update(
        minimum_sizes={"min_positives_per_split": 100,
                       "min_distinct_epitopes_per_split": None}))
    assert resolved_config(load_config(mini / "config.yaml")) == omitted


def test_null_cdr3_length_range_means_no_filter(mini):
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(cdr3_length_range=None))
    assert load_config(mini / "config.yaml").task.cdr3_length_range is None


@pytest.mark.parametrize("value", [[20, 10], [0, 5], [10], "10-20"])
def test_bad_cdr3_length_range(mini, value):
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(cdr3_length_range=value))
    with pytest.raises(ConfigError, match="cdr3_length_range"):
        load_config(mini / "config.yaml")


@pytest.mark.parametrize("value", [[9, 9], [9, 10, 9], [], [0]])
def test_bad_epitope_lengths(mini, value):
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(epitope_lengths=value))
    with pytest.raises(ConfigError, match="epitope_lengths"):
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


def _leaf_paths(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict) and v:
            yield from _leaf_paths(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}"


def test_resolved_config_records_defaults_and_overrides(mini):
    """§9: every effective parameter -- user value, default, or fixed constant -- is echoed."""

    def strip_defaulted(d):
        d.pop("random")
        d["task"].pop("epitope_lengths")
        d["task"].pop("cross_reactivity")
        d["resources"].pop("antigen_taxonomy")

    edit_yaml(mini / "config.yaml", strip_defaulted)
    resolved = resolved_config(load_config(mini / "config.yaml"))
    assert resolved["random"] == {"split_seed": 42, "sampling_seed": 42}
    assert resolved["task"]["epitope_lengths"] == [9]
    assert resolved["task"]["cross_reactivity"] == "strict_exclusion"
    assert resolved["resources"]["antigen_taxonomy"] == "lu9_v1"

    edit_yaml(mini / "config.yaml", lambda d: d.update(random={"split_seed": 7}))
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(epitope_lengths=[9, 10]))
    resolved = resolved_config(load_config(mini / "config.yaml"))
    assert resolved["random"] == {"split_seed": 7, "sampling_seed": 42}
    assert resolved["task"]["epitope_lengths"] == [9, 10]


def test_resolved_config_has_every_schema_key(mini):
    full = yaml.safe_load((mini / "config.yaml").read_text(encoding="utf-8"))
    resolved = resolved_config(load_config(mini / "config.yaml"))
    assert set(_leaf_paths(full)) | set(FIXED_CONSTANTS) == set(_leaf_paths(resolved))
