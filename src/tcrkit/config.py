"""Configuration schema (spec §9): closed key set, no defaults for user-defined items,
V1 fixed semantic constants echoed only in the resolved config."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ConfigError(Exception):
    """Configuration or input error (CLI exit code 4)."""


# Spec §9: not configurable; echoed in resolved_config only.
FIXED_CONSTANTS: dict[str, object] = {
    "task.target_mhc_class": "I",
    "isolation.exact_match": True,
    "isolation.internal_profile": "seen_epitope",
    "isolation.external_profile": "reference_unseen",
    "negative_sampling.strategy": "lu_style_refined_as_tcrkit_v1",
    "negative_sampling.final_negative_per_positive": 1,
    "negative_sampling.tier_priority": ["cross_class", "cross_allele", "cross_antigen", "random"],
    "negative_sampling.donor_selection": "unused_first_then_tier",
}

PositiveInt = Annotated[int, Field(ge=1)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Inputs(StrictModel):
    corpus_manifest: str
    reference_manifest: str


class Resources(StrictModel):
    ipd_imgt_hla_release: str
    evidence_policy_version: str
    antigen_taxonomy: Literal["lu9_v1"] = "lu9_v1"


class Task(StrictModel):
    epitope_lengths: Annotated[list[PositiveInt], Field(min_length=1)] = [9]
    cdr3_length_range: Annotated[list[PositiveInt], Field(min_length=2, max_length=2)] | None
    cross_reactivity: Literal["strict_exclusion", "retain_and_flag"] = "strict_exclusion"

    @model_validator(mode="after")
    def _check(self):
        if len(set(self.epitope_lengths)) != len(self.epitope_lengths):
            raise ValueError(f"epitope_lengths: duplicate values in {self.epitope_lengths}")
        r = self.cdr3_length_range
        if r is not None and r[0] > r[1]:
            raise ValueError(f"cdr3_length_range: min {r[0]} > max {r[1]}")
        return self


class Distance(StrictModel):
    min_allowed_distance: PositiveInt  # Levenshtein; 1 = exact only


class Isolation(StrictModel):
    cdr3: Distance
    epitope: Distance


class TargetRatios(StrictModel):
    train: NonNegativeFloat
    internal_test: NonNegativeFloat
    external_test: NonNegativeFloat

    @model_validator(mode="after")
    def _positive_total(self):
        if self.train + self.internal_test + self.external_test <= 0:
            raise ValueError("target_ratios must not all be zero")
        return self


class MinimumSizes(StrictModel):
    """§9 (Rev 1.5): the one [H] configuration item with defaults. A user may override either
    key with any non-negative integer, a lower value for a small fixture included; an omitted
    key takes the default and is indistinguishable in the products from the same value given
    explicitly, so the default relaxes nothing."""

    min_positives_per_split: NonNegativeInt = 100   # deduplicated eligible positives
    min_distinct_epitopes_per_split: NonNegativeInt | None = None


class Split(StrictModel):
    target_ratios: TargetRatios
    minimum_sizes: MinimumSizes = MinimumSizes()


class Random(StrictModel):
    split_seed: NonNegativeInt = 42
    sampling_seed: NonNegativeInt = 42


class Config(StrictModel):
    schema_version: Literal["2"]
    inputs: Inputs
    resources: Resources
    task: Task
    isolation: Isolation
    split: Split
    random: Random = Random()


def _fixed_constant_keys(raw: dict) -> list[str]:
    found = []
    for dotted in FIXED_CONSTANTS:
        node = raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                break
            node = node[part]
        else:
            found.append(dotted)
    return found


def describe_errors(err: ValidationError) -> str:
    lines = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"])
        if e["type"] == "extra_forbidden":
            lines.append(f"unknown key '{loc}'")
        else:
            lines.append(f"'{loc}': {e['msg']}")
    return "; ".join(lines)


def load_config(path: Path) -> Config:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"{path}: cannot read config: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: config must be a mapping")

    fixed = _fixed_constant_keys(raw)
    if fixed:
        raise ConfigError(
            f"{path}: {', '.join(fixed)}: V1 fixed semantic constant, not a configuration key"
        )
    try:
        return Config.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"{path}: {describe_errors(e)}") from e


def config_from_resolved(resolved: dict) -> Config:
    """Rebuild the configuration from a run's `resolved_config.yaml` (spec §8.1).

    The resolved config echoes the V1 fixed semantic constants, which the user's own
    configuration may not contain, so they are dropped again here; everything else is
    validated by the same schema. This is how `tcrkit audit` reads the configuration a
    frozen run was produced under, without asking for the original file.
    """
    raw = deepcopy(resolved)
    for dotted in FIXED_CONSTANTS:
        *parents, leaf = dotted.split(".")
        node = raw
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict):
            node.pop(leaf, None)
    raw = {key: value for key, value in raw.items() if value != {}}
    try:
        return Config.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"resolved configuration is not valid: {describe_errors(e)}") from e


def resolved_config(cfg: Config) -> dict:
    """User config plus every V1 fixed constant, as plain YAML/JSON-serialisable data."""
    resolved = cfg.model_dump(mode="json")
    for dotted, value in FIXED_CONSTANTS.items():
        *parents, leaf = dotted.split(".")
        node = resolved
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return resolved
