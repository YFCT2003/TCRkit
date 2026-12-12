"""Orchestration. Ticket 01: `validate` only (config + pinned resources + input manifests)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tcrkit.config import Config, load_config
from tcrkit.io import InputError, check_asset, check_ipd_release, load_manifest


@dataclass(frozen=True)
class Validation:
    config: Config
    ipd_dir: Path       # resources/ipd_imgt_hla/<pinned release>/
    assets: list[dict]  # one source record per input file, corpus first


def validate(config_path: Path, resources_root: Path) -> Validation:
    """Check config, then the pinned resources, then manifest structure, and only then
    the data files themselves (checksums and expected counts)."""
    config_path = Path(config_path)
    cfg = load_config(config_path)
    ipd_dir = check_ipd_release(resources_root, cfg.resources.ipd_imgt_hla_release)

    base = config_path.parent
    manifests = []
    for rel, kind in [(cfg.inputs.corpus_manifest, "corpus"), (cfg.inputs.reference_manifest, "reference_model")]:
        path = base / rel
        manifests.append((path, load_manifest(path, kind)))

    seen: set[str] = set()
    for path, m in manifests:
        for e in m.inputs:
            if e.asset_id in seen:
                raise InputError(f"{path}: duplicate asset_id '{e.asset_id}'")
            seen.add(e.asset_id)

    assets = [check_asset(e, m.meta, path.parent) for path, m in manifests for e in m.inputs]
    return Validation(cfg, ipd_dir, assets)
