"""Create inspection and build reports in a staging directory."""
import base64
import json
import random
import sys
import tomllib
from importlib import import_module, metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from tcrkit import defaults
from tcrkit.cleaning import clean_user
from tcrkit.readers import RELEASE, CsvInput, InputError, print_message, read_inputs
from tcrkit.reference import build_reference
from tcrkit.reporting.embeddings import Projection, project
from tcrkit.reporting.inputs import input_statistics
from tcrkit.reporting.splits import split_statistics


def _version() -> str:
    # Editable metadata can outlive the checkout that created it.
    package = Path(__file__).resolve().parents[1]
    project = package.parents[1] / "pyproject.toml"
    if package.parent.name == "src" and project.is_file():
        with project.open("rb") as stream:
            return tomllib.load(stream)["project"]["version"]
    return metadata.version("tcrkit")


def require_report_dependencies(*, build: bool = False) -> None:
    packages = {"matplotlib": "matplotlib", "jinja2": "Jinja2"}
    if build:
        packages["umap"] = "umap-learn"
    # The first UMAP import can consume global random numbers before splitting.
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        for name in packages:
            module = import_module(name)
            if name == "umap" and not hasattr(module, "UMAP"):
                raise ImportError("umap-learn is required for UMAP")
    except ImportError as exc:
        raise InputError(
            f"Cannot load {name} ({exc}). Install report dependencies with "
            f"python -m pip install {' '.join(packages.values())}."
        ) from exc
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def inspect_csv(data: CsvInput, *, output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise InputError(f"{output} already exists. Choose a new directory with --out.")
    require_report_dependencies()
    user, references = read_inputs(data, [])
    cleaned = clean_user(user, build_reference(user, references).binders)
    summary = {
        "mode": "inspect", "version": _version(), "hla_release": RELEASE,
        "seed": None, "checks": "not_run", **input_statistics(data, cleaned),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".tcrkit-") as work:
        staged = Path(work) / "report"
        write_report(staged, summary)
        staged.rename(output)
    count = summary["cleaning"]["positive_triplets"]
    print_message(f"User data only: {count} eligible positive triplets. "
                  f"Leakage checks were not run. Report: {output / 'report.html'}", sys.stdout)


def write_build_report(staged: Path, data: CsvInput, cleaned: pd.DataFrame,
                       references: list[tuple[CsvInput, pd.DataFrame]], *,
                       checked_counts: dict[str, int]) -> None:
    """Reuse the full build evidence after check_csvs has accepted the staged files."""
    try:
        splits, exports = split_statistics(staged, cleaned, references)
        projections = {field: project(field, groups) for field, groups in exports.items()}
        summary = {
            "mode": "build", "version": _version(), "hla_release": RELEASE,
            "seed": defaults.SEED, "checks": "passed",
            "min_cdr3_distance": defaults.MIN_CDR3_DISTANCE,
            "min_epitope_distance": defaults.MIN_EPITOPE_DISTANCE,
            # check_csvs returns these counts only after every applicable
            # check passes. Training is allowed to overlap the references.
            "donor_checks": {
                name: {
                    "checked_pairs": checked_counts[name],
                    "pmhc_balance": "passed",
                    "known_positive_exclusion_across_hla": "passed",
                    "cross_split_isolation_including_unused": "passed",
                    "reference_isolation_including_unused": (
                        "not_required" if name == "train" else "passed"),
                } for name in defaults.SPLITS
            },
            **input_statistics(data, cleaned, references),
            **splits,
            "umap": {field: view.summary for field, view in projections.items()},
        }
        write_report(staged / "report", summary, projections=projections)
    except Exception as exc:
        # Renderer and template libraries can raise exceptions outside the CLI's
        # build error types. Preserve their message and abort the staged export.
        raise RuntimeError(f"Could not generate build report: {exc}") from exc


def write_report(directory: Path, summary: dict, *,
                 projections: dict[str, Projection] | None = None) -> None:
    """Write the same aggregate data to JSON, standalone SVGs and a portable page."""
    from jinja2 import Environment, PackageLoader, StrictUndefined, TemplateError

    from tcrkit.reporting.figures import SPLIT_LABELS, STEPS, draw_figures, ratio

    directory.mkdir()
    figures = directory / "figures"
    figures.mkdir()
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    embedded = {}
    for name, svg in draw_figures(summary, projections):
        (figures / f"{name}.svg").write_bytes(svg)
        embedded[name] = base64.b64encode(svg).decode("ascii")
    env = Environment(loader=PackageLoader("tcrkit.reporting"), autoescape=True,
                      undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    try:
        page = env.get_template("report.html").render(
            s=summary, images=embedded, ratio=ratio, steps=STEPS, split_labels=SPLIT_LABELS)
    except TemplateError as exc:
        raise RuntimeError(f"Could not render report.html: {exc}") from exc
    (directory / "report.html").write_text(page, encoding="utf-8")
