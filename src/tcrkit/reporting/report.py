"""Create an input-only report and render statistics in a staging directory."""
import base64
import json
import sys
import tomllib
from importlib import import_module, metadata
from pathlib import Path
from tempfile import TemporaryDirectory

from tcrkit.cleaning import clean_user
from tcrkit.readers import RELEASE, CsvInput, InputError, print_message, read_inputs
from tcrkit.reference import build_reference
from tcrkit.reporting.inputs import input_statistics


def _version() -> str:
    # Editable metadata can outlive the checkout that created it.
    package = Path(__file__).resolve().parents[1]
    project = package.parents[1] / "pyproject.toml"
    if package.parent.name == "src" and project.is_file():
        with project.open("rb") as stream:
            return tomllib.load(stream)["project"]["version"]
    return metadata.version("tcrkit")


def require_report_dependencies() -> None:
    for name in ("matplotlib", "jinja2"):
        try:
            import_module(name)
        except ImportError as exc:
            raise InputError(
                f"Cannot load {name} ({exc}). Install input report dependencies with "
                "python -m pip install matplotlib Jinja2."
            ) from exc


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


def write_report(directory: Path, summary: dict) -> None:
    """Write the same aggregate data to JSON, standalone SVGs and a portable page."""
    from jinja2 import Environment, PackageLoader, StrictUndefined, TemplateError

    from tcrkit.reporting.figures import STEPS, draw_inputs, ratio

    directory.mkdir()
    figures = directory / "figures"
    figures.mkdir()
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    embedded = {}
    for name, svg in draw_inputs(summary):
        (figures / f"{name}.svg").write_bytes(svg)
        embedded[name] = base64.b64encode(svg).decode("ascii")
    env = Environment(loader=PackageLoader("tcrkit.reporting"), autoescape=True,
                      undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    try:
        page = env.get_template("report.html").render(
            s=summary, images=embedded, ratio=ratio, steps=STEPS)
    except TemplateError as exc:
        raise RuntimeError(f"Could not render report.html: {exc}") from exc
    (directory / "report.html").write_text(page, encoding="utf-8")
