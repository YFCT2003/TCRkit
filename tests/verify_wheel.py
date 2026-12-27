"""Run directly in a development environment to exercise a local wheel offline.

Use a new directory outside the checkout. Seed venvs with copies of already
installed dependencies so the check needs neither a package index nor a cache.
"""
import json
import os
import shutil
import subprocess
import sys
import tomllib
import venv
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
USER = "examples/user.csv --cdr3b cdr3b --epitope peptide --hla mhc --label label --species species"
REFS = ("--ref examples/reference_a.csv --cdr3b CDR3 --epitope Antigen --hla HLA --label Label "
        "--ref examples/reference_b.csv --cdr3b receptor --epitope epitope --hla allele --label binder")
CSVS = {"train.csv", "internal_test.csv", "external_test.csv"}


def seed(site, requirements):
    seen = set()
    pending = list(requirements)
    while pending:
        req = Requirement(pending.pop())
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        dist = distribution(req.name)
        if dist.name in seen:
            continue
        seen.add(dist.name)
        pending.extend(dist.requires or [])
        for file in dist.files:
            if ".." in file.parts or file.is_absolute() or "__pycache__" in file.parts:
                continue
            target = site / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist.locate_file(file), target)


def verify(work):
    assert not work.is_relative_to(ROOT)
    work.mkdir()
    os.chdir(work)
    for key in ("PYTHONPATH", "DISPLAY", "WAYLAND_DISPLAY"):
        os.environ.pop(key, None)
    os.environ.update(PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
                      PYTHONUTF8="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "mpl"),
                      NUMBA_CACHE_DIR=str(work / "numba"))
    source = work / "project"
    source.mkdir()
    for item in ("src/tcrkit", "resources"):
        shutil.copytree(ROOT / item, source / item, ignore=shutil.ignore_patterns("__pycache__"))
    for item in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copyfile(ROOT / item, source / item)
    shutil.copytree(ROOT / "examples", "examples")
    project = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pip = [sys.executable, "-m", "pip"]
    subprocess.run([*pip, "wheel", "--no-index", "--no-build-isolation", "--no-deps", str(source)],
                   check=True)
    wheel, = work.glob("tcrkit-*.whl")
    with ZipFile(wheel) as archive:
        for path in (source / "src/tcrkit/reporting").rglob("*"):
            if path.is_file():
                assert archive.read(path.relative_to(source / "src").as_posix()) == path.read_bytes()
        resources = [name for name in archive.namelist() if "/ipd_imgt_hla/" in name]
        assert len(resources) == 8
        for name in resources:
            assert archive.read(name) == (ROOT / "resources" / name.split("/", 2)[2]).read_bytes()
    for mode in ("base", "full"):
        env = work / mode
        venv.create(env, with_pip=False)
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        site = Path(subprocess.check_output(
            [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip())
        assert site.is_relative_to(env)
        requirements = project["dependencies"].copy()
        if mode == "full":
            requirements.extend(project["optional-dependencies"]["report"])
        seed(site, requirements)
        install = str(wheel) + ("[report]" if mode == "full" else "")
        subprocess.run([*pip, "--python", str(python), "install", "--no-index", install], check=True)
        # Deny network calls even if a library tries to recover a missing file.
        (site / "sitecustomize.py").write_text(
            "import sys\n"
            "def offline(event, args):\n"
            "    if event in ('socket.connect', 'socket.getaddrinfo'):\n"
            "        raise AssertionError(event)\n"
            "sys.addaudithook(offline)\n", encoding="utf-8")
        subprocess.run([python, "-c",
                        "import sys, tcrkit, sitecustomize, pathlib, importlib.util as u; "
                        "assert pathlib.Path(tcrkit.__file__).is_relative_to(sys.prefix); "
                        "assert all((u.find_spec(m) is not None) == (sys.argv[1]=='full') "
                        "for m in ('umap','jinja2','matplotlib'))", mode], check=True)
        cli = python.with_name("tcrkit.exe" if os.name == "nt" else "tcrkit")
        if mode == "base":
            subprocess.run([cli, "build", *USER.split(), *REFS.split(), "--out", "plain"], check=True)
            assert {p.name for p in Path("plain").iterdir()} == CSVS
        for command in ("inspect", "build"):
            args = [cli, command, *USER.split()]
            if command == "build":
                args.extend([*REFS.split(), "--report"])
            out = Path("inspect" if command == "inspect" else "output")
            if mode == "base":
                result = subprocess.run(args, capture_output=True, encoding="utf-8")
                assert result.returncode == 4 and "pip install" in result.stderr and not out.exists()
                continue
            subprocess.run(args, check=True)
            report = out if command == "inspect" else out / "report"
            page = (report / "report.html").read_text(encoding="utf-8")
            assert "@media print" in page and "window.print()" in page
            stats = json.loads((report / "summary.json").read_text(encoding="utf-8"))
            assert stats["mode"] == command and stats["version"] == project["version"]
            assert len(list((report / "figures").glob("*.svg"))) == (4 if command == "inspect" else 13)
    for name in CSVS:
        assert (work / "plain" / name).read_bytes() == (work / "output" / name).read_bytes()
    print("Verified base and report installations:", wheel)


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
