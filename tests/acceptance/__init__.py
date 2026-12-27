"""Test-only CLI observation. Pass the original file and mapping arguments to verify_*."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tcrkit import pipeline
from tcrkit.cli import main
from tcrkit.reporting import embeddings, figures, report

from .exports import SPLITS, exports
from .inputs import derive

CSVS = {s + ".csv" for s in SPLITS}


@dataclass
class Run:
    out: Path
    events: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    donors: list = field(default_factory=list)
    pairs: list = field(default_factory=list)
    checked: dict = field(default_factory=dict)
    encoded: dict = field(default_factory=dict)
    fits: list = field(default_factory=list)
    figures: dict = field(default_factory=dict)


def run(args, out):
    """Execute the real CLI with a fresh --out and observe actual decisions before publication."""
    trace = Run(out)
    plan_split, sample, check = pipeline.plan_csv_split, pipeline.sample_csv_negatives, pipeline.check_csvs
    write, views = report.write_build_report, figures._views
    encode = embeddings.features

    def observe_plan(cleaned, index):
        trace.events.append("plan")
        trace.flags = list(zip(cleaned.final_positive_eligible, cleaned.as_donor_eligible))
        return plan_split(cleaned, index)

    def sample_pairs(plan, binders, user, refs):
        trace.events.append("sample")
        trace.donors = sorted(zip(plan.donors.cdr3_canon, plan.donors.split))
        replacements = sample(plan, binders, user, refs)
        trace.pairs = sorted((r.split, r.cdr3_canon, r.epitope_canon, r.hla_canon, replacements[r.entity_id])
                             for r in plan.positives.itertuples())
        assert len(replacements) == len(trace.pairs)
        return replacements

    def check_files(staged, cleaned, refs, donors):
        assert not out.exists() and {p.name for p in staged.iterdir()} == CSVS
        assert sorted(zip(donors.cdr3_canon, donors.split)) == trace.donors
        assert trace.flags == list(zip(cleaned.final_positive_eligible, cleaned.as_donor_eligible))
        counts = check(staged, cleaned, refs, donors)
        trace.events.append("checked")
        trace.checked = counts.copy()
        return counts

    def write_after_check(staged, *a, **kw):
        assert not out.exists() and {p.name for p in staged.iterdir()} == CSVS
        trace.events.append("report")
        return write(staged, *a, **kw)

    def observe_views(*a):
        for name, fig in views(*a):
            assert name not in trace.figures
            trace.figures[name] = fig
            yield name, fig

    def observe_features(key, sequences):
        assert key not in trace.encoded
        trace.encoded[key] = list(sequences)
        return encode(key, sequences)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "plan_csv_split", observe_plan)
        patch.setattr(pipeline, "sample_csv_negatives", sample_pairs)
        patch.setattr(pipeline, "check_csvs", check_files)
        patch.setattr(report, "write_build_report", write_after_check)
        patch.setattr(figures, "_views", observe_views)
        patch.setattr(embeddings, "features", observe_features)
        if "--report" in args:
            import umap
            fit = umap.UMAP.fit_transform

            def observe_fit(model, matrix):
                before = matrix.copy()
                xy = fit(model, matrix)
                trace.fits.append((model, before, xy.copy()))
                return xy

            patch.setattr(umap.UMAP, "fit_transform", observe_fit)
        assert main([*args, "--out", str(out)]) == 0
    return trace


def compare(path, expected, actual):
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys(), (path, expected.keys() ^ actual.keys())
        for key, value in expected.items():
            compare(f"{path}.{key}", value, actual[key])
    elif isinstance(expected, list):
        assert len(expected) == len(actual), (path, len(expected), len(actual))
        for i, value in enumerate(expected):
            compare(f"{path}.{i}", value, actual[i])
    else:
        assert type(expected) is type(actual) and expected == actual, f"{path}: expected {expected!r}, got {actual!r}"


def verify_report(directory, expected, result, groups):
    assert {p.name for p in directory.iterdir()} == {"summary.json", "report.html", "figures"}
    compare("summary", expected, json.loads((directory / "summary.json").read_text(encoding="utf-8")))
    from .display import verify_display
    verify_display(directory, expected, result, groups)
    return expected


def verify_inspect(args, result):
    assert args[0] == "inspect" and "--ref" not in args
    assert not result.events and not result.encoded
    expected = derive(args)[0]
    expected.update(seed=None, checks="not_run")
    return verify_report(result.out, expected, result, {})


def verify_build(args, plain, reported):
    assert args[0] == "build" and "--ref" in args
    assert {p.name for p in plain.out.iterdir()} == CSVS
    assert {p.name for p in reported.out.iterdir()} == CSVS | {"report"}
    for file in CSVS:
        assert (plain.out / file).read_bytes() == (reported.out / file).read_bytes(), file
    assert plain.events == ["plan", "sample", "checked"] and not plain.figures and not plain.encoded
    assert reported.events == [*plain.events, "report"]
    for key in ("flags", "pairs", "donors", "checked"):
        compare(key, getattr(plain, key), getattr(reported, key))
    expected, flags, *evidence = derive(args)
    compare("eligibility", flags, reported.flags)
    groups = exports(reported, expected, *evidence)
    return verify_report(reported.out / "report", expected, reported, groups)
