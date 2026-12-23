"""CLI for CSV builds and legacy run bundles.

Exit codes: 0 success, 2 infeasible, 3 failed, 4 configuration or input error.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from tcrkit.cleaning import clean_user
from tcrkit.config import ConfigError
from tcrkit.io import InputError
from tcrkit.readers import read_inputs
from tcrkit.run import audit_run, run, validate

EXIT_CONFIG_ERROR = 4


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default exit code 2 would collide with "infeasible"
        self.print_usage(sys.stderr)
        self.exit(EXIT_CONFIG_ERROR, f"{self.prog}: error: {message}\n")


def _validate(args) -> int:
    try:
        v = validate(args.config, args.resources)
    except (ConfigError, InputError) as e:
        print(f"tcrkit validate: error: {e}", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    by_source = {}
    for a in v.assets:
        by_source.setdefault((a["role"], a["source"]), []).append(a)
    print("configuration and inputs valid")
    print(f"  IPD-IMGT/HLA release: {v.config.resources.ipd_imgt_hla_release} ({v.ipd_dir})")
    print(f"  sources: {len(by_source)}, input files: {len(v.assets)}, records: {sum(a['row_count'] for a in v.assets)}")
    for (role, source), assets in by_source.items():
        a = assets[0]
        status = f", coverage_status {a['coverage_status']}" if "coverage_status" in a else ""
        print(f"  {role}: {source} {a['dataset_version']} (parser_version {a['parser_version']}{status})")
        for x in assets:
            split = f" [{x['split']}]" if x["split"] else ""
            print(f"    {x['asset_id']}{split}: {x['row_count']} rows, {x['accepted_count']} source records, labels {x['label_counts']}")
    return 0


def _build(args) -> int:
    if args.config is not None:
        if args.out is None or args.ref:
            print("tcrkit build: --config requires --out and cannot use --ref", file=sys.stderr)
            return EXIT_CONFIG_ERROR
        args.resources = args.resources or Path("resources")
        return _run(args, reuse=None)
    if not args.ref:
        print("tcrkit build: CSV input requires --ref TRAIN.csv [TRAIN.csv ...]", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    if args.out is not None:
        print("tcrkit build: remove --out for CSV input. The output directory is output/.",
              file=sys.stderr)
        return EXIT_CONFIG_ERROR
    if args.resources is not None:
        print("tcrkit build: remove --resources for CSV input. HLA resources are located "
              "automatically.", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    try:
        user, references = read_inputs(args.data, args.ref)
    except InputError as exc:
        print(f"tcrkit build: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    print("CDR3beta uses the leading C heuristic. Trimmed sequences starting with C "
          "may miss padding and complete non-C sequences may receive extra C/F.")
    cleaned = clean_user(user)
    rejected = cleaned.loc[cleaned["reliable_positive"], "final_positive_rejections"]
    counts = Counter(reason for row in rejected for reason in row)
    positives = cleaned["final_positive_eligible"].sum()
    print(f"{args.data}: human MHC-I, 9-mer, CDR3beta length 10-20, "
          f"positives={positives}, references={len(references)}",
          *(f"{key}={n}" for key, n in counts.items()))
    if not positives:
        print(f"{args.data}: no eligible positives. Check the filter counts above and "
              "provide matching Label=1 rows with valid HLA-A/B/C alleles.", file=sys.stderr)
        return 2
    print("CSV input processed. Splitting and export are not implemented yet.", file=sys.stderr)
    return 3


def _sample(args) -> int:
    return _run(args, reuse=args.reuse)


def _run(args, reuse: Path | None) -> int:
    try:
        result = run(args.config, args.out, args.resources, reuse=reuse)
    except (ConfigError, InputError) as e:
        print(f"tcrkit {args.command}: error: {e}", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    stream = sys.stdout if result.exit_code == 0 else sys.stderr
    print(f"{result.status}: {result.message}", file=stream)
    print(f"  run bundle: {result.path}", file=stream)
    if result.audit is not None:
        for check in result.audit.checks:
            mark = "ok  " if check.passed else "FAIL"
            print(f"  {mark} {check.name} ({check.independence})", file=stream)
        for warning in result.audit.warnings:
            print(f"  warning: {warning['warning']}", file=stream)
    if result.exit_code != 0:
        print("  this run is NOT certified; its products are kept and marked as such",
              file=stream)
    return result.exit_code


def _audit(args) -> int:
    try:
        report = audit_run(args.run)
    except (ConfigError, InputError) as e:
        print(f"tcrkit audit: error: {e}", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    stream = sys.stdout if report.status != "failed" else sys.stderr
    print(f"{report.status} (read-only audit of {args.run})", file=stream)
    for check in report.checks:
        mark = "ok  " if check.passed else "FAIL"
        print(f"  {mark} {check.name} ({check.independence})", file=stream)
    for warning in report.warnings:
        print(f"  warning: {warning['warning']}", file=stream)
    return 0 if report.status != "failed" else 3


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="tcrkit", description="Auditable TCR-HLA-Epitope benchmark dataset curation.")
    sub = p.add_subparsers(dest="command", required=True, parser_class=_Parser)
    resources = dict(type=Path, default=Path("resources"),
                     help="directory holding ipd_imgt_hla/<release>/ (default: ./resources)")

    v = sub.add_parser("validate", help="check the configuration and input manifests only")
    v.add_argument("--config", type=Path, required=True)
    v.add_argument("--resources", **resources)
    v.set_defaults(func=_validate)

    b = sub.add_parser("build", help="build from a user CSV and reference training CSVs")
    source = b.add_mutually_exclusive_group(required=True)
    source.add_argument("data", type=Path, nargs="?")
    source.add_argument("--config", type=Path)
    b.add_argument("--ref", type=Path, nargs="+", action="extend", metavar="TRAIN.csv")
    b.add_argument("--out", type=Path)
    b.add_argument("--resources", type=Path)
    b.set_defaults(func=_build)

    s = sub.add_parser("sample", help="rerun Stage 3 and the audit on an existing run's "
                                      "frozen Stage 1 and Stage 2 products")
    s.add_argument("--config", type=Path, required=True)
    s.add_argument("--reuse", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--resources", **resources)
    s.set_defaults(func=_sample)

    a = sub.add_parser("audit", help="independent read-only audit of an existing run")
    a.add_argument("--run", type=Path, required=True)
    a.set_defaults(func=_audit)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
