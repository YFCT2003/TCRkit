"""Command-line entry point. Exit codes: 0 pass, 1 not implemented, 2 infeasible,
3 failed, 4 configuration/input error."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tcrkit.config import ConfigError
from tcrkit.io import InputError
from tcrkit.run import validate

EXIT_NOT_IMPLEMENTED = 1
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


def _not_implemented(args) -> int:
    print(f"tcrkit {args.command}: not implemented yet", file=sys.stderr)
    return EXIT_NOT_IMPLEMENTED


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="tcrkit", description="Auditable TCR-HLA-Epitope benchmark dataset curation.")
    sub = p.add_subparsers(dest="command", required=True, parser_class=_Parser)

    v = sub.add_parser("validate", help="check the configuration and input manifests only")
    v.add_argument("--config", type=Path, required=True)
    v.add_argument("--resources", type=Path, default=Path("resources"),
                   help="directory holding ipd_imgt_hla/<release>/ (default: ./resources)")
    v.set_defaults(func=_validate)

    b = sub.add_parser("build", help="run Stages 1-4 (not implemented yet)")
    b.add_argument("--config", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.set_defaults(func=_not_implemented)

    s = sub.add_parser("sample", help="re-run Stage 3 and audit on an existing run (not implemented yet)")
    s.add_argument("--config", type=Path, required=True)
    s.add_argument("--reuse", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(func=_not_implemented)

    a = sub.add_parser("audit", help="independent audit of an existing run (not implemented yet)")
    a.add_argument("--run", type=Path, required=True)
    a.set_defaults(func=_not_implemented)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
