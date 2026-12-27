"""Inspect a labelled CSV or build three checked CSVs with references."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from tcrkit.checks import CheckError
from tcrkit.pipeline import build_csv
from tcrkit.readers import CsvInput, InputError, print_message
from tcrkit.split import Infeasible

EXIT_INPUT_ERROR = 4
REPORT_INSTALL = 'From the checkout, install report dependencies with python -m pip install ".[report]"'
EXAMPLE_USER = ("examples/user.csv --cdr3b cdr3b --epitope peptide --hla mhc "
                "--label label --species species")


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default exit code 2 would collide with "infeasible"
        self.print_usage(sys.stderr)
        self.exit(EXIT_INPUT_ERROR, f"{self.prog}: error: {message}\n")


def _source(filename: str) -> CsvInput:
    return CsvInput(Path(filename), {})


class _Column(argparse.Action):
    """Bind a column to the most recently opened file, in argument order."""

    def __call__(self, parser, namespace, values, option_string=None):
        source = namespace.ref[-1] if namespace.ref else namespace.data
        if source is None:
            parser.error(f"place USER.csv before {option_string}")
        if self.dest in source.columns or not values.strip():
            raise InputError(f"{source.path}: specify one nonempty {option_string} column.")
        source.columns[self.dest] = values.strip()


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(prog="tcrkit", description="Prepare TCR-HLA-epitope datasets.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    build = sub.add_parser(
        "build", help="build three checked CSV files, optionally with --report", allow_abbrev=False,
        usage=("%(prog)s USER.csv --cdr3b COL --epitope COL --hla COL --label COL "
               "[--chain COL] [--species COL] --ref TRAIN.csv --cdr3b COL --epitope COL "
               "[--hla COL] [--label COL] [--chain COL] [--species COL] [--ref ...] "
               "[--out DIR] [--report]"),
        description="Column options apply to the preceding file. Start each reference with --ref.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(f"{REPORT_INSTALL}\n"
                "With --report, find report.html, summary.json and figures/ under DIR/report/.\n"
                "Full UMAP fits can take time. Omit --report for CSVs alone.\n\n"
                f"tcrkit build {EXAMPLE_USER} --ref examples/reference_a.csv "
                "--cdr3b CDR3 --epitope Antigen --hla HLA --label Label "
                "--ref examples/reference_b.csv --cdr3b receptor --epitope epitope "
                "--hla allele --label binder --report"),
    )
    inspect = sub.add_parser(
        "inspect", help="write an offline input quality report", allow_abbrev=False,
        usage=("%(prog)s USER.csv --cdr3b COL --epitope COL --hla COL --label COL "
               "[--chain COL] [--species COL] [--out DIR]"),
        description="Inspect user data alone. No references, splitting or leakage checks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(f"{REPORT_INSTALL}\n"
                "Find report.html, summary.json and figures/ directly under DIR.\n"
                "Review exclusions even if no positives qualify. References can change eligibility.\n\n"
                f"tcrkit inspect {EXAMPLE_USER}"),
    )
    inspect.set_defaults(ref=None)
    build.add_argument("--ref", type=_source, action="append", required=True,
                       metavar="TRAIN.csv", help="start one reference with its own columns")
    build.add_argument("--report", action="store_true",
                       help="include an offline report on inputs, splits, epitope abundance, "
                            "sequence distances, donor use and UMAP in report/")
    columns = (
        ("cdr3b", "confirmed beta-chain CDR3 (required for every file)"),
        ("epitope", "epitope (required for every file)"),
        ("hla", "HLA allele (required for user data)"),
        ("label", "binding label, 1 or 0 (required for user data)"),
        ("chain", "chain identifier (optional)"),
        ("species", "TCR species (optional)"),
    )
    for command, directory in ((build, "output"), (inspect, "inspect")):
        command.add_argument("data", type=_source, metavar="USER.csv", help="labelled user records")
        for flag, meaning in columns:
            command.add_argument(f"--{flag}", action=_Column, metavar="COL", help=meaning)
        command.add_argument("--out", type=Path, default=Path(directory), metavar="DIR",
                             help="new output directory (default: %(default)s/). Never overwrites.")
    if argv is None:
        argv = sys.argv[1:]
    try:
        args = parser.parse_args(argv)
        if args.command == "inspect":
            from tcrkit.reporting.report import inspect_csv

            inspect_csv(args.data, output=args.out)
        else:
            build_csv(args.data, args.ref, output=args.out, report=args.report)
    except InputError as exc:
        print_message(f"tcrkit {argv[0]}: {exc}", sys.stderr)
        return EXIT_INPUT_ERROR
    except Infeasible as exc:
        print_message(f"tcrkit build: {args.data.path}: {exc}", sys.stderr)
        return 2
    except KeyError as exc:
        print(f"tcrkit {args.command}: {args.data.path}: missing required {args.command} index entry {exc}. "
              "Output not published. Report this internal error.", file=sys.stderr)
        return 3
    except (CheckError, OSError, csv.Error, UnicodeError, RuntimeError) as exc:
        print_message(f"tcrkit {args.command}: {args.data.path}: output not published: {exc}", sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
