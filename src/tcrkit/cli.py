"""Build three checked CSVs from user and reference training data."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from tcrkit.checks import CheckError
from tcrkit.pipeline import build_csv, explain_infeasible
from tcrkit.readers import InputError
from tcrkit.split import Infeasible

EXIT_INPUT_ERROR = 4


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default exit code 2 would collide with "infeasible"
        self.print_usage(sys.stderr)
        self.exit(EXIT_INPUT_ERROR, f"{self.prog}: error: {message}\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(prog="tcrkit", description="Prepare TCR-HLA-epitope datasets.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    build = sub.add_parser("build", help="build three checked CSV files in output/")
    build.add_argument("data", type=Path, metavar="USER.csv", help="labelled user records")
    build.add_argument("--ref", type=Path, nargs="+", action="extend", required=True,
                       metavar="TRAIN.csv", help="one or more reference training files")
    args = parser.parse_args(argv)
    try:
        build_csv(args.data, args.ref)
    except InputError as exc:
        print(f"tcrkit build: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    except Infeasible as exc:
        print(f"tcrkit build: {args.data}: {explain_infeasible(exc)}", file=sys.stderr)
        return 2
    except KeyError as exc:
        print(f"tcrkit build: {args.data}: missing required build index entry {exc}. "
              "Output not published. Report this internal error.", file=sys.stderr)
        return 3
    except (CheckError, OSError, csv.Error, UnicodeError, RuntimeError) as exc:
        print(f"tcrkit build: {args.data}: output not published: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
