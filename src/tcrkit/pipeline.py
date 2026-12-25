"""Build and check the three CSVs before publishing the directory."""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from tcrkit import defaults
from tcrkit.checks import check_csvs
from tcrkit.cleaning import clean_user
from tcrkit.hla_sequences import resolve_sequences
from tcrkit.negatives import sample_csv_negatives
from tcrkit.readers import CsvInput, InputError, print_message, read_inputs
from tcrkit.reference import build_reference
from tcrkit.split import Infeasible, plan_csv_split


def explain_infeasible(exc: Infeasible) -> str:
    """Distinguish proven constraints from a bounded search that found no solution."""
    if exc.code == "no_positives":
        return exc.evidence["summary"]
    causes = {c["id"]: c["evidence"] for c in exc.evidence.get("falsified_conditions", [])}
    if "N1" in causes:
        return ("no eligible external_test epitope remains after reference and receptor "
                "group exclusion. Provide additional unexposed user data.")
    if "N2" in causes:
        return ("internal_test needs a train epitope with a separate unexposed "
                "receptor group. Provide more independent user receptors.")
    if "N3" in causes:
        return f"need at least {causes['N3']['required']} eligible positives across three splits."
    if "N6" in causes:
        epitope = causes["N6"]["epitopes_without_a_legal_donor"][0]["epitope"]
        return f"no eligible negative donor for {epitope}. Provide more unrelated user receptors."
    if "N4" in causes:
        return ("too few independent receptor groups to satisfy both test sets. "
                "Provide more unexposed receptors and epitopes.")
    message = "No legal split found within the search limit. A valid split may still exist."
    closest = exc.evidence.get("closest_attempt") or {}
    for problem in closest.get("violated_constraints", []):
        if "legal_donors" in problem:
            return (f"{message} Closest attempt: "
                    f"{problem['split']} {problem['epitope']} {problem['hla']} needs "
                    f"{problem['k']} negative donors, found {problem['legal_donors']}.")
    return message


def _paired_rows(positives, replacements, sequences):
    for row in positives.itertuples(index=False):
        target = row.epitope_canon, row.hla_canon, *sequences[row.hla_canon]
        yield *target, row.cdr3_canon, 1
        yield *target, replacements[row.entity_id], 0


def _write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("Epitope", "HLA", "HLA_pseudo", "HLA_full", "CDR3B", "Label"))
        writer.writerows(rows)


def build_csv(data: CsvInput, refs: list[CsvInput], *, output: Path = Path("output")) -> None:
    if output.exists() or output.is_symlink():
        raise InputError(f"{output} already exists. Choose a new directory with --out.")
    user, references = read_inputs(data, refs)
    print("CDR3B uses the leading C heuristic. Trimmed sequences starting with C "
          "may miss padding and complete non-C sequences may receive extra C/F.")
    index = build_reference(user, references)
    cleaned = clean_user(user, index.binders)
    rejected = cleaned.loc[cleaned["reliable_positive"], "final_positive_rejections"]
    reasons = Counter(reason for row in rejected for reason in row)
    positives = cleaned["final_positive_eligible"].sum()
    low, high = defaults.CDR3_LENGTH_RANGE
    input_negatives = int(user["source_label"].eq("0").sum())
    summary = (f"{data.path}: human MHC-I, {defaults.EPITOPE_LENGTH}-mer, CDR3B length {low}-{high}, "
               f"positives={positives}, input_negatives_excluded={input_negatives}, "
               f"references={len(references)}")
    print_message(summary + "".join(f" {key}={n}" for key, n in reasons.items()), sys.stdout)
    if not positives:
        raise Infeasible("no_positives", {"summary": "no eligible positives. Check the filter "
                         "counts above and provide Label=1 rows with valid HLA-A/B/C alleles."})

    plan = plan_csv_split(cleaned, index)
    replacements = sample_csv_negatives(plan, index.binders, user, references)

    try:
        sequences = resolve_sequences(set(plan.positives["hla_canon"]))
    except InputError as exc:
        raise InputError(f"{data.path}: {exc}") from exc

    # A same-filesystem directory rename publishes all three files in one step.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".tcrkit-") as work:
        staged = Path(work) / "output"
        staged.mkdir()
        for split in defaults.SPLITS:
            rows = plan.positives.loc[plan.positives["split"] == split]
            _write_csv(staged / f"{split}.csv", _paired_rows(rows, replacements, sequences))
        counts = check_csvs(staged, cleaned, references, plan.donors)
        staged.rename(output)

    print("Independent checks passed for supplied comparable data. "
          "Label=0 denotes generated presumed negatives.")
    print_message(f"Output: {output}", sys.stdout)
    total = sum(counts.values())
    for split, count in counts.items():
        share = count / total
        target = defaults.TARGET_RATIOS[split]
        peptides = plan.positives.loc[plan.positives["split"] == split, "epitope_canon"]
        sizes = peptides.value_counts()
        print(f"{split}: positives={count} negatives={count} share={share:.3%} "
              f"target={target:.0%} epitopes={len(sizes)} singleton_epitopes={sizes.eq(1).sum()}")
        if abs(share - target) > defaults.WARN_SHARE_DIFFERENCE + 1e-12:
            print(f"Warning: {split} share differs from target by more than "
                  f"{defaults.WARN_SHARE_DIFFERENCE * 100:g} percentage points. "
                  "Isolation and donor constraints take precedence.")
        if split != "train" and count < defaults.WARN_BELOW_TEST_POSITIVES:
            print(f"Warning: {split} has fewer than {defaults.WARN_BELOW_TEST_POSITIVES} "
                  "positives. Evaluation may be unstable.")
