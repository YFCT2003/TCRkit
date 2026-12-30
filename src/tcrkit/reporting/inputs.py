"""Input quality and eligibility before splitting (figures 1–4)."""
from collections import Counter
from collections.abc import Sequence

import pandas as pd

from tcrkit import defaults
from tcrkit.readers import CsvInput


def _distribution(counts: dict[str, int], denominator: int) -> dict:
    return {
        "denominator": denominator,
        "counts": counts,
        "fractions": {k: n / denominator if denominator else None for k, n in counts.items()},
    }


def _reasons(column: pd.Series) -> dict[str, int]:
    return dict(sorted(Counter(code for code in column if code).items()))


def _file(source: CsvInput, table: pd.DataFrame, role: str) -> dict:
    reasons = _reasons(table["cdr3_reason"])
    invalid = sum(reasons.values())
    padded = int(table["cdr3_padded"].sum())
    counts = {"kept": len(table) - padded - invalid, "padded": padded, "invalid": invalid}
    return {
        "role": role,
        "filename": source.path.name,
        "columns": source.columns.copy(),
        "rows": len(table),
        "cdr3": _distribution(counts, len(table)),
        "cdr3_invalid_reasons": reasons,
    }


def _length_counts(lengths: pd.Series) -> dict[str, int]:
    # JSON object keys are strings. Sort numerically before conversion.
    return {str(k): n for k, n in sorted(Counter(lengths).items())}


def _cdr3_length(table: pd.DataFrame, mapped: bool) -> dict:
    valid = table["cdr3_reason"].eq("")
    eligible = table["final_positive_eligible"]
    missing = table["source_tcr_species"].str.strip().eq("")
    inputs = valid & ~missing & ~table["species_declared_non_human"] if mapped else valid
    lengths = table["cdr3_length"]
    # A retained triplet with blank species can add a length absent from human input.
    observed = sorted(lengths[inputs | eligible].unique())

    def profile(mask: pd.Series) -> dict:
        counts = Counter(lengths[mask])
        return _distribution({str(k): counts[k] for k in observed}, int(mask.sum()))

    return {
        "valid_rows": int(valid.sum()),
        "valid_input": profile(inputs),
        "eligible_positives": profile(eligible),
        "valid_missing_species": int((valid & missing).sum()) if mapped else None,
        "eligible_missing_species": int((eligible & missing).sum()) if mapped else None,
        "task_range": list(defaults.CDR3_LENGTH_RANGE),
        "in_range": int(lengths[valid].between(*defaults.CDR3_LENGTH_RANGE).sum()),
    }


def _epitope_length(table: pd.DataFrame) -> dict:
    lengths = table.loc[table["epitope_reason"].eq(""), "epitope_length"]
    return {
        "valid_rows": len(lengths),
        "counts": _length_counts(lengths),
        "task_length": defaults.EPITOPE_LENGTH,
        "in_range": int(lengths.eq(defaults.EPITOPE_LENGTH).sum()),
        "invalid_reasons": _reasons(table["epitope_reason"]),
    }


def _hla(table: pd.DataFrame) -> dict:
    # Count each input row, even when other fields would exclude the sample.
    alleles = Counter(h for h in table["hla_two_field"] if h)
    ranked = sorted(alleles.items(), key=lambda item: (-item[1], item[0]))
    loci = {"A": 0, "B": 0, "C": 0}
    for allele, count in ranked:
        locus = allele.removeprefix("HLA-").partition("*")[0]
        loci[locus] += count
    valid = sum(loci.values())
    return {
        "input_rows": len(table),
        "valid_rows": valid,
        "top_15": [{"allele": h, "count": n} for h, n in ranked[:15]],
        "other": sum(n for _, n in ranked[15:]),
        "loci": _distribution(loci, valid),
        "invalid_reasons": _reasons(table["hla_reason"]),
    }


def _species(table: pd.DataFrame, mapped: bool) -> dict:
    if not mapped:
        return {"mapped": False}
    missing = int(table["source_tcr_species"].str.strip().eq("").sum())
    other = int(table["species_declared_non_human"].sum())
    return {"mapped": True, "human": len(table) - other - missing, "other": other, "missing": missing}


def _cleaning(table: pd.DataFrame) -> dict:
    # Use the decisions on the complete evidence. The display order differs
    # from the order of the rejection codes, including for non-positive rows.
    reasons = table["final_positive_rejections"]
    hits = {
        "label": ~table["reliable_positive"],
        "cdr3_invalid": table["cdr3_reason"].ne(""),
        "epitope_invalid": table["epitope_reason"].ne(""),
        "multi_target": table["multi_target"],
        "species": table["species_declared_non_human"],
        "cdr3_length": reasons.map(lambda r: "cdr3_length_out_of_task_range" in r),
        "epitope_length": reasons.map(lambda r: "epitope_length_out_of_task" in r),
        "hla": table["hla_reason"].ne(""),
        "conflict": table["conflict_isolated"],
        "duplicate_triplet": reasons.map(lambda r: "duplicate_triplet" in r),
    }
    remaining = pd.Series(True, index=table.index)
    steps = []
    for name, mask in hits.items():
        excluded = int((remaining & mask).sum())
        remaining &= ~mask
        steps.append({"step": name, "excluded": excluded, "remaining": int(remaining.sum()),
                      "all_hits": int(mask.sum())})

    counts = Counter(reason for row in reasons for reason in row)
    donors = table.loc[table["as_donor_eligible"], "cdr3_canon"]
    return {
        "input_rows": len(table),
        "steps": steps,
        "reason_counts": dict(sorted(counts.items())),
        "positive_triplets": int(table["final_positive_eligible"].sum()),
        "donor_rows": len(donors),
        "distinct_donors": int(donors.nunique()),
    }


def input_statistics(
    user: CsvInput,
    cleaned: pd.DataFrame,
    references: Sequence[tuple[CsvInput, pd.DataFrame]] = (),
) -> dict:
    """Summarize clean_user's full table and the ordered, normalized reference inputs."""
    files = [_file(user, cleaned, "user")]
    files.extend(_file(source, table, "reference") for source, table in references)
    mapped = "species" in user.columns
    return {
        "files": files,
        "cdr3_length": _cdr3_length(cleaned, mapped),
        "epitope_length": _epitope_length(cleaned),
        "hla": _hla(cleaned),
        "species": _species(cleaned, mapped),
        "cleaning": _cleaning(cleaned),
    }
