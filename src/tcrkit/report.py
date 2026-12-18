"""Exports, the production report, the certificate and the run manifest (spec §1, §7.2, §8).

What leaves a run:

- exactly three CSV files - `train.csv`, `internal_test.csv`, `external_test.csv` - whose
  first four columns are `Epitope,HLA,CDR3beta,Label`. There is **no** `validation.csv` and
  no fold file of any kind; downstream cross-validation inside `train.csv` is the
  downstream's own business and must group by the exported `atomic_group_id` (§1, §12 L14).
- one metadata sidecar joined on `example_id`, carrying the identities, the label source and
  the negative lineage of every exported row (§8.2).
- **one** production report, `report.json`, sectioned by the six contents of §8.2. Merging
  the seven illustrative files of §8.1 into one is an `[E]` decision and removes no required
  content; `audit_report.json` and `certificate.json` stay separate, because the audit has
  to be producible without reading the production report (§8.1).
- `manifest.json` with the checksum and the size of every file, and the column schema and
  dtype of the three CSVs (§8.1 [H]).

An infeasible or failed run still writes what it produced, and every artefact it writes says
`certified: false` with the terminal status, so it cannot be mistaken for a publishable
product (§8.1 [H], §10).
"""
from __future__ import annotations

from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from tcrkit import identity
from tcrkit.config import Config, resolved_config
from tcrkit.exposure import (
    CONFIRMED,
    DEV_ROLES,
    NOT_FOUND,
    POSSIBLE,
    UNVERIFIABLE,
)
from tcrkit.io import sha256_file
from tcrkit.negatives import DISCLAIMERS, LABEL_SEMANTICS, STRATEGY, antigen_types
from tcrkit.split import SPLITS

CSV_COLUMNS = ("Epitope", "HLA", "CDR3beta", "Label", "example_id")
CSV_DTYPES = {"Epitope": "string", "HLA": "string", "CDR3beta": "string", "Label": "int64",
              "example_id": "string"}
DATASET_FILES = {split: f"{split}.csv" for split in SPLITS}

# The lineage a generated negative carries into the sidecar (§6.6, §8.2).
LINEAGE_COLUMNS = ("target_id", "tier", "tier_name", "phase", "donor_used_count",
                   "donor_evidence_ids", "donor_class_set", "donor_allele_set",
                   "donor_allele_complete", "donor_antigen_set", "target_allele",
                   "target_antigen", "l3_excluded_full", "l3_excluded_partial",
                   "config_digest", "sampling_seed")
_INTEGER_LINEAGE = ("tier", "phase", "donor_used_count", "l3_excluded_full",
                    "l3_excluded_partial", "sampling_seed")
_TUPLE_LINEAGE = ("donor_evidence_ids", "donor_class_set", "donor_allele_set",
                  "donor_antigen_set")

PRESUMED_NEGATIVE = "as_generated_presumed_negative"

CERTIFICATION_MEANS = (
    "This certificate states only that, under the data coverage, definitions and policies "
    "recorded below, the declared construction constraints passed independent "
    "recomputation (§7.0)."
)
CERTIFICATION_DOES_NOT_MEAN = (
    "It does not state that the dataset is free of statistical bias.",
    "It does not state that every artificial negative is a true non-binder: Label=0 is an "
    "AS-Generated Presumed Negative (§12 L1).",
    "It does not state that a model's performance on this dataset extrapolates to "
    "real-world priors (§7.0, §12 L9).",
    "It makes no absolute claim about leakage: what passed the audit is the set of hard "
    "constraints declared here, for the coverage, definitions and policies declared here, "
    "and nothing wider (§7.2 [H]).",
)

# §12 [H]: every known limitation must appear in the certificate and the user documentation.
LIMITATIONS: dict[str, str] = {
    "L1": "Label=0 is an AS presumed negative, not an experimentally confirmed non-binder. "
          "Certification does not state that every artificial negative is a true negative.",
    "L2": "Cross-class and cross-allele reshuffling can introduce label-correlated "
          "covariate shift and shortcut-learning risk into the negative class (CD4 vs CD8 "
          "CDR3beta statistics, HLA-associated TCRbeta features, batch effects between "
          "sources). V1 does not detect or quantify that bias; the donor MHC class / allele "
          "composition and the tier composition in the negative sampling report are what a "
          "reader judges the risk from. Certification does not state that the dataset is "
          "free of statistical bias.",
    "L3": "The positive-conflict exclusion (L3) uses exact matching only. A donor a few "
          "residues away from a known binder can still be written as a negative of that "
          "epitope, and the resulting label noise concentrates on the best-studied "
          "epitopes. V1 implements no neighbour-level positive-conflict exclusion.",
    "L4": "The four-tier order is an unvalidated working hypothesis - especially Tier 2 "
          "within an allele group or supertype, where TCR recognition across close alleles "
          "is documented, and Tier 3 under the coarse Lu9 taxonomy. A tier must not be read "
          "as an experimentally established ordering of false-negative probability.",
    "L5": "Levenshtein distance captures neither nested or elongated peptide relations nor "
          "binding-core similarity, and is not equivalent to immunological "
          "cross-reactivity; it is only an operational definition of generalisation "
          "difficulty.",
    "L6": "CDR3beta alone is not a complete alpha-beta TCR identity; a beta-only "
          "multi-target observation is not confirmed cross-reactivity.",
    "L7": "External Test is a set difference against the declared Reference Universe, not a "
          "random sample and not an experimental external validation cohort. Its epitope "
          "diversity may be low, per-epitope variance high and statistical power limited; "
          "the tool runs no power analysis, and the user sets the lower bounds through "
          "`split.minimum_sizes`. Overlap with a reference model's historical *test* data "
          "is reported but not excluded, and because published models usually select their "
          "model on that test set, this is a soft exposure V1 does not remove.",
    "L8": "The composition of the datasets depends on the Reference Universe and on the "
          "input corpus; new evidence can cost existing samples their eligibility, so the "
          "size is not guaranteed to grow monotonically, and runs under different Reference "
          "Universes are not directly comparable with one another.",
    "L9": "The 1:1 positive-to-negative ratio does not reflect the real-world binding prior; "
          "absolute calibration or AUPRC values must not be interpreted through it.",
    "L10": "`verified_complete` holds only relative to the obtainable public training "
           "configuration. It cannot prove that a model never saw other, undisclosed data.",
    "L11": "Donor non-reuse is a preference, not a hard constraint. The two-phase greedy "
           "algorithm does not minimise reuse globally, and the pMHC round robin balances "
           "neither the tier composition between pMHC nor any tier ratio. The measured "
           "values in this run's report are the whole of what is claimed.",
    "L12": "The global split search of Stage 2 has no completeness guarantee. "
           "`split_search_exhausted` states that the current algorithm found no legal split "
           "within the declared scope; it does not state that none exists (§5.4.1).",
    "L13": "This tool makes no commitment about algorithmic complexity, running time, memory "
           "use or manageable data size. Only measurements of an actual run say anything "
           "about them.",
    "L14": "Only the isolation **between** the three splits is guaranteed. `train.csv` keeps "
           "neighbouring sequences inside it by design - they belong to one indivisible "
           "Atomic Group - so random k-fold cross-validation inside `train.csv` leaks "
           "between folds. Downstream must group by the exported `atomic_group_id` (e.g. "
           "GroupKFold). V1 exports no fold split and does not check a downstream one.",
    "L15": "V1 resolves no IPD-IMGT/HLA historical alias or deleted allele: it pins "
           "`Allelelist.txt` alone, so a renamed or deleted allele is judged an invalid "
           "official name and loses Final Positive Eligibility (the record is kept and the "
           "reason is locatable). This cannot produce a wrong certification, but it costs "
           "avoidable data, and the amount depends on the age gap between the pinned "
           "release and the sources.",
    "L16": "CDR3beta boundary standardisation and canonical identity carry residual "
           "uncertainty. (a) The canonical representation is the anchor-inclusive TRB "
           "junction and `C...F` is the default operational compatibility format; an "
           "undeclared `C...F` record rests on the `default_anchor_inclusive_cf` "
           "assumption, which is not source evidence. (b) `C...F` is not the only "
           "legitimate biological junction end: IMGT classifies human TRBJ2-7*02 as ORF "
           "with J-PHE 118 replaced by Val, so `C...YV` can be a real junction. (c) V1 "
           "performs no V/J annotation or inference and the input contract has no J "
           "declaration channel, so anchors are restored only where the source declares "
           "that the omitted residues are C and F (`anchor_trimmed_cf`); a bare "
           "`anchor_trimmed` declaration is `unresolved` rather than guessed at. (d) "
           "Undeclared non-`C...F` sequences (`C...YV` included) and bare `anchor_trimmed` "
           "sequences establish no canonical identity and enter neither the strict task nor "
           "the PKB, which costs data and leaves an L3 interception gap - a known positive "
           "that cannot be intercepted may be written as an artificial negative of that "
           "epitope. The loss is reported as measured counts only; V1 estimates no "
           "theoretical bound. (e) Among records declared `anchor_inclusive` with an "
           "atypical anchor, V1 cannot tell a real atypical anchor from a declaration "
           "inconsistent with the data; both are flagged `atypical_junction_anchor` and are "
           "locatable row by row. A source declaration guarantees only that the source "
           "publishes it so, never per-record biological truth. (f) Public corpora commonly "
           "publish anchor-inclusive junctions under the name \"CDR3\", while the AIRR "
           "schema keeps `cdr3_aa` and `junction_aa` apart, so a column name is no evidence "
           "of a convention and V1 infers none from the string shape. (g) A downstream "
           "reference model's published implementation may treat boundaries differently; "
           "TCRkit maintains a single canonical representation and does not rewrite "
           "sequences per downstream input format, so a model retrained on a TCRkit dataset "
           "is not directly comparable with its original published results.",
    "L17": "Coverage status depends on the candidate corpus. The four states are judged by "
           "the literal conditions of §4.8, so whether a reference record falls to "
           "`unverifiable` can depend on which dimensions happen to be comparable and to "
           "match in this run's candidate corpus. Coverage status - the reachability of "
           "`verified_complete` included - can therefore differ between corpora and is only "
           "reported as measured per run. \"A source that lacks a column can never be "
           "`verified_complete`\" is an inaccurate statement and is not made here.",
    "L18": "The Internal Test guarantee is single-axis. Internal's CDR3beta satisfies exact "
           "and neighbour isolation against both this run's Training and the Development "
           "Exposure of every `verified_complete` reference model, but its **epitope may "
           "have been seen** by those models while training or validating - the trade-off "
           "that keeps epitope diversity (§5.1). Cross-model comparison on Internal is "
           "therefore reference-unseen on the **receptor axis only**: for a model that has "
           "seen the epitope, its peptide-level prior remains, so absolute numbers on "
           "Internal are not directly equivalent between models, and strict cross-model "
           "generalisation comparison rests on External Test. The per-model exposure status "
           "of every Internal epitope is disclosed in this run's report. Excluding an "
           "exposed receptor together with its whole Atomic Group also costs data, and that "
           "amount is reported as measured counts.",
    "L19": "Donor allele resolvability is coupled to Final Positive Eligibility. §6.2 "
           "defines `donor_allele_set` as all of a donor's resolvable two-field MHC-I "
           "alleles, while V1 reads only the two-field allele Stage 1 fills for Final "
           "Positives (loci A/B/C). Donor evidence at a non-classical class I locus "
           "(HLA-E/F/G) is therefore recorded as having an unresolvable allele, which makes "
           "`allele_complete` false and sends the donor to Tier 4 where §6.2 would allow "
           "Tier 2 or Tier 3. The deviation is conservative - it only lowers a tier, never "
           "raises one - so it produces no negative that violates §6.4 and affects neither "
           "the 1:1 condition nor any other hard condition of certification. Its "
           "consequence is a tier composition shifted towards Tier 4, which must be "
           "disclosed as measured: the tier composition must not be claimed to reflect the "
           "full §6.2 judgement.",
}


def software_version() -> str:
    try:
        return version("tcrkit")
    except PackageNotFoundError:          # running from a source tree without an install
        return "unknown"


# --- the three datasets and the metadata sidecar (§1, §8.2) -------------------------------


def examples(cur, sp, neg) -> pd.DataFrame:
    """One row per exported example, positives and generated negatives together.

    `example_id` is derived from the example's content, never from a CSV row number (§3.2),
    and `atomic_group_id` is the group of that row's receptor, which is what a downstream
    grouped cross-validation has to split on (§1, §8.2, §12 L14).
    """
    group_of = dict(zip(sp.groups["cdr3_canon"], sp.groups["atomic_group_id"]))
    sources = _label_sources(cur.evidence)

    positives = pd.DataFrame({
        "split": list(sp.positives["split"]),
        "Epitope": list(sp.positives["epitope_canon"]),
        "HLA": list(sp.positives["hla_canon"]),
        "CDR3beta": list(sp.positives["cdr3_canon"]),
        "Label": 1,
        "entity_id": list(sp.positives["entity_id"]),
        "atomic_group_id": list(sp.positives["atomic_group_id"]),
        "label_source": [sources.get(e, ("", ()))[0] for e in sp.positives["entity_id"]],
        "evidence_ids": [sources.get(e, ("", ()))[1] for e in sp.positives["entity_id"]],
    })
    negatives = pd.DataFrame({
        "split": list(neg.rows["split"]),
        "Epitope": list(neg.rows["epitope_canon"]),
        "HLA": list(neg.rows["hla_canon"]),
        "CDR3beta": list(neg.rows["cdr3_canon"]),
        "Label": 0,
        "entity_id": [identity.entity_id(c, e, h) for c, e, h
                      in zip(neg.rows["cdr3_canon"], neg.rows["epitope_canon"],
                             neg.rows["hla_canon"])],
        "atomic_group_id": [group_of.get(c, "") for c in neg.rows["cdr3_canon"]],
        "label_source": PRESUMED_NEGATIVE,
        "evidence_ids": [() for _ in range(len(neg.rows))],
        **{column: list(neg.rows[column]) for column in LINEAGE_COLUMNS},
    })
    # A positive has no negative lineage, so the lineage columns are empty on its row: an
    # integer column keeps a missing value, a set column an empty set, a text column "".
    table = pd.concat([positives, negatives], ignore_index=True)
    for column in LINEAGE_COLUMNS:
        if column in _INTEGER_LINEAGE:
            table[column] = pd.to_numeric(table[column]).astype("Int64")
        elif column in _TUPLE_LINEAGE:
            table[column] = [() if not isinstance(v, tuple) else v for v in table[column]]
        elif column == "donor_allele_complete":
            table[column] = [None if not isinstance(v, bool) else v for v in table[column]]
        else:
            table[column] = table[column].fillna("")
    table["example_id"] = [
        identity.example_id(split, int(label), cdr3, epitope, hla)
        for split, label, cdr3, epitope, hla
        in zip(table["split"], table["Label"], table["CDR3beta"], table["Epitope"],
               table["HLA"])
    ]
    order = {split: i for i, split in enumerate(SPLITS)}
    return (table.assign(_split=table["split"].map(order))
            .sort_values(["_split", "Epitope", "HLA", "CDR3beta", "Label"], kind="stable")
            .drop(columns="_split").reset_index(drop=True))


def _label_sources(evidence: pd.DataFrame) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Canonical entity -> where its positive label comes from, and the evidence behind it."""
    rows = evidence.loc[evidence["final_positive_eligible"],
                        ["entity_id", "source", "label_meaning", "evidence_id"]]
    found: dict[str, tuple[set[str], list[str]]] = {}
    for entity, source, meaning, evidence_id in rows.itertuples(index=False, name=None):
        labels, ids = found.setdefault(entity, (set(), []))
        labels.add(f"{source}:{meaning}")
        ids.append(evidence_id)
    return {entity: ("; ".join(sorted(labels)), tuple(sorted(ids)))
            for entity, (labels, ids) in found.items()}


def write_datasets(table: pd.DataFrame, directory: Path) -> dict[str, Path]:
    """Write exactly the three CSVs of §1, four fixed columns first, and nothing else."""
    directory.mkdir(parents=True, exist_ok=True)
    written = {}
    for split, name in DATASET_FILES.items():
        rows = table.loc[table["split"] == split, list(CSV_COLUMNS)]
        path = directory / name
        rows.to_csv(path, index=False, lineterminator="\n")
        written[split] = path
    return written


# --- the production report (§8.2) -----------------------------------------------------------


def production_report(run_id: str, status: str, cfg: Config, cur, sp=None, neg=None,
                      table: pd.DataFrame | None = None,
                      infeasibility: dict | None = None) -> dict:
    """`report.json`: the six §8.2 sections of one run, in one file (§8.1 [E]).

    A run that stopped early writes the sections it reached and says why the others are
    absent; it is never mistaken for a certified product, because every artefact carries the
    terminal status and `certified` (§8.1 [H]).
    """
    unavailable = f"not produced: the run ended as {status}"
    return {
        "run_id": run_id,
        "status": status,
        "certified": status.startswith("certified"),
        "report_sections": ["data_retention", "split_composition", "datasets_metadata",
                            "exposure_report", "isolation_report", "negative_sampling"],
        "data_retention": cur.retention,
        "split_composition": _split_composition(cur, sp, neg, table) if sp is not None
        else unavailable,
        "datasets_metadata": _datasets_metadata(table) if table is not None else unavailable,
        "exposure_report": cur.exposure_report,
        "isolation_report": sp.isolation_report if sp is not None else unavailable,
        "negative_sampling": neg.report if neg is not None else unavailable,
        # Not one of the six §8.2 sections: the diagnostics of §5.3 and, when the run ended
        # as infeasible, the same code and guarantee level the certificate carries, so the
        # report does not have to be read beside the certificate to see it (§5.4.1, §7.2).
        "feasibility": {"stage2": sp.feasibility if sp is not None else unavailable,
                        **({"infeasibility": _infeasibility(infeasibility)}
                           if infeasibility else {})},
    }


def _split_composition(cur, sp, neg, table: pd.DataFrame | None) -> dict:
    """§8.2 split_composition, including the Rev 1.5 disclosures.

    The achieved-versus-target ratios are **transcribed** from Stage 2's own
    `isolation_report["ratios"]`, not recomputed here, so there is one measurement of the
    `[P]` preference and not two that can drift apart (§0, §5.3, §8.2).
    """
    positives, negatives = sp.positives, (neg.rows if neg is not None else None)
    antigen = antigen_types(cur.evidence)   # the Stage 3 resolution, not a second one
    per_split = {}
    for split in SPLITS:
        rows = positives[positives["split"] == split]
        generated = negatives[negatives["split"] == split] if negatives is not None else None
        cdr3 = set(rows["cdr3_canon"]) | (set(generated["cdr3_canon"]) if generated is not None
                                          else set())
        per_split[split] = {
            "positives": int(len(rows)),
            "negatives": int(len(generated)) if generated is not None else None,
            "examples": int(len(rows)) + (int(len(generated)) if generated is not None else 0),
            "unique_cdr3beta": len(cdr3),
            "unique_epitopes": rows["epitope_canon"].nunique(),
            "unique_hla": rows["hla_canon"].nunique(),
            "donors_allocated": int((sp.donors["split"] == split).sum()),
            "cdr3_length_distribution": _counts(len(s) for s in cdr3),
            "epitope_length_distribution": _counts(len(s) for s in set(rows["epitope_canon"])),
            "hla_distribution": _counts(rows["hla_canon"]),
            "antigen_distribution": _counts(antigen.get(e, "unknown")
                                            for e in rows["epitope_canon"]),
        }
    internal = positives[positives["split"] == "internal_test"]
    train = positives[positives["split"] == "train"]
    return {
        "per_split": per_split,
        # §5.3 [H] (Rev 1.5): the [P] preference discloses what it actually achieved.
        "ratios": {**sp.isolation_report["ratios"],
                   "source": "transcribed from the Stage 2 isolation_report; not recomputed",
                   "note": "`split.target_ratios` is a [P] preference, never a hard size "
                           "bound and never a reason for an infeasibility verdict (§5.4.1)"},
        "internal_per_epitope_against_training": {
            epitope: {"internal_test": int((internal["epitope_canon"] == epitope).sum()),
                      "train": int((train["epitope_canon"] == epitope).sum())}
            for epitope in sorted(set(internal["epitope_canon"]))
        },
        "internal_epitope_reference_development_exposure":
            _internal_epitope_exposure(cur, internal),
        "metadata_sidecar_rows": int(len(table)) if table is not None else None,
    }


def _internal_epitope_exposure(cur, internal: pd.DataFrame) -> dict:
    """Per Internal epitope, per reference model, whether that model's Development Exposure
    was found to hold it (§8.2, §12 L18).

    Internal's peptide axis is deliberately not reference-unseen, so this is a disclosure and
    never a violation. A model with unverifiable Development Exposure records cannot settle
    the question, which is why its coverage status is given beside the verdict: an
    unverifiable history is never read as "unexposed" (§4.8 [H]).
    """
    models = cur.exposure_report["models"]
    epitopes = sorted(set(internal["epitope_canon"]))
    matched = _epitope_states(cur.exposure, models)
    return {
        "states": {epitope: {model: matched[model].get(epitope, _unsettled(m))
                             for model, m in sorted(models.items())}
                   for epitope in epitopes},
        "models": {model: {"coverage_status": m["coverage_status"],
                           "development_unverifiable_records":
                               m["development_exposure"]["unverifiable_records"]}
                   for model, m in sorted(models.items())},
        "development_roles": sorted(DEV_ROLES),
        "note": "Internal's epitopes may have been seen by reference models; only its "
                "receptor axis is reference-unseen (§5.1, §12 L18). `no_exposure_found` is "
                "this run's measured verdict over the comparable records, not a claim that "
                "the model never saw the epitope; where a history holds unverifiable "
                "records, silence is reported as `unverifiable` (§4.8 [H])",
    }


def _epitope_states(exposure: pd.DataFrame, models: dict) -> dict[str, dict[str, str]]:
    """Per model, the strongest four-state verdict each epitope was matched under.

    A reference record whose comparable part matched but whose remaining fields are missing
    is `possible_exposure`, not `confirmed_exposure` (§4.8 [H]), so the candidate-side
    disclosure keeps the state of the row that matched rather than reducing every match to
    "seen". Where one record confirms and another only suggests, the stronger stands.
    """
    rank = (CONFIRMED, POSSIBLE, UNVERIFIABLE)
    rows = exposure[(exposure["dimension"] == "near_epitope")
                    & exposure["role"].isin(DEV_ROLES)]
    states: dict[str, dict[str, str]] = {model: {} for model in models}
    for model, state, keys in zip(rows["model"], rows["state"], rows["matched"]):
        if state not in rank or model not in states:
            continue
        for key in keys:
            held = states[model].get(key)
            if held is None or rank.index(state) < rank.index(held):
                states[model][key] = state
    return states


def _unsettled(model: dict) -> str:
    """The verdict for an epitope no Development Exposure record of this model matched.

    `no_exposure_found` is only honest when every record of that history was comparable; a
    model holding `unverifiable` Development Exposure records cannot settle the question,
    and §4.8 [H] forbids reading its silence as "unexposed".
    """
    return (NOT_FOUND
            if not model["development_exposure"]["unverifiable_records"] else UNVERIFIABLE)


def _datasets_metadata(table: pd.DataFrame) -> dict:
    """§8.2 datasets metadata: what the sidecar holds and how it joins to the CSVs."""
    return {
        "sidecar": "datasets/metadata.parquet",
        "join_key": "example_id",
        "columns": list(table.columns),
        "rows": int(len(table)),
        "rows_per_split": _counts(table["split"]),
        "label_sources": _counts(table["label_source"]),
        "atomic_group_id": "exported for every row, `train.csv` included, so that downstream "
                           "cross-validation inside Training can group by it and avoid "
                           "neighbour leakage between folds (§1, §12 L14)",
        "negative_lineage_columns": list(LINEAGE_COLUMNS),
        "note": "`example_id` and `entity_id` are derived from content, never from a CSV row "
                "number (§3.2); a negative's `entity_id` is the identity of the generated "
                "triplet and its `target_id` names the positive it is paired with",
    }


def _counts(values) -> dict[str, int]:
    """How many times each value occurs, by value - the shape every report count uses."""
    return {str(v): int(n) for v, n in sorted(Counter(values).items())}


# --- the certificate (§4.8, §7.0, §7.2, §12) ------------------------------------------------


def certificate(run_id: str, status: str, cfg: Config, cur, inputs: list[dict],
                audit_report=None, infeasibility: dict | None = None,
                failure: dict | None = None) -> dict:
    """`certificate.json`: the scope of what was certified, and of what was not (§7.2).

    The scope is bounded on purpose: the Reference Universe with each source's coverage
    status, the isolation thresholds and the distance definition, the pinned resource
    versions, the Evidence Policies, the cross-reactivity policy, the AS policy and its
    sampling preferences, the random seeds and the software version - plus every known
    limitation of §12. No `leakage-free` or `all true negatives` claim is made anywhere
    (§7.2 [H]).
    """
    certified = status.startswith("certified")
    return {
        "run_id": run_id,
        "status": status,
        "certified": certified,
        "certification_means": CERTIFICATION_MEANS,
        "certification_does_not_mean": list(CERTIFICATION_DOES_NOT_MEAN),
        "scope": {
            "reference_universe": _reference_universe(cur, inputs),
            "isolation": {
                "distance": "Levenshtein (insertion, deletion and substitution cost 1), "
                            "symmetric, not normalised by length and with no identity "
                            "threshold (§5.2)",
                "cdr3_min_allowed_distance": cfg.isolation.cdr3.min_allowed_distance,
                "epitope_min_allowed_distance": cfg.isolation.epitope.min_allowed_distance,
                "threshold_semantics": "min_allowed_distance = k forbids distances 0..k-1 "
                                       "between sets required to be isolated; k = 1 is "
                                       "exact-only (§5.2)",
                "exact_overlap": "always computed and always hard, whatever k is (§5.2)",
                "hard_edges": "same canonical CDR3beta, and CDR3beta closer than k; their "
                              "connected components are the indivisible Atomic Groups (§5.3)",
            },
            "resources": {
                "ipd_imgt_hla_release": cfg.resources.ipd_imgt_hla_release,
                "evidence_policy_version": cfg.resources.evidence_policy_version,
                "antigen_taxonomy": cfg.resources.antigen_taxonomy,
                "note": "releases are never mixed; V1 pins Allelelist.txt alone and resolves "
                        "no historical alias (§4.4, §12 L15)",
            },
            "evidence_policies": _evidence_policies(inputs),
            "cross_reactivity": {
                "policy": cfg.task.cross_reactivity,
                "key": "canonical epitope identity: the same epitope under a different HLA "
                       "is not a second target (§4.7)",
                "donor_rule": "a known multi-target CDR3beta is never an AS donor, under "
                              "either policy, and its reliable positives stay in the PKB",
            },
            "as_policy": {
                "strategy": STRATEGY,
                "label_semantics": LABEL_SEMANTICS,
                "negatives_per_positive": 1,
                "tier_priority": ["cross_class", "cross_allele", "cross_antigen", "random"],
                "donor_selection": "unused_first_then_tier",
                "sampling_preferences": [
                    "unused donors before used ones, which outranks the tier order",
                    "inside Phase 2, fewer earlier uses before a lower tier",
                    "no donor reuse cap exists, and no minimal reuse is claimed (§12 L11)",
                ],
                "disclaimers": list(DISCLAIMERS),
            },
            "task": {
                "target_mhc_class": "I",
                "epitope_lengths": list(cfg.task.epitope_lengths),
                "cdr3_length_range": cfg.task.cdr3_length_range,
            },
            "random": {"split_seed": cfg.random.split_seed,
                       "sampling_seed": cfg.random.sampling_seed,
                       "note": "a seed change may only move [P] choices; it can change "
                               "neither eligibility nor any hard constraint (§9)"},
            "software": {"name": "tcrkit", "version": software_version()},
            "resolved_config": resolved_config(cfg),
        },
        "guarantees": _guarantees(cur, certified),
        "known_limitations": dict(LIMITATIONS),
        "measured_limitation_disclosures": _measured_disclosures(cur),
        "warnings": list(audit_report.warnings) if audit_report is not None else [],
        "degraded_or_excluded_sources": dict(cur.exposure_report["degraded_sources"]),
        "audit": {
            "independence": {c.name: c.independence for c in audit_report.checks},
            "checks_passed": [c.name for c in audit_report.checks if c.passed],
            "checks_failed": [c.name for c in audit_report.failures],
            "read_only": True,
        } if audit_report is not None else "no audit was reached: the run ended before "
                                          "Stage 3 completed",
        **({"infeasibility": _infeasibility(infeasibility)} if infeasibility else {}),
        **({"failure": failure} if failure else {}),
    }


def _measured_disclosures(cur) -> dict:
    """The counts §12's limitations have to be read with, measured on this run.

    L16 is a compatibility assumption, not a fact: the certificate names the assumption and
    gives how many canonical identities rest on it, rather than only its prose. L16d/L3 are
    disclosed as the measured count of reliable positives with no canonical identity, which
    cannot take part in the §6.4 exclusion; no theoretical bound is estimated (§4.5, §12).
    """
    retention = cur.retention
    basis = retention.get("cdr3_identity_basis", {})
    return {
        "L16": {
            "assumption": identity.DEFAULT_ANCHOR_ASSUMPTION,
            "cdr3_identity_basis": dict(basis),
            "identities_resting_on_the_assumption":
                int(basis.get(identity.FORMAT_ASSUMED, 0)),
            "anchor_restored_from_a_declaration":
                int(retention.get("cdr3_anchor_restored_from_declaration", 0)),
            "atypical_anchors_reported_not_repaired":
                dict(retention.get("cdr3_atypical_anchor", {})),
        },
        "L3": {
            "reliable_positives_without_canonical_identity":
                int(retention.get("reliable_positives_without_canonical_identity", 0)),
            "note": "these known binders cannot take part in the §6.4 exclusion; the count "
                    "is the disclosure and no upper bound on the leak is estimated",
        },
        "L17": {
            "coverage_status_is_measured_per_run": True,
            "note": "a source's coverage status depends on which dimensions this run's "
                    "candidates made comparable; it is reported as measured here and never "
                    "as a permanent property of the source (§4.8, §12 L17)",
        },
    }


def _reference_universe(cur, inputs: list[dict]) -> dict:
    """Every reference source with its coverage status, and exactly what is claimed for it.

    §4.8 [H]: the strict Reference-Unseen guarantee covers `verified_complete` Development
    Exposure alone. For a `partial`, `declared_complete` or `unavailable` source the
    certificate claims no such guarantee and reports the observed exposure conclusions,
    `possible_exposure` and `unverifiable` counts included.
    """
    models = cur.exposure_report["models"]
    assets = [a for a in inputs if a["role"] == "reference_model"]
    universe = {}
    for model, m in sorted(models.items()):
        verified = m["coverage_status"] == "verified_complete"
        universe[model] = {
            "declared_coverage_status": m["declared_coverage_status"],
            "coverage_status": m["coverage_status"],
            "degradation_reason": m["degradation_reason"],
            "dataset_versions": m["dataset_versions"],
            "assets": [{"asset_id": a["asset_id"], "historical_split": a["split"],
                        "source": a["source"], "dataset_version": a["dataset_version"],
                        "records": a["row_count"], "sha256": a["sha256"],
                        "known_coverage_gaps": a["known_coverage_gaps"],
                        "acquisition_date": a["acquisition_date"],
                        "source_url": a["source_url"]}
                       for a in assets if a["namespace"] == model],
            "development_exposure": m["development_exposure"],
            "reference_unseen_guarantee": verified,
            "claim": (
                "the strict Reference-Unseen guarantee of this run rests on this source's "
                "Development Exposure (train + validation)"
                if verified else
                "no Reference-Unseen guarantee is claimed for this source; only the exposure "
                "conclusions observed in this run are reported (§4.8 [H])"
            ),
            "observed_exposure": {role: {"records": split["records"],
                                         "unverifiable_records": split["unverifiable_records"],
                                         "dimensions": split["dimensions"]}
                                  for role, split in m["by_split"].items()},
        }
    return {
        "models": universe,
        "strict_guarantee_rests_on": sorted(cur.exposure_report["verified_complete_models"]),
        "development_roles": sorted(DEV_ROLES),
        "historical_test": "reported only; never a hard exclusion for any split (§5.1, "
                           "§12 L7)",
        "coverage_status_note": "coverage status is judged by the literal conditions of §4.8 "
                                "and is reported as measured in this run. Whether a record "
                                "is unverifiable can depend on which dimensions the "
                                "candidate corpus makes comparable, so a source that lacks a "
                                "column is not thereby permanently barred from "
                                "`verified_complete` (§12 L17)",
        "unverifiable_rule": "`unverifiable` and `possible_exposure` are never counted as "
                             "`no_exposure_found` (§4.8 [H])",
    }


def _evidence_policies(inputs: list[dict]) -> dict:
    """What each source declared about itself, as declared - unknown stays unknown (§3.1)."""
    policies = {}
    for asset in inputs:
        policies.setdefault(asset["source"], {
            "role": asset["role"],
            "dataset_version": asset["dataset_version"],
            "parser_version": asset["parser_version"],
            "label_semantics": asset["label_semantics"],
            "cdr3_boundary_convention": asset["cdr3_boundary_convention"],
            "acquisition_date": asset["acquisition_date"],
            "source_url": asset["source_url"],
            "known_coverage_gaps": asset["known_coverage_gaps"],
            "assets": [],
        })["assets"].append(asset["asset_id"])
    return policies


def _guarantees(cur, certified: bool) -> list[str]:
    guarantees = [
        "Under the coverage, definitions and policies recorded above, the declared hard "
        "constraints of §5.1, §5.2, §5.3, §6.4 and §6.6 passed recomputation by the audit, "
        "each at the independence level `audit.independence` records for its check and no "
        "higher: `independent_impl` was recomputed by an implementation of its own, "
        "`shared_impl` rests on the canonical columns the production path produced, and "
        "`input_only` compares declared values without recomputing them (§7.1 [H])."
        if certified else
        "No construction guarantee is made: this run is not certified.",
        "External Test is a reference-history-independent test set built by this tool. It "
        "does not come from an independent wet-lab experiment and must not be described as "
        "an experimental external validation cohort (§1 [H]).",
        "Internal Test is reference-unseen on the receptor axis only; its epitopes may have "
        "been seen by reference models (§5.1, §12 L18).",
    ]
    if not cur.exposure_report["verified_complete_models"]:
        guarantees.append(
            "No reference model reached `verified_complete` in this run, so no strict "
            "Reference-Unseen guarantee is claimed against any reference history (§4.8 [H])."
        )
    return guarantees


def _infeasibility(evidence: dict) -> dict:
    """The §7.2 infeasibility record, with its guarantee level shown (§5.4.1 [H]).

    `split_search_exhausted` is displayed as what it is: the declared search found nothing.
    Wording such as "no legal split exists" or "proven infeasible" is forbidden for it.
    """
    code = evidence.get("code", "")
    return {
        "code": code,
        "guarantee_level": "proven" if code.endswith("proven_infeasible") else "not proven",
        "guarantee": evidence.get("guarantee", ""),
        "evidence": {k: v for k, v in evidence.items() if k not in ("code", "guarantee")},
    }


# --- the run manifest (§8.1) ------------------------------------------------------------------


def manifest(run_id: str, status: str, root: Path, inputs: list[dict],
             reuse: dict | None = None) -> dict:
    """`manifest.json`: every file of the bundle with its checksum, plus the CSV schema.

    Row counts come from the files themselves: a CSV's data rows, a Parquet table's rows and
    a text file's lines. The three datasets also carry their column schema and dtype, which
    §8.1 requires by name.
    """
    files = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative == "manifest.json":
            continue
        files[relative] = _file_entry(path)
    return {
        "run_id": run_id,
        "status": status,
        "certified": status.startswith("certified"),
        "software": {"name": "tcrkit", "version": software_version()},
        "datasets": {split: {"file": f"datasets/{name}",
                             "columns": list(CSV_COLUMNS),
                             "dtypes": dict(CSV_DTYPES)}
                     for split, name in DATASET_FILES.items()
                     if (root / "datasets" / name).is_file()},
        "inputs": [{"asset_id": a["asset_id"], "role": a["role"], "split": a["split"],
                    "source": a["source"], "dataset_version": a["dataset_version"],
                    "parser_version": a["parser_version"], "adapter": a["adapter"],
                    "path": a["path"], "sha256": a["sha256"], "row_count": a["row_count"],
                    "accepted_count": a["accepted_count"],
                    "label_counts": a["label_counts"]} for a in inputs],
        "files": files,
        **({"reuse": reuse} if reuse else {}),
    }


def _file_entry(path: Path) -> dict:
    entry = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    if path.suffix == ".csv":
        with open(path, encoding="utf-8") as f:
            entry["rows"] = max(sum(1 for _ in f) - 1, 0)   # the header is not a data row
    elif path.suffix == ".parquet":
        entry["rows"] = int(len(pd.read_parquet(path)))
    else:
        entry["lines"] = sum(1 for _ in open(path, encoding="utf-8"))
    return entry
