"""Stage 3 - Lu-style Refined AS with TCRkit-specific constraints (spec §6, §8.2, §9).

Every final positive keeps its Epitope and HLA and receives one presumed negative whose
CDR3beta comes from a reliable positive donor of the same split - Target HLA Preservation
(§6.1). The donor's own HLA, epitope and antigen type decide eligibility, tier and lineage
only; they never reach the generated row (§6.1, §4.6).

Three things this module must never do:

- It must not borrow a donor across splits or rewrite the frozen Stage 2 products (§6.6).
- It must not reach 1:1 by relaxing a scientific constraint, dropping a hard-to-match
  positive or duplicating a negative; there is no `drop_unmatched` option (§6.6).
- It must not call an implementation defect an infeasibility. The §5.4.2 criterion is exact
  for a committed split and donor allocation, so the two outcomes are disjoint: the criterion
  fails and the verdict is `negative_sampling_proven_infeasible` with its evidence, or the
  criterion holds and any unpaired target is a defect of this module, which raises and ends
  the run as `failed` (§6.5.1).

`Label = 0` means **AS-Generated Presumed Negative** throughout - the products, the report
and this module - and never an experimentally confirmed non-binder (§6.6, §12 L1). The
strategy's name is "Lu-style Refined AS with TCRkit-specific constraints": the four-tier
cascade and the 1:1 ratio come from Lu et al. (2026), the rest is TCRkit's own design, and
the tier order is a working hypothesis, not a measured ordering of false-negative
probability (§6.2, §12 L4, §13.2).

This module makes no claim about algorithmic complexity, running time or manageable data
size, and it never enumerates the TCR x pMHC product (§6.5.3, §12 L13).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from tcrkit import defaults
from tcrkit.config import Config, resolved_config
from tcrkit.curation import Curation
from tcrkit.pkb import Pkb
from tcrkit.reference import Binders
from tcrkit.split import SPLITS, Infeasible, Split

PROVEN_INFEASIBLE = "negative_sampling_proven_infeasible"

STRATEGY = "Lu-style Refined AS with TCRkit-specific constraints"
LABEL_SEMANTICS = ("Label=0 is an AS-Generated Presumed Negative, not an experimentally "
                   "confirmed non-binder (§6.6, §12 L1)")
DISCLAIMERS = (
    "The four-tier cascade and the default 1:1 ratio are taken from Lu et al. (2026); "
    "Target HLA Preservation, the global PKB exclusion, the within-split donor rules and "
    "the two-phase donor selection are TCRkit's own design. This is not an exact "
    "reproduction of that paper's sampling implementation (§13.2).",
    "The tier order is an unvalidated working hypothesis. It must not be read as an "
    "experimentally established ordering of false-negative probability (§12 L4).",
    "Donor reuse is a preference, not a hard constraint: no claim of minimal reuse, of any "
    "tier composition or of tier balance between pMHC is made. The measured values in this "
    "report are the whole of what is claimed (§6.5.1, §12 L11).",
)
TIER_NAMES = {1: "cross_mhc_class", 2: "cross_mhc_i_allele", 3: "cross_antigen_type",
              4: "random_reshuffling"}

# §6.3 [H]: the versioned antigen categories of the Lu9-compatible taxonomy, and the two
# values that mean "not decidable" - which are never categories and never reach Tier 3.
LU9_V1_CATEGORIES = ("Cancer", "HBV", "HHV", "HIV", "Influenza", "Other",
                     "SARS-CoV-1", "SARS-CoV-2", "YFV")
AMBIGUOUS = "ambiguous"
UNKNOWN = "unknown"

# A source declares a category by its name. Only two things about the writing are read as
# spelling rather than meaning: letter case, and which separator joins the parts of a
# hyphenated name - so `SARS-CoV-2`, `sars cov 2` and `SARS_CoV_2` are one declaration.
# **No character is ever deleted**: `sarscov2`, `SARS-CoV-2019` and `Cancer?` are not the
# category, because dropping or ignoring characters is how a near-miss turns into a false
# identification. V1 keeps no synonym or organism-name table, so any value the taxonomy does
# not hold is no category evidence - never guessed at, never filled with `Other` (§6.3 [H]).
_SEPARATORS = re.compile(r"[\s_-]+")
_CATEGORY_BY_SPELLING = {_SEPARATORS.sub("-", c.strip().lower()): c
                         for c in LU9_V1_CATEGORIES}


def _declared_category(value: str) -> str | None:
    """The lu9_v1 category this source value names, or None if it names none (§6.3)."""
    return _CATEGORY_BY_SPELLING.get(_SEPARATORS.sub("-", str(value).strip().lower()))


@dataclass(frozen=True, slots=True)
class Pmhc:
    """The target side of a tier judgement: the pMHC alone (§6.2).

    `allele` is the target's unique two-field MHC-I allele (§4.4) and `antigen` its
    canonical-epitope antigen type (§6.3). Neither the target's own CDR3beta nor its
    individual Evidence Records appear here, which is what makes the tier a function of
    `(pMHC, donor)` and the decomposition of §6.5 valid.
    """

    epitope: str
    hla: str
    allele: str
    antigen: str


@dataclass(frozen=True, slots=True)
class Donor:
    """A donor receptor and the aggregates of §6.2, over all its reliable positive evidence.

    `class_set` holds `I`, `II` and `unknown`: an Evidence Record whose MHC class cannot be
    resolved contributes the undecidable value rather than nothing, because missing
    information must not be read as a different class. `allele_complete` is false when any
    class I evidence of this donor has no resolvable two-field allele, and `antigen_set` may
    likewise hold `ambiguous` or `unknown` (§6.2, §6.3).
    """

    cdr3: str
    class_set: frozenset[str]
    allele_set: frozenset[str]
    allele_complete: bool
    antigen_set: frozenset[str]
    evidence_ids: tuple[str, ...]

    @property
    def signature(self) -> tuple:
        """Everything a tier judgement reads of this donor, and nothing else (§6.2).

        Two donors with the same signature get the same tier for any pMHC, which is what
        lets the judgement be made once per signature instead of once per donor (§6.5.3).
        """
        return (self.class_set, self.allele_set, self.allele_complete, self.antigen_set)


@dataclass(frozen=True, slots=True)
class TargetRow:
    """One final positive to be matched: its identity, its receptor and its pMHC."""

    entity_id: str
    cdr3: str          # lineage only: the tier predicate never reads it (§6.2)
    pmhc: Pmhc


@dataclass(frozen=True, slots=True)
class Pairing:
    target: TargetRow
    donor: Donor
    tier: int
    phase: int
    donor_used_count: int   # uses of this donor in this split *before* this pairing


@dataclass(frozen=True)
class Negatives:
    rows: pd.DataFrame   # one presumed negative per final positive, plus its lineage
    report: dict         # §8.2 negative_sampling content


def tier_of(target: Pmhc, donor: Donor) -> int:
    """The first tier of §6.2 whose predicate holds, for an MHC-I target.

    The judgement is made at set level: a donor attribute set that contains the target's
    attribute, or any undecidable value, does not qualify for that tier. Unknown is not
    Different and Ambiguous is not Different, so missing information can only move a
    candidate to a *lower* tier, never a higher one (§6.2 [H]).
    """
    if donor.class_set == {"II"}:
        return 1
    if donor.class_set == {"I"} and donor.allele_complete:
        if target.allele not in donor.allele_set:
            return 2
        if (target.antigen not in (AMBIGUOUS, UNKNOWN)
                and not donor.antigen_set & {target.antigen, AMBIGUOUS, UNKNOWN}):
            return 3
    return 4


def antigen_types(evidence: pd.DataFrame) -> dict[str, str]:
    """Canonical epitope -> its antigen type, `ambiguous` or `unknown` (§6.3).

    One category across all reliable evidence resolves the epitope; two or more make it
    `ambiguous`; no reliable category evidence leaves it `unknown`. The category comes from
    the source's own declaration and is never inferred from the peptide string.

    Keyed by canonical epitope over every reliable positive Evidence Record, whatever role
    its source has: a donor's own evidence may come from any of them, and a record with no
    canonical epitope identity carries no epitope here at all - it simply contributes no
    category, which leaves whatever reads it on `unknown`.

    [H] The result is a derived field for tier judgement only. It overwrites, merges and
    discards nothing: every record's `source_antigen_type` and the rest of its evidence
    context stay in the Stage 1 table and are what reports and downstream analyses of
    antigen provenance must read (§6.3).
    """
    found: dict[str, set[str]] = {}
    rows = evidence.loc[evidence["reliable_positive"] & (evidence["epitope_canon"] != ""),
                        ["epitope_canon", "source_antigen_type"]]
    for epitope, declared in rows.itertuples(index=False, name=None):
        category = _declared_category(declared)
        found.setdefault(epitope, set())
        if category:
            found[epitope].add(category)
    return {epitope: next(iter(c)) if len(c) == 1 else AMBIGUOUS if c else UNKNOWN
            for epitope, c in found.items()}


def donor_contexts(evidence: pd.DataFrame, receptors: set[str],
                   antigen: dict[str, str]) -> dict[str, Donor]:
    """CDR3beta -> its §6.2 aggregates, for each receptor in `receptors`.

    Aggregated over every reliable positive Evidence Record of that CDR3beta, whatever role
    its source has: §6.2 says "all its reliable positive evidence", and a wider set of
    evidence can only lower a tier, never raise it.

    One disclosed conservatism, declared as §12 L19: a resolvable two-field allele is read
    from `hla_two_field`, which Stage 1 fills only for the Final-Positive loci A/B/C (§4.4).
    Class I evidence at HLA-E/F/G therefore counts here as an unresolved allele and sets
    `allele_complete` to false, so such a donor falls to Tier 4 where §6.2 would allow Tier
    2. The direction is safe - it only lowers a tier, never raises one - and the effect is
    visible in the measured tier composition the report discloses (§8.2, §12 L11, L19).
    """
    columns = ["cdr3_canon", "epitope_canon", "mhc_class", "hla_two_field"]
    if "evidence_id" in evidence:
        columns.append("evidence_id")
    rows = evidence.loc[evidence["reliable_positive"] & evidence["cdr3_canon"].isin(receptors),
                        columns]
    classes: dict[str, set[str]] = {c: set() for c in receptors}
    alleles: dict[str, set[str]] = {c: set() for c in receptors}
    antigens: dict[str, set[str]] = {c: set() for c in receptors}
    complete = dict.fromkeys(receptors, True)
    ids: dict[str, list[str]] = {c: [] for c in receptors}
    for cdr3, epitope, mhc_class, two_field, *lineage in rows.itertuples(index=False, name=None):
        classes[cdr3].add(mhc_class or UNKNOWN)
        if mhc_class == "I":
            if two_field:
                alleles[cdr3].add(two_field)
            else:
                complete[cdr3] = False
        antigens[cdr3].add(antigen.get(epitope, UNKNOWN))
        ids[cdr3].extend(lineage)
    return {
        cdr3: Donor(cdr3=cdr3, class_set=frozenset(classes[cdr3]),
                    allele_set=frozenset(alleles[cdr3]), allele_complete=complete[cdr3],
                    antigen_set=frozenset(antigens[cdr3]), evidence_ids=tuple(sorted(ids[cdr3])))
        for cdr3 in sorted(receptors)
    }


def pair_split(targets: Iterable[TargetRow], legal: dict[Pmhc, tuple[Donor, ...]],
               seed: str) -> list[Pairing]:
    """Pair one split's targets with its legal donors, in the two phases of §6.5.2.

    `legal[p]` is `Legal(S, p) = D_S \\ Binders(E_p)` - the §6.4 rules other than L4 are
    already settled by it, and L4 is enforced here, within each pMHC. The traversal is a
    pMHC round robin, one target per pMHC per round, with pMHC and the targets inside a
    pMHC both in canonical identity order (§6.5.3).

    Phase 1 offers only donors this split has not used yet, ordered by tier; Phase 2 offers
    every legal donor not already used for this pMHC, ordered by `used_count` then tier.
    Phase 1 is tried first for every target, so "unused first" holds across tiers while
    "least used first" outranks the tier inside Phase 2 (§6.5.2 [P]).

    Ties are broken deterministically by the sampling sub-seed over canonical identities, so
    the same seed and input give the same assignment and the seed moves nothing but a tie.

    §6.5.3 [H]: no combination of pMHC and donor is enumerated for its own sake. The tier is
    judged when a candidate is actually weighed, and cached by `(pMHC, donor signature)` -
    donors that look alike to §6.2 share one judgement, so the cache holds signatures rather
    than receptors.
    """
    by_pmhc: dict[Pmhc, list[TargetRow]] = {}
    for target in targets:
        by_pmhc.setdefault(target.pmhc, []).append(target)
    order = sorted(by_pmhc, key=lambda p: (p.epitope, p.hla))
    for p in order:
        by_pmhc[p].sort(key=lambda t: (t.cdr3, t.entity_id))

    judged: dict[tuple, int] = {}

    def tier(p: Pmhc, d: Donor) -> int:
        key = (p, d.signature)
        if key not in judged:
            judged[key] = tier_of(p, d)
        return judged[key]

    tie: dict[str, str] = {}

    def tie_break(cdr3: str) -> str:
        if cdr3 not in tie:
            tie[cdr3] = _tie_break(seed, cdr3)
        return tie[cdr3]

    used_count: Counter[str] = Counter()
    used_in_pmhc: dict[Pmhc, set[str]] = {p: set() for p in order}

    pairings = []
    for round_index in range(max((len(t) for t in by_pmhc.values()), default=0)):
        for p in order:
            if round_index >= len(by_pmhc[p]):
                continue
            target = by_pmhc[p][round_index]
            unused = [d for d in legal[p] if not used_count[d.cdr3]]
            if unused:
                phase = 1
                chosen = min(unused, key=lambda d: (tier(p, d), tie_break(d.cdr3)))
            else:
                rest = [d for d in legal[p] if d.cdr3 not in used_in_pmhc[p]]
                if not rest:
                    raise RuntimeError(
                        f"implementation defect: no legal donor left for target "
                        f"{target.entity_id} of pMHC ({p.epitope}, {p.hla}) although the "
                        f"§5.4.2 criterion held; §6.5.1 [H] makes this a defect of Stage 3, "
                        f"not an infeasibility"
                    )
                phase = 2
                chosen = min(rest, key=lambda d: (used_count[d.cdr3], tier(p, d),
                                                  tie_break(d.cdr3)))
            pairings.append(Pairing(target=target, donor=chosen, tier=tier(p, chosen),
                                    phase=phase, donor_used_count=used_count[chosen.cdr3]))
            used_count[chosen.cdr3] += 1
            used_in_pmhc[p].add(chosen.cdr3)
    return pairings


def sample_csv_negatives(plan: Split, binders: Binders, user: pd.DataFrame,
                         references: list[pd.DataFrame]) -> dict[str, str]:
    """Map each positive ID to its replacement CDR3beta, keeping the target intact."""
    # References inform donor properties but only the user's allocated pool can donate.
    fields = ["reliable_positive", "cdr3_canon", "epitope_canon", "mhc_class", "hla_two_field"]
    evidence = pd.concat([table[fields] for table in (user, *references)], ignore_index=True)
    donors = donor_contexts(evidence, set(plan.donors["cdr3_canon"]), {})
    seed = _subseed(defaults.SEED)
    replacements = {}
    for split in SPLITS:
        pool = sorted(plan.donors.loc[plan.donors["split"] == split, "cdr3_canon"])
        targets, legal = [], {}
        positives = plan.positives.loc[plan.positives["split"] == split]
        for row in positives.itertuples(index=False):
            p = Pmhc(row.epitope_canon, row.hla_canon, row.hla_canon, UNKNOWN)
            targets.append(TargetRow(row.entity_id, row.cdr3_canon, p))
            if p not in legal:
                excluded = binders[p.epitope]
                legal[p] = tuple(donors[c] for c in pool if c not in excluded)
        for match in pair_split(targets, legal, seed):
            replacements[match.target.entity_id] = match.donor.cdr3
    return replacements


def sample_negatives(cfg: Config, cur: Curation, sp: Split) -> Negatives:
    """Generate one presumed negative per final positive, or raise (§6).

    Raises `Infeasible(negative_sampling_proven_infeasible)` when the §5.4.2 criterion does
    not hold on the committed split - a proven result, with the split, pMHC, `k` and
    `|Legal|` that violate it. Any other failure is an implementation defect and surfaces as
    an ordinary exception, which the run records as `failed` (§6.5.1 [H]).

    The frozen Stage 2 products are read and never written: the split assignment and the
    donor allocation stay exactly as committed (§5.4.2, §6.6).
    """
    antigen = antigen_types(cur.evidence)
    donors = donor_contexts(cur.evidence, set(sp.donors["cdr3_canon"]), antigen)
    allele_of = dict(zip(cur.evidence["hla_canon"], cur.evidence["hla_two_field"]))

    feasibility = _feasibility(sp, cur.pkb)
    violations = [r for r in feasibility["per_pmhc"] if not r["satisfied"]]
    if violations:
        raise Infeasible(PROVEN_INFEASIBLE, {
            "summary": "the §5.4.2 criterion does not hold on the committed split for "
                       f"{len(violations)} pMHC",
            "criterion": feasibility["criterion"],
            "violations": violations,
            "guarantee": "proven: for a committed split and donor allocation the criterion "
                         "is necessary and sufficient, so no 1:1 construction exists (§6.5.1)",
        })

    seed = _subseed(cfg.random.sampling_seed)
    digest = _config_digest(cfg)
    excluded = {(r["split"], r["epitope"]): (r["excluded_full"], r["excluded_partial"])
                for r in feasibility["per_pmhc"]}
    rows = []
    for split in SPLITS:
        pool = sorted(sp.donors.loc[sp.donors["split"] == split, "cdr3_canon"])
        targets, legal = [], {}
        for t in sp.positives[sp.positives["split"] == split].itertuples(index=False):
            p = Pmhc(epitope=t.epitope_canon, hla=t.hla_canon,
                     allele=allele_of.get(t.hla_canon, ""),
                     antigen=antigen.get(t.epitope_canon, UNKNOWN))
            targets.append(TargetRow(entity_id=t.entity_id, cdr3=t.cdr3_canon, pmhc=p))
            if p not in legal:   # Legal(S, p) depends on the pMHC, not on the target (§6.5.1)
                legal[p] = tuple(donors[c] for c in pool
                                 if c not in cur.pkb.binders_of(t.epitope_canon))
        # written in canonical identity order within the split, so the table does not depend
        # on the pairing order the round robin happened to produce (§9)
        rows += sorted(
            (_row(split, pairing, excluded, digest, cfg.random.sampling_seed)
             for pairing in pair_split(targets, legal, seed)),
            key=lambda r: (r["epitope_canon"], r["hla_canon"], r["cdr3_canon"]),
        )

    frame = pd.DataFrame(rows, columns=_COLUMNS)
    counts = one_to_one_counts(sp, frame)
    _require_one_to_one(counts)
    return Negatives(rows=frame, report=_report(cfg, seed, frame, counts, feasibility,
                                                antigen, cur.evidence))


# --- the §6.6 integrity conditions -------------------------------------------------------


def one_to_one_counts(sp: Split, rows: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Per split, the four counts §6.6 requires to agree, each taken from its own source.

    `positives` is counted on the frozen Stage 2 split and `negatives` on the generated
    table, so `N_positive == N_negative` is a comparison of two independent counts and not a
    restatement of one. `matched_targets` counts the distinct targets the table refers to,
    which together with the row count is the bijection, and `unique_triplets` is L4 read off
    the generated triplets themselves.
    """
    return {
        split: {
            "positives": int((sp.positives["split"] == split).sum()),
            "negatives": int(len(in_split)),
            "matched_targets": int(in_split["target_id"].nunique()),
            "unique_triplets": int(len(set(zip(in_split["epitope_canon"],
                                               in_split["hla_canon"],
                                               in_split["cdr3_canon"])))),
        }
        for split, in_split in ((s, rows[rows["split"] == s]) for s in SPLITS)
    }


def _require_one_to_one(counts: dict[str, dict[str, int]]) -> None:
    """Stop the run unless every split is 1:1, a bijection and free of repeated triplets.

    Reached only once the §5.4.2 criterion has held, so a disagreement here is a defect of
    this module and must end the run as `failed` - never as an infeasibility, and never as a
    quietly relaxed constraint (§6.5.1 [H], §6.6 [H]).
    """
    wrong = {split: c for split, c in counts.items() if len(set(c.values())) > 1}
    if wrong:
        raise RuntimeError(
            f"implementation defect: the §6.6 integrity conditions do not hold for "
            f"{sorted(wrong)} - counts {wrong}. Every split must satisfy "
            f"N_positive == N_negative == N_matched_targets == N_unique_negative_triplets; "
            f"the §5.4.2 criterion held, so this is a defect of Stage 3, not an infeasibility"
        )


# --- the §5.4.2 criterion on the committed split ----------------------------------------


def _feasibility(sp: Split, pkb: Pkb) -> dict:
    """`|D_S \\ Binders(E_p)| >= k_{S,p}` per split and pMHC, with the L3 exclusions behind
    it broken down into full and partial relations (§5.4.2, §6.4 L3, §8.2).

    Recomputed here rather than read from Stage 2's own precheck, so that a split which has
    changed since - an audit's forbidden edge, a reused Stage 2 product - is judged as it is
    now. A donor excluded for two pMHC is counted once per pMHC.
    """
    rows = []
    for split in SPLITS:
        pool = set(sp.donors.loc[sp.donors["split"] == split, "cdr3_canon"])
        in_split = sp.positives[sp.positives["split"] == split]
        for (epitope, hla), group in in_split.groupby(["epitope_canon", "hla_canon"]):
            excluded = pool & pkb.binders_of(epitope)
            reasons = Counter(pkb.reason[(cdr3, epitope)] for cdr3 in excluded)
            rows.append({"split": split, "epitope": epitope, "hla": hla,
                         "k": int(len(group)), "donor_pool": len(pool),
                         "legal_donors": len(pool - excluded),
                         "excluded_full": reasons["full"],
                         "excluded_partial": reasons["partial"],
                         "satisfied": len(pool - excluded) >= len(group)})
    rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["epitope"], r["hla"]))
    return {"criterion": "|D_S \\ Binders(E_p)| >= k_{S,p}",
            "satisfied": all(r["satisfied"] for r in rows),
            "per_pmhc": rows}


# --- rows and report --------------------------------------------------------------------


_COLUMNS = ["split", "target_id", "epitope_canon", "hla_canon", "cdr3_canon", "label",
            "tier", "tier_name", "phase", "donor_used_count", "donor_evidence_ids",
            "donor_class_set", "donor_allele_set", "donor_allele_complete",
            "donor_antigen_set", "target_allele", "target_antigen",
            "l3_excluded_full", "l3_excluded_partial", "config_digest", "sampling_seed"]


def _row(split: str, pairing: Pairing, excluded: dict, digest: str, seed: int) -> dict:
    """One presumed negative and the lineage §6.6 requires of it.

    `cdr3_canon` is the generated row's receptor, which is the donor's; the donor's own HLA,
    epitope and antigen type stay out of the triplet and appear only as context (§6.1).
    `donor_used_count` is how often this split had used the donor *before* this pairing, the
    value the §6.5.2 key was read from.
    """
    p, d = pairing.target.pmhc, pairing.donor
    full, partial = excluded[(split, p.epitope)]
    return {
        "split": split, "target_id": pairing.target.entity_id,
        "epitope_canon": p.epitope, "hla_canon": p.hla, "cdr3_canon": d.cdr3, "label": 0,
        "tier": pairing.tier, "tier_name": TIER_NAMES[pairing.tier], "phase": pairing.phase,
        "donor_used_count": pairing.donor_used_count, "donor_evidence_ids": d.evidence_ids,
        "donor_class_set": tuple(sorted(d.class_set)),
        "donor_allele_set": tuple(sorted(d.allele_set)),
        "donor_allele_complete": d.allele_complete,
        "donor_antigen_set": tuple(sorted(d.antigen_set)),
        "target_allele": p.allele, "target_antigen": p.antigen,
        "l3_excluded_full": full, "l3_excluded_partial": partial,
        "config_digest": digest, "sampling_seed": seed,
    }


def _report(cfg: Config, seed: str, rows: pd.DataFrame, counts: dict, feasibility: dict,
            antigen: dict[str, str], evidence: pd.DataFrame) -> dict:
    """The §8.2 `negative_sampling` content: what was actually produced, measured.

    Every number here is a measurement of this run. None of it is a guarantee about tier
    composition, reuse or balance between pMHC, which §6.5.1 and §12 L11 forbid claiming.
    """
    return {
        "strategy": STRATEGY,
        "strategy_key": "lu_style_refined_as_tcrkit_v1",
        "label_semantics": LABEL_SEMANTICS,
        "tier_names": {str(t): name for t, name in TIER_NAMES.items()},
        "disclaimers": list(DISCLAIMERS),
        "seed": {"sampling_seed": cfg.random.sampling_seed, "sub_seed": seed},
        "feasibility": feasibility,
        "antigen_resolution": _antigen_report(cfg, antigen, evidence),
        "per_split": {split: _split_report(rows[rows["split"] == split], counts[split],
                                           feasibility, split)
                      for split in SPLITS},
    }


def _split_report(rows: pd.DataFrame, counts: dict[str, int], feasibility: dict,
                  split: str) -> dict:
    uses = Counter(rows["cdr3_canon"])
    total = len(rows)
    exclusions = [r for r in feasibility["per_pmhc"] if r["split"] == split]
    return {
        # the §6.6 counts, each from its own source and checked to agree before this report
        # was written; `positives` is read off the frozen Stage 2 split, not off this table
        **counts,
        "tiers": {
            str(tier): {"count": int((rows["tier"] == tier).sum()),
                        "proportion": round(float((rows["tier"] == tier).sum() / total), 6)
                        if total else 0.0,
                        "name": TIER_NAMES[tier]}
            for tier in sorted(TIER_NAMES)
        },
        "phases": {"phase_1": int((rows["phase"] == 1).sum()),
                   "phase_2": int((rows["phase"] == 2).sum())},
        "donor_reuse": {
            "distinct_donors_used": len(uses),
            # how many donors were used once, twice, ...; no cap exists to compare it to
            "uses_per_donor": {str(n): c for n, c in sorted(Counter(uses.values()).items())},
            "max_uses": max(uses.values(), default=0),
        },
        # the donors' own MHC class and allele composition, by pairing, as §8.2 and §12 L2
        # require for a reader judging the covariate shift this sampling can introduce
        "donor_mhc_class": _composition(rows["donor_class_set"]),
        "donor_alleles": _composition(rows["donor_allele_set"], empty="no_resolved_allele"),
        # summed over this split's pMHC: a donor excluded for two pMHC counts twice
        "l3_exclusions": {"full": sum(r["excluded_full"] for r in exclusions),
                          "partial": sum(r["excluded_partial"] for r in exclusions)},
    }


def _composition(column, empty: str = UNKNOWN) -> dict[str, int]:
    """How many pairings each attribute value appears in; a donor with two values counts in
    both, so these are attribute frequencies and not a partition of the pairings."""
    counts: Counter[str] = Counter()
    for values in column:
        counts.update(values or (empty,))
    return {value: int(n) for value, n in sorted(counts.items())}


def _antigen_report(cfg: Config, antigen: dict[str, str], evidence: pd.DataFrame) -> dict:
    """What the §6.3 resolution made of the sources' declarations, including the values it
    could not place in the pinned taxonomy - which stay `unknown` and are disclosed."""
    declared = evidence.loc[evidence["reliable_positive"] & (evidence["source_antigen_type"] != ""),
                            "source_antigen_type"]
    outside = Counter(value for value in declared if _declared_category(value) is None)
    resolved = Counter(antigen.values())
    return {
        "taxonomy": cfg.resources.antigen_taxonomy,
        "categories": sorted(LU9_V1_CATEGORIES),
        # over every canonical epitope with reliable positive evidence, whatever the role of
        # the source it came from, because a donor's own evidence may come from any of them
        "epitopes_by_resolution": {value: int(n) for value, n in sorted(resolved.items())},
        "source_values_outside_the_taxonomy": {v: int(n) for v, n in sorted(outside.items())},
        "note": "a derived field for tier judgement only; the evidence-level antigen "
                "context is kept unchanged in the Stage 1 table (§6.3). An unrecognised "
                "declaration contributes no category, so an epitope resolves from whatever "
                "recognised categories its other records declare",
    }


# --- determinism (§9) --------------------------------------------------------------------


def _subseed(sampling_seed: int) -> str:
    """The Stage 3 sub-seed, derived from the configured root seed (§9)."""
    return hashlib.sha256(f"stage3:{sampling_seed}".encode("utf-8")).hexdigest()


def _tie_break(seed: str, cdr3: str) -> str:
    """The deterministic tie-break of §6.5.2: the sub-seed over the canonical identity. It
    is read only after tier and `used_count`, so changing the seed moves nothing else."""
    return hashlib.sha256(f"{seed}:{cdr3}".encode("utf-8")).hexdigest()


def _config_digest(cfg: Config) -> str:
    """Identity of the resolved configuration this sampling ran under, so each negative row
    carries the configuration version §6.6 requires alongside the seed."""
    payload = json.dumps(resolved_config(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
