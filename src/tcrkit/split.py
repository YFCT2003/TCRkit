"""Stage 2 - Leakage-aware Positive Splitting (spec §5.1, §5.3, §5.4.1, §5.4.2, §8.2).

The tool assigns eligible positives and donors to train / internal_test / external_test so
that the three leak into each other under none of the declared isolation rules, and confirms
before committing a split that negative sampling is still possible on it (§5.4.2).

Two things this module must never do. It must not relax a constraint to find a split -
no threshold is widened, no Hard Edge is cut, no sequence is dropped (§5.3). And it must
not overstate what it found: a search that gave up is `split_search_exhausted`, never a
proof that no legal split exists; only a falsified necessary condition is
`split_proven_infeasible` (§5.4.1).

Structure of the problem:

- Hard Edges join records with the same canonical CDR3beta, and ones whose CDR3beta are
  closer than `isolation.cdr3.min_allowed_distance`. Their connected components are the
  Atomic Groups, which are never split, donor-only receptors included (§5.3).
- Epitope conditions are per-split conditions, *not* global Hard Edges: making them global
  would tie every record of one epitope into a single indivisible component (§5.3). They
  are therefore represented apart from the graph, as conditions on candidate splits.
- Because External's epitopes must stay at least `isolation.epitope.min_allowed_distance`
  from Training's, epitopes within that distance of each other share a side; and because an
  Atomic Group holding positives of two epitopes cannot be torn apart, those epitopes' sides
  are linked as well. The closure of both relations is a *placement unit*: wholly External,
  or wholly not. Units are what the search chooses between.
- The reference history binds the two test splits asymmetrically (Rev 1.5, §5.1). On the
  receptor axis both are strict: a CDR3beta seen in reference training - donor-only
  ones included - may appear in neither Internal nor External, and because its Atomic Group
  is indivisible the whole group is confined to Training. On the peptide axis only External
  is strict: Internal's epitopes may have been seen by reference models, which is what keeps
  Internal's epitope diversity, and that single-axis guarantee is declared as §12 L18.
- Target ratios guide the first construction. A donor shortage can trigger another
  construction with different sizes. Neither strategy enumerates all legal splits.

Determinism (§9): every traversal is in canonical-identity lexicographic order, and the
`split_seed` sub-seed derived here only permutes the order in which already-eligible units
are offered to the greedy construction - a [P] tie-break. Eligibility, thresholds and the
validation gate are identical in every attempt, so a different seed can change which legal
split is committed but never an eligibility or hard-constraint conclusion.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass

import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from tcrkit import defaults
from tcrkit.config import Config, MinimumSizes, TargetRatios
from tcrkit.config import Split as SplitSettings
from tcrkit.curation import Curation
from tcrkit.distance import cross_pairs, distance, neighbor_pairs
from tcrkit.exposure import exposed_candidates
from tcrkit.identity import atomic_group_id
from tcrkit.reference import Binders, ReferenceIndex

SPLITS = defaults.SPLITS

# [E] How many distinct candidate assignments one run may try. Not a configuration key:
# the §9 schema is closed, and an unknown key must end the run with exit code 4. Raising it
# widens the search only; it can never relax a constraint, because every candidate passes
# the same validation gate.
MAX_SPLIT_ATTEMPTS = 64

# Which split pairs each isolation constraint covers (§5.1). Every CDR3beta pairing is
# isolated; for epitopes, Internal's must *appear* in Training, so only External is isolated
# - and External against Internal follows from External against Training, which §5.1 notes
# the audit may check as a redundant one.
CDR3_ISOLATED_PAIRS = (("train", "internal_test"), ("train", "external_test"),
                       ("internal_test", "external_test"))
EPITOPE_ISOLATED_PAIRS = (("train", "external_test"), ("internal_test", "external_test"))

PROVEN_INFEASIBLE = "split_proven_infeasible"
SEARCH_EXHAUSTED = "split_search_exhausted"

# §5.4.1 [H]: `split_search_exhausted` is *not* a proof. The wording of this diagnosis is
# part of the contract - it must not read as "no legal split exists" (§5.4.1, §7.2).
EXHAUSTED_DIAGNOSIS = (
    "No legal split was found within the declared search scope, and no necessary condition "
    "of §5.4.1 was falsified. This states what the current algorithm did not find; it is "
    "not a result about whether a legal split exists."
)


class Infeasible(Exception):
    """A run that cannot produce a certified dataset (spec §5.4, §6.6, §7.2).

    `code` is one of `split_proven_infeasible`, `split_search_exhausted` (both from this
    module) or `negative_sampling_proven_infeasible` (Stage 3), and `evidence` carries the
    locatable grounds. The three differ in guarantee level and must never be conflated:
    only the `proven` ones assert that no construction exists (§5.4.1).
    """

    def __init__(self, code: str, evidence: dict):
        super().__init__(f"{code}: {evidence.get('summary', '')}".strip())
        self.code = code
        self.evidence = evidence


@dataclass(frozen=True)
class _Structure:
    """What the Hard Edge graph and the reference history make of this corpus (§5.3).

    Computed once from the eligible positives and read by both the necessary conditions and
    the search, which ask the same questions of it - what can go where, and how much is left
    if something does.
    """

    units: dict[str, dict]                      # placement unit id -> groups, epitopes, size
    exposed_groups: set[str]                    # Atomic Groups confined to Training (§5.1)
    internal_epitopes: set[str]                 # epitopes that can appear in Internal at all
    by_epitope: dict[str, dict[str, int]]       # epitope -> Atomic Group -> positive count
    group_positives: dict[str, int]             # Atomic Group -> positive count
    total_positives: int                        # = sum(group_positives.values())


@dataclass(frozen=True)
class Split:
    """The frozen Stage 2 product. Downstream stages read it and never rewrite it (§5.4.2)."""

    positives: pd.DataFrame   # one candidate positive sample per row, + split
    donors: pd.DataFrame      # one eligible donor CDR3beta per row, + split (donor-only too)
    groups: pd.DataFrame      # cdr3_canon -> atomic_group_id
    feasibility: dict         # §5.4.1 necessary conditions, §5.4.2 recomputation, search log
    isolation_report: dict    # §8.2 isolation_report content


def plan_csv_split(cleaned: pd.DataFrame, reference: ReferenceIndex) -> Split:
    """Split user positives and donors under the V1 CSV defaults."""
    positives, donors = _candidates(cleaned, "hla_two_field")
    k_cdr3, k_epitope = defaults.MIN_CDR3_DISTANCE, defaults.MIN_EPITOPE_DISTANCE
    blocked = reference.blocked_candidates(
        set(positives["cdr3_canon"]) | set(donors["cdr3_canon"]),
        set(positives["epitope_canon"]), k_cdr3, k_epitope,
    )
    settings = SplitSettings(
        target_ratios=TargetRatios(**defaults.TARGET_RATIOS),
        minimum_sizes=MinimumSizes(min_positives_per_split=defaults.MIN_POSITIVES_PER_SPLIT),
    )
    return _plan(positives, donors, reference.binders, blocked, settings, defaults.SEED,
                 k_cdr3, k_epitope)


def plan_split(cfg: Config, cur: Curation) -> Split:
    """Legacy bundles already contain the candidate matches for train and validation."""
    user = cur.evidence[cur.evidence["role"] == "user_corpus"]
    positives, donors = _candidates(user, "hla_canon")
    blocked = {
        "cdr3": exposed_candidates(cur.exposure, "near_cdr3"),
        "epitope": exposed_candidates(cur.exposure, "near_epitope"),
    }
    return _plan(positives, donors, cur.pkb.binders, blocked, cfg.split, cfg.random.split_seed,
                 cfg.isolation.cdr3.min_allowed_distance, cfg.isolation.epitope.min_allowed_distance)


def _plan(positives: pd.DataFrame, donors: pd.DataFrame, binders: Binders,
          blocked: dict[str, set], settings: SplitSettings, seed: int,
          k_cdr3: int, k_epitope: int) -> Split:
    group_of = _atomic_groups(set(positives["cdr3_canon"]) | set(donors["cdr3_canon"]), k_cdr3)
    positives["atomic_group_id"] = positives["cdr3_canon"].map(group_of)
    donors["atomic_group_id"] = donors["cdr3_canon"].map(group_of)

    # Any reference hit confines the entire connected component to train, even
    # when the only matching member is eligible solely as a negative donor.
    exposed_groups = {group_of[seq] for seq in blocked["cdr3"] if seq in group_of}

    by_epitope = _by_epitope(positives)
    group_positives = {group: int(n) for group, n
                       in positives.groupby("atomic_group_id").size().items()}
    structure = _Structure(
        units=_placement_units(positives, group_of, blocked, exposed_groups, k_epitope),
        exposed_groups=exposed_groups,
        internal_epitopes=_internal_epitopes(by_epitope, exposed_groups),
        by_epitope=by_epitope,
        group_positives=group_positives,
        total_positives=sum(group_positives.values()),
    )
    minimums = settings.minimum_sizes
    conditions = _necessary_conditions(positives, donors, binders, minimums, structure)
    # §5.3 [H] (Rev 1.5): both verdicts below carry the same component diagnostics; only
    # their guarantee level differs (§5.4.1).
    falsified = [c for c in conditions if c["falsified"]]
    if falsified:
        raise Infeasible(PROVEN_INFEASIBLE, {
            "summary": "necessary condition(s) " + ", ".join(c["id"] for c in falsified)
                       + " of §5.4.1 are falsified",
            "falsified_conditions": falsified,
            "necessary_conditions": conditions,
            "guarantee": "proven: a hard constraint of §5.1/§5.3/§5.4.2 cannot be satisfied",
            **_diagnostics(positives, donors, group_of, structure),
        })

    assignment, search = _search(settings, seed, positives, donors, binders, blocked, structure,
                                 k_cdr3, k_epitope)
    if assignment is None:
        raise Infeasible(SEARCH_EXHAUSTED, {
            "summary": EXHAUSTED_DIAGNOSIS,
            "necessary_conditions": conditions,
            "guarantee": "not proven: the declared search found no legal split",
            **_diagnostics(positives, donors, group_of, structure),
            **search,
        })

    positives["split"] = positives["atomic_group_id"].map(assignment)
    donors["split"] = donors["atomic_group_id"].map(assignment)
    feasibility = {
        "status": "feasible",
        "necessary_conditions": conditions,
        "negative_sampling_precheck": _precheck(positives, donors, binders),
        "search": search,
        "guarantee": "a legal split was found and validated; §5.4.1 makes no claim of "
                     "optimality and none is made here",
    }
    return Split(
        positives=positives,
        donors=donors,
        groups=pd.DataFrame({"cdr3_canon": sorted(group_of), "atomic_group_id":
                             [group_of[c] for c in sorted(group_of)]}),
        feasibility=feasibility,
        isolation_report=_isolation_report(positives, donors, group_of, settings.target_ratios,
                                           k_cdr3, k_epitope),
    )


# --- candidates and Atomic Groups (§5.3) ------------------------------------------------


def _candidates(ev: pd.DataFrame, hla: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The eligible positive samples and donor receptors, in canonical order.

    A candidate positive sample is one canonical triplet, however many Evidence Records back
    it (§4.1.3); a donor is one canonical CDR3beta. Eligibility was decided and recorded by
    Stage 1 and is only read here (§4.6).

    Only the User Corpus supplies candidates. §3.1 [H] forbids reference model history from
    being mixed into this run's own records merely because it was provided: it is a fixed
    external constraint and a source of PKB relations (§4.5), and neither its positives nor
    its receptors are written into the datasets this run builds.
    """
    positives = (
        ev.loc[ev["final_positive_eligible"],
               ["entity_id", "cdr3_canon", "epitope_canon", hla]]
        .rename(columns={hla: "hla_canon"})
        .drop_duplicates("entity_id")
        .sort_values(["cdr3_canon", "epitope_canon", "hla_canon", "entity_id"], kind="stable")
        .reset_index(drop=True)
    )
    eligible_donors = ev.loc[ev["as_donor_eligible"], "cdr3_canon"]
    donors = pd.DataFrame({"cdr3_canon": sorted(set(eligible_donors) - {""})})
    donors["donor_only"] = ~donors["cdr3_canon"].isin(set(positives["cdr3_canon"]))
    return positives, donors


def _atomic_groups(sequences: set[str], k: int) -> dict[str, str]:
    """CDR3beta -> Atomic Group id: the connected components of the Hard Edge graph (§5.3).

    Edges join sequences closer than `k`; identical canonical sequences are one node, so
    "same canonical CDR3beta is one group" holds by construction. Donor-only receptors are
    nodes like any other, so they cannot leak across splits either (§5.1, §5.3).
    """
    nodes = sorted(sequences - {""})
    members: defaultdict[str, list[str]] = defaultdict(list)
    for seq, component in _components(nodes, neighbor_pairs(nodes, k)).items():
        members[component].append(seq)
    # The id is derived from the component's own members, so it is stable across runs and
    # input orderings and is never a row number or a label index (3.2).
    return {seq: atomic_group_id(group) for group in members.values() for seq in group}


def _components(nodes: list[str], edges: set[tuple[str, str]]) -> dict[str, str]:
    """Node -> component id: the connected components of an undirected graph, each named by
    its lexicographically first member, so the naming cannot depend on input order.
    """
    if not nodes:
        return {}
    position = {node: i for i, node in enumerate(nodes)}
    pairs = [(position[a], position[b]) for a, b in edges]
    graph = coo_matrix(([1] * len(pairs), ([a for a, _ in pairs], [b for _, b in pairs])),
                       shape=(len(nodes), len(nodes)))
    _, labels = connected_components(graph, directed=False)
    first: dict[int, str] = {}
    for node, label in zip(nodes, labels):      # nodes are sorted, so the first one wins
        first.setdefault(label, node)
    return {node: first[label] for node, label in zip(nodes, labels)}


def _placement_units(positives: pd.DataFrame, group_of: dict[str, str],
                     blocked: dict[str, set], exposed_groups: set[str],
                     k_epitope: int) -> dict[str, dict]:
    """Unit id -> the groups, epitopes and positive count that must share a side.

    Epitopes within `k_epitope` of each other cannot be on opposite sides of the Training /
    External boundary, and an Atomic Group holding two epitopes' positives ties those
    epitopes together as well. The closure is what the search assigns. `external_eligible`
    records whether the reference history already forbids this unit from External - on either
    axis, since External is strict about both the receptor and the peptide (§5.1).
    """
    epitopes = sorted(set(positives["epitope_canon"]))
    blocks = _components(epitopes, {pair for pair in neighbor_pairs(epitopes, k_epitope)})
    # one group may hold positives of several epitopes: link those epitopes' blocks
    group_blocks: defaultdict[str, set[str]] = defaultdict(set)
    for group, epitope in zip(positives["atomic_group_id"], positives["epitope_canon"]):
        group_blocks[group].add(blocks[epitope])
    linked = {(a, b) for found in group_blocks.values()
              for a, b in zip(sorted(found), sorted(found)[1:])}
    unit_of_block = _components(sorted(set(blocks.values())), linked)

    units: dict[str, dict] = {}
    for group, found in sorted(group_blocks.items()):
        unit = unit_of_block[sorted(found)[0]]
        units.setdefault(unit, {"groups": set(), "epitopes": set(), "positives": 0})
        units[unit]["groups"].add(group)
    for unit, data in units.items():
        rows = positives[positives["atomic_group_id"].isin(data["groups"])]
        data["epitopes"] = set(rows["epitope_canon"])
        data["positives"] = int(len(rows))
        exposed_epitopes = data["epitopes"] & blocked["epitope"]
        exposed = data["groups"] & exposed_groups
        data["external_eligible"] = not exposed_epitopes and not exposed
        data["external_blocked_by"] = {
            "epitope_exposed_in_reference_development": sorted(exposed_epitopes),
            "atomic_groups_with_an_exposed_cdr3": sorted(exposed),
        }
    return units


def _internal_epitopes(by_epitope: dict[str, dict[str, int]],
                       exposed_groups: set[str]) -> set[str]:
    """The epitopes that can appear in Internal at all (§5.1, Rev 1.5).

    Internal's epitope must also appear in Training, so the epitope needs positives in at
    least two Atomic Groups - one group cannot be in both splits (§5.3) - and at least one of
    them must be free to move to Internal, which a group holding a reference-exposed CDR3beta
    is not. This is an upper bound on Internal's epitopes, which is what the necessary
    conditions and the construction's guards both need.
    """
    return {epitope for epitope, groups in by_epitope.items()
            if len(groups) >= 2 and set(groups) - exposed_groups}


# --- necessary conditions N1-N6 (§5.4.1) ------------------------------------------------


def _necessary_conditions(positives: pd.DataFrame, donors: pd.DataFrame, binders: Binders, minimums,
                          structure: _Structure) -> list[dict]:
    """N1-N6 of §5.4.1, each decided on its own and each carrying locatable evidence.

    These are pruning before the search, not a post-mortem: a falsified one ends the run as
    `split_proven_infeasible` before any candidate is built. Only hard constraints may
    falsify a condition - `split.target_ratios` is a [P] preference and is never a size
    ceiling, so no condition below reads it. The sole hard size constraint is the lower
    bound in `split.minimum_sizes` (§5.4.1).

    Both minimums are read, and either one being positive is enough to make a split's
    candidate set matter: with `min_positives_per_split = 0` and
    `min_distinct_epitopes_per_split = 1` an empty Internal still breaks a hard constraint
    (§5.4.1 Rev 1.5). Only where *both* are zero may a split legitimately stay empty, and an
    empty candidate set then violates no hard constraint; such a condition is reported as not
    falsified, because `split_proven_infeasible` may only rest on a hard constraint.
    """
    min_positives = minimums.min_positives_per_split
    min_epitopes = minimums.min_distinct_epitopes_per_split or 0
    required = bool(min_positives or min_epitopes)

    units, internal_epitopes = structure.units, structure.internal_epitopes
    external_epitopes = {e for unit in units.values() if unit["external_eligible"]
                         for e in unit["epitopes"]}
    groups_per_epitope = {e: len(groups) for e, groups in structure.by_epitope.items()}
    all_donors = set(donors["cdr3_canon"])

    conditions = [
        _condition(
            "N1", "External's candidate epitope set is empty or below "
                  "`min_distinct_epitopes_per_split`",
            falsified=required
            and (not external_epitopes or len(external_epitopes) < min_epitopes),
            evidence={"candidate_epitopes": sorted(external_epitopes),
                      "min_distinct_epitopes_per_split": min_epitopes,
                      "units_blocked_from_external": {
                          unit: data["external_blocked_by"]
                          for unit, data in sorted(units.items())
                          if not data["external_eligible"]}},
        ),
        _condition(
            "N2", "Internal's candidate epitope set is empty or below "
                  "`min_distinct_epitopes_per_split`: too few epitopes can appear in "
                  "Training and in Internal at once",
            falsified=required
            and (not internal_epitopes or len(internal_epitopes) < min_epitopes),
            evidence={"candidate_epitopes": sorted(internal_epitopes),
                      "min_distinct_epitopes_per_split": min_epitopes,
                      "groups_per_epitope": {e: int(n) for e, n in
                                             sorted(groups_per_epitope.items())},
                      "atomic_groups_barred_from_internal_by_reference_exposure":
                          sorted(structure.exposed_groups)},
        ),
        _condition(
            "N3", "fewer eligible positives than the sum of the splits' "
                  "`min_positives_per_split`",
            falsified=len(positives) < min_positives * len(SPLITS),
            evidence={"eligible_positive_samples": int(len(positives)),
                      "required": min_positives * len(SPLITS)},
        ),
    ]
    conditions.append(_n4(positives, structure, min_positives, min_epitopes,
                          external_epitopes))
    conditions.append(_n5(positives, structure, min_positives, min_epitopes))
    conditions.append(_n6(positives, all_donors, binders))
    return conditions


def _condition(ident: str, statement: str, falsified: bool, evidence: dict) -> dict:
    return {"id": ident, "statement": statement, "falsified": bool(falsified),
            "evidence": evidence}


def _external_capacity(units: dict[str, dict], without: set[str]) -> tuple[int, set[str]]:
    """An upper bound on what External can still hold without the named groups."""
    usable = [u for u in units.values()
              if u["external_eligible"] and not (u["groups"] & without)]
    return sum(u["positives"] for u in usable), {e for u in usable for e in u["epitopes"]}


def _by_epitope(positives: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Epitope -> its Atomic Groups and how many positives each of them holds.

    Built once, in canonical order. The capacity bound below is recomputed for many
    candidate group sets - once per Atomic Group in N4 and N5, and once per remaining unit in
    every step of the construction - so it reads this mapping rather than the frame.
    """
    counts = positives.groupby(["epitope_canon", "atomic_group_id"]).size()
    found: defaultdict[str, dict[str, int]] = defaultdict(dict)
    for (epitope, group), n in counts.items():
        found[epitope][group] = int(n)
    return dict(found)


def _internal_capacity(by_epitope: dict[str, dict[str, int]], internal_epitopes: set[str],
                       exposed_groups: set[str], without: set[str],
                       enough: tuple[int, int] | None = None) -> tuple[int, set[str]]:
    """An upper bound on the positives and epitopes Internal can hold without those groups.

    Only positives whose epitope can be seen in Training at all are counted, and of those
    only the groups free to move - a group holding a reference-exposed CDR3beta is confined
    to Training (Rev 1.5, §5.1). For each epitope one group has to stay in Training: where
    some group is already confined there that one serves, and otherwise the smallest movable
    group is the least that can be left behind. Deducting it keeps this an upper bound, which
    is what a necessary condition needs to stay sound.

    `enough` is a (positives, epitopes) pair at which the count may stop. The pair returned
    is then a part of the bound rather than the whole of it, which is sound for asking
    whether the bound *reaches* a minimum and unsound as a value - a truncated bound in a
    necessary condition would be a false proof (§5.4.1 [H]). Only `_capacity_reaches` passes
    it, and it returns the verdict rather than the pair, so no caller can hold a truncated
    bound; `_capacity`, which the necessary conditions read, cannot truncate at all
    ([E], §12 L13).
    """
    capacity, epitopes = 0, set()
    for epitope in sorted(internal_epitopes):
        if enough is not None and capacity >= enough[0] and len(epitopes) >= enough[1]:
            break
        present = {g: n for g, n in by_epitope.get(epitope, {}).items() if g not in without}
        movable = {g: n for g, n in present.items() if g not in exposed_groups}
        if not movable:
            continue
        usable = sum(movable.values())
        if len(movable) == len(present):        # nothing is confined, so one has to stay
            usable -= min(movable.values())
        if usable > 0:
            capacity += usable
            epitopes.add(epitope)
    return capacity, epitopes


def _capacity(structure: _Structure, without: set[str] = frozenset(),
              confined: set[str] = frozenset()) -> tuple[int, set[str]]:
    """`_internal_capacity` over this corpus' structure.

    The two ways of taking a group away from Internal are *not* interchangeable:

    - `without` - the group left the corpus for External, anchor and all;
    - `confined` - the group stays in Training, so Internal cannot use it, but it still
      serves as its epitope's Training anchor.

    Passing a Training-confined group as `without` would delete the anchor it provides and
    understate Internal's capacity; in a necessary condition that is a false proof (§5.4.1).
    """
    return _internal_capacity(structure.by_epitope, structure.internal_epitopes,
                              structure.exposed_groups | confined, without)


def _capacity_reaches(structure: _Structure, without: set[str], min_positives: int,
                      min_epitopes: int) -> bool:
    """Whether `_capacity` reaches those minimums, counted only until it does.

    The construction asks this of every remaining unit at every step, where only the verdict
    is wanted; stopping at the minimum gives the same verdict for a fraction of the work.
    The truncated bound stays inside this function, so it can never be read as the bound
    itself (§5.4.1 [H], §12 L13).
    """
    capacity, epitopes = _internal_capacity(
        structure.by_epitope, structure.internal_epitopes, structure.exposed_groups, without,
        enough=(min_positives, min_epitopes))
    return capacity >= min_positives and len(epitopes) >= min_epitopes


def _n4(positives: pd.DataFrame, structure: _Structure, min_positives: int,
        min_epitopes: int, external_epitopes: set[str]) -> dict:
    """N4: one Atomic Group demanded by two mutually exclusive split conditions.

    A group whose removal puts both External and Internal below their minimums is required
    by both; its epitopes would have to be unseen (External) and seen in Training (Internal)
    at once, which no assignment satisfies (§5.1, §5.3).

    Soundness: both capacities are upper bounds. `_external_capacity` sums every
    external-eligible unit that does not hold the group, and every legal External is a union
    of such units; `_internal_capacity` likewise bounds Internal from above while ignoring
    External's own demands. So "capacity without g < minimum" really does mean every legal
    split holds g in that split, and two such demands cannot both be met. Both minimums are
    tested on both sides, so a group demanded only through the epitope minimum is caught too.

    Internal's side is read with `without`, not `confined`, and that is sound only because
    the conjunction is taken: a group reaches it having been shown to be demanded by
    External, so in every legal split it *is* in External - gone from Internal's corpus
    along with the Training anchor it would otherwise have provided. N5, where the group is
    forced the other way, must therefore read it the other way (see there).
    """
    demanded = []
    if min_positives or min_epitopes:
        for group in sorted(structure.group_positives):
            without = {group}
            ext_positives, ext_epitopes = _external_capacity(structure.units, without)
            int_positives, int_epitopes = _capacity(structure, without)
            short_external = (ext_positives < min_positives
                              or len(ext_epitopes) < min_epitopes)
            short_internal = (int_positives < min_positives
                              or len(int_epitopes) < min_epitopes)
            if short_external and short_internal:
                demanded.append({
                    "atomic_group_id": group,
                    "epitopes": sorted(set(positives.loc[positives["atomic_group_id"] == group,
                                                        "epitope_canon"])),
                    "external_positives_without_it": ext_positives,
                    "external_epitopes_without_it": sorted(ext_epitopes),
                    "internal_positives_without_it": int_positives,
                    "internal_epitopes_without_it": sorted(int_epitopes),
                })
    return _condition(
        "N4", "an Atomic Group is required by both External (epitope unseen) and Internal "
              "(epitope seen in Training), which are mutually exclusive",
        falsified=bool(demanded),
        evidence={"groups_demanded_by_both": demanded,
                  "min_positives_per_split": min_positives,
                  "min_distinct_epitopes_per_split": min_epitopes,
                  "external_candidate_epitopes": sorted(external_epitopes)},
    )


def _n5(positives: pd.DataFrame, structure: _Structure, min_positives: int,
        min_epitopes: int) -> dict:
    """N5: a group forced wholly into one split leaves the others below their minimums.

    A group is forced into Training when the reference history bars it from External and it
    cannot serve Internal either - because its own CDR3beta is reference-exposed (Rev 1.5),
    or because its epitopes appear in no other group and so cannot stay seen in Training. If
    what is left cannot fill the other two splits, no assignment exists (§5.3,
    `minimum_sizes`).

    The group is forced into *Training*, which is why the two capacities take it away in
    different ways: External loses its whole unit (`without`), while for Internal the group
    is merely `confined` - unusable itself, but still its epitope's Training anchor, so the
    other groups of that epitope remain free to move to Internal. Taking it away from
    Internal as if it were gone would understate the capacity and prove an infeasibility
    that is not there (§5.4.1 [H]).
    """
    forced = []
    if min_positives or min_epitopes:
        blocked_groups = {g for u in structure.units.values() if not u["external_eligible"]
                          for g in u["groups"]}
        for group in sorted(blocked_groups):
            epitopes = set(positives.loc[positives["atomic_group_id"] == group,
                                         "epitope_canon"])
            if (group not in structure.exposed_groups
                    and epitopes & structure.internal_epitopes):
                continue  # it could still serve Internal; nothing forces it to Training
            ext_positives, ext_epitopes = _external_capacity(structure.units, {group})
            int_positives, int_epitopes = _capacity(structure, confined={group})
            if (ext_positives < min_positives or len(ext_epitopes) < min_epitopes
                    or int_positives < min_positives or len(int_epitopes) < min_epitopes):
                forced.append({
                    "atomic_group_id": group,
                    "forced_into": "train",
                    "epitopes": sorted(epitopes),
                    "cdr3_exposed_in_reference_development":
                        group in structure.exposed_groups,
                    "external_positives_without_it": ext_positives,
                    "external_epitopes_without_it": sorted(ext_epitopes),
                    "internal_positives_with_it_confined_to_training": int_positives,
                    "internal_epitopes_with_it_confined_to_training": sorted(int_epitopes),
                    "min_positives_per_split": min_positives,
                    "min_distinct_epitopes_per_split": min_epitopes,
                })
    return _condition(
        "N5", "an Atomic Group must belong to one split as a whole, and the remaining "
              "candidates cannot satisfy the other splits' `minimum_sizes`",
        falsified=bool(forced),
        evidence={"forced_groups": forced},
    )


def _n6(positives: pd.DataFrame, all_donors: set[str], binders: Binders) -> dict:
    """N6: an epitope with no legal donor at all, in any split (§5.4.2, §6.4 L3)."""
    empty = []
    for epitope in sorted(set(positives["epitope_canon"])):
        if all_donors <= binders[epitope]:
            empty.append({"epitope": epitope,
                          "eligible_donors": len(all_donors),
                          "known_binders_excluded": len(all_donors)})
    return _condition(
        "N6", "an epitope whose legal donor set (`AllEligibleDonors \\ Binders(E)`) is "
              "empty: its positives can get no negative under any split",
        falsified=bool(empty),
        evidence={"epitopes_without_a_legal_donor": empty,
                  "eligible_donors": len(all_donors)},
    )


# --- the search (§5.4.1) -----------------------------------------------------------------


def _search(settings: SplitSettings, split_seed: int, positives: pd.DataFrame,
            donors: pd.DataFrame, binders: Binders, blocked: dict[str, set], structure: _Structure,
            k_cdr3: int, k_epitope: int) -> tuple[dict[str, str] | None, dict]:
    """Deterministic greedy construction with a bounded number of restarts (§5.4.1, §9).

    Every attempt passes the same validation gate, so a restart can only change which legal
    split is committed - never whether a constraint holds. Alternate ratio-guided
    attempts with retries informed by observed donor shortages.
    """
    seed = _subseed(split_seed)
    seen: set[tuple] = set()
    tried = 0
    best = None
    retry = {}
    for attempt in range(MAX_SPLIT_ATTEMPTS):
        assignment = _greedy(settings, positives, donors, binders, structure, seed, attempt,
                             retry if attempt % 2 else {})
        signature = tuple(sorted(assignment.items()))
        if signature in seen:
            continue
        seen.add(signature)
        tried += 1
        violations = _violations(settings, positives, donors, assignment, binders,
                                 blocked, k_cdr3, k_epitope)
        if not violations:
            return assignment, {
                "attempts": tried,
                "scope": _scope(structure.units),
                "stop_reason": "a legal split was found and validated",
            }
        retry = _retry_sizes(violations, assignment, structure)
        shortfall = sum(v.get("shortfall", 0) for v in violations)
        score = (len(violations), shortfall, tried)
        if best is None or score < best[0]:
            best = (score, {"attempt": tried, "violated_constraints": violations})
    # Neither wording may suggest the space of legal splits was enumerated: what ran out is
    # this algorithm's own supply of candidates (§5.4.1).
    stop = (f"attempt budget exhausted after {MAX_SPLIT_ATTEMPTS} distinct candidates"
            if tried == MAX_SPLIT_ATTEMPTS else
            f"the {MAX_SPLIT_ATTEMPTS} seeded restarts produced no further distinct "
            f"candidate assignment, so the search stopped at {tried}")
    return None, {
        "attempts": tried,
        "scope": _scope(structure.units),
        "stop_reason": stop,
        "closest_attempt": best[1] if best else None,
    }


def _retry_sizes(violations: list[dict], assignment: dict[str, str],
                 structure: _Structure) -> dict[str, int]:
    """Suggest new sizes without changing the minimums used by the validation gate."""
    # A donor can serve several pMHCs but only once per pMHC. Use the largest
    # shortage as a hint. New positives may themselves bring additional demand.
    sizes = {}
    for v in violations:
        if "legal_donors" in v:
            split = v["split"]
            sizes[split] = max(sizes.get(split, 0), v["shortfall"])
    for group, count in structure.group_positives.items():
        split = assignment[group]
        if split in sizes:
            sizes[split] += count
    return sizes


def _scope(units: dict[str, dict]) -> dict:
    """What the search was allowed to vary, so a reader can tell how wide it was (§5.4.1)."""
    return {
        "strategy": "deterministic greedy with seeded restarts and donor shortage retries",
        "max_attempts": MAX_SPLIT_ATTEMPTS,
        "placement_units": len(units),
        "units_eligible_for_external": sum(1 for u in units.values()
                                           if u["external_eligible"]),
        "varied": ["which units are offered to External first",
                   "which groups are offered to Internal first",
                   "preferred split sizes after donor shortages"],
        "never_varied": ["isolation thresholds", "Atomic Group membership",
                         "eligibility decisions", "the reference history",
                         "the §5.4.2 precheck"],
        # §5.3 [H] (Rev 1.5): the ratio target is never an implicit minimum, so the
        # construction may skip and stop rather than be forced past a hard constraint.
        "guards": ["a unit whose placement would leave Training or Internal unable to meet a "
                   "hard minimum is skipped, not taken",
                   "all candidates must satisfy the same within-split donor checks"],
    }


def _subseed(split_seed: int) -> str:
    """The Stage 2 sub-seed, derived from the configured root seed (§9)."""
    return hashlib.sha256(f"stage2:{split_seed}".encode("utf-8")).hexdigest()


def _rank(keys: list[str], seed: str, attempt: int) -> dict[str, int]:
    """Key -> its position: canonical order on attempt 0, a seeded permutation of it
    afterwards ([P] only). Eligibility and every guard are identical on retries (§9)."""
    if attempt == 0:
        order = sorted(keys)
    else:
        order = sorted(keys, key=lambda key: hashlib.sha256(
            f"{seed}:{attempt}:{key}".encode("utf-8")).hexdigest())
    return {key: i for i, key in enumerate(order)}


def _choose(options: dict[str, tuple[int, set[str]]], count: int, epitopes: set[str],
            wanted: float, min_positives: int, min_epitopes: int,
            rank: dict[str, int], contested: set[str] = frozenset()) -> str | None:
    """The next candidate this split should take, or None when it should stop filling.

    Fill to the minimums first, then stop when adding a unit cannot improve the
    target size. On a donor retry, min_positives here can include an additional
    search preference. The feasibility checks still use the original minimums.

    `contested` names the options the *other* test split could also use. They lose exact
    ties only - never a comparison the ratio target decides - which is the [P] preference of
    §5.3 Rev 1.5: where two placements satisfy every hard constraint and the other goals are
    equal, a contested group is left to Internal.
    """
    if not options:
        return None

    def key(item: tuple[str, tuple[int, set[str]]]) -> tuple:
        name, (size, found) = item
        # Close the remaining gap before using the ratio to break ties.
        shortfall = (max(0, min_positives - count - size)
                     + max(0, min_epitopes - len(epitopes | found)))
        return (shortfall, abs(count + size - wanted), name in contested, rank[name])

    name, (size, _found) = min(options.items(), key=key)
    met = count >= min_positives and len(epitopes) >= min_epitopes
    if met and abs(count + size - wanted) >= abs(count - wanted):
        return None
    return name


def _greedy(settings: SplitSettings, positives: pd.DataFrame, donors: pd.DataFrame, binders: Binders,
            structure: _Structure, seed: str, attempt: int, retry: dict[str, int]) -> dict[str, str]:
    """One candidate assignment: Atomic Group id -> split.

    External is filled first because its candidate eligibility is the strictest, so its
    scarcity is settled before anything else competes for the same groups; then Internal
    takes groups whose epitope still has a Training positive, and everything left is
    Training. Donor-only groups are placed last, where the §5.4.2 count needs them most.
    Minimum sizes come before the ratio target, which is a preference and never a ceiling
    (§5.3, §5.4.1).
    """
    minimums = settings.minimum_sizes
    min_positives = minimums.min_positives_per_split
    min_epitopes = minimums.min_distinct_epitopes_per_split or 0
    ratios = settings.target_ratios
    total = len(positives)
    share = ratios.train + ratios.internal_test + ratios.external_test

    units, exposed_groups = structure.units, structure.exposed_groups
    assignment: dict[str, str] = {}

    # --- External -------------------------------------------------------------------
    eligible = {u: d for u, d in units.items() if d["external_eligible"]}
    # a unit holding an epitope Internal could use is contested: on an exact tie it is left
    # to Internal, whose own candidates are what External's placement takes away (§5.3 [P])
    contested = {u for u, d in eligible.items()
                 if d["epitopes"] & structure.internal_epitopes}
    rank = _rank(list(eligible), seed, attempt)
    # A shortage in train calls for reserving more positives there, while
    # still aiming for the original test shares wherever there is room.
    reserve = retry.get("train", min_positives)
    wanted = total * ratios.external_test / share
    fill = retry.get("external_test", min_positives)
    chosen: set[str] = set()                     # the units going to External
    taken: set[str] = set()                      # and the Atomic Groups they hold
    count, epitopes = 0, set()
    while True:
        # Keep enough groups for train and for an internal set anchored in train.
        options = {
            unit: (data["positives"], data["epitopes"])
            for unit, data in eligible.items()
            if unit not in chosen
            and total - count - data["positives"] >= reserve + min_positives
            and _rest_is_viable(structure, taken | data["groups"],
                                min_positives, min_epitopes)
        }
        pick = _choose(options, count, epitopes, wanted, fill, min_epitopes, rank,
                       contested)
        if pick is None:
            break
        chosen.add(pick)
        taken |= eligible[pick]["groups"]
        count += eligible[pick]["positives"]
        epitopes |= eligible[pick]["epitopes"]
    for group in sorted(taken):
        assignment[group] = "external_test"

    # --- Internal -------------------------------------------------------------------
    # Everything not in External starts in Training; groups then move to Internal while
    # their epitope keeps a Training positive, which is what "seen" requires (§5.1).
    for group in (g for u in units.values() for g in u["groups"] if g not in assignment):
        assignment[group] = "train"
    in_train = positives[positives["atomic_group_id"].map(assignment).eq("train")]
    sizes = dict(in_train.groupby("atomic_group_id").size())
    epitopes_of = {g: set(rows["epitope_canon"])
                   for g, rows in in_train.groupby("atomic_group_id")}
    remaining = dict(in_train.groupby("epitope_canon")["atomic_group_id"].nunique())
    rank = _rank(list(sizes), seed, attempt)
    wanted = total * ratios.internal_test / share
    fill = retry.get("internal_test", min_positives)
    moved, count, epitopes = set(), 0, set()
    while True:
        options = {}
        for group, size in sizes.items():
            if group in moved or group in exposed_groups:
                continue  # a reference-exposed receptor stays in Training (Rev 1.5, §5.1)
            if any(remaining.get(e, 0) <= 1 for e in epitopes_of[group]):
                continue  # moving it would leave its epitope unseen in Training
            if len(in_train) - count - size < reserve:
                continue
            options[group] = (size, epitopes_of[group])
        pick = _choose(options, count, epitopes, wanted, fill, min_epitopes, rank)
        if pick is None:
            break
        assignment[pick] = "internal_test"
        moved.add(pick)
        count += sizes[pick]
        epitopes |= epitopes_of[pick]
        for epitope in epitopes_of[pick]:
            remaining[epitope] -= 1

    _allocate_donors(positives, donors, assignment, exposed_groups, binders, seed, attempt)
    return assignment


def _rest_is_viable(structure: _Structure, external_groups: set[str],
                    min_positives: int, min_epitopes: int) -> bool:
    """Whether Training and Internal can still meet their hard minimums once those Atomic
    Groups have gone to External (§5.3 Rev 1.5).

    Every test here is an upper bound, so this only refuses a placement that no completion
    could have used: Training and Internal share what External leaves and are disjoint, so
    both need `min_positives` out of it, and Internal's own capacity is bounded by
    `_internal_capacity`. Training's distinct epitopes are bounded below by Internal's,
    because an Internal epitope must appear in Training as well.

    The construction asks this of every remaining unit at every step, so each count here
    stops as soon as it reaches the minimum it is compared with - the verdict is the same
    ([E], §12 L13).
    """
    rest = structure.total_positives - sum(structure.group_positives.get(group, 0)
                                           for group in external_groups)
    if rest < 2 * min_positives:
        return False
    if not _capacity_reaches(structure, external_groups, min_positives, min_epitopes):
        return False
    reachable = 0
    for groups in structure.by_epitope.values():
        if reachable >= min_epitopes:
            return True
        if not external_groups.issuperset(groups):
            reachable += 1
    return reachable >= min_epitopes


def _allocate_donors(positives: pd.DataFrame, donors: pd.DataFrame, assignment: dict[str, str],
                     exposed_groups: set[str], binders: Binders, seed: str, attempt: int) -> None:
    """Place the donor-only Atomic Groups where the §5.4.2 count still falls short.

    A donor sharing a group with a positive is already placed: the group is indivisible
    (§5.3). The groups left hold donors alone, so they are free, and each goes to the split
    whose shortfall is largest - with the reference history still barring both test splits
    where it does (§5.1). Each donor ends up in exactly one split (§5.3).

    A donor-only group belongs to no placement unit (units are built from positives), so its
    own exposure decides it here: a receptor seen in reference training belongs to
    Training and nowhere else, Internal included (Rev 1.5, §5.1 [H]).
    """
    members_of = {group: set(members) for group, members
                  in donors.groupby("atomic_group_id")["cdr3_canon"]}
    free = sorted(set(donors["atomic_group_id"]) - set(assignment))
    binds = _binder_epitopes(binders)
    gap = {split: _donor_gap(positives, donors, assignment, binders, split, binds)
           for split in SPLITS}
    for group in sorted(free, key=_rank(free, seed, attempt).get):
        members = members_of[group]
        allowed = ["train"] if group in exposed_groups else list(SPLITS)
        # where this group closes the most of the §5.4.2 gap; a donor that is a known binder
        # of a split's epitopes closes nothing there, however short that split is (§6.4 L3)
        gain = {split: gap[split].closed_by(members) for split in allowed}
        pick = max(allowed, key=lambda s: (gain[s], -SPLITS.index(s)))
        assignment[group] = pick
        gap[pick].add(members)


@dataclass
class _DonorGap:
    """One split's §5.4.2 gap, kept up to date as donor-only groups are allocated to it.

    The gap is `Σ_p max(0, k_{S,p} - |D_S \\ Binders(E_p)|)`, the same sum `_precheck`
    recomputes before a split is committed. The construction asks what each candidate group
    would close of it, once per split per group, so the parts of the sum are held here
    instead of being read off the frames again: while donors are allocated the demand
    `k_{S,p}` does not change - a free group holds donors alone, no positives - and the pool
    grows only by the group that was chosen. `[E]`: this changes how the number is obtained,
    never the number (§5.4.2, §12 L13).
    """

    demand: list[tuple[str, int]]   # (epitope, k_{S,p}) for each pMHC with positives here
    pool: set[str]                  # D_S, the donor CDR3beta allocated to this split
    overlap: dict[str, int]         # epitope -> |D_S ∩ Binders(E)|
    binds: dict[str, set[str]]      # CDR3beta -> the epitopes it is a known binder of

    def closed_by(self, members: set[str]) -> int:
        """How much of the gap those donors would close if they joined this split."""
        added = members - self.pool
        if not added:
            return 0
        hits = Counter(e for cdr3 in added for e in self.binds.get(cdr3, ()))
        have = len(self.pool)
        closed = 0
        for epitope, k in self.demand:
            legal = have - self.overlap[epitope]
            if legal < k:   # only a pMHC that still lacks legal donors has anything to close
                closed += min(k, legal + len(added) - hits[epitope]) - legal
        return closed

    def add(self, members: set[str]) -> None:
        """Record that those donors now belong to this split."""
        for cdr3 in members - self.pool:
            self.pool.add(cdr3)
            for epitope in self.binds.get(cdr3, ()):
                if epitope in self.overlap:
                    self.overlap[epitope] += 1


def _donor_gap(positives: pd.DataFrame, donors: pd.DataFrame, assignment: dict[str, str],
               binders: Binders, split: str, binds: dict[str, set[str]]) -> _DonorGap:
    """This split's §5.4.2 gap as it stands under the current assignment."""
    pool = set(donors.loc[donors["atomic_group_id"].map(assignment).eq(split), "cdr3_canon"])
    rows = positives[positives["atomic_group_id"].map(assignment).eq(split)]
    demand = [(epitope, int(k)) for (epitope, _hla), k
              in rows.groupby(["epitope_canon", "hla_canon"]).size().items()]
    return _DonorGap(demand=demand, pool=pool, binds=binds,
                     overlap={epitope: len(pool & binders[epitope])
                              for epitope, _k in demand})


def _binder_epitopes(binders: Binders) -> dict[str, set[str]]:
    """CDR3beta -> the epitopes it is a known binder of: `Binders(E)` read the other way,
    which is how a candidate donor's exclusions are found without scanning every epitope."""
    found: defaultdict[str, set[str]] = defaultdict(set)
    for epitope, receptors in binders.items():
        for cdr3 in receptors:
            found[cdr3].add(epitope)
    return found


# --- validation of a candidate split (§5.1, §5.4.2) ---------------------------------------


def _violations(settings: SplitSettings, positives: pd.DataFrame, donors: pd.DataFrame,
                assignment: dict[str, str], binders: Binders, blocked: dict[str, set],
                k_cdr3: int, k_epitope: int) -> list[dict]:
    """Every §5.1 / §5.3 / §5.4.2 constraint this candidate breaks, with locatable evidence.

    Recomputed from the assignment itself rather than from the construction's bookkeeping,
    so a flaw in the greedy shows up here instead of being carried through. The §5.4.2
    precheck is part of the gate: a candidate that fails it is never committed (§5.4.2).
    """
    pos = positives.assign(split=positives["atomic_group_id"].map(assignment))
    don = donors.assign(split=donors["atomic_group_id"].map(assignment))
    by_split = {s: pos[pos["split"] == s] for s in SPLITS}
    epitopes = {s: set(by_split[s]["epitope_canon"]) for s in SPLITS}
    out = []

    # §5.3: no Atomic Group may straddle two splits, donor-only receptors included.
    for frame, what in ((pos, "positive"), (don, "donor")):
        straddling = frame.groupby("atomic_group_id")["split"].nunique()
        for group in sorted(straddling[straddling > 1].index):
            out.append({"constraint": "atomic_group_not_split", "subject": what,
                        "atomic_group_id": group,
                        "splits": sorted(set(frame.loc[frame["atomic_group_id"] == group,
                                                       "split"]))})
    if don["split"].isna().any():
        out.append({"constraint": "every_donor_is_allocated",
                    "donors": sorted(don.loc[don["split"].isna(), "cdr3_canon"])})

    # §5.1: Internal's epitopes must appear exactly in Training.
    unseen = sorted(epitopes["internal_test"] - epitopes["train"])
    if unseen:
        out.append({"constraint": "internal_epitope_seen_in_training", "epitopes": unseen})

    # §5.1: External's epitopes must be isolated from Training's, exactly and by neighbour.
    near = cross_pairs(epitopes["external_test"], epitopes["train"], k_epitope)
    if near:
        out.append({"constraint": "external_epitope_isolated_from_training",
                    "min_allowed_distance": k_epitope, "pairs": sorted(near)})

    # §5.1 [H]: no two splits may hold the same CDR3beta or a forbidden neighbour, donors
    # included. Atomic Groups make this constructive, but the gate recomputes it over every
    # pairing the constraint covers rather than trusting the construction it validates - so
    # the set declared in CDR3_ISOLATED_PAIRS is exactly the set checked here.
    cdr3 = {s: set(by_split[s]["cdr3_canon"]) | set(don.loc[don["split"] == s, "cdr3_canon"])
            for s in SPLITS}
    for left, right in CDR3_ISOLATED_PAIRS:
        pairs = cross_pairs(cdr3[left], cdr3[right], k_cdr3)
        if pairs:
            out.append({"constraint": "cdr3_isolated_between_splits", "splits": [left, right],
                        "min_allowed_distance": k_cdr3, "pairs": sorted(pairs)})

    # §5.1: exact triplet and TCR-epitope are forbidden against Training in both.
    for split in ("internal_test", "external_test"):
        shared_triplet = set(by_split[split]["entity_id"]) & set(by_split["train"]["entity_id"])
        shared_pair = set(zip(by_split[split]["cdr3_canon"], by_split[split]["epitope_canon"])) \
            & set(zip(by_split["train"]["cdr3_canon"], by_split["train"]["epitope_canon"]))
        if shared_triplet:
            out.append({"constraint": "exact_triplet_not_shared_with_training",
                        "split": split, "entity_ids": sorted(shared_triplet)})
        if shared_pair:
            out.append({"constraint": "tcr_epitope_not_shared_with_training",
                        "split": split, "pairs": sorted(shared_pair)})

    # §5.1, §4.8: the reference history binds the two test splits asymmetrically (Rev 1.5).
    # On the receptor axis both are strict - the donors allocated to a split count as its
    # receptors - while on the peptide axis only External is: Internal's epitopes may have
    # been seen by reference models, which is what keeps its epitope diversity (§12 L18).
    for split in ("internal_test", "external_test"):
        found = sorted(cdr3[split] & blocked["cdr3"])
        if found:
            out.append({
                "constraint": f"{split.removesuffix('_test')}_cdr3_unseen_in_reference"
                              "_development",
                "split": split, "cdr3": found})
    exposed_epitopes = sorted(epitopes["external_test"] & blocked["epitope"])
    if exposed_epitopes:
        out.append({"constraint": "external_epitope_unseen_in_reference_development",
                    "epitope": exposed_epitopes})

    # §5.3 priority 2 / §5.4.1: the configured minimum sizes are a hard lower bound.
    minimums = settings.minimum_sizes
    for split in SPLITS:
        missing = minimums.min_positives_per_split - len(by_split[split])
        if missing > 0:
            out.append({"constraint": "min_positives_per_split", "split": split,
                        "have": int(len(by_split[split])),
                        "required": minimums.min_positives_per_split, "shortfall": int(missing)})
        if minimums.min_distinct_epitopes_per_split:
            short = minimums.min_distinct_epitopes_per_split - len(epitopes[split])
            if short > 0:
                out.append({"constraint": "min_distinct_epitopes_per_split", "split": split,
                            "have": len(epitopes[split]),
                            "required": minimums.min_distinct_epitopes_per_split,
                            "shortfall": int(short)})

    # §5.4.2: the closed-form negative-sampling criterion, recomputed before committing.
    for row in _precheck(pos, don, binders)["per_pmhc"]:
        if not row["satisfied"]:
            out.append({"constraint": "negative_sampling_feasibility_5_4_2", **row,
                        "shortfall": row["k"] - row["legal_donors"]})
    return out


def _precheck(positives: pd.DataFrame, donors: pd.DataFrame, binders: Binders) -> dict:
    """The §5.4.2 criterion `|D_S \\ Binders(E_p)| >= k_{S,p}`, per split and pMHC.

    Exact and sufficient for a *given* split and donor allocation - it says nothing about
    the global search of §5.4.1 (§5.4.2, §6.5.1).
    """
    rows = []
    for split in SPLITS:
        pool = set(donors.loc[donors["split"] == split, "cdr3_canon"])
        in_split = positives[positives["split"] == split]
        for (epitope, hla), group in in_split.groupby(["epitope_canon", "hla_canon"]):
            legal = pool - binders[epitope]
            rows.append({"split": split, "epitope": epitope, "hla": hla,
                         "k": int(len(group)), "donor_pool": len(pool),
                         "legal_donors": len(legal), "satisfied": len(legal) >= len(group)})
    rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["epitope"], r["hla"]))
    return {"criterion": "|D_S \\ Binders(E_p)| >= k_{S,p}",
            "satisfied": all(r["satisfied"] for r in rows),
            "per_pmhc": rows}


# --- diagnostics for an infeasible run (§5.3, §5.4.1) --------------------------------------


def _diagnostics(positives: pd.DataFrame, donors: pd.DataFrame, group_of: dict[str, str],
                 structure: _Structure) -> dict:
    """The §5.3 report an infeasible run owes its reader, whichever verdict it reached.

    Rev 1.5 [H]: `split_proven_infeasible` and `split_search_exhausted` differ in guarantee
    level, not in how locatable their evidence is - both carry the Atomic Group size
    distribution, the largest component with the epitopes and HLA it holds, and what the
    placement units look like. The constraints that could not be satisfied sit beside this,
    in `falsified_conditions` and `closest_attempt` respectively.
    """
    units = structure.units
    return {
        "atomic_groups": _atomic_group_summary(positives, group_of),
        "placement_units": {
            "count": len(units),
            "positives_per_unit": {unit: data["positives"]
                                   for unit, data in sorted(units.items())},
            "eligible_for_external": sorted(u for u, d in units.items()
                                            if d["external_eligible"]),
            "blocked_from_external": {unit: data["external_blocked_by"]
                                      for unit, data in sorted(units.items())
                                      if not data["external_eligible"]},
        },
        # Rev 1.5 §5.1: these groups hold a reference-exposed CDR3beta, so the whole group -
        # positives and donors alike - can only be Training.
        "atomic_groups_confined_to_training": sorted(structure.exposed_groups),
        "eligible_positive_samples": int(len(positives)),
        "eligible_donors": int(len(donors)),
    }


def _atomic_group_summary(positives: pd.DataFrame, group_of: dict[str, str]) -> dict:
    """§5.3 / §8.2: the Atomic Group size distribution and the largest component with the
    epitopes and HLA it holds. Oversized components are reported as they are - nothing here
    widens a threshold, cuts a Hard Edge or drops a sequence."""
    sizes = Counter(Counter(group_of.values()).values())
    members: defaultdict[str, set[str]] = defaultdict(set)
    for seq, group in group_of.items():
        members[group].add(seq)
    largest = max(members, key=lambda g: (len(members[g]), g)) if members else ""
    in_largest = positives[positives["cdr3_canon"].isin(members[largest])] if largest \
        else positives.iloc[:0]
    return {
        "count": len(members),
        "size_distribution": {str(size): int(n) for size, n in sorted(sizes.items())},
        "largest": {
            "atomic_group_id": largest,
            "size": len(members[largest]) if largest else 0,
            "share_of_sequences": round(len(members[largest]) / len(group_of), 4)
            if group_of else 0.0,
            "epitopes": sorted(set(in_largest["epitope_canon"])),
            "hla": sorted(set(in_largest["hla_canon"])),
        },
    }


# --- isolation_report (§8.2) --------------------------------------------------------------


def _isolation_report(positives: pd.DataFrame, donors: pd.DataFrame,
                      group_of: dict[str, str], ratios, k_cdr3: int, k_epitope: int) -> dict:
    """§8.2 isolation_report: nearest-neighbour distances under the enabled thresholds, the
    Atomic Group size distribution, and the largest component with what it holds.

    Oversized components are reported as they are. Nothing here widens a threshold, cuts a
    Hard Edge or drops a sequence; a corpus that cannot be split is for the user to
    reconfigure and rerun (§5.3).
    """
    cdr3 = {s: set(positives.loc[positives["split"] == s, "cdr3_canon"])
               | set(donors.loc[donors["split"] == s, "cdr3_canon"]) for s in SPLITS}
    epitope = {s: set(positives.loc[positives["split"] == s, "epitope_canon"]) for s in SPLITS}
    return {
        "thresholds": {"cdr3_min_allowed_distance": k_cdr3,
                       "epitope_min_allowed_distance": k_epitope},
        "hard_edges": ["same canonical CDR3beta", f"CDR3beta Levenshtein < {k_cdr3}"],
        # §5.3: donor, sample and study ids are preserved by Stage 1 and reported, but V1
        # does not make them global Hard Edges; a stricter policy must be declared and its
        # data loss assessed by the user. V1's input contract declares no donor/sample/study
        # field, so there is no such id to key on here: whatever a source wrote is kept
        # verbatim in the Evidence Record's `source_*` columns (§3.2) and counted there,
        # and this flag records that none of it constrains the partition.
        "source_ids_as_hard_edges": False,
        "source_ids_preserved_in": "evidence.source_* (Stage 1, §3.2)",
        "nearest_cross_split_distance": {
            "cdr3": _distance_histogram(cdr3, k_cdr3, CDR3_ISOLATED_PAIRS),
            "epitope": _distance_histogram(epitope, k_epitope, EPITOPE_ISOLATED_PAIRS),
        },
        "atomic_groups": _atomic_group_summary(positives, group_of),
        # §5.1: pMHC overlap between Internal and Training is allowed and reported apart.
        "internal_pmhc_shared_with_training": sorted(
            set(zip(positives.loc[positives["split"] == "internal_test", "epitope_canon"],
                    positives.loc[positives["split"] == "internal_test", "hla_canon"]))
            & set(zip(positives.loc[positives["split"] == "train", "epitope_canon"],
                      positives.loc[positives["split"] == "train", "hla_canon"]))
        ),
        "split_sizes": {s: {"positives": int((positives["split"] == s).sum()),
                            "donors": int((donors["split"] == s).sum()),
                            "distinct_epitopes": len(epitope[s])} for s in SPLITS},
        # §0 / §5.3 [H]: `target_ratios` is a [P] preference, so what it actually achieved
        # has to be disclosed quantitatively rather than assumed (Rev 1.5).
        "ratios": _ratios(positives, ratios),
    }


def _ratios(positives: pd.DataFrame, ratios) -> dict:
    """The [P] target share of each split beside the share actually achieved (§8.2)."""
    share = ratios.train + ratios.internal_test + ratios.external_test
    total = len(positives)
    return {
        "target": {s: round(getattr(ratios, s) / share, 4) for s in SPLITS},
        "achieved": {s: round(int((positives["split"] == s).sum()) / total, 4) if total else 0.0
                     for s in SPLITS},
    }


def _distance_histogram(by_split: dict[str, set[str]], k: int,
                        constrained: tuple[tuple[str, str], ...]) -> dict:
    """How many cross-split sequence pairs sit at each distance the threshold speaks about.

    Only the split pairs the isolation constraint actually covers are examined: Internal's
    epitopes are *required* to appear in Training (§5.1), so that overlap is the design and
    not a violation, while every CDR3beta pairing is under the constraint.

    Distances 0..k-1 are what the threshold forbids and must be empty; distance k is the
    closest legal pair, which is the informative end of the distribution. Computing it only
    out to k keeps the report exact without claiming anything about pairs further apart.
    """
    histogram: Counter = Counter()
    pairs_by_distance: defaultdict[int, list] = defaultdict(list)
    for left, right in constrained:
        for a, b in cross_pairs(by_split[left], by_split[right], k + 1):
            d = distance(a, b)
            histogram[d] += 1
            if d < k:
                pairs_by_distance[d].append({"splits": [left, right], "pair": [a, b]})
    return {
        "counted_up_to": k,
        "constrained_split_pairs": [list(pair) for pair in constrained],
        "pairs_at_distance": {str(d): int(n) for d, n in sorted(histogram.items())},
        "violating_pairs": [p for d in sorted(pairs_by_distance) for p in pairs_by_distance[d]],
        # The window is exact but bounded, so say outright when the nearest cross-split pair
        # lies beyond it rather than leaving an empty histogram to be read as "no neighbours".
        "nearest_pair_distance": min(histogram) if histogram else None,
        "beyond_window": not histogram,
    }
