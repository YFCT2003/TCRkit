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

from tcrkit.config import Config
from tcrkit.curation import Curation
from tcrkit.distance import cross_pairs, distance, neighbor_pairs
from tcrkit.exposure import exposed_candidates
from tcrkit.identity import atomic_group_id
from tcrkit.pkb import Pkb

SPLITS = ("train", "internal_test", "external_test")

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
class Split:
    """The frozen Stage 2 product. Downstream stages read it and never rewrite it (§5.4.2)."""

    positives: pd.DataFrame   # one candidate positive sample per row, + split
    donors: pd.DataFrame      # one eligible donor CDR3beta per row, + split (donor-only too)
    groups: pd.DataFrame      # cdr3_canon -> atomic_group_id
    feasibility: dict         # §5.4.1 necessary conditions, §5.4.2 recomputation, search log
    isolation_report: dict    # §8.2 isolation_report content


def plan_split(cfg: Config, cur: Curation) -> Split:
    """Split the eligible positives and donors, or raise `Infeasible` (§5.1, §5.3, §5.4)."""
    positives, donors = _candidates(cur)
    k_cdr3 = cfg.isolation.cdr3.min_allowed_distance
    k_epitope = cfg.isolation.epitope.min_allowed_distance

    group_of = _atomic_groups(set(positives["cdr3_canon"]) | set(donors["cdr3_canon"]), k_cdr3)
    positives["atomic_group_id"] = positives["cdr3_canon"].map(group_of)
    donors["atomic_group_id"] = donors["cdr3_canon"].map(group_of)

    # The reference history is a fixed external constraint: it is never moved to make a
    # legal split possible (§5.3). The strict Reference-Unseen guarantee rests on
    # `verified_complete` Development Exposure alone, so that is the Reference Universe the
    # hard exclusion is read from; other sources are reported, not enforced (§4.8, §5.1).
    verified = cur.exposure_report["verified_complete_models"]
    blocked = {
        "cdr3": exposed_candidates(cur.exposure, "near_cdr3", models=verified),
        "epitope": exposed_candidates(cur.exposure, "near_epitope", models=verified),
    }

    units = _placement_units(positives, group_of, blocked, k_epitope)
    minimums = cfg.split.minimum_sizes
    conditions = _necessary_conditions(positives, donors, units, cur.pkb, minimums)
    falsified = [c for c in conditions if c["falsified"]]
    if falsified:
        raise Infeasible(PROVEN_INFEASIBLE, {
            "summary": "necessary condition(s) " + ", ".join(c["id"] for c in falsified)
                       + " of §5.4.1 are falsified",
            "falsified_conditions": falsified,
            "necessary_conditions": conditions,
            "guarantee": "proven: a hard constraint of §5.1/§5.3/§5.4.2 cannot be satisfied",
        })

    assignment, search = _search(cfg, positives, donors, units, cur.pkb, blocked,
                                 k_cdr3, k_epitope)
    if assignment is None:
        raise Infeasible(SEARCH_EXHAUSTED, {
            "summary": EXHAUSTED_DIAGNOSIS,
            "necessary_conditions": conditions,
            "guarantee": "not proven: the declared search found no legal split",
            **search,
        })

    positives["split"] = positives["atomic_group_id"].map(assignment)
    donors["split"] = donors["atomic_group_id"].map(assignment)
    feasibility = {
        "status": "feasible",
        "necessary_conditions": conditions,
        "negative_sampling_precheck": _precheck(positives, donors, cur.pkb),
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
        isolation_report=_isolation_report(positives, donors, group_of, k_cdr3, k_epitope),
    )


# --- candidates and Atomic Groups (§5.3) ------------------------------------------------


def _candidates(cur: Curation) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The eligible positive samples and donor receptors, in canonical order.

    A candidate positive sample is one canonical triplet, however many Evidence Records back
    it (§4.1.3); a donor is one canonical CDR3beta. Eligibility was decided and recorded by
    Stage 1 and is only read here (§4.6).

    Only the User Corpus supplies candidates. §3.1 [H] forbids reference model history from
    being mixed into this run's own records merely because it was provided: it is a fixed
    external constraint and a source of PKB relations (§4.5), and neither its positives nor
    its receptors are written into the datasets this run builds.
    """
    ev = cur.evidence[cur.evidence["role"] == "user_corpus"]
    positives = (
        ev.loc[ev["final_positive_eligible"],
               ["entity_id", "cdr3_canon", "epitope_canon", "hla_canon"]]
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
                     blocked: dict[str, set], k_epitope: int) -> dict[str, dict]:
    """Unit id -> the groups, epitopes and positive count that must share a side.

    Epitopes within `k_epitope` of each other cannot be on opposite sides of the Training /
    External boundary, and an Atomic Group holding two epitopes' positives ties those
    epitopes together as well. The closure is what the search assigns. `external_eligible`
    records whether the reference history already forbids this unit from External.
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

    cdr3_of_group: defaultdict[str, set[str]] = defaultdict(set)
    for seq, group in group_of.items():
        cdr3_of_group[group].add(seq)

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
        exposed_cdr3 = {seq for group in data["groups"] for seq in cdr3_of_group[group]
                        } & blocked["cdr3"]
        data["external_eligible"] = not exposed_epitopes and not exposed_cdr3
        data["external_blocked_by"] = {
            "epitope_exposed_in_reference_development": sorted(exposed_epitopes),
            "cdr3_exposed_in_reference_development": sorted(exposed_cdr3),
        }
    return units


# --- necessary conditions N1-N6 (§5.4.1) ------------------------------------------------


def _necessary_conditions(positives: pd.DataFrame, donors: pd.DataFrame,
                          units: dict[str, dict], pkb: Pkb,
                          minimums) -> list[dict]:
    """N1-N6 of §5.4.1, each decided on its own and each carrying locatable evidence.

    These are pruning before the search, not a post-mortem: a falsified one ends the run as
    `split_proven_infeasible` before any candidate is built. Only hard constraints may
    falsify a condition - `split.target_ratios` is a [P] preference and is never a size
    ceiling, so no condition below reads it. The sole hard size constraint is the lower
    bound in `split.minimum_sizes` (§5.4.1).

    Where a minimum is zero the corresponding split may legitimately stay empty, and an
    empty candidate set then violates no hard constraint; such a condition is reported as
    not falsified, because `split_proven_infeasible` may only rest on a hard constraint.
    """
    min_positives = minimums.min_positives_per_split
    min_epitopes = minimums.min_distinct_epitopes_per_split or 0

    external_epitopes = {e for unit in units.values() if unit["external_eligible"]
                         for e in unit["epitopes"]}
    # An Internal epitope must also appear in Training, so it needs positives in at least
    # two Atomic Groups: one group cannot be in both splits (§5.1, §5.3).
    groups_per_epitope = positives.groupby("epitope_canon")["atomic_group_id"].nunique()
    internal_epitopes = set(groups_per_epitope[groups_per_epitope >= 2].index)
    all_donors = set(donors["cdr3_canon"])

    conditions = [
        _condition(
            "N1", "External's candidate epitope set is empty or below "
                  "`min_distinct_epitopes_per_split`",
            falsified=bool(min_positives or min_epitopes)
            and (not external_epitopes or len(external_epitopes) < min_epitopes),
            evidence={"candidate_epitopes": sorted(external_epitopes),
                      "min_distinct_epitopes_per_split": min_epitopes,
                      "units_blocked_from_external": {
                          unit: data["external_blocked_by"]
                          for unit, data in sorted(units.items())
                          if not data["external_eligible"]}},
        ),
        _condition(
            "N2", "Internal's candidate epitope set is empty: no epitope of Training can "
                  "also appear in Internal",
            falsified=bool(min_positives) and not internal_epitopes,
            evidence={"candidate_epitopes": sorted(internal_epitopes),
                      "groups_per_epitope": {e: int(n) for e, n in
                                             sorted(groups_per_epitope.items())}},
        ),
        _condition(
            "N3", "fewer eligible positives than the sum of the splits' "
                  "`min_positives_per_split`",
            falsified=len(positives) < min_positives * len(SPLITS),
            evidence={"eligible_positive_samples": int(len(positives)),
                      "required": min_positives * len(SPLITS)},
        ),
    ]
    conditions.append(_n4(positives, units, internal_epitopes, min_positives, min_epitopes,
                          external_epitopes))
    conditions.append(_n5(positives, units, internal_epitopes, min_positives))
    conditions.append(_n6(positives, all_donors, pkb))
    return conditions


def _condition(ident: str, statement: str, falsified: bool, evidence: dict) -> dict:
    return {"id": ident, "statement": statement, "falsified": bool(falsified),
            "evidence": evidence}


def _external_capacity(units: dict[str, dict], without: set[str]) -> tuple[int, set[str]]:
    """An upper bound on what External can still hold without the named groups."""
    usable = [u for u in units.values()
              if u["external_eligible"] and not (u["groups"] & without)]
    return sum(u["positives"] for u in usable), {e for u in usable for e in u["epitopes"]}


def _internal_capacity(positives: pd.DataFrame, internal_epitopes: set[str],
                       without: set[str]) -> int:
    """An upper bound on what Internal can still hold without the named groups.

    Only positives whose epitope can be seen in Training at all are counted, and for each
    such epitope one group has to stay in Training; the smallest of them is the least that
    can be left behind, so deducting it keeps this an upper bound - which is what a
    necessary condition needs to stay sound.
    """
    rows = positives[positives["epitope_canon"].isin(internal_epitopes)
                     & ~positives["atomic_group_id"].isin(without)]
    capacity = 0
    for _epitope, group in rows.groupby("epitope_canon"):
        per_group = group.groupby("atomic_group_id").size()
        if len(per_group) < 2:
            continue  # its only remaining group must stay in Training
        capacity += int(per_group.sum() - per_group.min())
    return capacity


def _n4(positives: pd.DataFrame, units: dict[str, dict], internal_epitopes: set[str],
        min_positives: int, min_epitopes: int, external_epitopes: set[str]) -> dict:
    """N4: one Atomic Group demanded by two mutually exclusive split conditions.

    A group whose removal puts both External and Internal below their minimums is required
    by both; its epitopes would have to be unseen (External) and seen in Training (Internal)
    at once, which no assignment satisfies (§5.1, §5.3).
    """
    demanded = []
    if min_positives or min_epitopes:
        for group in sorted(set(positives["atomic_group_id"])):
            without = {group}
            ext_positives, ext_epitopes = _external_capacity(units, without)
            short_external = (ext_positives < min_positives
                              or len(ext_epitopes) < min_epitopes)
            short_internal = _internal_capacity(positives, internal_epitopes, without) \
                < min_positives
            if short_external and short_internal:
                demanded.append({
                    "atomic_group_id": group,
                    "epitopes": sorted(set(positives.loc[positives["atomic_group_id"] == group,
                                                        "epitope_canon"])),
                    "external_positives_without_it": ext_positives,
                    "external_epitopes_without_it": sorted(ext_epitopes),
                    "internal_positives_without_it":
                        _internal_capacity(positives, internal_epitopes, without),
                })
    return _condition(
        "N4", "an Atomic Group is required by both External (epitope unseen) and Internal "
              "(epitope seen in Training), which are mutually exclusive",
        falsified=bool(demanded),
        evidence={"groups_demanded_by_both": demanded,
                  "min_positives_per_split": min_positives,
                  "external_candidate_epitopes": sorted(external_epitopes)},
    )


def _n5(positives: pd.DataFrame, units: dict[str, dict], internal_epitopes: set[str],
        min_positives: int) -> dict:
    """N5: a group forced wholly into one split leaves the others below their minimums.

    A group the reference history bars from External, and whose epitopes appear in no other
    group - so it cannot be Internal either, which needs its epitope in Training as well -
    is forced into Training. If the positives left over cannot fill the other two splits,
    no assignment exists (§5.3, `minimum_sizes`).
    """
    forced = []
    if min_positives:
        blocked_groups = {g for u in units.values() if not u["external_eligible"]
                          for g in u["groups"]}
        for group in sorted(blocked_groups):
            epitopes = set(positives.loc[positives["atomic_group_id"] == group,
                                         "epitope_canon"])
            if epitopes & internal_epitopes:
                continue  # it could still serve Internal; nothing forces it to Training
            without = {group}
            ext_positives, _ = _external_capacity(units, without)
            int_positives = _internal_capacity(positives, internal_epitopes, without)
            if ext_positives < min_positives or int_positives < min_positives:
                forced.append({
                    "atomic_group_id": group,
                    "forced_into": "train",
                    "epitopes": sorted(epitopes),
                    "external_positives_without_it": ext_positives,
                    "internal_positives_without_it": int_positives,
                    "min_positives_per_split": min_positives,
                })
    return _condition(
        "N5", "an Atomic Group must belong to one split as a whole, and the remaining "
              "candidates cannot satisfy the other splits' `min_positives_per_split`",
        falsified=bool(forced),
        evidence={"forced_groups": forced},
    )


def _n6(positives: pd.DataFrame, all_donors: set[str], pkb: Pkb) -> dict:
    """N6: an epitope with no legal donor at all, in any split (§5.4.2, §6.4 L3)."""
    empty = []
    for epitope in sorted(set(positives["epitope_canon"])):
        legal = all_donors - pkb.binders_of(epitope)
        if not legal:
            empty.append({"epitope": epitope,
                          "eligible_donors": len(all_donors),
                          "known_binders_excluded": len(all_donors & pkb.binders_of(epitope))})
    return _condition(
        "N6", "an epitope whose legal donor set (`AllEligibleDonors \\ Binders(E)`) is "
              "empty: its positives can get no negative under any split",
        falsified=bool(empty),
        evidence={"epitopes_without_a_legal_donor": empty,
                  "eligible_donors": len(all_donors)},
    )


# --- the search (§5.4.1) -----------------------------------------------------------------


def _search(cfg: Config, positives: pd.DataFrame, donors: pd.DataFrame,
            units: dict[str, dict], pkb: Pkb, blocked: dict[str, set],
            k_cdr3: int, k_epitope: int) -> tuple[dict[str, str] | None, dict]:
    """Deterministic greedy construction with a bounded number of restarts (§5.4.1, §9).

    Every attempt passes the same validation gate, so a restart can only change which legal
    split is committed - never whether a constraint holds. Attempt 0 is the canonical order;
    later attempts permute the order eligible units are offered in, by a `split_seed`
    sub-seed, which is a [P] tie-break. Identical assignments are not retried.
    """
    seed = _subseed(cfg.random.split_seed)
    seen: set[tuple] = set()
    tried = 0
    best = None
    for attempt in range(MAX_SPLIT_ATTEMPTS):
        assignment = _greedy(cfg, positives, donors, units, pkb, blocked, seed, attempt)
        signature = tuple(sorted(assignment.items()))
        if signature in seen:
            continue
        seen.add(signature)
        tried += 1
        violations = _violations(cfg, positives, donors, assignment, pkb,
                                 blocked, k_cdr3, k_epitope)
        if not violations:
            return assignment, {
                "attempts": tried,
                "scope": _scope(units),
                "stop_reason": "a legal split was found and validated",
            }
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
        "scope": _scope(units),
        "stop_reason": stop,
        "closest_attempt": best[1] if best else None,
    }


def _scope(units: dict[str, dict]) -> dict:
    """What the search was allowed to vary, so a reader can tell how wide it was (§5.4.1)."""
    return {
        "strategy": "deterministic greedy over placement units, with seeded restarts that "
                    "reorder eligible units only",
        "max_attempts": MAX_SPLIT_ATTEMPTS,
        "placement_units": len(units),
        "units_eligible_for_external": sum(1 for u in units.values()
                                           if u["external_eligible"]),
        "varied": ["which units are offered to External first",
                   "which groups are offered to Internal first"],
        "never_varied": ["isolation thresholds", "Atomic Group membership",
                         "eligibility decisions", "the reference history",
                         "the §5.4.2 precheck"],
    }


def _subseed(split_seed: int) -> str:
    """The Stage 2 sub-seed, derived from the configured root seed (§9)."""
    return hashlib.sha256(f"stage2:{split_seed}".encode("utf-8")).hexdigest()


def _order(keys: list[str], seed: str, attempt: int) -> list[str]:
    """Canonical order on attempt 0, a seeded permutation of it afterwards ([P] only)."""
    if attempt == 0:
        return sorted(keys)
    return sorted(keys, key=lambda key: hashlib.sha256(
        f"{seed}:{attempt}:{key}".encode("utf-8")).hexdigest())


def _greedy(cfg: Config, positives: pd.DataFrame, donors: pd.DataFrame,
            units: dict[str, dict], pkb: Pkb, blocked: dict[str, set],
            seed: str, attempt: int) -> dict[str, str]:
    """One candidate assignment: Atomic Group id -> split.

    External is filled first because it is the most constrained side, then Internal from the
    groups whose epitope still has a Training positive, then everything else is Training.
    Donor-only groups are placed last, where the §5.4.2 count needs them most. Minimum sizes
    come before the ratio target, which is a preference and never a ceiling (§5.3, §5.4.1).
    """
    minimums = cfg.split.minimum_sizes
    min_positives = minimums.min_positives_per_split
    min_epitopes = minimums.min_distinct_epitopes_per_split or 0
    ratios = cfg.split.target_ratios
    total = len(positives)
    share = ratios.train + ratios.internal_test + ratios.external_test

    def satisfied(count: int, epitopes: set, wanted: float) -> bool:
        """Whether this split may stop taking more. The hard minimums come first and the
        ratio target only afterwards: `target_ratios` is a [P] preference and is never a
        size ceiling, so it may not stop a split below a minimum (§5.3, §5.4.1)."""
        return count >= min_positives and len(epitopes) >= min_epitopes and count >= wanted

    assignment: dict[str, str] = {}
    external_positives, external_epitopes = 0, set()
    wanted_external = total * ratios.external_test / share
    for unit in _order([u for u, d in units.items() if d["external_eligible"]], seed, attempt):
        data = units[unit]
        if satisfied(external_positives, external_epitopes, wanted_external):
            break
        for group in sorted(data["groups"]):
            assignment[group] = "external_test"
        external_positives += data["positives"]
        external_epitopes |= data["epitopes"]

    # Everything not in External starts in Training; groups then move to Internal while
    # their epitope keeps a Training positive, which is what "seen" requires (§5.1).
    rest = [g for u in units.values() for g in u["groups"] if g not in assignment]
    for group in rest:
        assignment[group] = "train"
    in_train = positives[positives["atomic_group_id"].map(assignment).eq("train")]
    remaining = dict(in_train.groupby("epitope_canon")["atomic_group_id"].nunique())
    internal_positives, internal_epitopes = 0, set()
    wanted_internal = total * ratios.internal_test / share
    for group in _order(sorted(set(in_train["atomic_group_id"])), seed, attempt):
        rows = in_train[in_train["atomic_group_id"] == group]
        epitopes = set(rows["epitope_canon"])
        if any(remaining.get(e, 0) <= 1 for e in epitopes):
            continue  # moving it would leave its epitope unseen in Training
        if satisfied(internal_positives, internal_epitopes, wanted_internal):
            break
        assignment[group] = "internal_test"
        internal_positives += len(rows)
        internal_epitopes |= epitopes
        for epitope in epitopes:
            remaining[epitope] -= 1

    _allocate_donors(positives, donors, assignment, units, pkb, blocked["cdr3"],
                     seed, attempt)
    return assignment


def _allocate_donors(positives: pd.DataFrame, donors: pd.DataFrame, assignment: dict[str, str],
                     units: dict[str, dict], pkb: Pkb, blocked_cdr3: set,
                     seed: str, attempt: int) -> None:
    """Place the donor-only Atomic Groups where the §5.4.2 count still falls short.

    A donor sharing a group with a positive is already placed: the group is indivisible
    (§5.3). The groups left hold donors alone, so they are free, and each goes to the split
    whose shortfall is largest - with the reference history still barring External where it
    does (§5.1). Each donor ends up in exactly one split (§5.3).
    """
    # A donor-only group belongs to no placement unit (units are built from positives), so
    # its own exposure has to be read here: a receptor the verified reference developed on
    # may not be allocated to External either (§5.1 [H]).
    blocked_from_external = {g for u in units.values() if not u["external_eligible"]
                             for g in u["groups"]}
    blocked_from_external |= set(
        donors.loc[donors["cdr3_canon"].isin(blocked_cdr3), "atomic_group_id"])
    free = [g for g in donors["atomic_group_id"] if g not in assignment]
    for group in _order(sorted(set(free)), seed, attempt):
        members = set(donors.loc[donors["atomic_group_id"] == group, "cdr3_canon"])
        allowed = [s for s in SPLITS
                   if not (s == "external_test" and group in blocked_from_external)]
        # where this group closes the most of the §5.4.2 gap; a donor that is a known binder
        # of a split's epitopes closes nothing there, however short that split is (§6.4 L3)
        gain = {
            split: _shortfall(positives, donors, assignment, pkb, split, set())
            - _shortfall(positives, donors, assignment, pkb, split, members)
            for split in allowed
        }
        assignment[group] = max(allowed, key=lambda s: (gain[s], -SPLITS.index(s)))


def _shortfall(positives: pd.DataFrame, donors: pd.DataFrame, assignment: dict[str, str],
               pkb: Pkb, split: str, extra: set[str]) -> int:
    """How many donors this split would still lack under §5.4.2 if `extra` joined it."""
    pool = set(donors.loc[donors["atomic_group_id"].map(assignment).eq(split),
                          "cdr3_canon"]) | extra
    rows = positives[positives["atomic_group_id"].map(assignment).eq(split)]
    lack = 0
    for (epitope, _hla), group in rows.groupby(["epitope_canon", "hla_canon"]):
        lack += max(0, len(group) - len(pool - pkb.binders_of(epitope)))
    return lack


# --- validation of a candidate split (§5.1, §5.4.2) ---------------------------------------


def _violations(cfg: Config, positives: pd.DataFrame, donors: pd.DataFrame,
                assignment: dict[str, str], pkb: Pkb, blocked: dict[str, set],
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

    # §5.1, §4.8: External carries the strict Reference-Unseen constraint. Its receptors
    # include the donors allocated to it, whose CDR3beta also appear in External's rows.
    external_sequences = {"cdr3": cdr3["external_test"],
                          "epitope": epitopes["external_test"]}
    for kind, sequences in external_sequences.items():
        found = sorted(sequences & blocked[kind])
        if found:
            out.append({"constraint": f"external_{kind}_unseen_in_reference_development",
                        kind: found})

    # §5.3 priority 2 / §5.4.1: the configured minimum sizes are a hard lower bound.
    minimums = cfg.split.minimum_sizes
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
    for row in _precheck(pos, don, pkb)["per_pmhc"]:
        if not row["satisfied"]:
            out.append({"constraint": "negative_sampling_feasibility_5_4_2", **row,
                        "shortfall": row["k"] - row["legal_donors"]})
    return out


def _precheck(positives: pd.DataFrame, donors: pd.DataFrame, pkb: Pkb) -> dict:
    """The §5.4.2 criterion `|D_S \\ Binders(E_p)| >= k_{S,p}`, per split and pMHC.

    Exact and sufficient for a *given* split and donor allocation - it says nothing about
    the global search of §5.4.1 (§5.4.2, §6.5.1).
    """
    rows = []
    for split in SPLITS:
        pool = set(donors.loc[donors["split"] == split, "cdr3_canon"])
        in_split = positives[positives["split"] == split]
        for (epitope, hla), group in in_split.groupby(["epitope_canon", "hla_canon"]):
            legal = pool - pkb.binders_of(epitope)
            rows.append({"split": split, "epitope": epitope, "hla": hla,
                         "k": int(len(group)), "donor_pool": len(pool),
                         "legal_donors": len(legal), "satisfied": len(legal) >= len(group)})
    rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["epitope"], r["hla"]))
    return {"criterion": "|D_S \\ Binders(E_p)| >= k_{S,p}",
            "satisfied": all(r["satisfied"] for r in rows),
            "per_pmhc": rows}


# --- isolation_report (§8.2) --------------------------------------------------------------


def _isolation_report(positives: pd.DataFrame, donors: pd.DataFrame,
                      group_of: dict[str, str], k_cdr3: int, k_epitope: int) -> dict:
    """§8.2 isolation_report: nearest-neighbour distances under the enabled thresholds, the
    Atomic Group size distribution, and the largest component with what it holds.

    Oversized components are reported as they are. Nothing here widens a threshold, cuts a
    Hard Edge or drops a sequence; a corpus that cannot be split is for the user to
    reconfigure and rerun (§5.3).
    """
    sizes = Counter(Counter(group_of.values()).values())
    members: defaultdict[str, set[str]] = defaultdict(set)
    for seq, group in group_of.items():
        members[group].add(seq)
    largest = max(members, key=lambda g: (len(members[g]), g)) if members else ""
    in_largest = positives[positives["cdr3_canon"].isin(members[largest])] if largest \
        else positives.iloc[:0]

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
        "atomic_groups": {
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
        },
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
