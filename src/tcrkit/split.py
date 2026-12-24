"""Split positive examples and donors without separating similar receptors.

Each connected component of receptor neighbours stays together. A reference
hit confines its entire component to training. External epitopes must be
absent from both training and the references, so all groups linked by a
shared epitope have to agree on whether to enter the external set. Internal
epitopes must retain at least one group in training.

Ratio targets guide a bounded search. Each attempt is checked for isolation
and enough legal donors per target. Exhaustion is not proof of infeasibility.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass

import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from tcrkit import defaults
from tcrkit.distance import cross_pairs, neighbor_pairs
from tcrkit.identity import atomic_group_id
from tcrkit.reference import Binders, ReferenceIndex

SPLITS = defaults.SPLITS

MAX_SPLIT_ATTEMPTS = 64

CDR3_ISOLATED_PAIRS = (("train", "internal_test"), ("train", "external_test"),
                       ("internal_test", "external_test"))
PROVEN_INFEASIBLE = "split_proven_infeasible"
SEARCH_EXHAUSTED = "split_search_exhausted"

# A search limit cannot establish that a split is impossible.
EXHAUSTED_DIAGNOSIS = (
    "No legal split was found within the search limit. This is "
    "not a result about whether a legal split exists."
)


class Infeasible(Exception):
    """A constraint failed or the bounded search ran out of candidates."""

    def __init__(self, code: str, evidence: dict):
        super().__init__(f"{code}: {evidence.get('summary', '')}".strip())
        self.code = code
        self.evidence = evidence


@dataclass(frozen=True)
class _Structure:
    """Group sizes and placement constraints shared by all search attempts."""

    units: dict[str, dict]                      # placement unit id -> groups, epitopes, size
    exposed_groups: set[str]                    # Atomic Groups confined to Training
    internal_epitopes: set[str]                 # epitopes that can appear in Internal at all
    by_epitope: dict[str, dict[str, int]]       # epitope -> Atomic Group -> positive count
    group_positives: dict[str, int]             # Atomic Group -> positive count


@dataclass(frozen=True)
class Split:
    """The checked placement of user positives and donors."""

    positives: pd.DataFrame   # one candidate positive sample per row, + split
    donors: pd.DataFrame      # one eligible donor CDR3beta per row, + split (donor-only too)
    groups: pd.DataFrame      # cdr3_canon -> atomic_group_id
    feasibility: dict         # necessary conditions, donor counts and search diagnostics


def plan_csv_split(cleaned: pd.DataFrame, reference: ReferenceIndex) -> Split:
    """Split user positives and donors under the V1 CSV defaults."""
    positives, donors = _candidates(cleaned)
    k_cdr3, k_epitope = defaults.MIN_CDR3_DISTANCE, defaults.MIN_EPITOPE_DISTANCE
    blocked = reference.blocked_candidates(
        set(positives["cdr3_canon"]) | set(donors["cdr3_canon"]),
        set(positives["epitope_canon"]), k_cdr3, k_epitope,
    )
    binders = reference.binders
    seed = defaults.SEED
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
        units=_placement_units(positives, blocked, exposed_groups, k_epitope),
        exposed_groups=exposed_groups,
        internal_epitopes=_internal_epitopes(by_epitope, exposed_groups),
        by_epitope=by_epitope,
        group_positives=group_positives,
    )
    conditions = _necessary_conditions(positives, donors, binders, structure)
    # Separate a failed necessary condition from an exhausted search.
    falsified = [c for c in conditions if c["falsified"]]
    if falsified:
        raise Infeasible(PROVEN_INFEASIBLE, {
            "summary": "Failed necessary conditions: " + ", ".join(c["id"] for c in falsified),
            "falsified_conditions": falsified,
            "necessary_conditions": conditions,
            "guarantee": "proven: a required split constraint cannot be satisfied",
            **_diagnostics(positives, donors, group_of, structure),
        })

    assignment, search = _search(seed, positives, donors, binders, blocked, structure,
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
        "guarantee": "a legal split was found and validated",
    }
    return Split(
        positives=positives,
        donors=donors,
        groups=pd.DataFrame({"cdr3_canon": sorted(group_of), "atomic_group_id":
                             [group_of[c] for c in sorted(group_of)]}),
        feasibility=feasibility,
    )


# candidates and Atomic Groups


def _candidates(ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return unique eligible user triplets and donor receptors in canonical order.

    References supply constraints and known positive pairs only.
    """
    positives = (
        ev.loc[ev["final_positive_eligible"],
               ["entity_id", "cdr3_canon", "epitope_canon", "hla_two_field"]]
        .rename(columns={"hla_two_field": "hla_canon"})
        .drop_duplicates("entity_id")
        .sort_values(["cdr3_canon", "epitope_canon", "hla_canon", "entity_id"], kind="stable")
        .reset_index(drop=True)
    )
    eligible_donors = ev.loc[ev["as_donor_eligible"], "cdr3_canon"]
    donors = pd.DataFrame({"cdr3_canon": sorted(set(eligible_donors) - {""})})
    donors["donor_only"] = ~donors["cdr3_canon"].isin(set(positives["cdr3_canon"]))
    return positives, donors


def _atomic_groups(sequences: set[str], k: int) -> dict[str, str]:
    """Map receptors to connected components, including donor-only sequences.

    Each distinct receptor is one node. Edges join sequences closer than
    the threshold, so even a chain of neighbours stays in one split.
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


def _placement_units(positives: pd.DataFrame,
                     blocked: dict[str, set], exposed_groups: set[str],
                     k_epitope: int) -> dict[str, dict]:
    """Unit id -> the groups, epitopes and positive count that must share a side.

    Epitopes within `k_epitope` of each other cannot be on opposite sides of the Training /
    External boundary, and an Atomic Group holding two epitopes' positives ties those
    epitopes together as well. The closure is what the search assigns. `external_eligible`
    records whether the reference history already forbids this unit from External - on either
    axis, since External is strict about both the receptor and the peptide.
    """
    epitopes = sorted(set(positives["epitope_canon"]))
    blocks = _components(epitopes, neighbor_pairs(epitopes, k_epitope))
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
    for epitope, count in positives["epitope_canon"].value_counts().items():
        data = units[unit_of_block[blocks[epitope]]]
        data["epitopes"].add(epitope)
        data["positives"] += int(count)
    for data in units.values():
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
    """An internal epitope needs one training group and one movable group.

    A group confined to training by a reference hit still provides an anchor.
    """
    return {epitope for epitope, groups in by_epitope.items()
            if len(groups) >= 2 and set(groups) - exposed_groups}


# Necessary conditions for nonempty splits and legal negative donors


def _necessary_conditions(positives: pd.DataFrame, donors: pd.DataFrame, binders: Binders,
                          structure: _Structure) -> list[dict]:
    """Impossibility proofs for the fixed one-positive minimum.

    External takes whole units. With only one eligible unit, removing it must
    leave an internal epitope with a training anchor. Units partition epitopes,
    so removing one cannot affect another unit's anchors. Reference-confined
    groups still provide training anchors.
    """
    eligible = [u for u in structure.units.values() if u["external_eligible"]]
    external = set().union(*(u["epitopes"] for u in eligible))
    internal = structure.internal_epitopes
    required = len(SPLITS) * defaults.MIN_POSITIVES_PER_SPLIT
    return [
        _condition("N1", "no eligible external epitope", not external, {
            "candidate_epitopes": sorted(external),
            "units_blocked_from_external": {
                unit: data["external_blocked_by"] for unit, data in structure.units.items()
                if not data["external_eligible"]},
        }),
        _condition("N2", "no internal epitope with a training anchor", not internal, {
            "candidate_epitopes": sorted(internal),
            "groups_per_epitope": {e: len(groups) for e, groups in structure.by_epitope.items()},
        }),
        _condition("N3", "too few positives", len(positives) < required,
                   {"eligible_positive_samples": len(positives), "required": required}),
        _condition("N4", "external would take all internal epitopes",
                   len(eligible) == 1 and bool(internal) and internal <= external,
                   {"shared_epitopes": sorted(internal & external)}),
        _n6(positives, set(donors["cdr3_canon"]), binders),
    ]


def _condition(ident: str, statement: str, falsified: bool, evidence: dict) -> dict:
    return {"id": ident, "statement": statement, "falsified": bool(falsified),
            "evidence": evidence}


def _by_epitope(positives: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Count positives per epitope and receptor group."""
    counts = positives.groupby(["epitope_canon", "atomic_group_id"]).size()
    found: defaultdict[str, dict[str, int]] = defaultdict(dict)
    for (epitope, group), n in counts.items():
        found[epitope][group] = int(n)
    return dict(found)


def _n6(positives: pd.DataFrame, all_donors: set[str], binders: Binders) -> dict:
    """Check whether any epitope lacks a legal donor even across the full pool."""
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


# the search


def _search(split_seed: int, positives: pd.DataFrame,
            donors: pd.DataFrame, binders: Binders, blocked: dict[str, set], structure: _Structure,
            k_cdr3: int, k_epitope: int) -> tuple[dict[str, str] | None, dict]:
    """Deterministic greedy construction with a bounded number of restarts.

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
        assignment = _greedy(positives, donors, binders, structure, seed, attempt,
                             retry if attempt % 2 else {})
        signature = tuple(sorted(assignment.items()))
        if signature in seen:
            continue
        seen.add(signature)
        tried += 1
        violations = _violations(positives, donors, assignment, binders,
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
    # this algorithm's own supply of candidates.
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
    """What the search was allowed to vary, so a reader can tell how wide it was."""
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
                         "the within-split donor count check"],
        # A target ratio never overrides a hard constraint.
        "guards": ["a unit whose placement would leave Training or Internal unable to meet a "
                   "hard minimum is skipped, not taken",
                   "all candidates must satisfy the same within-split donor checks"],
    }


def _subseed(split_seed: int) -> str:
    """Derive a reproducible seed for split search, independent of sampling."""
    return hashlib.sha256(f"stage2:{split_seed}".encode("utf-8")).hexdigest()


def _rank(keys: list[str], seed: str, attempt: int) -> dict[str, int]:
    """Use canonical order first, then seeded permutations under the same constraints."""
    if attempt == 0:
        order = sorted(keys)
    else:
        order = sorted(keys, key=lambda key: hashlib.sha256(
            f"{seed}:{attempt}:{key}".encode("utf-8")).hexdigest())
    return {key: i for i, key in enumerate(order)}


def _choose(options: dict[str, int], count: int, wanted: float, min_positives: int,
            rank: dict[str, int], contested: set[str] = frozenset()) -> str | None:
    """The next candidate this split should take, or None when it should stop filling.

    Fill to the minimums first, then stop when adding a unit cannot improve the
    target size. On a donor retry, min_positives here can include an additional
    search preference. The feasibility checks still use the original minimums.

    When two placements tie, reserve the group that both tests could use
    for the internal test.
    """
    if not options:
        return None

    def key(item: tuple[str, int]) -> tuple:
        name, size = item
        shortfall = max(0, min_positives - count - size)
        return (shortfall, abs(count + size - wanted), name in contested, rank[name])

    name, size = min(options.items(), key=key)
    met = count >= min_positives
    if met and abs(count + size - wanted) >= abs(count - wanted):
        return None
    return name


def _greedy(positives: pd.DataFrame, donors: pd.DataFrame, binders: Binders,
            structure: _Structure, seed: str, attempt: int, retry: dict[str, int]) -> dict[str, str]:
    """Assign receptor groups to splits, starting with the most constrained test.

    Choose external units first. Internal groups must keep a training
    example for each epitope. Allocate donor-only groups last to cover
    shortages. Minimum sizes take precedence over the ratio target.
    """
    min_positives = defaults.MIN_POSITIVES_PER_SPLIT
    ratios = defaults.TARGET_RATIOS
    total = len(positives)
    share = sum(ratios.values())

    units, exposed_groups = structure.units, structure.exposed_groups
    assignment: dict[str, str] = {}

    # --- External -------------------------------------------------------------------
    eligible = {u: d for u, d in units.items() if d["external_eligible"]}
    # a unit holding an epitope Internal could use is contested: on an exact tie it is left
    # to Internal, which loses these candidates when they go to External.
    contested = {u for u, d in eligible.items()
                 if d["epitopes"] & structure.internal_epitopes}
    rank = _rank(list(eligible), seed, attempt)
    # A shortage in train calls for reserving more positives there, while
    # still aiming for the original test shares wherever there is room.
    reserve = retry.get("train", min_positives)
    wanted = total * ratios["external_test"] / share
    fill = retry.get("external_test", min_positives)
    chosen: set[str] = set()                     # the units going to External
    taken: set[str] = set()                      # and the Atomic Groups they hold
    count, epitopes = 0, set()
    while True:
        # Keep enough groups for train and for an internal set anchored in train.
        options = {
            unit: data["positives"]
            for unit, data in eligible.items()
            if unit not in chosen
            and total - count - data["positives"] >= reserve + min_positives
            and structure.internal_epitopes - epitopes - data["epitopes"]
        }
        pick = _choose(options, count, wanted, fill, rank, contested)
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
    # their epitope keeps a Training positive, which is what "seen" requires.
    for group in (g for u in units.values() for g in u["groups"] if g not in assignment):
        assignment[group] = "train"
    in_train = positives[positives["atomic_group_id"].map(assignment).eq("train")]
    sizes = dict(in_train.groupby("atomic_group_id").size())
    epitopes_of = {g: set(rows["epitope_canon"])
                   for g, rows in in_train.groupby("atomic_group_id")}
    remaining = dict(in_train.groupby("epitope_canon")["atomic_group_id"].nunique())
    rank = _rank(list(sizes), seed, attempt)
    wanted = total * ratios["internal_test"] / share
    fill = retry.get("internal_test", min_positives)
    # Equal-size groups differ only by rank. Once a group would remove
    # the last training anchor it can never become eligible later.
    buckets = defaultdict(list)
    for group in sorted(sizes, key=rank.get, reverse=True):
        if group not in exposed_groups:
            buckets[sizes[group]].append(group)
    count = 0
    while True:
        options = {}
        for size, groups in buckets.items():
            if len(in_train) - count - size < reserve:
                continue
            while groups and any(remaining[e] <= 1 for e in epitopes_of[groups[-1]]):
                groups.pop()
            if groups:
                options[groups[-1]] = size
        pick = _choose(options, count, wanted, fill, rank)
        if pick is None:
            break
        assignment[pick] = "internal_test"
        buckets[sizes[pick]].pop()
        count += sizes[pick]
        for epitope in epitopes_of[pick]:
            remaining[epitope] -= 1

    _allocate_donors(positives, donors, assignment, exposed_groups, binders, seed, attempt)
    return assignment


def _allocate_donors(positives: pd.DataFrame, donors: pd.DataFrame, assignment: dict[str, str],
                     exposed_groups: set[str], binders: Binders, seed: str, attempt: int) -> None:
    """Place each donor-only group where it covers the largest shortage.

    Donors grouped with positives already have a split. A remaining group
    with any reference hit must also stay in training.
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
        # A known binder cannot reduce the shortage for its own epitope.
        gain = {split: gap[split].closed_by(members) for split in allowed}
        pick = max(allowed, key=lambda s: (gain[s], -SPLITS.index(s)))
        assignment[group] = pick
        gap[pick].add(members)


@dataclass
class _DonorGap:
    """Track unmet demand for distinct donors per peptide and HLA.

    Adding donor-only groups grows the pool without changing demand.
    Maintain the known-binder overlap incrementally, then recompute
    these counts independently in _precheck before accepting the split.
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
    """Compute current donor demand and known-binder counts for one split."""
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


# validation of a candidate split


def _violations(positives: pd.DataFrame, donors: pd.DataFrame,
                assignment: dict[str, str], binders: Binders, blocked: dict[str, set],
                k_cdr3: int, k_epitope: int) -> list[dict]:
    """Recheck isolation and donor availability directly from a proposed assignment."""
    pos = positives.assign(split=positives["atomic_group_id"].map(assignment))
    don = donors.assign(split=donors["atomic_group_id"].map(assignment))
    by_split = {s: pos[pos["split"] == s] for s in SPLITS}
    epitopes = {s: set(by_split[s]["epitope_canon"]) for s in SPLITS}
    out = []

    # No Atomic Group may straddle two splits, donor-only receptors included.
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

    # Internal's epitopes must appear exactly in Training.
    unseen = sorted(epitopes["internal_test"] - epitopes["train"])
    if unseen:
        out.append({"constraint": "internal_epitope_seen_in_training", "epitopes": unseen})

    # External's epitopes must be isolated from Training's, exactly and by neighbour.
    near = cross_pairs(epitopes["external_test"], epitopes["train"], k_epitope)
    if near:
        out.append({"constraint": "external_epitope_isolated_from_training",
                    "min_allowed_distance": k_epitope, "pairs": sorted(near)})

    # Check every pair of splits, including unused donor receptors.
    cdr3 = {s: set(by_split[s]["cdr3_canon"]) | set(don.loc[don["split"] == s, "cdr3_canon"])
            for s in SPLITS}
    for left, right in CDR3_ISOLATED_PAIRS:
        pairs = cross_pairs(cdr3[left], cdr3[right], k_cdr3)
        if pairs:
            out.append({"constraint": "cdr3_isolated_between_splits", "splits": [left, right],
                        "min_allowed_distance": k_cdr3, "pairs": sorted(pairs)})

    # Exact triplet and TCR-epitope are forbidden against Training in both.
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

    # Both tests exclude reference receptors and their neighbours.
    # Only the external test excludes reference epitopes.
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

    # A ratio target cannot justify an empty split.
    for split in SPLITS:
        missing = defaults.MIN_POSITIVES_PER_SPLIT - len(by_split[split])
        if missing > 0:
            out.append({"constraint": "min_positives_per_split", "split": split,
                        "have": int(len(by_split[split])),
                        "required": defaults.MIN_POSITIVES_PER_SPLIT, "shortfall": int(missing)})

    # Each positive needs a distinct legal donor within its peptide and HLA.
    for row in _precheck(pos, don, binders)["per_pmhc"]:
        if not row["satisfied"]:
            out.append({"constraint": "negative_sampling_feasibility", **row,
                        "shortfall": row["k"] - row["legal_donors"]})
    return out


def _precheck(positives: pd.DataFrame, donors: pd.DataFrame, binders: Binders) -> dict:
    """Compare target counts with available donors after known-binder exclusion.

    This criterion is sufficient for a fixed allocation because different
    targets may reuse donors. It cannot decide whether another split exists.
    """
    rows = []
    for split in SPLITS:
        pool = set(donors.loc[donors["split"] == split, "cdr3_canon"])
        in_split = positives[positives["split"] == split]
        for (epitope, hla), group in in_split.groupby(["epitope_canon", "hla_canon"]):
            legal = len(pool) - len(pool & binders[epitope])
            rows.append({"split": split, "epitope": epitope, "hla": hla,
                         "k": int(len(group)), "donor_pool": len(pool),
                         "legal_donors": legal, "satisfied": legal >= len(group)})
    rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["epitope"], r["hla"]))
    return {"criterion": "|D_S \\ Binders(E_p)| >= k_{S,p}",
            "satisfied": all(r["satisfied"] for r in rows),
            "per_pmhc": rows}


# diagnostics for an infeasible run


def _diagnostics(positives: pd.DataFrame, donors: pd.DataFrame, group_of: dict[str, str],
                 structure: _Structure) -> dict:
    """Explain which groups and placement constraints limited the search."""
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
        # Any reference hit confines the whole receptor group to training.
        "atomic_groups_confined_to_training": sorted(structure.exposed_groups),
        "eligible_positive_samples": int(len(positives)),
        "eligible_donors": int(len(donors)),
    }


def _atomic_group_summary(positives: pd.DataFrame, group_of: dict[str, str]) -> dict:
    """Summarize group sizes and the targets in the largest component."""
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
