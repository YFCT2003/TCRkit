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
from itertools import combinations

import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from tcrkit import defaults
from tcrkit.defaults import SPLITS
from tcrkit.distance import cross_pairs, neighbor_pairs
from tcrkit.identity import atomic_group_id
from tcrkit.reference import Binders, ReferenceIndex

MAX_SPLIT_ATTEMPTS = 64


class Infeasible(Exception):
    """A required condition failed or the bounded search found no split."""


class SearchExhausted(Infeasible):
    """The search limit does not prove infeasibility."""

    def __init__(self, attempts: int, violations: list[dict]):
        self.attempts = attempts
        message = (f"No legal split found within the search limit ({attempts} distinct "
                   "assignments checked). A valid split may still exist.")
        for v in violations:
            if "legal_donors" in v:
                noun = "donor" if v["k"] == 1 else "donors"
                message += (f" Closest attempt: {v['split']} {v['epitope']} {v['hla']} "
                            f"needs {v['k']} negative {noun}, found {v['legal_donors']}.")
                break
        else:
            if violations:
                message += f" Closest attempt failed {violations[0]['constraint']}."
        super().__init__(message)


@dataclass(frozen=True)
class _Structure:
    """Group sizes and placement constraints shared by all search attempts."""

    units: dict[str, dict]                      # placement unit id -> groups, epitopes, size
    exposed_groups: set[str]                    # Atomic Groups confined to Training
    internal_epitopes: set[str]                 # epitopes that can appear in Internal at all
    group_positives: dict[str, int]             # Atomic Group -> positive count


@dataclass(frozen=True)
class Split:
    """The checked placement of user positives and donors."""

    positives: pd.DataFrame   # one candidate positive sample per row, + split
    donors: pd.DataFrame      # one eligible donor CDR3beta per row, + split (donor-only too)


def plan_csv_split(cleaned: pd.DataFrame, reference: ReferenceIndex) -> Split:
    """Split user positives and donors under the V1 CSV defaults."""
    positives, donors = _candidates(cleaned)
    receptors = set(positives["cdr3_canon"]) | set(donors["cdr3_canon"])
    blocked = reference.blocked_candidates(receptors, set(positives["epitope_canon"]))
    group_of = _atomic_groups(receptors)
    positives["atomic_group_id"] = positives["cdr3_canon"].map(group_of)
    donors["atomic_group_id"] = donors["cdr3_canon"].map(group_of)

    # Any reference hit confines the entire connected component to train, even
    # when the only matching member is eligible solely as a negative donor.
    exposed_groups = {group_of[seq] for seq in blocked["cdr3"] if seq in group_of}

    structure = _Structure(
        units=_placement_units(positives, blocked["epitope"], exposed_groups),
        exposed_groups=exposed_groups,
        internal_epitopes=_internal_epitopes(positives, exposed_groups),
        group_positives=positives["atomic_group_id"].value_counts().to_dict(),
    )
    _check_requirements(positives, donors, reference.binders, structure)
    assignment = _search(positives, donors, reference.binders, blocked, structure)
    positives["split"] = positives["atomic_group_id"].map(assignment)
    donors["split"] = donors["atomic_group_id"].map(assignment)
    return Split(positives, donors)


def _candidates(ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return unique eligible user triplets and donor receptors in canonical order.

    References supply constraints and known positive pairs only.
    """
    positives = (
        ev.loc[ev["final_positive_eligible"],
               ["entity_id", "cdr3_canon", "epitope_canon", "hla_two_field"]]
        .rename(columns={"hla_two_field": "hla_canon"})
        .sort_values(["cdr3_canon", "epitope_canon", "hla_canon", "entity_id"], kind="stable")
        .reset_index(drop=True)
    )
    eligible_donors = ev.loc[ev["as_donor_eligible"], "cdr3_canon"]
    donors = pd.DataFrame({"cdr3_canon": sorted(set(eligible_donors) - {""})})
    return positives, donors


def _atomic_groups(sequences: set[str]) -> dict[str, str]:
    """Map receptors to connected components, including donor-only sequences.

    Each distinct receptor is one node. Edges join sequences closer than
    the threshold, so even a chain of neighbours stays in one split.
    """
    nodes = sorted(sequences - {""})
    members: defaultdict[str, list[str]] = defaultdict(list)
    edges = neighbor_pairs(nodes, defaults.MIN_CDR3_DISTANCE)
    for seq, component in _components(nodes, edges).items():
        members[component].append(seq)
    result = {}
    for group in members.values():
        group_id = atomic_group_id(group)
        result.update(dict.fromkeys(group, group_id))
    return result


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
                     blocked_epitopes: set[str], exposed_groups: set[str]) -> dict[str, dict]:
    """Unit id -> the groups, epitopes and positive count that must share a side.

    Neighbouring epitopes cannot be on opposite sides of the Training /
    External boundary, and an Atomic Group holding two epitopes' positives ties those
    epitopes together as well. The closure is what the search assigns. `external_eligible`
    records whether the reference history already forbids this unit from External - on either
    axis, since External is strict about both the receptor and the peptide.
    """
    epitopes = sorted(set(positives["epitope_canon"]))
    blocks = _components(epitopes, neighbor_pairs(epitopes, defaults.MIN_EPITOPE_DISTANCE))
    # one group may hold positives of several epitopes: link those epitopes' blocks
    group_blocks: defaultdict[str, set[str]] = defaultdict(set)
    for group, epitope in zip(positives["atomic_group_id"], positives["epitope_canon"]):
        group_blocks[group].add(blocks[epitope])
    linked = {(a, b) for found in group_blocks.values()
              for a, b in zip(sorted(found), sorted(found)[1:])}
    unit_of_block = _components(sorted(set(blocks.values())), linked)

    units: dict[str, dict] = {}
    for group, found in sorted(group_blocks.items()):
        unit = unit_of_block[min(found)]
        units.setdefault(unit, {"groups": set(), "epitopes": set(), "positives": 0})
        units[unit]["groups"].add(group)
    for epitope, count in positives["epitope_canon"].value_counts().items():
        data = units[unit_of_block[blocks[epitope]]]
        data["epitopes"].add(epitope)
        data["positives"] += int(count)
    for data in units.values():
        exposed_epitopes = data["epitopes"] & blocked_epitopes
        exposed = data["groups"] & exposed_groups
        data["external_eligible"] = not exposed_epitopes and not exposed
    return units


def _internal_epitopes(positives: pd.DataFrame, exposed_groups: set[str]) -> set[str]:
    """Require a movable receptor group and a separate training anchor."""
    groups = positives.groupby("epitope_canon")["atomic_group_id"]
    return {epitope for epitope, ids in groups
            if ids.nunique() >= 2 and set(ids) - exposed_groups}


def _check_requirements(positives: pd.DataFrame, donors: pd.DataFrame, binders: Binders,
                        structure: _Structure) -> None:
    """Check necessary conditions before the bounded search."""
    eligible = [u for u in structure.units.values() if u["external_eligible"]]
    internal = structure.internal_epitopes
    required = len(SPLITS) * defaults.MIN_POSITIVES_PER_SPLIT
    issues = []
    if not eligible:
        issues.append("no eligible external_test epitope remains after reference and receptor "
                      "group exclusion. Provide additional unexposed user data.")
    if not internal:
        issues.append("internal_test needs a train epitope with a separate unexposed "
                      "receptor group. Provide more independent user receptors.")
    if len(positives) < required:
        issues.append(f"need at least {required} eligible positives across three splits.")
    pool = set(donors["cdr3_canon"])
    for epitope in sorted(set(positives["epitope_canon"])):
        if pool <= binders[epitope]:
            issues.append(f"no eligible negative donor for {epitope}. "
                          "Provide more unrelated user receptors.")
            break
    # External takes whole units. Its only possible unit cannot consume
    # every epitope that could anchor an internal test.
    if len(eligible) == 1 and internal and internal <= eligible[0]["epitopes"]:
        issues.append("too few independent receptor groups to satisfy both test sets. "
                      "Provide more unexposed receptors and epitopes.")
    if issues:
        raise Infeasible(" ".join(issues))


def _search(positives: pd.DataFrame, donors: pd.DataFrame, binders: Binders,
            blocked: dict[str, set[str]], structure: _Structure) -> dict[str, str]:
    """Alternate ratio-guided attempts with retries informed by donor shortages.

    Every distinct candidate must pass the same isolation and capacity checks.
    """
    # Preserve the split seed prefix so existing datasets reproduce exactly.
    seed = hashlib.sha256(f"stage2:{defaults.SEED}".encode()).hexdigest()
    seen = set()
    best_score, closest = None, []
    retry = {}
    for attempt in range(MAX_SPLIT_ATTEMPTS):
        assignment = _greedy(positives, donors, binders, structure, seed, attempt,
                             retry if attempt % 2 else {})
        signature = tuple(sorted(assignment.items()))
        if signature in seen:
            continue
        seen.add(signature)
        violations = _violations(positives, donors, assignment, binders, blocked)
        if not violations:
            return assignment
        retry = _retry_sizes(violations, assignment, structure)
        score = (len(violations), sum(v.get("shortfall", 0) for v in violations))
        if best_score is None or score < best_score:
            best_score, closest = score, violations
    raise SearchExhausted(len(seen), closest)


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
    these counts independently in _violations before accepting the split.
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
                assignment: dict[str, str], binders: Binders,
                blocked: dict[str, set[str]]) -> list[dict]:
    """Recheck isolation and donor availability directly from a proposed assignment."""
    pos = positives.assign(split=positives["atomic_group_id"].map(assignment))
    don = donors.assign(split=donors["atomic_group_id"].map(assignment))
    by_split = {s: pos[pos["split"] == s] for s in SPLITS}
    epitopes = {s: set(by_split[s]["epitope_canon"]) for s in SPLITS}
    out = []

    # Every row must have a valid assignment, including unused donors.
    # Mapping by group assigns all members together by construction.
    if not pos["split"].isin(SPLITS).all() or not don["split"].isin(SPLITS).all():
        out.append({"constraint": "missing_split"})

    # Internal's epitopes must appear exactly in Training.
    if not epitopes["internal_test"] <= epitopes["train"]:
        out.append({"constraint": "internal_epitope_seen_in_training"})

    # External's epitopes must be isolated from Training's, exactly and by neighbour.
    near = cross_pairs(epitopes["external_test"], epitopes["train"], defaults.MIN_EPITOPE_DISTANCE)
    if near:
        out.append({"constraint": "external_epitope_isolated_from_training"})

    # Check every pair of splits, including unused donor receptors.
    cdr3 = {s: set(by_split[s]["cdr3_canon"]) | set(don.loc[don["split"] == s, "cdr3_canon"])
            for s in SPLITS}
    for left, right in combinations(SPLITS, 2):
        pairs = cross_pairs(cdr3[left], cdr3[right], defaults.MIN_CDR3_DISTANCE)
        if pairs:
            out.append({"constraint": "cdr3_isolated_between_splits"})

    # Both tests exclude reference receptors. Only external excludes reference peptides.
    for split in ("internal_test", "external_test"):
        if cdr3[split] & blocked["cdr3"]:
            out.append({"constraint": "reference_receptor_overlap", "split": split})
    if epitopes["external_test"] & blocked["epitope"]:
        out.append({"constraint": "reference_epitope_overlap"})

    # A ratio target cannot justify an empty split.
    for split in SPLITS:
        missing = defaults.MIN_POSITIVES_PER_SPLIT - len(by_split[split])
        if missing > 0:
            out.append({"constraint": "min_positives_per_split", "split": split,
                        "shortfall": missing})

    # Each positive needs a distinct legal donor within its peptide and HLA.
    for split, rows in by_split.items():
        pool = set(don.loc[don["split"] == split, "cdr3_canon"])
        for (epitope, hla), k in rows.groupby(["epitope_canon", "hla_canon"]).size().items():
            legal = len(pool) - len(pool & binders[epitope])
            if legal < k:
                out.append({"constraint": "negative_sampling_feasibility", "split": split,
                            "epitope": epitope, "hla": hla, "k": k,
                            "legal_donors": legal, "shortfall": k - legal})
    return out
