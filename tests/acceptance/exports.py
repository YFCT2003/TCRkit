"""Independent checks over exported pairs, reference fields and all allocated donors."""
import csv
import inspect
from collections import Counter
from itertools import combinations

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance.Levenshtein import distance

from .inputs import bins, distribution

SPLITS = ("train", "internal_test", "external_test")
LABELS = dict(zip(SPLITS, ("Train", "Internal", "External")))
FIELDS = ("cdr3b", "epitope")


def distances(left, right, nearest=False):
    """Count one-edit pairs and optionally all directed minima, without a cutoff on minima."""
    if len(left) * len(right) <= 100_000:
        rows = [[distance(a, b) for b in right] for a in left]
        return sum(row.count(1) for row in rows), [min(row) for row in rows] if nearest else []
    # Tile the target dimension too, including the final partial tile.
    a, b = list(left), list(right)
    ones, minima = 0, []
    for i in range(0, len(a), 512):
        block = a[i:i+512]
        best = np.full(len(block), np.iinfo(np.int32).max)
        for j in range(0, len(b), 16384):
            tile = process.cdist(block, b[j:j+16384], scorer=distance, workers=-1,
                                 score_cutoff=None if nearest else 1, dtype=np.int32)
            ones += int(np.count_nonzero(tile == 1))
            if nearest:
                best = np.minimum(best, tile.min(axis=1))
        if nearest:
            minima.extend(best.tolist())
    return ones, minima


def sequences(expected, groups, refs, pools):
    sources, overlap, nearest = {}, {}, {}
    for i, rows in enumerate(refs, 1):
        sources[f"reference_{i}"] = dict(filename=expected["files"][i]["filename"], rows=len(rows),
                                         non_comparable={f: sum(not getattr(r, f) for r in rows) for f in FIELDS})
    for field in FIELDS:
        sets = groups[field].copy()
        for key, rows in zip(sources, refs, strict=True):
            sets[key] = {getattr(r, field) for r in rows} - {""}
        matrix = {a: {b: len(x & y) for b, y in sets.items()} for a, x in sets.items()}
        pairs = []
        hist = {q: {} for q in SPLITS[1:]}
        for a, b in combinations(sets, 2):
            q, t = (b, a) if a == "train" else (a, b)
            directed = q in hist and (t == "train" or t in sources)
            count, minima = distances(sets[q], sets[t], directed)
            pairs.append(dict(left=a, right=b, count=count))
            if directed:
                hist[q][t] = distribution(bins(minima, (0, 1)))
                if field == "epitope" and q == "internal_test" and t == "train":
                    assert max(minima) == 0, "internal epitopes absent from training"
                elif field == "cdr3b" or q == "external_test":
                    assert min(minima) >= 2, (field, q, t, min(minima))
        overlap[field] = dict(intersection=matrix, one_edit_pairs=pairs)
        nearest[field] = hist
        if field == "cdr3b":
            for a, b in combinations(sets, 2):
                if a not in pools or (a == "train" and b in sources):
                    continue
                x, y = pools[a], pools.get(b, sets[b])
                assert x.isdisjoint(y) and not distances(x, y)[0], ("donor isolation", a, b)
    expected.update(sequence_overlap=dict(references=sources, **overlap), nearest_distance=nearest)


def share(k, n):
    return dict(count=k, denominator=n, fraction=k / n)


def tier(evidence, target):
    if all(kind == "II" for kind, _ in evidence):
        return 1
    if all(kind == "I" and allele and allele != target for kind, allele in evidence):
        return 2
    return 4


def embedding(field, groups):
    import umap

    counts = Counter(seq for seqs in groups.values() for seq in seqs)
    n = len(counts)
    receptor = field == "cdr3b"
    params = dict(metric="cosine" if receptor else "euclidean", init="random", n_components=2,
                  min_dist=.1, n_neighbors=min(n-1, 15) if n >= 3 else None, random_state=42, n_jobs=1)
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        params["compatibility_layout"] = True
    return dict(version=umap.__version__, parameters=params, minimum_size=3, union_size=n,
                encoding="overlapping 2-mer frequencies" if receptor else "positional one-hot",
                dimensions=400 if receptor else 180, shared=sum(k > 1 for k in counts.values()),
                split_sizes={s: len(g) for s, g in groups.items()},
                fitted=n if n >= 3 else 0, overview_points=n if n >= 3 else 0,
                reason=None if n >= 3 else f"UMAP needs at least 3 distinct sequences for two neighbors. Found {n}.")


def exports(result, expected, eligible, pool, targets, evidence, refs):
    pools = {s: {c for c, name in result.donors if name == s} for s in SPLITS}
    assert Counter(c for c, _ in result.donors) == Counter(pool), "donor allocation"
    assert set.union(*pools.values()) == pool, "donor split"
    groups = {f: {} for f in FIELDS}
    summary, abundance, tiers, reuse, lengths, checks = {}, {}, {}, {}, {}, {}
    pairs, seen, proteins = [], set(), {}
    for s in SPLITS:
        with (result.out / f"{s}.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            assert next(reader) == ["Epitope", "HLA", "HLA_pseudo", "HLA_full", "CDR3B", "Label"]
            rows = list(reader)
        pos, neg = rows[::2], rows[1::2]
        for i, (p, r) in enumerate(zip(pos, neg, strict=True)):
            where = f"{s}.csv pair {i+1}"
            assert len(p) == len(r) == 6 and p[:4] == r[:4] and (p[5], r[5]) == ("1", "0"), where
            assert proteins.setdefault(p[1], p[2:4]) == p[2:4], f"{where} inconsistent HLA sequences"
            for row in (p, r):
                key = row[4], row[0], row[1]
                assert key not in seen and row[4] in pools[s], where
                seen.add(key)
            assert p[0] not in targets[r[4]], f"{where} known positive"
            pairs.append((s, p[4], p[0], p[1], r[4]))
        n = len(pos)
        assert n and result.checked[s] == n, s
        c = {r[4] for r in rows}
        e = Counter(p[0] for p in pos)
        groups["cdr3b"][s], groups["epitope"][s] = c, set(e)
        summary[s] = dict(positives=n, presumed_negatives=n, rows=len(rows), distinct_cdr3b=len(c),
                          distinct_epitopes=len(e), distinct_hla=len({r[1] for r in rows}),
                          target_share=.8 if s == "train" else .1, positive_share=n / len(eligible))
        abundance[s] = dict(positives=n, distinct_epitopes=len(e), distribution=bins(e.values()),
                            top_1=share(max(e.values()), n), top_10=share(sum(k for _, k in e.most_common(10)), n),
                            singletons=share(list(e.values()).count(1), len(e)))
        tiers[s] = distribution(bins((tier(evidence[r[4]], r[1]) for r in neg), (1, 2, 4)))
        uses = Counter(r[4] for r in neg)
        reuse[s] = dict(distinct_donors=len(uses), max_uses=max(uses.values()),
                        distribution=distribution(bins(uses.values())),
                        positive_overlap=share(len(uses.keys() & {p[4] for p in pos}), len(uses)))
        lengths[s] = {k: distribution(bins(len(r[4]) for r in items))
                      for k, items in [("positive", pos), ("presumed_negative", neg)]}
        checks[s] = dict(checked_pairs=n, pmhc_balance="passed", known_positive_exclusion_across_hla="passed",
                         cross_split_isolation_including_unused="passed",
                         reference_isolation_including_unused="not_required" if s == "train" else "passed")
    assert {p[1:4] for p in pairs} == eligible, "exported positive triplets"
    positive_lengths = expected["cdr3_length"]["eligible_positives"]
    assert positive_lengths == distribution(bins((len(p[1]) for p in pairs), map(int, positive_lengths["counts"])))
    assert sorted(pairs) == result.pairs, "positive allocation or donor pairing"
    sequences(expected, groups, refs, pools)
    expected.update(seed=42, checks="passed", min_cdr3_distance=2, min_epitope_distance=2,
                    split_summary=dict(total_positives=len(eligible), splits=summary), epitope_abundance=abundance,
                    donor_distribution=tiers, donor_reuse=reuse, positive_negative_cdr3_length=lengths,
                    donor_checks=checks, umap={f: embedding(f, groups[f]) for f in FIELDS})
    return groups
