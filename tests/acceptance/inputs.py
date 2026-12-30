"""Derive input statistics and eligible rows from CLI file groups and raw evidence."""
import csv
import hashlib
import re
import tomllib
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from typing import NamedTuple

import mhcgnomes

ROOT = Path(__file__).resolve().parents[2]
AA = "ACDEFGHIKLMNPQRSTVWY"
STEPS = dict(label="Non-positive label", cdr3_invalid="Invalid CDR3β",
             epitope_invalid="Invalid epitope", multi_target="Multiple targets",
             species="Species exclusion", cdr3_length="CDR3β length",
             epitope_length="Epitope length", hla="Unverified target HLA",
             conflict="Label conflict", duplicate_triplet="Duplicate triplet")


class HLA(NamedTuple):
    name: str
    kind: str
    reason: str
    verified: bool = False

    @property
    def target(self):
        return "" if self.reason else self.name


@cache
def release():
    data = (ROOT / "resources/ipd_imgt_hla/3.66.0/Allelelist.txt").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "1913c5f748e6d649017996686e135dc6ffedc53215d4da7efad8f9165f3d2f35"
    # An expression suffix on the second field (e.g. A*02:15N) is not a
    # separate record for an unsuffixed allele.
    return set(re.findall(r",(\w+\*\d+:\d+)(?=:|\s|$)", data.decode()))


@cache
def restriction(raw):
    if not raw:
        return HLA("", "", "hla_missing")
    parts = [p for p in re.split("[/,]", raw) if p]
    if len(parts) != 1:
        items = [restriction(part) for part in parts]
        name = "/".join(h.name or p for h, p in zip(items, parts))
        if items and all(h.kind == "II" for h in items):
            return HLA(name, "II", "hla_class_ii_pair", all(h.verified for h in items))
        return HLA(name, "", "hla_ambiguous_multiple")
    allele = mhcgnomes.parse(parts[0], collapse_singleton_haplotypes=False, raise_on_error=False)
    if getattr(allele, "species", None) and allele.species.mhc_prefix != "HLA":
        return HLA("", "", "hla_non_human")
    if not isinstance(allele, (mhcgnomes.Allele, mhcgnomes.Serotype, mhcgnomes.Supertype)):
        return HLA("", "", "hla_unparsable")
    locus = allele.gene_name
    kind = "I" if locus in ("A", "B", "C", "E", "F", "G") else ""
    if locus in "DRA DRB1 DRB3 DRB4 DRB5 DQA1 DQA2 DQB1 DQB2 DPA1 DPA2 DPB1 DPB2 DMA DMB DOA DOB".split():
        kind = "II"
    name = allele.to_string()
    if not isinstance(allele, mhcgnomes.Allele):
        return HLA(name, kind, "hla_low_resolution")
    if allele.mutations or allele.gene.mutations:
        return HLA("", "", "hla_unparsable")
    for suffixes, reason in [("GP", "hla_group_designation"), ("NQLSCA", "hla_abnormal_expression")]:
        if set(suffixes).intersection(allele.annotations):
            return HLA(name, kind, reason)
    fields = allele.allele_fields
    if allele.annotations or not all(f.isdigit() for f in fields):
        return HLA(name, kind, "hla_unparsable")
    if len(fields) < 2:
        return HLA(name, kind, "hla_low_resolution")
    key = locus + "*" + ":".join(fields[:2])
    if key not in release():
        return HLA(name, kind, "hla_allele_not_in_release")
    if locus in ("A", "B", "C"):
        return HLA("HLA-" + key, kind, "", True)
    return HLA(name, kind, "hla_class_ii" if kind == "II" else "hla_locus_unsupported", True)


class Row(NamedTuple):
    cdr3b: str
    epitope: str
    hla: HLA
    label: str
    species: str
    before: int
    c_error: str
    e_error: str

    @property
    def key(self):
        return self.cdr3b, self.epitope, self.hla.name


def records(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        lines = (r for r in csv.reader(stream, strict=True) if any(v.strip() for v in r))
        header = [h.strip() for h in next(lines)]
        index = {k: header.index(v) for k, v in columns.items()}
        for cells in lines:
            values = {k: "".join(cells[i].split()) for k, i in index.items()}
            c, e = values["cdr3b"].upper(), values["epitope"]
            before = len(c)
            chain = cells[index["chain"]].strip().upper() if "chain" in index else ""
            required = "chain" in index and columns["cdr3b"].lower() == "cdr3"
            ce = ee = ""
            if not c:
                ce = "cdr3_missing"
            elif (chain or required) and chain not in ("TRB", "B", "BETA", "TCRB", "Β"):
                ce = "cdr3_chain_conflict"
            elif "*" in c:
                ce = "cdr3_internal_stop"
            elif set(c).difference(AA):
                ce = "cdr3_unresolved_residue"
            elif c[0] != "C":
                c = "C" + c + "F"
            if not e:
                ee = "epitope_missing"
            elif e.lower() != e and e.upper() != e:
                ee = "epitope_mixed_case"
            elif set(e.upper()).difference(AA):
                ee = "epitope_nonstandard_residue"
            host = values.get("species", "")
            human = re.sub("[-_]", "", host.casefold()) in ("human", "homosapiens", "9606")
            species = "missing" if not host else "human" if human else "other"
            yield Row("" if ce else c, "" if ee else e.upper(), restriction(values.get("hla", "").upper()),
                      values.get("label", ""), species, before, ce, ee)


def distribution(counts):
    n = sum(counts.values())
    return dict(denominator=n, counts=counts, fractions={k: v / n if n else None for k, v in counts.items()})


def bins(values, include=()):
    counts = Counter(values)
    return {str(k): counts[k] for k in sorted(set(counts).union(include))}


def reasons(values):
    return dict(sorted(Counter(filter(None, values)).items()))


def eligibility(user, targets):
    positives = {r.key for r in user if r.label == "1" and all(r[:2])}
    negatives = [r for r in user if r.label == "0" and all(r[:2])]
    conflict = positives.intersection(r.key for r in negatives)
    unknown = {r[:2] for r in negatives if not r.hla.verified} & {key[:2] for key in positives}
    eligible, donors, flags = set(), set(), []
    first, hits, codes = Counter(), Counter(), Counter()
    for r in user:
        checks = dict(
            label=r.label != "1" and "label_not_reliable_positive",
            cdr3_invalid=r.c_error, epitope_invalid=r.e_error,
            multi_target=len(targets[r.cdr3b]) > 1 and "cross_reactivity_strict_exclusion",
            species=r.species == "other" and "species_not_human",
            cdr3_length=r.cdr3b and not 10 <= len(r.cdr3b) <= 20 and "cdr3_length_out_of_task_range",
            epitope_length=r.epitope and len(r.epitope) != 9 and "epitope_length_out_of_task",
            hla=r.hla.reason,
            conflict=(r.key in conflict or r[:2] in unknown) and "evidence_conflict_isolated")
        failed = [name for name, code in checks.items() if code]
        donor = not set(failed).difference(("hla", "epitope_length")) and r.key not in donors
        if donor:
            donors.add(r.key)
        if not failed and r.key in eligible:
            checks["duplicate_triplet"] = "duplicate_triplet"
            failed.append("duplicate_triplet")
        flags.append((not failed, donor))
        if failed:
            first[failed[0]] += 1
            hits.update(failed)
            codes.update(checks[k] for k in failed)
        else:
            eligible.add(r.key)
    pool = {key[0] for key in donors}
    steps, remaining = [], len(user)
    for step in STEPS:
        remaining -= first[step]
        steps.append(dict(step=step, excluded=first[step], remaining=remaining, all_hits=hits[step]))
    assert remaining == len(eligible)
    flow = dict(input_rows=len(user), steps=steps, reason_counts=dict(sorted(codes.items())),
                positive_triplets=len(eligible), donor_rows=len(donors), distinct_donors=len(pool))
    return flow, flags, eligible, pool


def derive(args):
    groups = [(Path(args[1]), {})]
    for option, value in zip(args[2::2], args[3::2], strict=True):
        if option == "--ref":
            groups.append((Path(value), {}))
        else:
            groups[-1][1][option[2:]] = value.strip()
    files, tables = [], []
    targets, evidence = defaultdict(set), defaultdict(set)
    for path, columns in groups:
        rows = list(records(path, columns))
        for r in rows:
            if r.label == "1" and r.cdr3b:
                evidence[r.cdr3b].add((r.hla.kind, r.hla.target))
                if r.epitope:
                    targets[r.cdr3b].add(r.epitope)
        bad = reasons(r.c_error for r in rows)
        padded = sum(len(r.cdr3b) > r.before for r in rows)
        invalid = sum(bad.values())
        files.append(dict(role="reference" if tables else "user", filename=path.name,
                          columns=columns, rows=len(rows), cdr3_invalid_reasons=bad,
                          cdr3=distribution(dict(kept=len(rows)-invalid-padded, padded=padded, invalid=invalid))))
        tables.append(rows)
    user = tables[0]
    n = len(user)
    flow, flags, eligible, pool = eligibility(user, targets)
    valid = [r for r in user if r.cdr3b]
    lengths = [len(r.epitope) for r in user if r.epitope]
    alleles = Counter(r.hla.target for r in user if r.hla.target)
    top = sorted(alleles, key=lambda h: (-alleles[h], h))[:15]
    loci = {k: sum(v for h, v in alleles.items() if h[4] == k) for k in "ABC"}
    species = dict(mapped="species" in groups[0][1])
    if species["mapped"]:
        species.update({k: sum(r.species == k for r in user) for k in ("missing", "human", "other")})
    inputs = [len(r.cdr3b) for r in valid if not species["mapped"] or r.species == "human"]
    positives = [len(c) for c, _, _ in eligible]
    missing = sum(r.species == "missing" for r in valid)
    kept_missing = sum(ok and r.species == "missing" for r, (ok, _) in zip(user, flags, strict=True))
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    expected = dict(
        mode=args[0], version=version, hla_release="3.66.0", files=files, cleaning=flow, species=species,
        cdr3_length=dict(valid_rows=len(valid), task_range=[10, 20],
                         valid_input=distribution(bins(inputs, positives)),
                         eligible_positives=distribution(bins(positives, inputs)),
                         valid_missing_species=missing if species["mapped"] else None,
                         eligible_missing_species=kept_missing if species["mapped"] else None,
                         in_range=sum(10 <= len(r.cdr3b) <= 20 for r in valid)),
        epitope_length=dict(valid_rows=len(lengths), counts=bins(lengths), task_length=9,
                             in_range=lengths.count(9), invalid_reasons=reasons(r.e_error for r in user)),
        hla=dict(input_rows=n, valid_rows=alleles.total(), loci=distribution(loci),
                 top_15=[dict(allele=h, count=alleles[h]) for h in top],
                 other=sum(alleles[h] for h in alleles.keys() - set(top)),
                 invalid_reasons=reasons(r.hla.reason for r in user)))
    return expected, flags, eligible, pool, targets, evidence, tables[1:]
