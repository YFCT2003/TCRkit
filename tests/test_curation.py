"""Stage 1 curation: adaptation, canonical identity, eligibility, evidence integration and
cross-reactivity (spec §1.1, §3.2, §4.1-§4.4, §4.6, §4.7, §8.2, §9)."""
import pytest

from conftest import edit_json, edit_yaml
from tcrkit import identity
from tcrkit.curation import REASONS, curate
from tcrkit.io import InputError, sha256_file
from tcrkit.run import validate

pytestmark = pytest.mark.stage


def curated(mini):
    return curate(validate(mini / "config.yaml", mini / "resources"))


def row(ev, cdr3, epitope=None, hla=None):
    """The evidence rows whose source values are these."""
    m = ev["source_cdr3b"] == cdr3
    if epitope is not None:
        m &= ev["source_epitope"] == epitope
    if hla is not None:
        m &= ev["source_hla"] == hla
    return ev[m]


def one(ev, *args, **kwargs):
    found = row(ev, *args, **kwargs)
    assert len(found) == 1, f"expected one row, got {len(found)}"
    return found.iloc[0]


# --- 1. source adaptation (§4.1, §11) ---------------------------------------------------


def test_every_source_record_becomes_exactly_one_evidence_record(mini):
    """§3.2: filtering never removes a source record."""
    v = validate(mini / "config.yaml", mini / "resources")
    cur = curate(v)
    assert len(cur.evidence) == sum(a["row_count"] for a in v.assets)
    assert cur.evidence.groupby(["asset_id", "source_row"]).size().max() == 1


def test_raw_values_source_ids_and_extra_columns_are_kept(mini):
    """§11 source adapter: two schemas; raw values, source ids and extra columns survive."""
    ev = curated(mini).evidence
    piste = one(ev, "CAWGGVQGINEQYF")
    assert (piste["asset_id"], piste["namespace"], piste["split"]) == ("mini_ref.train", "mini_ref", "train")
    assert piste["source_hla"] == "HLA-A02:01"          # raw spelling, not the completed one
    assert piste["source_HLA_sequence"].startswith("YFAMY")  # column no field maps to
    corpus = one(ev, "CASSLGQAYEQYF")
    assert corpus["source_study"] == "s7" and corpus["source_note"].startswith("10-mer")


def test_dtype_drift_between_files_of_one_source_does_not_reach_canonical_identity(mini):
    """§11: `9` in one file and `9.0` in another are kept verbatim and are not used as
    canonical identity; the epitope length is computed from the sequence."""
    ev = curated(mini).evidence
    assert one(ev, "CAWGGVQGINEQYF")["source_peplen"] == "9.0"   # ref_train
    assert one(ev, "CASSGTSYGYT")["source_peplen"] == "9"        # ref_test
    assert one(ev, "CAWGGVQGINEQYF")["epitope_length"] == 9


def test_a_column_absent_from_one_file_of_a_source_is_empty_not_missing(mini):
    ev = curated(mini).evidence
    assert one(ev, "CASSGTSYGYT")["source_AA"] == "SLFNTVATI_HLA-A02:01"
    assert one(ev, "CAWGGVQGINEQYF")["source_AA"] == ""


def test_undeclared_label_meaning_is_an_input_error(mini):
    """§3.1: a table whose column semantics cannot be interpreted is not claimed as input."""
    edit_json(mini / "corpus_manifest.json",
              lambda m: m["corpus"]["label_semantics"].update({"1": "probably_binding"}))
    with pytest.raises(InputError, match="probably_binding"):
        curated(mini)


# --- 2. canonical identity (§4.2, §4.3, §4.4) -------------------------------------------


def test_cdr3_keeps_raw_canonical_convention_and_basis(mini):
    """§4.2: all four of raw, canonical, boundary convention and conversion basis are kept."""
    r = one(curated(mini).evidence, "CASSIRSSYEQYF", "GILGFVFTL", "HLA-A*02:01")
    assert r["source_cdr3b"] == "CASSIRSSYEQYF"
    assert r["cdr3_canon"] == "CASSIRSSYEQYF"
    assert r["cdr3_boundary_convention"] == "undeclared"
    assert "anchor-inclusive" in r["cdr3_conversion_basis"]


def test_without_a_declared_convention_no_residue_is_added_or_removed(mini):
    """Ruling 7 and §4.2: the differing terminal residue of `CATSSTGTGGGETQY` is not read as
    an anchor-trimmed convention; the record is kept with a reason instead."""
    r = one(curated(mini).evidence, "CATSSTGTGGGETQY", "GILGFVFTL")
    assert (r["cdr3_canon"], r["cdr3_reason"]) == ("", "cdr3_boundary_unknown")
    assert r["cdr3_conversion_basis"] == ""


def test_a_declared_convention_is_converted_deterministically_and_recorded(mini):
    """§4.2.3 B3a: a source that declares *which* anchor residues it omitted is converted by
    the versioned source adaptation, and the basis of the conversion is kept."""
    undeclared = one(curated(mini).evidence, "ASSLWEKLAKNIQY")
    assert (undeclared["cdr3_canon"], undeclared["cdr3_reason"]) == ("", "cdr3_boundary_unknown")

    edit_json(mini / "corpus_manifest.json",
              lambda m: m["corpus"].update(cdr3_boundary_convention="anchor_trimmed_cf"))
    ev = curated(mini).evidence
    r = one(ev, "ASSLWEKLAKNIQY")
    assert r["cdr3_canon"] == "CASSLWEKLAKNIQYF"
    assert r["cdr3_boundary_convention"] == "anchor_trimmed_cf"
    assert r["cdr3_identity_basis"] == "source_declared"
    assert "the omitted residues are C and F" in r["cdr3_conversion_basis"]
    # the declaration belongs to that source only; the reference source keeps its own
    assert one(ev, "CASSGTSYGYT")["cdr3_boundary_convention"] == "undeclared"


def test_anchor_trimmed_without_declared_residues_is_not_restored(mini):
    """§4.2.3 B3b (final ruling 1): declaring only that the anchors were omitted does not make
    their restoration determinate, so nothing is added and the record keeps a locatable
    reason. V1 does not fall back on "human functional TRBJ always ends in F"."""
    edit_json(mini / "corpus_manifest.json",
              lambda m: m["corpus"].update(cdr3_boundary_convention="anchor_trimmed"))
    r = one(curated(mini).evidence, "ASSLWEKLAKNIQY")
    assert (r["cdr3_canon"], r["cdr3_reason"]) == ("", "cdr3_anchor_residues_undeclared")
    assert (r["cdr3_identity_basis"], r["cdr3_conversion_basis"]) == ("unresolved", "")
    assert not r["final_positive_eligible"] and not r["as_donor_eligible"]


def test_a_declaration_is_followed_but_a_disagreeing_row_is_locatable(mini):
    """§4.2.3 B3a: the declaration is the basis of the conversion, so it is not second-guessed
    from the residues. The one row where declaration and sequence could disagree - a
    trimmed sequence that already reads C...F - says so in its recorded basis."""
    edit_json(mini / "corpus_manifest.json",
              lambda m: m["corpus"].update(cdr3_boundary_convention="anchor_trimmed_cf"))
    ev = curated(mini).evidence
    trimmed = one(ev, "ASSLWEKLAKNIQY")
    already = one(ev, "CASSIRSSYEQYF", "GILGFVFTL", "HLA-A*02:01")
    assert "already read" not in trimmed["cdr3_conversion_basis"]
    assert already["cdr3_canon"] == "CCASSIRSSYEQYFF"
    assert "already read C...F" in already["cdr3_conversion_basis"]


def test_a_declared_atypical_anchor_is_kept_and_stays_eligible(mini):
    """§4.2.3 B2: with a source declaration behind it, a junction that does not read C...F
    keeps its real residue, is flagged, and its task eligibility is unaffected - while the
    same sequence form with no declaration gets no canonical identity at all (B5)."""
    undeclared = one(curated(mini).evidence, "CASSLGQAYEQYV")
    assert (undeclared["cdr3_canon"], undeclared["cdr3_reason"]) == ("", "cdr3_boundary_unknown")
    assert not undeclared["final_positive_eligible"]

    edit_json(mini / "corpus_manifest.json",
              lambda m: m["corpus"].update(cdr3_boundary_convention="anchor_inclusive"))
    r = one(curated(mini).evidence, "CASSLGQAYEQYV")
    assert r["cdr3_canon"] == "CASSLGQAYEQYV"          # the V is kept, not rewritten to F
    assert (r["cdr3_identity_basis"], r["cdr3_atypical_anchor"]) == ("source_declared", "j_anchor")
    assert r["final_positive_eligible"] and r["as_donor_eligible"]


def test_both_incomplete_hla_spellings_resolve_to_the_same_allele(mini):
    """§4.4: the adaptation step completes a missing `*` and a missing `HLA-` prefix, the
    pinned release then validates the result, and the completion basis is recorded."""
    ev = curated(mini).evidence
    no_star = one(ev, "CASSLSGGNEQFF")
    no_prefix = one(ev, "CASSLGTGNEQFF")
    assert no_star["hla_two_field"] == no_prefix["hla_two_field"] == "HLA-A*02:01"
    assert no_star["hla_completion_basis"] == "inserted * separator"
    assert no_prefix["hla_completion_basis"] == "added HLA- prefix"


def test_identifiers_do_not_depend_on_row_order(mini):
    """§3.2, §9: stable identifiers follow a reproducible identity rule, not a CSV row
    number, and the canonical identity and eligibility conclusions survive a permutation."""
    before = curated(mini).evidence
    csv = mini / "corpus.csv"
    head, *body = csv.read_text(encoding="utf-8").strip("\n").split("\n")
    csv.write_text("\n".join([head, *reversed(body)]) + "\n", encoding="utf-8", newline="\n")
    edit_json(mini / "corpus_manifest.json", lambda m: m["inputs"][0].update(sha256=sha256_file(csv)))
    after = curated(mini).evidence

    compared = [
        "evidence_id", "entity_id", "cdr3_canon", "epitope_canon", "hla_canon", "hla_two_field",
        "mhc_class", "pkb_relation", "multi_target", "conflict_isolated",
        "final_positive_eligible", "as_donor_eligible",
        "final_positive_rejections", "as_donor_rejections",
    ]
    assert before[compared].equals(after[compared])


# --- 3. eligibility (§4.2, §4.3, §4.4, §4.6) --------------------------------------------


def test_strict_task_exclusion_does_not_erase_the_identity_used_for_exposure(mini):
    """§4.2: the two eligibilities are separate in the data structure. A record excluded
    from the strict task keeps the canonical identity of the dimensions that did normalise,
    and names the dimension that failed, so Ticket 04 can decide its exposure state."""
    r = one(curated(mini).evidence, "CATSSTGTGGGETQY", "GILGFVFTL")
    assert r["cdr3_reason"] == "cdr3_boundary_unknown"
    assert (r["epitope_canon"], r["hla_canon"]) == ("GILGFVFTL", "HLA-A*02:01")
    assert not r["final_positive_eligible"]


@pytest.mark.parametrize(
    "cdr3, reason",
    [("CASSYF", "cdr3_length_out_of_task_range"), ("CASSLGQAYEQYF", "epitope_length_out_of_task")],
)
def test_task_length_limits_are_not_statements_about_legality(mini, cdr3, reason):
    """§4.2, §4.3: a sequence outside the task's lengths is not an illegal biological
    sequence; it stays a donor candidate and a PKB relation."""
    r = one(curated(mini).evidence, cdr3)
    assert r["final_positive_rejections"] == (reason,)
    assert r["as_donor_eligible"] and r["pkb_relation"] == "full"


def test_final_positive_requires_a_unique_valid_two_field_class_i_allele(mini):
    ev = curated(mini).evidence
    assert one(ev, "CASSLSGGNEQFF")["final_positive_eligible"]
    for cdr3, reason in [
        ("CASSLQRGNEQFF", "hla_allele_not_in_release"),
        ("CASSLNRGNEQFF", "hla_non_human"),
        ("CASSLRGNEQFF", "hla_class_ii_pair"),
        ("CASSQDLNTEAFF", "hla_missing"),
    ]:
        r = one(ev, cdr3)
        assert r["final_positive_rejections"] == (reason,), cdr3
        assert not r["final_positive_eligible"]


@pytest.mark.parametrize(
    "cdr3, relation",
    [
        ("CASSLSGGNEQFF", "full"),     # HLA-A02:01 -> a confirmed two-field allele
        ("CASSLRGNEQFF", "full"),      # a class II alpha/beta pair is one restriction
        ("CASSQDLNTEAFF", "partial"),  # no HLA at all
        ("CASSLQRGNEQFF", "partial"),  # an allele the pinned release does not have
        ("CASSLNRGNEQFF", "partial"),  # non-human MHC
    ],
)
def test_full_needs_a_confirmed_restriction_everything_else_is_partial(mini, cdr3, relation):
    """§4.5: Full is a reliable (CDR3beta, HLA, Epitope) relation; an HLA that is missing
    or not fully clear makes it Partial. An allele §4.4 just called invalid is never Full."""
    assert one(curated(mini).evidence, cdr3)["pkb_relation"] == relation


def test_high_resolution_hla_information_is_kept(mini):
    """§4.4: the two-field allele is the requirement; the source's own spelling and
    resolution are not thrown away."""
    r = one(curated(mini).evidence, "CASSLQRGNEQFF")
    assert (r["source_hla"], r["hla_canon"]) == ("HLA-A*02:999", "HLA-A*02:999")


def test_mhc_ii_records_keep_their_fields_and_get_a_class(mini):
    """§4.4: MHC-II evidence keeps every original field and is judged class II when the
    evidence is reliable; V1 applies no strict DR/DQ/DP pairing rule."""
    r = one(curated(mini).evidence, "CASSLRGNEQFF")
    assert r["source_hla"] == "DQA1*01:02/DQB1*06:02"
    assert (r["mhc_class"], r["hla_canon"]) == ("II", "HLA-DQA1*01:02/HLA-DQB1*06:02")
    assert r["as_donor_eligible"] and not r["final_positive_eligible"]


def test_final_positive_and_donor_eligibility_are_recorded_separately(mini):
    """§4.6: the two conclusions come from different conditions and donor-only evidence is
    not counted as a final positive."""
    cur = curated(mini)
    ev = cur.evidence
    donor_only = ev[ev["as_donor_eligible"] & ~ev["final_positive_eligible"]]
    assert set(donor_only["source_cdr3b"]) >= {"CASSYF", "CASSLGQAYEQYF", "CASSLRGNEQFF", "CASSQDLNTEAFF"}
    assert cur.retention["as_donor_only"] == len(donor_only)
    assert cur.retention["final_positive_eligible"] == int(ev["final_positive_eligible"].sum())
    assert not (ev["final_positive_eligible"] & ~ev["as_donor_eligible"] & ~ev["multi_target"]).any()


# --- 4. evidence integration (§1.1, §4.1) -----------------------------------------------


def test_no_unified_confidence_score_is_derived(mini):
    """§4.1.2: source confidence semantics are never made comparable across sources."""
    columns = curated(mini).evidence.columns
    assert not [c for c in columns if "confidence" in c or "score" in c]


def test_identical_triplets_are_one_candidate_sample_with_all_evidence_kept(mini):
    """§4.1.3: positives that canonicalise to the same triplet merge into one candidate
    sample, and every Evidence Record behind it stays in the table."""
    ev = curated(mini).evidence
    mirrored = row(ev, "CASSLAPGATNEKLFF")
    assert len(mirrored) == 2
    assert mirrored["entity_id"].nunique() == 1 and mirrored["evidence_id"].nunique() == 2
    assert set(mirrored["source_study"]) == {"s1", "s1-mirror"}
    assert curated(mini).retention["final_positive_candidate_samples"] < int(ev["final_positive_eligible"].sum())


def test_fields_of_different_records_are_never_combined(mini):
    """§1.1: merging evidence must not assemble a record that no experiment reports. Each
    row's values come from one source row of one asset only."""
    v = validate(mini / "config.yaml", mini / "resources")
    ev = curate(v).evidence
    corpus = ev[ev["asset_id"] == "mini.corpus"]
    assert (corpus["source_HLA_sequence"] == "").all()   # a reference-only column
    reference = ev[ev["asset_id"] == "mini_ref.train"]
    assert (reference["source_study"] == "").all()       # a corpus-only column


def test_mirrored_import_is_an_evidence_cluster_and_not_a_possible_duplicate(mini):
    """§4.1.4: the one decidable case is a source-declared upstream record id."""
    mirrored = row(curated(mini).evidence, "CASSLAPGATNEKLFF")
    assert set(mirrored["evidence_cluster_id"]) == {"UP1"}
    assert not mirrored["possible_evidence_duplicate"].any()


def test_same_publication_and_triplet_is_only_a_possible_duplicate(mini):
    """§4.1.4: one publication plus a similar triplet is not proof of one experiment."""
    ev = curated(mini).evidence
    flagged = row(ev, "CASSLVVGNEQFF")
    assert len(flagged) == 2 and flagged["possible_evidence_duplicate"].all()
    assert set(flagged["evidence_cluster_id"]) == {""}
    assert not one(ev, "CASSPDRGEQYF", "NLVPMVATV", "HLA-B*07:02")["possible_evidence_duplicate"]


def test_contradicting_experimental_evidence_is_isolated_without_a_vote(mini):
    """§4.1.5: a reliable positive contradicted by an experimental negative isolates both
    records; the positive relation still reaches the PKB."""
    ev = curated(mini).evidence
    conflicted = row(ev, "CASSPDRGEQYF", "NLVPMVATV", "HLA-A*02:01")
    assert len(conflicted) == 2 and conflicted["conflict_isolated"].all()
    assert not conflicted["final_positive_eligible"].any()
    assert set(conflicted.loc[conflicted["label_class"] == "positive", "pkb_relation"]) == {"full"}
    # isolation is keyed on the canonical triplet: the same pair under another HLA stands
    other_hla = one(ev, "CASSPDRGEQYF", "NLVPMVATV", "HLA-B*07:02")
    assert not other_hla["conflict_isolated"] and other_hla["final_positive_eligible"]


def test_an_experimental_negative_without_a_restriction_conflicts_with_every_hla(mini):
    """§4.1.5: the conflict key is the canonical triplet, and the pair (CDR3beta, epitope)
    when the negative carries no known restriction - it cannot be narrowed to one allele,
    so it contradicts the positives under every HLA."""
    edit_json(mini / "corpus_manifest.json", lambda m: m["inputs"][0]["column_mapping"].pop("hla"))
    ev = curated(mini).evidence
    corpus = ev[ev["adapter"] == "generic_table"]
    contradicted = corpus[corpus["source_cdr3b"] == "CASSPDRGEQYF"]
    assert len(contradicted) == 3 and contradicted["conflict_isolated"].all()
    assert set(contradicted["source_mhc"]) == {"HLA-A*02:01", "HLA-B*07:02"}
    # still reliable positives, so the relations still reach the PKB
    assert set(contradicted.loc[contradicted["label_class"] == "positive", "pkb_relation"]) == {"partial"}
    # and a pair no negative contradicts is untouched
    assert not corpus.loc[corpus["source_cdr3b"] == "CASSLVVGNEQFF", "conflict_isolated"].any()


def test_historical_artificial_negatives_are_not_experimental_negatives(mini):
    """§4.1.6: a reference model's artificial negative is not evidence of non-binding; it
    never enters the PKB and never isolates a positive."""
    r = one(curated(mini).evidence, "CAWGGVQGINEQYF")
    assert (r["label_meaning"], r["label_class"]) == ("historical_negative", "artificial_negative")
    assert r["pkb_relation"] == "" and not r["conflict_isolated"]


# --- 5. cross-reactivity and donor eligibility (§4.6, §4.7) -----------------------------


def test_multi_target_is_keyed_on_canonical_epitope_identity(mini):
    """§4.7: the same epitope under different HLA is not a second target."""
    ev = curated(mini).evidence
    assert row(ev, "CASSIRSSYEQYF")["multi_target"].all()           # two epitopes
    assert not row(ev, "CASSPDRGEQYF")["multi_target"].any()        # one epitope, two HLA
    assert one(ev, "CASSPDRGEQYF", "NLVPMVATV", "HLA-B*07:02")["distinct_epitopes"] == 1


def test_possible_and_confirmed_cross_reactivity_are_kept_apart(mini):
    """§4.7, §12 L6: a beta-only multi-target observation is never recorded as confirmed."""
    ev = curated(mini).evidence
    multi = row(ev, "CASSIRSSYEQYF")
    assert multi["possible_cross_reactivity"].all()
    assert not ev["confirmed_cross_reactivity"].any()


@pytest.mark.parametrize("policy", ["strict_exclusion", "retain_and_flag"])
def test_both_cross_reactivity_policies_change_final_eligibility_by_definition(mini, policy):
    """§4.7: both policies are implemented; under either, a known multi-target CDR3beta is
    no AS donor and its reliable positives still reach the PKB."""
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(cross_reactivity=policy))
    cur = curated(mini)
    multi = row(cur.evidence, "CASSIRSSYEQYF")
    assert multi["final_positive_eligible"].all() == (policy == "retain_and_flag")
    assert not multi["as_donor_eligible"].any()
    assert set(multi["pkb_relation"]) == {"full"}
    assert cur.retention["as_donor_lost_to_multi_target"] == 3


def test_the_policy_difference_is_locatable_in_the_retention_counts(mini):
    """§4.7, §8.2: records that lose Final Positive eligibility only to the multi-target
    judgement are counted on their own."""
    strict = curated(mini).retention
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(cross_reactivity="retain_and_flag"))
    retained = curated(mini).retention
    assert strict["final_positive_lost_to_multi_target"] == 3
    assert retained["final_positive_lost_to_multi_target"] == 0
    assert retained["final_positive_eligible"] == strict["final_positive_eligible"] + 3


def test_retain_and_flag_adds_no_grouping_constraint(mini):
    """§4.7: identical canonical CDR3beta are already one Atomic Group through Stage 2's
    hard edges (§5.3), so this policy introduces no further same-group requirement."""
    edit_yaml(mini / "config.yaml", lambda d: d["task"].update(cross_reactivity="retain_and_flag"))
    columns = set(curated(mini).evidence.columns)
    assert not [c for c in columns if "group" in c]


# --- 6. data_retention (§8.2) -----------------------------------------------------------


def test_retention_separates_source_records_evidence_and_unique_triplets(mini):
    v = validate(mini / "config.yaml", mini / "resources")
    cur = curate(v)
    r = cur.retention
    assert r["source_records"] == r["evidence_records"] == sum(a["row_count"] for a in v.assets)
    assert r["unique_triplets"] == cur.evidence.loc[
        cur.evidence["entity_id"] != "", "entity_id"
    ].nunique()
    assert r["unique_triplets"] < r["evidence_records"]
    assert r["evidence_by_role"] == {"user_corpus": 27, "reference_model": 12}


def test_every_reason_code_emitted_has_a_documented_meaning(mini):
    """§8.2: a report must be able to explain each rejection reason it counts."""
    cur = curated(mini)
    emitted = {r for column in ("final_positive_rejections", "as_donor_rejections")
               for row in cur.evidence[column] for r in row}
    emitted |= set(cur.evidence[["cdr3_reason", "epitope_reason", "hla_reason"]].values.ravel())
    assert emitted - {""} <= set(identity.REASONS) | set(REASONS)


def test_every_rejection_reason_is_counted(mini):
    cur = curated(mini)
    counts = cur.retention["final_positive_rejections"]
    assert counts["cdr3_boundary_unknown"] == 6
    assert sum(counts.values()) == sum(len(r) for r in cur.evidence["final_positive_rejections"])
    assert cur.retention["final_positive_eligible"] + len(
        [r for r in cur.evidence["final_positive_rejections"] if r]
    ) == len(cur.evidence)
