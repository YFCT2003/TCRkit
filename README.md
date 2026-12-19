# TCRkit

Auditable TCR–HLA–Epitope benchmark dataset curation toolkit (V1, in development).
Specification: `docs/TCRkit_V1_Development_Plan_Revised.md`; architecture: `docs/TCRkit_V1_Architecture.md`.

```bash
mamba env create -f environment.yml   # creates env "TCRkit" and installs tcrkit (editable)
mamba activate TCRkit
pytest
tcrkit validate --config configs/example.yaml --resources tests/fixtures/mini/resources
```

## Command line

```bash
tcrkit validate --config CONFIG [--resources DIR]       # check config, pinned resources and input manifests only
tcrkit build    --config CONFIG --out DIR               # Stages 1-4; writes one run bundle
tcrkit sample   --config CONFIG --reuse RUN --out DIR   # rerun Stage 3 + audit on an existing run's frozen products
tcrkit audit    --run RUN                               # independent, read-only audit of an existing run
```

- `--config`: YAML configuration; relative paths inside it are resolved against its directory.
- `--resources`: directory holding the pinned reference resources (default `./resources`, relative to
  the current directory).

Exit codes: `0` certified (`certified_pass` or `certified_pass_with_warnings`) · `2` infeasible ·
`3` failed · `4` configuration/input error (including command-line usage errors). Configuration and
input errors stop before a run starts: no run status or certificate is produced.

`tcrkit sample --reuse RUN` reads that run's frozen Stage 1 and Stage 2 products and reruns the
negative sampling and the audit alone, writing a new run bundle that records where it reused from.
It is refused unless the inputs are the ones that run was curated from, the configuration is the
same apart from `random.sampling_seed` — the one key a resampling may change — and the frozen Stage 1
and Stage 2 files still match the checksums in the source run's `manifest.json`.

A run never writes into an existing run's directory: two runs over the same inputs and configuration
within one second take `<run_id>` and `<run_id>-2`, so no run can overwrite another's products.

`tcrkit validate` checks, in order: the configuration (closed key set, spec §9); the pinned
IPD-IMGT/HLA release; the structure of both input manifests; then each input file's sha256 and
expected counts. It reports the number of sources, files and records, and each source's versions.

## Outputs

A run writes one bundle under `--out`:

```
runs/<run_id>/
├── manifest.json            # sha256 and row/line count of every file; the CSV columns and dtypes
├── resolved_config.yaml     # every effective value, defaults and fixed constants included
├── inputs.json              # the frozen input records the run was built from
├── stage1/  stage2/  stage3/   # the frozen stage products (Parquet + JSON), never rewritten
├── datasets/                # train.csv, internal_test.csv, external_test.csv + metadata.parquet
└── reports/                 # report.json, audit_report.json, certificate.json
```

The datasets are **exactly three** CSVs whose first four columns are `Epitope,HLA,CDR3beta,Label`,
plus `example_id`, which joins each row to the metadata sidecar. There is no `validation.csv` and no
cross-validation fold file: splitting `train.csv` further is the downstream's own job, and it must
group by the exported `atomic_group_id` to avoid neighbour leakage between folds (spec §1, §12 L14).
The sidecar also carries `entity_id`, the label source and every negative's lineage — target,
donor evidence, tier, phase, donor use count, configuration digest and seed.

`report.json` is one production report with the six sections of spec §8.2 (`data_retention`,
`split_composition`, `datasets_metadata`, `exposure_report`, `isolation_report`,
`negative_sampling`). `audit_report.json` and `certificate.json` stay separate, because the
independent audit has to be producible without reading the production report.

The audit recomputes the hard conditions from the frozen products — the neighbour isolation by
direct pairwise comparison of every pair the constraints cover, the four exposure states, the tiers,
the PKB exclusion and the 1:1 bijection compared as **sets** — and reports the independence level of
each check, together with what a check does *not* recompute. `tcrkit audit --run` additionally
rechecks every file of the bundle, and every input still in place, against the checksums in
`manifest.json`, which is what tells a product replaced after certification from one that was not,
and compares the three CSVs and the sidecar with the frozen products row by row — the first four
columns, the label, the identities, the Atomic Group and every negative's lineage — so that an
export agreeing in shape but not in content is rejected and located. A bundle that is missing a
stage product, or whose Parquet or JSON cannot be read, ends in an input error naming the file
(exit code 4); it is never a silent pass. The audit is read-only: it repairs nothing, and a failed
check ends the run as `failed`, to be fixed by rerunning Stage 3 on the frozen upstream products
rather than by patching a product.

Terminal status, as recorded in every artefact: `certified_pass`, `certified_pass_with_warnings`,
`infeasible` or `failed`. **Only a certified run writes `datasets/`**; an infeasible or failed run
keeps the products it reached, with `certified: false` in each artefact, so it cannot be mistaken for
a publishable result. A run that includes a reference source which is not `verified_complete` is
capped at `certified_pass_with_warnings`, and the certificate then claims no Reference-Unseen
guarantee for that source (spec §4.8, §7.2).

The certificate bounds what was certified: the Reference Universe with each source's coverage
status, the isolation thresholds and the distance definition, the pinned resource versions, the
Evidence Policies, the cross-reactivity and AS policies with their sampling preferences, the seeds,
the software version — and all of §12's known limitations, L1 to L19. It states that certification
means only that the declared construction constraints passed independent recomputation, and makes no
absolute claim about leakage or about artificial negatives being true non-binders.

## Configuration

See `configs/example.yaml` (commented, runnable on the bundled test data) and spec §9. The key set is
closed; the eight V1 fixed semantic constants (e.g. `task.target_mhc_class = I`) are not configuration
keys and are rejected if present. Items marked `<user-defined>` in the spec have no default; the other
keys default to the spec's values (`antigen_taxonomy: lu9_v1`, `epitope_lengths: [9]`,
`cross_reactivity: strict_exclusion`, seeds `42`) and may be overridden. The resolved config records
every effective value, defaults and fixed constants included.

## Resources

The project pins IPD-IMGT/HLA **3.66.0**.

```
resources/
└── ipd_imgt_hla/
    ├── 3.66.0.source.json    # tracked: source repository, commit, URL and sha256 of each file
    └── 3.66.0/               # not tracked (.gitignore): exactly as in resources.ipd_imgt_hla_release
        └── Allelelist.txt
```

The release files are not distributed with this repository; fetch them from the commit recorded in
`3.66.0.source.json` and check the sha256:

```bash
mkdir -p resources/ipd_imgt_hla/3.66.0
curl -L -o resources/ipd_imgt_hla/3.66.0/Allelelist.txt \
  https://raw.githubusercontent.com/ANHIG/IMGTHLA/b2055ea33ef464781b9e8ecab20b275b6704f878/Allelelist.txt
sha256sum resources/ipd_imgt_hla/3.66.0/Allelelist.txt   # must match 3.66.0.source.json
```

The `# version: IPD-IMGT/HLA <release>` header of `Allelelist.txt` must name the configured release,
otherwise validation stops: releases are never mixed. A test subset (11 alleles copied verbatim from
3.66.0) lives in `tests/fixtures/mini/resources/`.

V1 pins `Allelelist.txt` alone and **resolves no historical alias**: an allele that the pinned release
renamed or deleted is reported as absent from it (`hla_allele_not_in_release`) rather than resolved to
its current name. The record is kept with a locatable reason and never silently accepted, so this
cannot produce a wrong certification, but it does cost data whose amount grows with the age gap
between your sources and the pinned release. Deferred to a later version by spec §4.4 and declared as
known limitation §12 L15.

## Input manifests

Two JSON (or YAML) manifests in the structure of `example_data/PISTE/manifest.json`. Paths inside a
manifest are relative to the manifest. All metadata values are strings: in YAML, quote dates and
versions (`dataset_version: '2026-10-21'`), otherwise YAML reads them as dates or numbers and
validation rejects them. Annotated example (comments are not valid JSON):

```jsonc
{
  "schema_version": "3",
  "reference_model": {                 // a user-corpus manifest has a "corpus" block instead
    "model_id": "piste",               // reference_model only
    "model_version": null,             // reference_model only; optional
    "coverage_status": "declared_complete",  // reference_model only: verified_complete | declared_complete | partial | unavailable
    "source": "PISTE",
    "dataset_version": "2026-10-21",
    "parser_version": "1",
    "label_semantics": {"0": "historical_negative", "1": "historical_positive"},
    "cdr3_boundary_convention": null,  // optional; null = the source declares none
    "acquisition_date": null,          // optional; null = unknown
    "source_url": null,                // optional; null = unknown
    "known_coverage_gaps": null        // optional; null = unknown, [] = declared none
  },
  "inputs": [{
    "asset_id": "piste.train", "namespace": "piste",
    "role": "reference_model",         // "user_corpus" in a corpus manifest
    "split": "train",                  // reference only: train | validation | test; not allowed for user_corpus
    "adapter": "piste",                // piste (fixed columns) | generic_table (needs column_mapping)
    "column_mapping": null,            // generic_table: {"cdr3b": col, "epitope": col, "label": col, ...}
    "path": "train_data.csv",
    "sha256": "<64 hex>",
    "expected_counts": {"row_count": 0, "accepted_count": 0, "label_counts": {"0": 0, "1": 0}}
  }]
}
```

`generic_table` maps `cdr3b`, `epitope` and `label` (required) plus `hla`, `chain`,
`tcr_species`, `upstream_record_id`, `publication` and `antigen_type` (optional) to source columns.
The optional ones are only ever read, never inferred: Stage 1 uses them to interpret the chain and
species a record reports, to recognise two imports of one upstream record as a single Evidence
Cluster, and to flag same-publication records with the same triplet as a possible duplicate (spec
§4.1, §4.2).

`antigen_type` is the source's own antigen category for that epitope, which the negative sampling
reads for its Tier 3 judgement (spec §6.3). A value counts only when it names one of the nine
versioned `lu9_v1` categories — `Cancer`, `HBV`, `HHV`, `HIV`, `Influenza`, `Other`, `SARS-CoV-1`,
`SARS-CoV-2`, `YFV`. Only two things about the writing are read as spelling: letter case, and which
separator (`-`, `_` or a space) joins the parts of a hyphenated name — so `SARS-CoV-2`, `sars cov 2`
and `SARS_CoV_2` are one declaration. **No character is ever dropped to reach a match**: `sarscov2`,
`SARS-CoV-2019`, `SARS-CoV`, `Influenza A` and `Cancer?` name no category. V1 keeps no synonym or
organism-name table: a value the taxonomy does not hold contributes no category — the epitope then
resolves from whatever recognised categories its other records declare, and `unknown` if there are
none — and every such value is listed in the report. A category is never guessed from the peptide and
`Other` is never used to fill a missing one. One canonical epitope whose records declare two
recognised categories resolves to `ambiguous`; neither `ambiguous` nor `unknown` can reach Tier 3.

`cdr3_boundary_convention` is what the source declares about its own CDR3β boundaries, and the
declaration must itself have a traceable basis in the source's own documentation — it is never made
to raise the retention rate (spec §4.2.3):

| Declared | Effect |
|---|---|
| `anchor_inclusive` | the source publishes anchor-inclusive junctions. A sequence that does not read `C…F` is **kept verbatim** and flagged `atypical_junction_anchor`: under that declaration the terminal residue is a real one, and eligibility is unaffected. `C…F` is only this tool's default compatibility format — IMGT classifies human TRBJ2-7\*02 as ORF with J-PHE 118 replaced by Val, so `C…YV` can be a real junction |
| `anchor_trimmed_cf` | the source omits both anchor residues **and states they are C and F**, so restoring them is determinate |
| `anchor_trimmed` | the anchors are omitted but the source does not say which residues they were. No restoration is determinate, so the record is kept with the reason `cdr3_anchor_residues_undeclared` and no canonical identity |
| absent | nothing is declared. A sequence reading `C…F` is accepted under the named `default_anchor_inclusive_cf` compatibility assumption, which is recorded per record and is **not** source evidence; anything else is kept with the reason `cdr3_boundary_unknown` and no residue is added or removed |

A convention is never inferred from a terminal residue, a similar sequence, a length, a V/J gene name
or a cross-database match. Every record carries `cdr3_identity_basis` — `source_declared`,
`format_assumed` or `unresolved` — which keeps three things apart: that the source record is retained
(always), what its canonical identity rests on, and whether it is eligible for the benchmark task.
`source_declared` means the boundary writing has a source declaration behind it, never that the
sequence has been verified biologically. Records with no canonical identity stay in the table, are
counted separately in `data_retention`, and are given no fabricated PKB relation (spec §4.5, §12 L16).

The counts describe reading only; quality curation happens in Stage 1 and never removes source records.
`row_count` = data rows in the file; `accepted_count` = rows the adapter kept as source records (in V1,
every row of a well-formed file, so equal to `row_count`); `label_counts` = rows per raw label value.
Every label value present must be declared in `label_semantics`. Unknown metadata is recorded as
unknown (`null`), never invented. Each `asset_id` is a global identifier and must be unique across
both manifests.

## Negative samples

The negatives are generated by **Lu-style Refined AS with TCRkit-specific constraints**: each final
positive keeps its epitope and HLA and receives one presumed negative whose CDR3β comes from a
reliable positive donor of the same split, so every split is exactly 1:1 (spec §6).

**`Label = 0` means AS-Generated Presumed Negative, not an experimentally confirmed non-binder.**
The four-tier cascade and the 1:1 ratio come from Lu et al. (2026); Target HLA Preservation, the
global PKB exclusion, the within-split donor rules and the two-phase donor selection are TCRkit's
own design — this is not a reproduction of that paper's sampling implementation. The tier order is
an unvalidated working hypothesis and must not be read as an ordering of false-negative probability
(spec §12 L1, L4, §13.2). Donor reuse has no hard cap: reuse is a preference only, and the measured
tier composition, reuse distribution and donor MHC class / allele composition in the report are the
whole of what is claimed (spec §12 L11). A donor restricted by a non-classical class I locus
(HLA-E/F/G) is read conservatively as having no resolvable allele and falls to Tier 4, which shifts
the measured tier composition towards Tier 4 (spec §12 L19).
