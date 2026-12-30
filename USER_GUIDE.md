# TCRkit user guide

For installation and a runnable Bash example, see the [README](README.md#quick-start).
This guide follows a build from the input columns to the checks on the final CSVs.

- [Input columns](#input-columns) and [PowerShell example](#powershell-example)
- [Normalization and filtering](#normalization-and-filtering)
- [Splitting and negative sampling](#splitting-and-negative-sampling)
- [HLA sequence mapping](#hla-sequence-mapping) and [offline deployment](#offline-deployment)
- [Offline reports](#offline-reports)
- [Reading the results](#reading-the-results) and [common errors](#common-errors)

TCRkit reads the original CSVs without modifying them. By default, `build` writes
to `output/` and `inspect` to `inspect/` in the working directory.
Use `--out runs/combined` to select a new directory.
TCRkit creates missing parents and rejects an existing destination.

## Input columns

Use a UTF-8 CSV with one header row. Put the user file first, followed by its
column options. Each `--ref` starts a new group for exactly one file. Specify
its columns before the next `--ref`. No names are inferred or inherited, even
when two files share a basename or use the output schema.

| Option | Selects | User | Each reference |
| --- | --- | --- | --- |
| `--cdr3b` | Confirmed CDR3β sequence | Required | Required |
| `--epitope` | Peptide sequence | Required | Required |
| `--hla` | HLA allele name | Required | Optional |
| `--label` | Binding label | Required, 0 or 1 | Optional, 0, 1 or blank |
| `--chain` | Chain identifier | Optional | Optional |
| `--species` | TCR species | Optional | Optional |

Use the exact header spelling and capitalization. TCRkit trims leading and
trailing whitespace. Quote names containing spaces. Each selected header must
occur once and each column can serve only one field. Rename duplicate headers
in a copy if needed. Check the mappings printed for every file.

### PowerShell example

Run this from the repository root after installation. It uses the same [synthetic
inputs](examples/) as the README and writes to a separate destination.

```powershell
tcrkit build examples/user.csv `
    --cdr3b cdr3b --epitope peptide --hla mhc --label label --species species `
    --ref examples/reference_a.csv `
    --cdr3b CDR3 --epitope Antigen --hla HLA --label Label `
    --ref examples/reference_b.csv `
    --cdr3b receptor --epitope epitope --hla allele --label binder `
    --out runs/combined
```

To use one reference, remove the second `--ref` and its column options. To add
another, repeat `--ref PATH` followed by its mappings. Check the printed paths
and headers, especially when several sources have a file named `train.csv`.
Changing the reference list can change the [eligible sample count](#known-positives-and-multi-target-exclusion).

### Choosing columns for your data

- **Chain.** Confirm that `--cdr3b` selects a beta-chain sequence. For mixed
  chains, specify `--chain`. Accepted values are `TRB`, `B`, `BETA`, `TCRB` and `β`,
  ignoring case. Other nonempty values disqualify the receptor. With a column
  named `CDR3` and a selected chain column, a blank chain also disqualifies it.
  Other sequence headers allow blank chain cells. Resolve uncertain rows before use.
- **Species.** Select the TCR species with `--species` for mixed user data.
  Human HLA alone does not establish human TCR origin. The filter accepts `human`,
  `Homo sapiens` and `9606`, ignoring case, whitespace, hyphens and underscores.
  Other nonempty values exclude user samples and donors. Blank cells pass this
  filter. Omitting the option disables it entirely. Verify human origin separately
  for rows with missing metadata.
- **HLA.** Select the allele column even if the table also contains protein
  sequences. If a reference supplies only sequences, omit `--hla`. TCRkit does
  not infer an allele from a sequence.
- **Labels.** Use `1` for a positive and `0` for a negative. For a confirmed
  positive-only user table, add a column filled with `1` in a copy. Reference
  labels may be blank. A missing or entirely blank reference label column triggers
  a warning. That file still constrains the split but contributes no known positive
  pairs. An unselected column is ignored even when its header is `Label`.

### How each input contributes

| Use | User table | Reference training tables |
| --- | --- | --- |
| Exported positives and donor receptors | Eligible positive records | Never |
| Known binding pairs and multi-target filtering | Comparable positives | Comparable positives |
| Evidence for donor ranking | Positive records | Positive records |
| Test exclusions against reference data | Candidates being checked | All comparable sequences, including negative and unlabelled rows |

Each reference contributes its comparable receptors and peptides independently.
For example, a row with `XXX` in the receptor field can still block its peptide
from the external set. A missing peptide leaves the receptor available for
comparison. Missing HLA does not invalidate either sequence. A reference with
no comparable receptors or no comparable peptides stops the build.

## Normalization and filtering

### Sequence identity

The same normalization applies to user and reference records. Both sequence
fields use the 20 standard amino acid codes `ACDEFGHIKLMNPQRSTVWY`.

1. **CDR3β.** Remove whitespace and uppercase the sequence. Reject an empty
   value, conflicting chain, stop character (`*`) or unresolved residue before
   adding anything. Keep a valid sequence starting with C. Otherwise prepend C
   and append F. The final residue does not influence this decision.
2. **Epitope.** Remove whitespace and accept uppercase or lowercase peptides.
   Convert lowercase to uppercase. Reject mixed case because it may encode a
   modification. Empty sequences and nonstandard residues are invalid.
3. **HLA.** Parse each distinct name with [mhcgnomes](https://pypi.org/project/mhcgnomes/).
   Keep the raw value and parsed resolution in memory. Verify the first two
   fields against IPD-IMGT/HLA 3.66.0. For example, `A0201`, `A*2:1` and
   `HLA-A*02:01:01:01` share the key `HLA-A*02:01`. Only unambiguous HLA-A,
   HLA-B and HLA-C alleles qualify as targets. Serotypes, one-field names,
   expression suffixes, G/P groups, mutants and multiple alternatives do not.

| Raw CDR3β | Result | Reason |
| --- | --- | --- |
| `CASSLGQETQYV` | `CASSLGQETQYV` | Starts with C, even though it ends in V |
| `ASSLGQETQY` | `CASSLGQETQYF` | Both ends padded |
| `ASSLGQETQF` | `CASSLGQETQFF` | An existing F is retained |
| `XXX` | Invalid | `cdr3_unresolved_residue` |

The leading-C heuristic can miss a trimmed sequence that still starts with C
or add residues to an already complete sequence. Inspect the padding rate for
each source and verify the original convention if the rate is unexpected.

### Known positives and multi-target exclusion

Before applying task filters, collect each distinct normalized CDR3β–peptide
pair labelled `1` across all inputs. This includes comparable pairs with missing
HLA or off-task lengths. Keep these pairs for negative exclusion even if a row
later fails the user filters.

Count distinct positive peptides per CDR3β. Two or more exclude that receptor
from **every split**, both as a positive and as a donor. This conservative rule
cannot establish cross-reactivity of a complete receptor.

Suppose the user table contains a positive pair between receptor R and peptide P.
The effect of a second record in a reference depends on its peptide and label.

| Additional record for R | Distinct positive peptides | Effect on R |
| --- | --- | --- |
| P, different HLA, label `1` | 1 | Still eligible under this rule |
| Q, label `0` or blank | 1 | Still eligible under this rule |
| Q, label `1`, even without HLA | 2 | Excluded from all samples and donors |

In all three cases R occurs in the reference, so it cannot enter either test set.
Adding a reference can therefore change both the total number of positives and
their distribution. The split targets use the eligible total after cleaning.

### Conflicts, eligibility and duplicates

Within the user table, opposite labels on the same normalized CDR3β, peptide
and verified two-field HLA exclude the conflicting records from samples and
donors. A user negative without a confirmed HLA conflicts with every positive
HLA for that receptor–peptide pair. Distinct confirmed HLA alleles remain
separate. A reference negative alone does not cancel a user positive.

Both roles require a user positive with a valid receptor and peptide. The
species, conflict and multi-target filters apply to both roles.

| Requirement after normalization | Exported positive | Donor receptor |
| --- | --- | --- |
| CDR3β length | 10–20 residues | 10–20 residues |
| Original peptide length | 9 residues | Any valid length |
| Original HLA | Verified two-field HLA-A/B/C | May be missing or outside the target set |

Eligible duplicate triplets contribute once. A donor supplies only its receptor,
so a positive with a 10-residue peptide can donate without becoming an exported
positive. A donor pool counts each normalized receptor once.

## Splitting and negative sampling

### Isolation rules

Distances are Levenshtein edit counts. Each insertion, deletion or substitution
costs one edit. A minimum distance of 2 excludes identical sequences and one-edit
neighbours, including reference peptides one residue shorter or longer.

| Comparison | CDR3β | Peptides |
| --- | --- | --- |
| Internal test vs. train | Distance ≥ 2 | Each internal peptide occurs in train |
| External test vs. train | Distance ≥ 2 | Distance ≥ 2 |
| External test vs. internal test | Distance ≥ 2 | Distance ≥ 2 because every internal peptide occurs in train |
| Internal test vs. each reference | Distance ≥ 2 | Overlap allowed |
| External test vs. each reference | Distance ≥ 2 | Distance ≥ 2 |
| Train vs. each reference | Overlap allowed | Overlap allowed |

These rules cover both output labels. Peptide comparisons ignore HLA. The
following steps apply to the combined evidence from all references.

1. **Group receptors.** Connect identical and one-edit neighbouring receptors,
   including donor-only receptors. If A is adjacent to B and B to C, all three
   stay together even when A and C differ by two edits. A reference match or
   one-edit neighbour confines the whole group to training.
2. **Choose external groups.** Keep neighbouring peptides on the same side of
   the external boundary. Peptides linked through a shared receptor group also
   move together. A reference hit on either axis blocks that entire unit from
   external testing.
3. **Choose internal groups.** Move eligible groups from training only while
   at least one training example remains for every internal peptide.
4. **Allocate remaining donors.** Assign donor-only groups within the same
   isolation constraints, favouring the split where they cover the largest
   donor shortage.

The search targets 80% training, 10% internal and 10% external positives with
seed 42. Each split needs at least one positive. For each peptide–HLA target
with *k* positives, its split needs at least *k* distinct legal donor receptors.
The search makes up to 64 attempts, using observed shortages to guide retries.
No retry relaxes isolation. An exhausted search can miss a valid partition.

### Generating presumed negatives

For each positive, TCRkit retains its peptide and HLA and replaces its receptor with one
from the same split. It excludes any known positive receptor for that peptide across all
HLA values. User negatives are never copied. A donor may serve different peptide–HLA
targets, but only once per target.

TCRkit cycles through peptide–HLA targets. It first chooses among legal donors with the
fewest uses in the split, including unused donors. For equal use counts, it ranks donors
by their positive records across all inputs, then breaks ties with the fixed seed.

| Preference | Positive evidence for the donor |
| --- | --- |
| Tier 1 | MHC class II only |
| Tier 2 | MHC class I only, with every two-field allele verified and different from the target HLA |
| Tier 3 (historical, inactive) | MHC class I only, with every two-field allele verified, at least one matching the target HLA, and all donor antigen categories known and distinct from the target's known category |
| Tier 4 | All other eligible donors, including matching HLA, mixed classes or unknown class |

TCRkit keeps the original tier numbers for comparison with earlier results.
The CSV workflow accepts no antigen-category input and never assigns Tier 3.
Different peptide sequences alone cannot establish different antigen categories.
Eligible donors that would have met the historical Tier 3 criteria fall into Tier 4.

These preferences may let a model exploit MHC class or allele differences.
The 1:1 ratio is an evaluation convention and does not estimate binding prevalence.

## HLA sequence mapping

| Output | Meaning |
| --- | --- |
| `HLA` | Verified two-field allele, such as `HLA-A*02:01` |
| `HLA_pseudo` | 34 amino acids at the [NetMHCpan contact positions](https://pmc.ncbi.nlm.nih.gov/articles/PMC11540059/) |
| `HLA_full` | Complete HLA class I heavy-chain precursor including its signal peptide, without β2-microglobulin |

For each exported allele, TCRkit matches an aligned protein to a complete coding
sequence with the same IPD allele name. It skips expression suffixes and requires
the translation from start to stop to match the protein. Identical matches count
once. The 34 positions are numbered on the mature chain and mapped through the
locus alignment to account for gaps. Both rows in a pair use the target allele.

If the two-field name has no complete match, multiple distinct complete matches
or a missing contact residue, the build reports the affected alleles and stops
before publishing. This check applies only to exported targets. It does not
remove evidence or filter the donor pool.

The [IPD-IMGT/HLA 3.66.0 file list](resources/ipd_imgt_hla/3.66.0.source.json)
includes `Allelelist.txt`, plus `msf/{locus}_prot.msf` and `fasta/{locus}_nuc.fasta`
for each required locus (A, B or C). TCRkit verifies each file by SHA-256.
Missing files download into the same resource directory. The program never
consults a per-user HLA cache.

## Offline deployment

A fresh clone includes all seven reference files in `resources/ipd_imgt_hla/3.66.0/`.
After installing the dependencies, you can run the first build offline. For a source
checkout or editable install, TCRkit finds these files relative to the code, regardless
of your working directory. Keep the directory intact when copying the project.

To package the data, check that all seven original files are present, then run
`python -m pip wheel --no-deps . -w dist` from the checkout. The wheel includes
the files under `tcrkit/_resources/ipd_imgt_hla/3.66.0/`. Install the wheel into
an environment with the dependencies available. A complete installation works
with read-only resources. An incomplete installation needs network and write
access to restore missing files. See the [database terms](https://www.ebi.ac.uk/ipd/imgt/hla/licence/).

For a disconnected machine, prepare a fresh wheel directory on a connected
machine with the same Python version, OS and architecture. Include all report
dependencies by running this from the checkout.

```bash
python -m pip wheel --wheel-dir wheelhouse ".[report]"
```

Transfer `wheelhouse/` and, for the examples, `examples/`. In a clean environment
on the offline machine, run the following from their parent directory.

```bash
python -m pip install --no-index --find-links wheelhouse "tcrkit[report]"
```

## Offline reports

For a local checkout, install with `python -m pip install -e ".[report]"`.
The following PowerShell examples use separate new destinations.

```powershell
tcrkit inspect examples/user.csv `
    --cdr3b cdr3b --epitope peptide --hla mhc --label label --species species `
    --out runs/quality

tcrkit build examples/user.csv `
    --cdr3b cdr3b --epitope peptide --hla mhc --label label --species species `
    --ref examples/reference_a.csv `
    --cdr3b CDR3 --epitope Antigen --hla HLA --label Label `
    --ref examples/reference_b.csv `
    --cdr3b receptor --epitope epitope --hla allele --label binder `
    --report --out runs/reported
```

| Command | Report directory in this example | Contents |
| --- | --- | --- |
| `inspect` | `runs/quality/` | Four input figures, no dataset CSVs |
| `build --report` | `runs/reported/report/` | Thirteen figures alongside the three CSVs in the parent directory |

Open `report.html` in a browser. You can copy it alone. Select a number at
the top to jump to its section.

| Summary | What it counts |
| --- | --- |
| Input rows | Nonblank data rows in the user CSV before filtering, including repeats and both labels. |
| Eligible positive triplets | Distinct combinations of normalized CDR3β, epitope and two-field HLA that qualify as positives. |
| Total exported samples (Build only) | Rows across all three CSVs. Each eligible positive contributes one positive row and one paired presumed negative row. |

`inspect` uses only the user CSV and runs no splitting, pairing or leakage checks.
In a build, reference positives can reveal additional targets for a receptor
and reduce the eligible count. For example, if 19 triplets qualify in Inspect
and one loses eligibility in Build, the build exports 18 pairs (36 rows).

**Split tables** filters only per-split details. The summary, figures and
cross-source comparisons stay unchanged. Choose **All splits** to see all rows.
**Print report** and the browser's print command expand all tables and include
all splits. Closing the preview restores the filter and expanded tables.
**Download SVG** saves the same file as in `figures/`. With JavaScript disabled,
use the standalone SVGs. The JSON file `summary.json` contains aggregate counts,
denominators, thresholds, mappings and run settings. Percentages on the page
are rounded to two decimal places. An empty denominator has no percentage.

**Before sharing**, check the filenames and mapped headers. These are visible
even though the report omits input directories, raw records and sequence strings.
When saving a PDF, check the print preview. If your browser adds the local
path to the report, turn off headers and footers before saving.
The exported CSVs contain the actual sequences.

### Reading the figures

- **1 · Receptor length.** Compare normalized CDR3β lengths as percentages
  within each group. With `--species`, the input group counts valid CDR3β rows
  explicitly marked human. Without it, all valid CDR3β rows count. Both cases
  include repeats, both labels and lengths outside 10–20 aa. The second group
  counts each eligible positive triplet once. Blank species can pass eligibility
  even though they are excluded from the human input group. Differences reflect
  filtering and deduplication together. Expand the table for exact counts.
  In `summary.json`, `cdr3_length.valid_input` and `cdr3_length.eligible_positives`
  replace `before` and `after`. Each has its own denominator, counts and fractions.
  A zero denominator gives no percentage.
- **2 · Epitope length.** The 9-mer share uses all rows with a valid epitope
  before filtering, including repeats, both labels and all species. Invalid
  epitopes are listed separately by reason.
- **3 · HLA distribution.** Coverage uses all input rows. Allele and locus
  shares use verified rows only. The chart ranks up to 15 two-field alleles
  by count, breaks ties by allele name and groups the rest as Other alleles.
- **4 · Positive eligibility.** Subtract only first exclusions at each step.
  All hits can overlap because they include previously excluded rows. The final
  count uses distinct eligible positive triplets. Eligible donor rows and
  distinct donor receptors are counted separately from positives and from
  actual donor use. With zero positives, follow the link to the step
  that removed the last row.
- **5 · Split sizes.** Compare each bar (the split’s share of all positives)
  with its target line. Exported rows include positives and presumed negatives.
  Distinct receptors, epitopes and HLA alleles count both labels within each split.
- **6 · Epitope rank and abundance.** Each split ranks normalized epitopes by
  decreasing positive triplet count across HLA alleles. Ties occupy consecutive
  ranks. Both axes use logarithmic scales. Top 1 and Top 10 shares use all
  positive triplets in the split. Top 10 covers all positives if there are
  fewer than ten epitopes. The tables show what fraction of distinct epitopes
  in the split have exactly *k* positive triplets. Singletons have *k* = 1.
- **7 · Sequence overlap.** Each panel counts distinct sequences. The diagonal
  gives each source's size. Other cells give exact intersections. Shading scales
  with log(1 + count) up to each panel's maximum. The table separately counts
  pairs exactly one edit apart. Two such neighbours contribute two pairs.
- **8 · Nearest edit distance.** Each distinct test query contributes one minimum
  per target (training or a numbered reference), even for tied neighbours.
  Shading shows the percentage of queries in that direction. Both figures use
  both exported labels and all comparable reference sequences, including negative
  and unlabelled rows. CDR3β and epitopes are deduplicated independently.
  Isolation checks also cover unused donors.
- **9–10 · Presumed negatives.** Tier shares count all presumed negative rows
  in each split. Reuse shares count distinct donor CDR3β sequences actually
  used in that split. The same denominator applies to the share also found in
  its positives. Section 04 includes eligible donors even if unused.
  A tier cannot establish biological nonbinding.
- **11 · CDR3β length by label.** Each percentage uses all rows with that
  label in that split. A reused donor counts once per use. The three panels
  share a vertical scale. Filled dots on a solid line show positives. Open
  circles on a dashed line show presumed negatives. A dot centred in a circle
  indicates overlapping values. Check the table for small differences that
  may be hard to see.
- **12–13 · UMAP.** Each map fits the full distinct union from both labels in
  the three CSVs. Receptor 2-mer frequencies lose global order. Peptide features
  retain all nine positions. The four panels of each map share one fit and
  the same axis limits. One unit has the same display length on both axes.
  Each split's percentage uses the full distinct union for that map.
  A shared peptide appears once as a diamond in the overview and is highlighted
  at the same coordinates in each split that contains it. The split percentages
  can therefore sum to more than 100%. Reference-only sequences and unused
  donors add no points. With fewer than three distinct sequences, the report
  explains why it skipped the fit. Separation or overlap in two dimensions
  cannot establish whether leakage occurred. Use the independent checks
  to assess isolation.

Report generation follows the independent CSV checks. A failure during a build
leaves the entire new destination unpublished. Run `inspect` separately for
input diagnostics. The default build needs no report dependencies.

## Reading the results

### Terminal summary

For each file, `kept`, `padded` and `invalid` count CDR3β outcomes. The denominator
of `padded_fraction` is all nonblank data rows. Separate reason counts can
overlap. For example, a multi-target record can also have an invalid HLA.
Subtracting all reason counts from the input size will double-count some rows.

For each split, `share` is its fraction of all eligible positives.
`epitopes` counts distinct peptides across HLA alleles. `singleton_epitopes`
counts peptides with exactly one positive in that split. A warning appears
when a share differs from its target by more than 5 percentage points or a
test set has fewer than 100 positives. Warnings leave the split unchanged.
The synthetic example triggers both test-size warnings because each test
contains only two positives.

### CSV checks and row order

Before publishing, TCRkit reads the staged CSVs and checks the labels, targets, donors,
known positive exclusions and sequence isolation. Groups may contain similar receptors
within a split. A random subdivision of training rows can therefore leak near neighbours.

Each positive row is immediately followed by its presumed negative. Compare adjacent
rows to see which receptor replaced the original for the same peptide and HLA.
For independent examples, enable row-level shuffling in the training loader. Shuffling
whole pairs leaves the order inside each pair intact. For evaluation, keep predictions
aligned with labels. Exclude row numbers and positions from model inputs in every split.

To reuse a training CSV as a reference, specify
`--cdr3b CDR3B --epitope Epitope --hla HLA --label Label`.
Its `0` rows represent generated presumed negatives.

## Common errors

| Message or symptom | What to check |
| --- | --- |
| Missing or multiple columns | Check the printed header. Specify each required option once per file. Check spelling, case and duplicate headers. |
| Unknown label | Convert the source labels to 0 or 1 only after confirming their meaning. For positive-only user tables, add `Label=1` to every row. |
| No comparable reference CDR3β or epitope | Check the chain, sequence alphabet and column choice. A wholly unusable axis stops the build. |
| HLA download or digest failure | Check network and resource directory write access. Restore any corrupt file from the URL in the error. |
| Cannot resolve HLA_pseudo and HLA_full | Check the listed user alleles and the column selected by `--hla`. See [HLA sequence mapping](#hla-sequence-mapping). |
| No eligible positives | Check HLA resolution, peptide length, receptor length, species and conflicts. |
| No external or internal candidates | Supply additional independent user receptors and new epitopes. Keep all relevant reference training files. |
| Donor shortage or search limit | Supply more independent donors. A bounded search can miss a valid partition. |
| Output already exists | Choose a new directory with `--out`. |
| Cannot load matplotlib, jinja2 or umap | Install the report extra in the environment that runs `tcrkit`. The UMAP distribution is `umap-learn`. |
| Slow first build with a report | UMAP initialization, full fits and exact distances can be expensive. Allow time and memory for the complete data, or omit `--report` for CSVs alone. |
| Report controls missing | Open the copied HTML in a browser that allows local scripts. A file previewer may suppress them. |

Exit code 0 means success. Code 2 means a constraint failed or the search exhausted its
attempts. Code 3 indicates an internal, verification or publication error. Code 4
indicates invalid arguments, inputs or an unavailable HLA resource. A failed build
leaves existing output in place.
