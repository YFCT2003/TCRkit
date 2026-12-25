# TCRkit user guide

Use the [build command](README.md#quick-start) with your labelled table and the training
tables of the models you want to compare. TCRkit reads the originals without editing them.
The default destination is `output/`. Use `--out runs/combined` to choose a new directory.
Missing parent directories are created. The destination itself must not already exist.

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

```powershell
tcrkit build example_data/self_model/training.csv `
    --cdr3b cdr3b --epitope peptide --hla mhc --label label --species TCR_SPECIES `
    --ref example_data/PISTE/train_data.csv `
    --cdr3b CDR3 --epitope MT_pep --hla HLA_type --label Label `
    --ref example_data/epiTCR/train.csv `
    --cdr3b CDR3b --epitope epitope --hla HLA --label binder `
    --out runs/combined
```

Replace these local example paths and headers with your own. This example uses
`TCR_SPECIES` to exclude non-human user samples and donors. Without `--species`,
no species filter is applied. Use human-only user data in that case.

- **CDR3β**. Use `--cdr3b CDR3` only if the source confirms beta chains or you
  supply a chain column with `--chain`. For a generic `CDR3` with a selected
  chain column, only rows marked `TRB`, `B`, `BETA`, `TCRB` or `β` supply
  receptors. A conflicting chain value also disqualifies an explicit beta sequence.
- **HLA**. Select the allele column. In the second reference above, `HLA` contains
  allele names and `MHC` contains sequences. Only the selected `HLA` column is used.
  The receptor species is a separate attribute. Select it with `--species` when
  your data include TCRs from multiple species, even if every MHC is human.
- **Labels**. Confirm that `1` means positive and `0` means negative. A reference
  with no `--label` or only blank labels still constrains both tests, but contributes
  no known positive pairs. TCRkit prints a warning. Provide all available labels.

The three output files use `Epitope,HLA,HLA_pseudo,HLA_full,CDR3B,Label`. To read a file with this
header, specify `--cdr3b CDR3B --epitope Epitope --hla HLA --label Label`.

## HLA sequence mapping

Pass the allele column to `--hla`. Input sequence columns are ignored. TCRkit does
not infer an allele from a pseudo-sequence. If a reference only has sequences, omit
its `--hla` and its comparable receptors and peptides still constrain the splits.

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

For a source checkout or editable install, keep `resources/ipd_imgt_hla/3.66.0/`
in the project root. The command finds it from the code location, so the working
directory can be anywhere. Git ignores the raw data. A fresh clone has the
source list and needs the original files copied or downloaded before offline use.

To package the data, check that all seven original files are present, then run
`python -m pip wheel --no-deps . -w dist` from the checkout. The wheel includes
the files under `tcrkit/_resources/ipd_imgt_hla/3.66.0/`. Install the wheel into
an environment with the dependencies available. A complete installation works
with read-only resources. An incomplete installation needs network and write
access to restore missing files. See the [database terms](https://www.ebi.ac.uk/ipd/imgt/hla/download/).

## Normalization and filtering

- **CDR3β**. TCRkit removes whitespace, uppercases and requires standard amino acids.
  A valid sequence beginning with C is kept, including `CASSLGQETQYV`. Otherwise it adds
  C and F, so `ASSLGQETQF` becomes `CASSLGQETQFF`. A trimmed sequence already starting
  with C can miss padding, and a complete sequence beginning with another residue can
  receive extra residues. Either error can affect matching. The printed padding fraction
  uses all nonblank rows in that file as its denominator.
- **Epitope**. TCRkit accepts standard amino acids in upper or lower case. Mixed case is
  excluded because it can encode modifications.
- **HLA**. TCRkit uses mhcgnomes to parse each distinct name in the selected
  user and reference columns. The original value and parsed resolution are
  retained in memory. For example, `A0201`, `HLA-A*0201`, `A*2:1`, `A:02:01` and
  `HLA-A*02:01:01:01` share the two-field key `HLA-A*02:01`. Only unambiguous
  human HLA-A, B or C targets verified at two fields in IPD-IMGT/HLA 3.66.0
  qualify. Serotypes (`HLA-A2`), one-field names (`A*02`), expression suffixes,
  G/P groups, mutants and multiple alternatives cannot supply a target.
- **Evidence**. Before filtering, all comparable positive CDR3β–epitope pairs from all
  inputs enter the exclusion set, even when HLA is missing. User records with conflicting
  labels for the same normalized triplet are isolated. A user negative with unconfirmed
  HLA conflicts with every positive HLA for that receptor and epitope. Duplicate eligible
  triplets contribute once.
- **Targets**. Positives require a 9-mer, a normalized CDR3β of 10–20 residues and a verified
  two-field allele. Use human data. If a TCR species is supplied, accepted values include
  `human`, `Homo sapiens` and `9606`. Missing species cannot establish human origin.
  A receptor can still donate when its original peptide length or HLA is outside the
  target criteria. Its normalized CDR3β must still be 10–20 residues long.
- **Multiple peptides**. Before task filters and conflict checks, TCRkit counts distinct
  positive peptides for each normalized CDR3β across your table and all references.
  A second peptide excludes that CDR3β from both samples and donors, even if the second
  record lacks HLA. A second HLA for the same peptide does not change the count.
  This conservative filter cannot establish cross-reactivity of the complete receptor.
  A row can match several filters, so the counts can overlap.

## Splitting and negative sampling

TCRkit groups identical CDR3β sequences and chains of one-edit neighbours, including
donor-only receptors. A match or a one-edit neighbour in any reference confines the
whole group to training. Insertions, deletions and substitutions each cost one edit.
Every external epitope must be at least two Levenshtein edits from every training
epitope and every comparable reference epitope, regardless of HLA or label. This
excludes identical peptides and one-edit neighbours, including reference peptides
one residue shorter or longer. One-edit neighbours among eligible user peptides
stay on the same side of the external split. Internal epitopes must still occur
exactly in training. If only one dimension of a reference row is comparable, the
other dimension remains unknown.

The seed is 42. The search aims for 80% training, 10% internal and 10% external positives.
Each split needs at least one positive and enough distinct legal donors for every
peptide–HLA target. Whole groups and reference overlap can substantially reduce the
external fraction. The terminal shows each split's share of all positives, its target,
the number of distinct peptides and how many have just one positive (`singleton_epitopes`).
Counts combine HLA variants of the same peptide. TCRkit warns when a share differs from
its target by more than 5 percentage points or a test set has fewer than 100 positives.
These warnings leave the split unchanged.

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
| Tier 4 | All other eligible donors, including matching HLA, mixed classes or unknown class |

The numbering matches earlier reports. CSV inputs have no antigen category for Tier 3.
These preferences may let a model exploit MHC class or allele differences.
The 1:1 ratio is an evaluation convention and does not estimate binding prevalence.

Before publishing, TCRkit reads the staged CSVs and checks the labels, targets, donors,
known positive exclusions and sequence isolation. Groups may contain similar receptors
within a split. A random subdivision of training rows can therefore leak near neighbours.

Each positive row is immediately followed by its presumed negative. Compare adjacent
rows to see which receptor replaced the original for the same peptide and HLA.
For independent examples, enable row-level shuffling in the training loader. Shuffling
whole pairs leaves the order inside each pair intact. For evaluation, keep predictions
aligned with labels. Exclude row numbers and positions from model inputs in every split.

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

Exit code 0 means success. Code 2 means a constraint failed or the search exhausted its
attempts. Code 3 indicates an internal, verification or publication error. Code 4
indicates invalid arguments, inputs or an unavailable HLA resource. A failed build
leaves existing output in place.
