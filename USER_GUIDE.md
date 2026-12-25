# TCRkit user guide

Use the [build command](README.md#quick-start) with your labelled table and the training
tables of the models you want to compare. File names and directories can be arbitrary.
Keep the originals and clarify ambiguous column names in copies.

## Input columns

Use one UTF-8 CSV header. Matching ignores case, whitespace, underscores, dots and hyphens.
Aliases match the entire name. A file may supply one column per field.

| Field | Accepted headers | User | Reference |
| --- | --- | --- | --- |
| CDR3β | `CDR3beta`, `CDR3β`, `cdr3b`, `CDR3_beta`, `TRB_CDR3` | Required | Required |
| Epitope | `Epitope`, `peptide`, `MT_pep` | Required | Required |
| HLA allele | `HLA`, `mhc`, `HLA_type`, `mhc_allele` | Required column | Optional |
| Label | `Label`, `binding`, `binder` | Required, 0 or 1 | Optional, 0, 1 or blank |
| Chain | `chain`, `tcr_chain` | Optional for explicit β headers | Same |
| TCR species | `species`, `TCR_SPECIES` | Optional | Optional |

A generic `CDR3` needs a chain column. Only rows marked `TRB`, `B`, `BETA`, `TCRB`
or `β` supply comparable receptors through this column. A separate α column is ignored.
When an explicit β header is present, a conflicting chain value still disqualifies that receptor.

For example, a training table headed `CDR3,MT_pep,HLA_type,Label,HLA_sequence,peplen`
does not identify the chain. If the source confirms β, rename just `CDR3` to `CDR3beta`.
In a table headed `CDR3b,epitope,HLA,MHC,binder`, check which column contains allele names.
When `MHC` contains amino acid sequences, rename it to `MHC_sequence` and keep `HLA`.

Check the column mappings printed for every file. TCRkit treats `1` as positive evidence
and `0` as negative input. Verify these meanings with the data provider before use.
A reference without recognized labels still constrains the tests but adds no known
positive pairs. Supply all available positive labels to reduce false negatives.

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
- **HLA**. A unique classical HLA-A, B or C allele must resolve in IPD-IMGT/HLA 3.66.0
  at two fields. For example, `A02:01` and `HLA-A*02:01:01:01` both give `HLA-A*02:01`.
  One-field names such as `A*02` and ambiguous alternatives do not qualify.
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
external fraction. Check the printed counts, especially for small test sets.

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

## Common errors

| Message or symptom | What to check |
| --- | --- |
| Missing or multiple columns | Compare the printed header with the alias table. Rename extra matches and confirm chain identity. |
| Unknown label | Convert the source labels to 0 or 1 only after confirming their meaning. For positive-only user tables, add `Label=1` to every row. |
| No comparable reference CDR3β or epitope | Check the chain, sequence alphabet and column choice. A wholly unusable axis stops the build. |
| HLA download or digest failure | Check network and resource directory write access. Restore any corrupt file from the URL in the error. |
| No eligible positives | Check HLA resolution, peptide length, receptor length, species and conflicts. |
| No external or internal candidates | Supply additional independent user receptors and new epitopes. Keep all relevant reference training files. |
| Donor shortage or search limit | Supply more independent donors. A bounded search can miss a valid partition. |
| Output already exists | Move the old directory aside or run from another directory. |

Exit code 0 means success. Code 2 means a constraint failed or the search exhausted its
attempts. Code 3 indicates an internal, verification or publication error. Code 4
indicates invalid arguments, inputs or an unavailable HLA resource. A failed build
leaves existing output in place.
