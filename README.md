# TCRkit

TCRkit builds three CSV datasets for training and evaluating TCR–pMHC binding predictors.
It takes your labelled records and one or more reference training tables. Each reference
constrains both test sets. Only your records supply examples and donor receptors.

## Quick start

From this checkout, install with Python 3.11 or later using `python -m pip install -e .`.
Then run the following command in a directory where `output/` does not exist.

```bash
tcrkit build my_data.csv \
    --cdr3b cdr3b --epitope peptide --hla mhc --label label \
    --ref model_a/train.csv \
    --cdr3b CDR3 --epitope MT_pep --hla HLA_type --label Label \
    --ref model_b/train.csv \
    --cdr3b CDR3b --epitope epitope --hla HLA --label binder
```

For a single reference, omit the second `--ref` and its columns. Use `--out runs/experiment1` to choose
a new destination. Existing files and directories are never overwritten.
TCRkit reads the pinned [IPD-IMGT/HLA files](resources/ipd_imgt_hla/3.66.0.source.json)
from `resources/ipd_imgt_hla/3.66.0/` in the checkout, regardless of the working
directory. Missing files download there automatically. For offline deployment,
copy that directory with the project or [build a wheel](USER_GUIDE.md#offline-deployment)
with all seven files present.

## Input

Supply UTF-8, comma-separated files with one header row. Specify the column names for each
file immediately after its path. Matching is case-sensitive and ignores outer whitespace.
The following example illustrates the user schema. A full build needs enough independent
receptors and epitopes for three splits and their negative samples.

```csv
cdr3b,peptide,mhc,label
CASSLGQETQYV,GILGFVFTL,A*02:01,1
ASSLGQETQY,NLVPMVATV,HLA-A02:01,1
```

- **User data** require all four columns. Use `1` for positives and `0` for negatives.
  For a confirmed positive-only file, add a `label` column filled with `1`.
- **Reference training data** require CDR3β and epitope. Include HLA and labels when available.
  All comparable rows constrain the test sets regardless of their label.
- **Optional fields** include `--chain COLUMN` and `--species COLUMN`. For mixed-species
  data, select the TCR species column so non-human records are filtered out of the user
  sample and donor pools. For mixed chains, supply the chain column.

TCRkit uses [mhcgnomes](https://pypi.org/project/mhcgnomes/) to normalize the
allele column selected by each `--hla`. For example, `A0201`, `A*2:1` and
`HLA-A*02:01` all resolve to `HLA-A*02:01`. For mixed-species TCRs, also
select the receptor species with `--species`.

Only selected columns are read. Confirm the beta chain and label meanings before
running. The [input guide](USER_GUIDE.md#input-columns) includes a PowerShell example.

TCRkit combines positive evidence across all inputs. If a normalized CDR3β has positive
records for two or more distinct peptides, it cannot appear as a sample or a donor.
Different HLA alleles for the same peptide count as one peptide.

## Output

A successful build publishes exactly three files. Each has the header
`Epitope,HLA,HLA_pseudo,HLA_full,CDR3B,Label`.

Supply the allele name via `--hla`. TCRkit retains the two-field name in `HLA` and
adds the 34-residue `HLA_pseudo` and the full heavy-chain precursor `HLA_full`
(including its signal peptide). Both sequences are shared by each positive and its
paired negative. See [HLA sequence mapping](USER_GUIDE.md#hla-sequence-mapping).

| File | Epitope rule |
| --- | --- |
| `output/train.csv` | May overlap reference training data |
| `output/internal_test.csv` | Present in this build's training set |
| `output/external_test.csv` | At least two Levenshtein edits from every epitope in this build's training set and all supplied references |

Across splits, and between either test set and any reference, CDR3β sequences must be
at least two Levenshtein edits apart. TCRkit checks both labels before publishing.
These checks cover the comparable data you supplied. Undisclosed training records remain unknown.

Each positive (`1`) is followed by its generated **presumed negative** (`0`) with the same
peptide and two-field HLA. This order makes pairs easy to inspect. Exclude row indices
from model inputs and shuffle individual training examples when sampling independently.
A negative is a sampling assumption, without experimental confirmation.
The [user guide](USER_GUIDE.md) covers normalization, filters, split sizes and common errors.

## License

TCRkit code is [MIT licensed](LICENSE). The original HLA reference files are
© IPD-IMGT/HLA Database, release 3.66.0, distributed under the
[Creative Commons Attribution-NoDerivs license](https://www.ebi.ac.uk/ipd/imgt/hla/download/).
[Source files](https://github.com/ANHIG/IMGTHLA/tree/b2055ea33ef464781b9e8ecab20b275b6704f878)
are included unchanged when available at build time.
