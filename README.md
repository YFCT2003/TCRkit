# TCRkit

TCRkit builds three CSV datasets for training and evaluating TCR–pMHC binding predictors.
It takes your labelled records and one or more reference training tables. Each reference
constrains both test sets. Only your records supply examples and donor receptors.

## Quick start

From this checkout, install with Python 3.11 or later using `python -m pip install -e .`.
Then run the following command in a directory where `output/` does not exist.

```bash
tcrkit build my_data.csv --ref model_a/train.csv model_b/train.csv
```

For a single reference, omit the second path.
TCRkit reads the pinned [IPD-IMGT/HLA files](resources/ipd_imgt_hla/3.66.0.source.json)
from `resources/ipd_imgt_hla/3.66.0/` in the checkout, regardless of the working
directory. Missing files download there automatically. For offline deployment,
copy that directory with the project or [build a wheel](USER_GUIDE.md#offline-deployment)
with all seven files present.

## Input

Supply UTF-8, comma-separated files with one header row. Column names are matched independently
in each file. The following example illustrates the user schema. A full build needs enough
independent receptors and epitopes for three splits and their negative samples.

```csv
CDR3beta,Epitope,HLA,Label
CASSLGQETQYV,GILGFVFTL,A*02:01,1
ASSLGQETQY,NLVPMVATV,HLA-A02:01,1
```

- **User data** require all four columns. Use `1` for positives and `0` for negatives.
  For a confirmed positive-only file, add a `Label` column filled with `1`.
- **Reference training data** require CDR3β and epitope. Include HLA and labels when available.
  All comparable rows constrain the test sets regardless of their label.
- **Ambiguous headers** need clarification. Check the chain before renaming a generic
  `CDR3` column to `CDR3beta`. If `HLA` holds allele names and `MHC` holds sequences,
  rename the latter to `MHC_sequence`. See the [input guide](USER_GUIDE.md#input-columns).

TCRkit combines positive evidence across all inputs. If a normalized CDR3β has positive
records for two or more distinct peptides, it cannot appear as a sample or a donor.
Different HLA alleles for the same peptide count as one peptide.

## Output

A successful build publishes exactly three files. Each has the header
`Epitope,HLA,CDR3beta,Label`.

| File | Epitope rule |
| --- | --- |
| `output/train.csv` | May overlap reference training data |
| `output/internal_test.csv` | Present in this build's training set |
| `output/external_test.csv` | At least two Levenshtein edits from every epitope in this build's training set and all supplied references |

Across splits, and between either test set and any reference, CDR3β sequences must be
at least two Levenshtein edits apart. TCRkit checks both labels before publishing.
These checks cover the comparable data you supplied. Undisclosed training records remain unknown.

Each positive (`1`) has one generated **presumed negative** (`0`) with the same peptide and
two-field HLA. A negative is a sampling assumption, without experimental confirmation.
The [user guide](USER_GUIDE.md) covers normalization, filters, split sizes and common errors.

## License

TCRkit code is [MIT licensed](LICENSE). The original HLA reference files are
© IPD-IMGT/HLA Database, release 3.66.0, distributed under the
[Creative Commons Attribution-NoDerivs license](https://www.ebi.ac.uk/ipd/imgt/hla/download/).
[Source files](https://github.com/ANHIG/IMGTHLA/tree/b2055ea33ef464781b9e8ecab20b275b6704f878)
are included unchanged when available at build time.
