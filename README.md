# TCRkit

[![CI](https://github.com/YFCT2003/TCRkit/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/YFCT2003/TCRkit/actions/workflows/tests.yml)

TCRkit is a Python toolkit for building reproducible, leakage-aware datasets
for benchmarking TCR–pMHC binding predictors.

Sequence overlap between training and test datasets can lead to overly optimistic
estimates of model generalization. TCRkit integrates multiple reference training
datasets, enforces sequence-based isolation, and generates matched negative
samples to support consistent evaluation across models.

**Current scope** · Human HLA-A, HLA-B and HLA-C · 9-residue peptides · CDR3β lengths of 10–20 residues after normalization

![After standardization, reference data guide sample filtering and leakage-aware splitting. TCRkit samples negatives within each split and independently validates all three CSVs before export.](assets/workflow.svg)

## Highlights

- **Multiple references.** Map different column names for each training table in one command.
- **Sequence isolation.** Keep every test CDR3β at least two Levenshtein edits from the other splits and all references, including negative donors.
- **Two evaluation settings.** Test new receptors against familiar peptides or hold out peptides too.
- **Matched pairs.** Keep the peptide and HLA fixed while excluding known positive receptor–peptide pairs from negative sampling.
- **Reproducible output.** Use a fixed seed and recheck the exported rows before publishing.

## Installation

Clone the repository and choose one installation method.

```bash
git clone https://github.com/YFCT2003/TCRkit.git
cd TCRkit
```

### Conda or Mamba

The [environment file](environment.yml) installs Python 3.12, TCRkit and its development dependencies.
You can replace `mamba` with `conda` in both commands.

```bash
mamba env create -f environment.yml
mamba activate TCRkit
```

### pip

In an activated environment with Python 3.11 or later, run one of these commands from the repository root.

```bash
# Build CSV datasets only
python -m pip install -e .

# Build CSV datasets, inspect inputs and generate reports
python -m pip install -e ".[report]"
```

The Conda development environment already includes the report dependencies.

**Offline HLA mapping.** The repository includes all seven required IPD-IMGT/HLA
files (53.5 MB). Once dependencies are installed, the first build can run offline.
See [offline deployment](USER_GUIDE.md#offline-deployment) for wheel packaging.

## Quick start

Run this Bash example from the repository root using the [synthetic CSVs](examples/).
**Column options belong to the file immediately before them.** Each `--ref` starts
a new file and its own column mapping. On Windows, use the [PowerShell example](USER_GUIDE.md#powershell-example).

```bash
tcrkit build examples/user.csv \
    --cdr3b cdr3b --epitope peptide --hla mhc --label label --species species \
    --ref examples/reference_a.csv \
    --cdr3b CDR3 --epitope Antigen --hla HLA --label Label \
    --ref examples/reference_b.csv \
    --cdr3b receptor --epitope epitope --hla allele --label binder
```

The example produces 16 training pairs, 2 internal test pairs and 2 external test pairs.
Expect warnings about the small test sets. For another run, add `--out runs/demo2` to choose
a new directory. TCRkit refuses to overwrite existing output.

## Offline reports

To find out which records qualify before choosing references, run the following
from the checkout with the report dependencies installed.

```bash
tcrkit inspect examples/user.csv \
    --cdr3b cdr3b --epitope peptide --hla mhc --label label --species species
```

Open `inspect/report.html` even if no positives qualify. This command uses only
your input and runs no leakage checks. Reference evidence can change eligibility.

To see how the checked CSVs compare, add `--report` to a build.

```bash
tcrkit build examples/user.csv \
    --cdr3b cdr3b --epitope peptide --hla mhc --label label --species species \
    --ref examples/reference_a.csv \
    --cdr3b CDR3 --epitope Antigen --hla HLA --label Label \
    --ref examples/reference_b.csv \
    --cdr3b receptor --epitope epitope --hla allele --label binder \
    --out runs/reported --report
```

Open `runs/reported/report/report.html`. Either HTML file works on its own.
Its directory also contains `summary.json` and individual SVGs under `figures/`.
Full UMAP fits and exact distances can take time. Use the default build for CSVs
alone. See [reading reports](USER_GUIDE.md#offline-reports) for interpretation,
privacy and troubleshooting.

## Input

Use UTF-8 CSV files with a header. Column names are case-sensitive.

| File | Required options | Optional options |
| --- | --- | --- |
| Your labelled data | `--cdr3b`, `--epitope`, `--hla`, `--label` | `--chain`, `--species` |
| Each reference training table | `--cdr3b`, `--epitope` | `--hla`, `--label`, `--chain`, `--species` |

Supply HLA **allele names** and use `1` for positive and `0` for negative.
Include reference labels when available. For mixed data, select the TCR species
and chain columns. See [input requirements](USER_GUIDE.md#input-columns).

TCRkit [normalizes and filters](USER_GUIDE.md#normalization-and-filtering) your records before splitting.

- **CDR3β padding.** A valid sequence that does not start with C gains a leading C and a trailing F.
- **Multi-target receptors.** A CDR3β with positive records for two or more peptides across all inputs is excluded from every output file.
- **Your negatives.** Rows labelled `0` help detect conflicting labels but are never exported. TCRkit generates every output negative.

## Output

```text
output/
├── train.csv
├── internal_test.csv
└── external_test.csv
```

| File | Purpose |
| --- | --- |
| `train.csv` | Training examples, which may overlap the references |
| `internal_test.csv` | New receptors for peptides present in this build's training set |
| `external_test.csv` | New receptors and new peptides |

New means at least two Levenshtein edits from every corresponding sequence in this build's
training set and all supplied references. One edit is an insertion, deletion or substitution.

Each positive (`1`) is followed by a **presumed negative** (`0`) for the same peptide
and HLA. Here is the first pair from the example's `external_test.csv`.
Only the two HLA sequence columns are shortened for display.

```csv
Epitope,HLA,HLA_pseudo,HLA_full,CDR3B,Label
QLDGYAFIV,HLA-A*02:01,YFAMY…,MAVMA…,CASSMKGNEQYF,1
QLDGYAFIV,HLA-A*02:01,YFAMY…,MAVMA…,CASSNADNEQYF,0
```

Labels alternate between `1` and `0`. Shuffle individual rows for training and never use
row position as a model input.

## Scope and limitations

- Isolation covers comparable records in the supplied files. Undisclosed training data remain unknown.
- The CDR3β padding rule can misidentify trimmed or complete sequences. A β chain alone cannot establish full receptor specificity.
- Generated negatives lack experimental confirmation. The 1:1 ratio does not estimate binding prevalence.
- The target split is 80% / 10% / 10% with seed 42. Isolation and donor constraints can leave a much smaller external set.

## Documentation

The [user guide](USER_GUIDE.md) explains [filtering](USER_GUIDE.md#normalization-and-filtering),
[split and donor rules](USER_GUIDE.md#splitting-and-negative-sampling),
[HLA sequence mapping](USER_GUIDE.md#hla-sequence-mapping) and [common errors](USER_GUIDE.md#common-errors).

## Project Structure

```text
TCRkit/
├── assets/                # Workflow diagram
├── examples/              # Runnable synthetic CSVs
├── resources/             # Bundled HLA reference files and source list
├── src/tcrkit/
│   ├── __init__.py        # Package initializer
│   ├── cli.py             # Command-line arguments
│   ├── pipeline.py        # Build workflow and CSV export
│   ├── readers.py         # CSV input and column mapping
│   ├── identity.py        # Sequence and HLA normalization
│   ├── hla_sequences.py   # HLA pseudo-sequence and full protein mapping
│   ├── cleaning.py        # Filtering, label conflicts and deduplication
│   ├── reference.py       # Reference sequences and known positive pairs
│   ├── distance.py        # Levenshtein distance and neighbour search
│   ├── split.py           # Receptor grouping and dataset splitting
│   ├── negatives.py       # Donor selection and negative sampling
│   ├── checks.py          # Independent checks before publication
│   ├── reporting/         # Optional statistics, SVG figures and offline page
│   └── defaults.py        # Task settings and thresholds
├── tests/                 # Automated tests
├── environment.yml        # Conda environment
├── pyproject.toml         # Package configuration and dependencies
├── README.md
├── USER_GUIDE.md
└── LICENSE
```

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The real-data regressions skip when the local research datasets are absent.
The bundled examples use synthetic labels and are intended for learning the CLI.

## Citation and support

If you use TCRkit in research, cite [the repository](https://github.com/YFCT2003/TCRkit)
and record the release tag or commit you ran. For help, open a
[GitHub issue](https://github.com/YFCT2003/TCRkit/issues) with a minimal synthetic example.

## License

TCRkit code is [MIT licensed](LICENSE). The original HLA reference files are
© IPD-IMGT/HLA Database, release 3.66.0, distributed under the
[Creative Commons Attribution-NoDerivs license](https://www.ebi.ac.uk/ipd/imgt/hla/licence/).
TCRkit bundles seven unchanged [source files](https://github.com/ANHIG/IMGTHLA/tree/b2055ea33ef464781b9e8ecab20b275b6704f878).

Please cite the database paper when using these files.

Barker DJ et al. [The IPD-IMGT/HLA database: recent developments in
sequence submission](https://doi.org/10.1093/nar/gkaf1218). *Nucleic Acids Research*
54(D1), D1152–D1158 (2026).
