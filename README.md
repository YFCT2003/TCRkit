# TCRkit

Auditable TCR–HLA–Epitope benchmark dataset curation toolkit (V1, in development).

```bash
conda activate Biopython
pip install -e ".[dev]"
pytest
tcrkit validate --config tests/fixtures/mini/config.yaml --resources tests/fixtures/mini/resources
```

`tcrkit validate` checks the configuration (closed key set) and every input
manifest (sha256, expected counts, split roles, pinned IPD-IMGT/HLA release)
before any scientific processing. The pinned HLA release is looked up at
`resources/ipd_imgt_hla/<release>/Allelelist.txt` under the current directory
(override with `--resources`).

Exit codes: `0` pass · `1` not implemented · `2` infeasible · `3` failed · `4` configuration/input error.
