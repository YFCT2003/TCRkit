# TCRkit

Auditable TCR–HLA–Epitope benchmark dataset curation toolkit (V1, in development).

```bash
mamba env create -f environment.yml   # creates env "TCRkit" and installs tcrkit (editable)
mamba activate TCRkit
pytest
tcrkit validate --config tests/fixtures/mini/config.yaml --resources tests/fixtures/mini/resources
```

`tcrkit validate` checks the configuration (closed key set) and every input
manifest (sha256, expected counts, split roles, pinned IPD-IMGT/HLA release)
before any scientific processing. The pinned HLA release is looked up at
`resources/ipd_imgt_hla/<release>/Allelelist.txt` under the current directory
(override with `--resources`).

Exit codes: `0` pass · `1` not implemented · `2` infeasible · `3` failed · `4` configuration/input error.
