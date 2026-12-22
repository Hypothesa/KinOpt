# Data Processing

The `processing` package prepares data for KinOpt and maps optimization outputs into network-oriented tables.

---

## Package Structure

```text
processing/
├── __init__.py
├── cleanup.py
├── map.py
└── raw/
```

---

## `processing.cleanup`

`cleanup.py` prepares time-series input files from raw CSV data in `processing/raw/`.

Typical responsibilities include:

- Cleaning interaction records.
- Transforming phosphoproteomics and transcriptomics time-series values.
- Propagating standard deviations where available.
- Producing standardized CSV inputs for KinOpt workflows.

---

## `processing.map`

`map.py` maps optimization results back to kinase-substrate and phosphorylation-site relationships.

Typical responsibilities include:

- Reading KinOpt result tables.
- Extracting non-zero or relevant optimization coefficients.
- Producing edge and node tables for downstream network inspection.
- Adding kinetic strength information to mapped relationships.

---

## Raw Inputs

Raw input files are expected under `processing/raw/`. They are not included in the repository (the folder is
ignored by git); the workflow was written for files such as:

- `CollecTRI.csv`
- `MS_Gaussian_updated_09032023.csv`
- `Rout_LimmaTable.csv`
- `input2.csv`

---

## Outputs

`python -m processing.cleanup` writes `input1.csv`, `input1_wstd.csv`, `input2.csv`, `input3.csv` and `input4.csv`
only to the configured output folder, `[paths] data_dir` of `config.toml`; existing files of the same name there are replaced. Each `process_*` function also takes an
`out_dir` argument. Nothing is written next to the code or into other folders.

Time columns are named by their time in minutes. The MS table only numbers its time points, so their times are declared
in `[processing] ms_times` of `config.toml` (no default). The files still name proteins by gene symbol: list them with
`kinopt entities`, map them with ptmweave and convert `input2.csv` with `kinopt convert-input2`, as described under
[Inputs](../inputs.md#upgrading-from-kinopt-011).
