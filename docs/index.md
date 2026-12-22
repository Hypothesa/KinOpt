---
hide:
  - toc
---

# KinOpt Documentation

KinOpt estimates cumulative kinase effects on substrate phosphorylation from time-series phosphoproteomics data,
including the effect of a kinase's own phosphorylation (autophosphorylation) on its activity. This documentation
covers the Python modules in this repository:

- `kinopt/`
- `processing/`
- `config/`
- `config_loader.py`

KinOpt was split out of [PhosKinTime](https://github.com/bibymaths/phoskintime) (PhosKinTime v0.4.0:
[doi:10.5281/zenodo.15351017](https://doi.org/10.5281/zenodo.15351017)).

Cite KinOpt as [doi:10.5281/zenodo.24676890](https://doi.org/10.5281/zenodo.24676890) (all versions); release 0.12.0
is [doi:10.5281/zenodo.25543471](https://doi.org/10.5281/zenodo.25543471).

---

## Overview

KinOpt is organized around a kinase-phosphorylation optimization workflow:

1. Prepare a study folder, or the separate input files (see [Inputs](Documentation/inputs.md)).
2. Fit the kinase weights (α) and kinase-site weights (β) with `kinopt.local`.
3. Review fitted outputs with `kinopt.fitanalysis`.
4. Inspect feasibility and optimality diagnostics with `kinopt.optimality`.
5. Load runtime settings with `config.toml` through `config_loader.py`.

The model, the constraints and the solver options are described in
[Kinase Optimization](Documentation/kinopt/README.md).

---

## Package Areas

### `kinopt`

- `kinopt.local` runs the constrained optimization. The default method is SciPy SLSQP with the constraints and bounds
  as hard constraints (`scipy-slsqp`), with 64 starts. Penalty-based JAX/JAXopt methods are available as approximate
  options.
- `kinopt.fitanalysis` contains post-fit analysis helpers.
- `kinopt.optimality` checks the constraints of a results workbook and summarizes residuals and observed values.

The evolutionary submodule `kinopt.evol` was removed and is not part of KinOpt.

### `processing`

The `processing` package prepares raw data and maps optimization outputs to analysis-friendly tables:

- `processing.cleanup` for input cleanup and transformation.
- `processing.map` for result mapping and network table generation.

### `config`

- `config.cli` for the Typer command-line wrapper.
- `config.logconf` for logger setup.

### `config_loader.py`

`config_loader.py` loads `config.toml` and provides cached access to configuration sections and mode-specific
overrides.

---

## Installing KinOpt

```bash
pip install kinopt          # or, in a clone: pixi install
```

---

## Use cases

Each path below runs on the synthetic example that ships with KinOpt: `kinopt example <folder>` writes a
`config.toml` and small input files (series, ids, a network) generated from a fixed seed (three kinases, four sites; random numbers, not
biology). All three are run by the test suite exactly as shown here.

### 1. The command line

```bash
--8<-- "examples/cli_example.sh"
```

`kinopt run STUDY` fits a PhosKinTime [study folder](Documentation/inputs.md#study-folder). Without one, `kinopt run` and
`kinopt-local` read `config.toml` (the one given with `--config`, else the one above the working
directory, or in a clone the repository's) and accept overrides on the command line. See the
[Command line](Documentation/cli.md) page for every subcommand and option.

### 2. As a library

```python
--8<-- "examples/library_example.py"
```

`api.run` writes the same outputs as the command line, including the run bundle; see the
[API Reference](reference.md) and the [Run bundle](Documentation/bundle.md) schema.

### 3. A complete script

[`run_kinopt.py`](examples/run_kinopt.py) (download) fits the example or your own project, writes the results,
the run bundle and the network readout tables, and checks the bundle:

```python
--8<-- "examples/run_kinopt.py"
```

```bash
python run_kinopt.py                                         # the synthetic example
python run_kinopt.py --config config.toml --out results --n-starts 64
```

### 4. The guided GUI

`kinopt-app` opens a step-by-step GUI in the browser (inputs, validation, configuration, run, results); see
[The KinOpt app](Documentation/app.md), with a video tutorial.

### 5. Tutorials

Jupyter notebooks, executed when this site is built: from the input format, the parameter layout and the objective
to a full run, its diagnostics and KKT conditions, and the library API with the run bundle; see
[Tutorials](tutorials/index.md).

See the [Configuration Reference](Documentation/configuration.md) for every setting.
