# Configuration Reference

KinOpt reads `config.toml` from the project root: the first folder with a `config.toml` above `config_loader.py`
(a clone of the repository), otherwise the first one above the working directory (an installed package, run from a
project folder). Without one, KinOpt stops with an error. `config_loader.load(mode, section)` merges the section with its
mode-specific overrides (`[kinopt.modes.local]`) and adds the `[paths]` table. `kinopt.local.config.constants`
turns the result into module constants and command-line defaults.

---

## `[paths]`

Paths are relative to the folder of `config.toml` unless absolute.

| Key | Default in `config.toml` | Description |
|---|---|---|
| `data_dir` | `data` | Folder with `input1`, `ids` and `network` |
| `results_dir` | `results_test` | Output folder of a run (workbook, plots, report, multistart files) |
| `logs_dir` | `results_test/logs` | Log files of tools that run outside a fit. Since 0.11.0 a run logs to `<results_dir>/logs`, so the log belongs to the run and goes into its bundle |
| `ode_data_dir` | `data` | Target of the optional workbook copy (`--copy_to_ode_data_dir`) |

Use a new `results_dir` for each run: outputs in an existing folder are overwritten.

---

## `[kinopt]`

| Key | Default | Description |
|---|---|---|
| `input1` | `input1.csv` | Time series: the key column of `ids` and one column per time, named by the time ([Inputs](inputs.md)) |
| `ids` | `ids.csv` | Canonical ids of input1's rows, from `ptmweave map --key` |
| `network` | `network` | ptmweave network folder (`ptmweave-network/1`) |
| `time_unit` | required | Unit of input1's time headers: `min`, `h` or `s` |
| `value_type` | required | What input1's values are: `linear_fc`, `log2_fc`, `intensity` or `log2_intensity` |
| `baseline` | — | Intensities only: the reference time in `time_unit`, or `"first"` |
| `alpha_prior`, `alpha_prior_strength` | — | Opt-in [prior on α](inputs.md#optional-prior-on-alpha); set both or neither |
| `control_protein` | — | Protein of the bundle table `control_dag` (its sites and their kinases): accession or gene symbol of a protein with a fitted site. Not set: the table is empty |
| `out_file` | `kinopt_results.xlsx` | Results workbook name |
| `time_points` | — | Optional check: the times (minutes) input1 must have. The times come from input1's headers; there is no default grid |
| `lower_bound`, `upper_bound` | -4.0, 4.0 | Bounds of β (α is always between 0 and 1) |
| `loss_type` | `weighted` | `base`, `weighted`, `softl1`, `cauchy` or `arctan` (see [Metrics](metrics.md)) |
| `loss_version` | 2 | Scale of the `weighted` loss. 1 only reproduces runs of 0.10.0 and 0.11.0 (see [Metrics](metrics.md#optimization-losses-loss_type)) |
| `kinase_data_fallback` | `drop` | A kinase with neither an input1 series nor a declared drive: `drop` (only that kinase; the site's other weights are flagged as conditional), `error` (the run stops) or `drop_sites` (its sites are dropped). See [Kinases without data](inputs.md#kinases-without-data) |
| `baseline_share` | `false` | Also fit a constant share per site; see [Baseline share](inputs.md#baseline-share) |
| `alpha_uniform_strength` | — (off) | Optional penalty towards uniform α; a number above 0. Not with `baseline_share`. See [Optional penalties](inputs.md#optional-penalties) |
| `beta_uniform_strength` | — (off) | Optional penalty towards uniform β, for kinases with several series; a number above 0 |
| `derivative_strength` | — (off) | Optional penalty on observed against predicted slopes over time; a number above 0 |
| `estimate_missing_kinases` | — | Deprecated: `true` is `kinase_data_fallback = "error"`, `false` is `"drop_sites"` |
| `scaling_method` | `none` | `none`, `min_max`, `log`, `temporal`, `segmented`, `slope` or `cumulative` |
| `split_point` | 9 | Split for `temporal` scaling |
| `segment_points` | `[0, 3, 6, 9, 14]` | Segments for `segmented` scaling |
| `method` | `scipy-slsqp` | Solver (see below) |
| `prediction_transform` | `none` | Transform of the summed prediction, in the objective and in Estimated: `none` (x; default from 0.11.0), `clip` (max(0, x), the default up to 0.10.0) or `softplus` (log(1 + exp(x)), smooth and positive). Sites whose fitted prediction is negative are flagged. Recorded in the Summary sheet, `run_config.json` and the run bundle; see [why](kinopt/README.md#model) ([issue #4](https://github.com/bibymaths/KinOpt/issues/4)) |
| `start_seed` | 20260115 | Seed of the starting values (α, β) |
| `n_starts` | 64 | Number of multistart starts (10 if the key is absent) |
| `jitter_scale` | 0.10 | Jitter of the starting values as a fraction of each bound's span (0.20 if absent) |

`[kinopt.modes.local]` holds overrides for `kinopt.local`; it currently sets `method = "scipy-slsqp"`.

### Solver methods (`method`)

| Method | Constraints | Notes |
|---|---|---|
| `scipy-slsqp` (default) | Hard: Σα = 1 per site, Σβ = 1 per kinase, bounds | SciPy SLSQP, maxiter 20000, finite-difference gradients; the validated method (release 0.10.0) |
| `projected-gradient` | Box bounds by projection; sums by penalty | JAXopt; approximate |
| `lbfgsb` | Bounds; sums by penalty | JAXopt LBFGSB; approximate |
| `slsqp` | Bounds; sums by penalty | Name kept for compatibility: runs JAXopt LBFGSB with the penalty, not SciPy |
| `trust-constr` | — | Rejected with an error: it would not keep the sum-to-one constraints |
| `non-negative` | Non-negativity by projection; sums by penalty | JAXopt; approximate |
| `unconstrained` | Sums by penalty only | JAXopt LBFGS; approximate |

The approximate methods add a quadratic penalty (weight 1e4) for the sum-to-one constraints, so the sums are met only
approximately (residuals of order 1e-6 have been observed) and the runs may stop at the iteration cap (200000) without
converging. Use them for exploration, not for results. With the `weighted` loss the penalty is raised (up to 1e8) until the sums hold.
`projected-gradient` rarely converges fully with it; `lbfgsb` and `unconstrained` come close to `scipy-slsqp`, but need many iterations.

### Multistart

Each start draws its own starting point from the starting values: with probability 0.25 uniformly within the
bounds, otherwise by jittering the starting values (`jitter_scale`). Start *i* uses seed 20260115 + *i*. Starts
run in parallel on all cores. The workbook holds the best start: feasible and converged starts first, then the
lowest objective. With `scipy-slsqp` one start takes several minutes, so a default run of 64 starts takes about
20 minutes on a machine with enough cores.

---

## Command-line options (`kinopt-local`, `python -m kinopt.local`)

The defaults come from `config.toml`: the file given with `--config`, else the one found above the working
directory (in a clone, the repository's). `kinopt run` takes the same settings with hyphens; see
[Command line](cli.md).

| Option | Description |
|---|---|
| `--config PATH` | The config.toml to use (new in 0.11.0) |
| `--lower_bound`, `--upper_bound` | Bounds of β |
| `--loss_type` | Loss function |
| `--loss_version` | 2, or 1 to reproduce a run of 0.10.0 or 0.11.0 |
| `--kinase_data_fallback` | `drop`, `error` or `drop_sites` |
| `--estimate_missing_kinases yes/no` | Deprecated: `yes` is `error`, `no` is `drop_sites` |
| `--scaling_method`, `--split_point`, `--segment_points` | Scaling of the time series |
| `--method` | Any method in the table above (aliases: `l-bfgs-b`, `lbfgs-b`, `projected_gradient`, `nonnegative`, `lbfgs-unconstrained`). The same names are accepted in `config.toml`; any other name stops with an error |
| `--prediction_transform` | `none` (default), `clip` or `softplus` |
| `--copy_to_ode_data_dir` | Also copy the workbook into `paths.ode_data_dir` (it may overwrite the workbook there). Off by default |

---

## Configuration Consumers

| Section or file | Consumer |
|---|---|
| `config.toml` | `config_loader.py` |
| `[paths]` | `kinopt.local`, `kinopt.fitanalysis`, `kinopt.optimality` |
| `[kinopt]`, `[kinopt.modes.local]` | `kinopt.api.load_config` (used by `kinopt run` and `kinopt-local`), `kinopt.local.config.constants` |
| `config.logconf` | Logger setup |
