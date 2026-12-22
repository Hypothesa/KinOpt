# KinOpt Optimization Package

The `kinopt` package contains the kinase-phosphorylation optimization workflow.

---

## Model

For each phosphosite *i* with a series in `input1` and at least one `enzyme->site` edge of sign +1 in the network, with
the kinases *k* of those edges:

$$
\hat P_i(t) = \phi\Big(\sum_{k} \alpha_{ik}\, a_k(t)\Big), \qquad
a_k(t) = \sum_{j} \beta_{kj}\, X_{kj}(t)
$$

with the prediction transform $\phi$ (`prediction_transform`): the identity (`none`, default from 0.11.0),
$\max(0, x)$ (`clip`, the default up to 0.10.0) or $\log(1 + e^x)$ (`softplus`).

- $X_{kj}(t)$ are the time series of kinase *k* in `input1`: its protein row and its own phosphosite rows. The
  β of a kinase's own sites carry the effect of its (auto)phosphorylation on its activity $a_k$.
- Constraints: $0 \le \alpha_{ik} \le 1$ with $\sum_k \alpha_{ik} = 1$ for every site; $\beta_{kj}$ between
  `lower_bound` and `upper_bound` with $\sum_j \beta_{kj} = 1$ for every kinase.
- A kinase with a single series has β = 1 by its constraint; the results mark it as not fitted. See
  [Kinases with incomplete data](../inputs.md#kinases-with-incomplete-data).
- Optional: a constant [baseline share](../inputs.md#baseline-share) per site.
- **Signs.** α is never negative. A negative β is kept in every output: the component counts against the kinase's
  activity (it falls when the activity rises). It is a fitted coefficient, not evidence of inhibition. Network scores are
  recorded, never used as weights.
- The objective is the loss between the observed site series and $\hat P_i(t)$ (see [Metrics](../metrics.md)).
- Why `none` is the default ([issue #4](https://github.com/bibymaths/KinOpt/issues/4)): with `clip`, a site whose
  summed prediction is below zero has a zero gradient, which can stop the multistart short of the best fit. On the
  reference inputs, `clip` evaluated at the best `none` solution gives exactly the same objective (0.153191): no
  prediction is negative there, so `none` reaches a better optimum of the same problem that `clip`'s zero gradient
  blocks. Because a phosphorylation level cannot be negative, every run flags each site whose fitted prediction is
  negative at any time point (a warning, the sheet "Prediction Check" and the bundle table `prediction_check`).

Each kinase's rows and its β use one ordering (sorted kinase names). Releases before 0.10.0 laid the rows out in
the order kinases first appeared in the old `input2` file and so applied β to other kinases' series (defect K1, fixed in 0.10.0).

---

## Package Structure

```text
kinopt/
├── __init__.py
├── fitanalysis/
│   ├── __init__.py
│   ├── __main__.py
│   └── helpers/
├── local/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config/
│   ├── exporter/
│   ├── objfn/
│   ├── opt/
│   ├── optcon/
│   └── utils/
├── optimality/
│   ├── __init__.py
│   ├── checks.py           # constraint checks of a results workbook
│   └── kkt_diagnostics.py  # KKT conditions of a solution
├── api.py                  # library API: load_config, RunConfig, validate_inputs, run, read_results
├── cli.py                  # the `kinopt` command
├── analysis/               # network readouts and curve similarity (tables)
├── bundle/                 # run bundles and their contract
├── app/                    # the GUI `kinopt-app`
└── examples/               # the synthetic example project
```

---

## `kinopt.local`

`kinopt.local` runs the constrained optimization. It contains:

- The objective function (JAX, `jax.numpy`, float64) in `objfn`.
- Input, parameter and constraint construction in `optcon`.
- The solvers and the multistart in `opt`: SciPy SLSQP with hard constraints (`scipy-slsqp`, default) and the
  penalty-based JAXopt methods (approximate options). See the
  [Configuration Reference](../configuration.md#solver-methods-method).
- Export helpers in `exporter` and data and parameter utilities in `utils`.

### Convergence and acceptance

SLSQP gets the exact gradient of the objective (`jax.grad`, compiled) and stops when the objective changes by less
than `ftol = 1e-12` (`SLSQP_FTOL`). Each start is then checked:

- **converged**: SLSQP reports success;
- **feasible**: every residual of Σα = 1 and Σβ = 1 and every bound violation is at most 1e-10;
- **KKT**: the first-order optimality conditions hold (`kinopt.optimality.kkt_diagnostics`, with SLSQP's own
  multipliers, or with estimated ones if only those satisfy the conditions): stationarity at most 1e-5, primal and dual feasibility at most 1e-10, complementary slackness at
  most 1e-8.

A start that passes all three is *accepted*; the selected start is the accepted start with the lowest objective
(if no start is accepted, a warning is logged and the feasible start with the lowest objective is selected). The
verdict of every start is in `multistart_summary.csv` (`max_residual`, `kkt_stationarity`, `kkt_passed`,
`accepted`) and in the bundle table `multistart`.

**Why 1e-5 for stationarity.** The residual is $\lVert \nabla f + A^\top\lambda - \mu_l + \mu_u \rVert_\infty$
divided by $\max(1, \lVert \nabla f \rVert_\infty)$, so it is relative to the size of the gradient. On the
reference inputs, a start that has truly converged reaches about 1e-7 with the settings above, while the solutions
of 0.10.0 (finite-difference gradients, SciPy's default `ftol = 1e-6`) stopped at 1.4e-4 to 3.6e-4. The tolerance
1e-5 lies between the two, two orders of magnitude from each, so it separates converged from unconverged starts
without depending on rounding noise. It is also the tolerance of the sibling package TFOpt. The constraint
tolerance 1e-10 is the one of `kinopt.optimality.checks`; SLSQP keeps the constraints to about 1e-15.

Entities without a canonical id, network sites without an `input1` row and phosphatase edges are listed and not fitted. A
kinase without any `input1` series or declared drive is dropped and reported, and the other weights of its sites are flagged as conditional
(`kinase_data_fallback`, see [Inputs](../inputs.md#kinases-without-data)).

Run it with:

```bash
pixi run kinopt-local
```

or:

```bash
PYTHONPATH=. python -m kinopt.local [--method scipy-slsqp] [--copy_to_ode_data_dir]
```

### Outputs (in `paths.results_dir`)

| Path | Content |
|---|---|
| `kinopt_results.xlsx` | Sheets `Alpha Values`, `Beta Values`, `Summary`, `Observed`, `Estimated`, `Residuals`, `KKT`, `KKT Multipliers`, `Prediction Check` (selected start) |
| `General/multistart_summary.csv` | Per start: objective, success, constraint violation, largest residual, KKT stationarity and verdict, accepted |
| `General/multistart_params.npz` | Parameter vector of every start |
| `General/` | Also the analysis plots and tables (goodness of fit, parameter distributions, constraint residuals, observed range, kinase-substrate table) |
| `<GENE>/` | Per-gene fit and residual plots (one folder per fitted gene) |
| `report.html` | Report of all plots and tables |
| `logs/` | Run log |
| `run_config.json` | Resolved configuration, seeds, versions, input sha256s, selected start, KKT verdicts, negative predictions |
| `<results folder name>.kinopt.zip` | The [run bundle](../bundle.md) |

`Estimated` holds the prediction after the prediction transform. The `Summary` sheet has the objective of the
configured loss in the row `Objective (<loss_type>)`, the unweighted sum of squared residuals in the row "SSE", and
the rows "Prediction transform", "Method" and "Sites with a negative prediction". The workbook is copied into
`paths.ode_data_dir` only with `--copy_to_ode_data_dir`.

---

## `kinopt.fitanalysis`

`kinopt.fitanalysis` provides post-fit analysis helpers for reviewing optimization outputs (goodness of fit, PCA and
t-SNE of the parameters, parameter distributions, kinase-substrate tables). It runs at the end of `kinopt.local`
on that run's workbook. To run it again on an existing results folder (the workbook at the top of
`paths.results_dir`), use `python -m kinopt.fitanalysis` or the task `pixi run kinopt-fitanalysis`.

---

## `kinopt.optimality`

`kinopt.optimality` checks the results against the constraints within a tolerance (Σα = 1 per site, Σβ = 1 per
kinase, 0 ≤ α ≤ 1, β within its bounds) and summarizes residuals and observed values, used to inspect
optimization results after a run.
