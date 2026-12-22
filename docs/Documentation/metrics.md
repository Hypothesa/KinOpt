# Metrics and Diagnostics

KinOpt uses an optimization loss and post-fit diagnostics to evaluate kinase-phosphorylation fits.

---

## Optimization losses (`loss_type`)

With residuals $d_{it} = P_{it} - \hat P_{it}$ (observed minus the fitted prediction, after the prediction
transform) over $n$ sites and the time
points $t$ (`kinopt/local/objfn/minfn.py`):

| `loss_type` | Objective |
|---|---|
| `base` | $\frac{1}{n} \sum_{i,t} d_{it}^2$ |
| `weighted` (default) | $\sum_{i,t} w_t\, d_{it}^2 \,/\, \big(n \sum_t w_t V_t\big)$ with $V_t = \operatorname{Var}_i P_{it}$ and $w_t = 1 / (V_t + 10^{-8})$ |
| `softl1` | $\frac{1}{n} \sum_{i,t} 2\big(\sqrt{1 + d_{it}^2/2} - 1\big)$ |
| `cauchy` | $\frac{1}{n} \sum_{i,t} \log\big(1 + d_{it}^2/2\big)$ |
| `arctan` | $\frac{1}{n} \sum_{i,t} \arctan\big(d_{it}^2\big)$ |

The `weighted` loss is about 1 when the prediction equals the mean of the sites at every time, whatever the data. It needs sites that
differ: with one site, or sites that are always equal, the run stops.

This is `loss_version = 2`. Until 0.11.0 the divisor was $n \sum_t w_t$ (`loss_version = 1`), which let the solver stop far from the best
fit when all sites are equal at a time point ([known issue KO1](https://github.com/bibymaths/KinOpt/blob/main/KNOWN_ISSUES.md)). Objective values of the two versions are not comparable. Version 1
is kept only to reproduce old runs, and its convergence and KKT checks are made on the scale of version 2.

An unknown `loss_type` is rejected on the command line; in code it falls back to `base`.

---

## Summary sheet

The `Summary` sheet of `kinopt_results.xlsx` reports the solver status, iterations and function evaluations, the
objective value, and MSE, RMSE, MAE, MAPE and R² of the fitted prediction against the observed series (unweighted,
over all sites and time points). The row `Objective (<loss_type>)` (e.g. "Objective (weighted)") holds the
objective value of the configured loss; the row "SSE" holds the unweighted sum of squared residuals over all sites
and time points (until 0.10.0 the "SSE" row held the objective value,
[issue #5](https://github.com/bibymaths/KinOpt/issues/5)).

---

## Fit Analysis

`kinopt.fitanalysis` provides post-fit helpers for reviewing optimization results. It runs after `kinopt.local` has
written the results workbook.

---

## Constraint check

`kinopt.optimality` checks the results against the constraints (sums to one and bounds, within a tolerance of
1e-10), logs any violation, and summarizes the residuals and the observed values. It computes no KKT conditions
and no sensitivities.

---

## Curve Similarity

`kinopt similarity <results_dir>` (library: `kinopt.analysis.curve_similarity`) writes the discrete Fréchet distance
between the observed and estimated series of every site; the run bundle carries the same numbers in the table
`curve_similarity`.
