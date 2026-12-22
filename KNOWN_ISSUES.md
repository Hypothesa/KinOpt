# Known issues

Scientific and correctness issues that change results. Fixed issues stay listed with the affected versions.

| ID | Affected versions | Short description | State |
|---|---|---|---|
| KO1 | 0.10.0, 0.11.0, and the code before the first release | The default loss (`weighted`) lets the solver stop far from the best fit when all sites are equal, or nearly equal, at a time point | Fixed in 0.12.0 (`loss_version = 2`) |

## KO1: the weighted loss stops too early

**Defect.** The `weighted` loss weights time point *t* by $w_t = 1/(\mathrm{Var}_t + 10^{-8})$, where $\mathrm{Var}_t$ is the variance over
the sites, and divided the sum by $n \sum_t w_t$. Where all sites have the same value, $w_t$ is $10^8$. It then dominates the divisor,
and the misfit at all other times is divided by about $10^8$. The solver stops when the loss changes by less than $10^{-12}$, and the
KKT check has a tolerance of $10^{-5}$, so both passed after a few iterations, wherever the start happened to be.

**Who is affected.** Fits with `loss_type = "weighted"` (the default) on data with a time point at which the fitted sites are equal or
nearly equal: for example at the first time of fold changes that all start at 1, or where all curves cross. Data whose sites
differ at every time are not affected in this way. The other
losses are not affected.

**What was wrong.** α and β, and everything computed from them. More starts do not help. The run looked good: a very small objective,
and every start accepted. On invented data with known shares, a share of 0.4 was fitted as 1.0.

**How to recognize an affected run.** Its objective (Summary sheet, `Objective (weighted)`) is far smaller than its MSE, for example
1e-7 against 1e-2. An objective of the size of the MSE suggests that no single time point dominates, but only a new fit shows whether
the weights change.

**Fix.** The divisor is now $n \sum_t w_t \mathrm{Var}_t$ (`loss_version = 2`). The minimum is at the same α and β, but the loss is
about 1 for a prediction that equals the mean of the sites, so the solver's and the KKT tolerances mean what they should. If the sites
do not differ at any time (or there is only one site), the run stops with an error; use `loss_type = "base"` then.

**What to do.** Check your fits. This command fits the same data with both versions and lists every α and β that changes by more than 0.05
(in a clone of the repository):

```bash
pixi run -e dev compare-loss STUDY                                    # a study folder
pixi run -e dev compare-loss --config config.toml                     # the files of a config.toml
pixi run -e dev compare-loss --input1 input1.csv --input2 input2.csv  # the files of 0.11.0 and earlier
```

Objective values of the two versions are not comparable. `loss_version = 1` keeps the old scaling, only to reproduce an old run: the fit
and the selected start are those of 0.11.0, but the convergence and KKT checks are made on the new scale, so a stalled fit is
reported as not converged. A bundle without the manifest field `loss` (schema 1.0) has version 1.
