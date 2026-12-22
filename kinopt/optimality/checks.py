"""Constraint checks and summary statistics on the KinOpt results workbook.

Reads the results workbook written by `kinopt.local` (`OUT_FILE`) and checks the fitted parameters against
KinOpt's constraints, within a tolerance: Σα = 1 per (gene, phosphosite), Σβ = 1 per kinase, 0 <= α <= 1 and
β within its bounds. It also summarizes the residuals (observed minus estimated) and the observed values, logs
the results (also as LaTeX tables), and saves `constraint_residuals.png` and `observed_range.png` to `OUT_DIR`.

It computes no KKT conditions; those are in `kinopt.optimality.kkt_diagnostics` (issue #8). The entry point is
`post_optimization_results`, called at the end of `kinopt.local`. Until KinOpt 0.10 this module was
`kinopt.optimality.KKT`; that deprecated alias was removed in 0.11.0.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from kinopt.local.config import constants
from kinopt.local.utils.timecols import time_columns
from kinopt.local.config.logconf import LazyLogger

logger = LazyLogger()

#: Largest |sum - 1| or bound excess that is not reported as a violation (rounding error of float sums).
CONSTRAINT_TOL = 1e-10


def generate_latex_table(summary_dict, table_caption, table=None):
    """Format a summary dictionary as a two-column LaTeX table (Metric, Value).

    Args:
        summary_dict (dict): Metric names mapped to values; one table row per entry.
        table_caption (str): Caption for the table.
        table (str): Unused.

    Returns:
        str: LaTeX source of a `table` environment with a `tabular` and the caption.
    """
    latex_table = "\n\\begin{table}[H]\n\\centering\n\\begin{tabular}{|l|c|}\\hline\n"
    latex_table += "Metric & Value \\\\ \\hline\n"
    for key, value in summary_dict.items():
        latex_table += f"{key} & {value} \\\\ \\hline\n"
    latex_table += "\\end{tabular}\n"
    latex_table += f"\\caption{{{table_caption}}}\n\\end{table}\n"
    return latex_table


def log_constraint_check(results, logger_obj=None):
    """Log the result of the constraint check at INFO level.

    Args:
        results (dict): The dictionary returned by `process_excel_results`.
        logger_obj (logging.Logger): Logger to write to. Defaults to the module logger.
    """
    log = logger_obj or logger
    tol = results["tolerance"]
    a, b, bounds = (results["alpha_constraint_violations"], results["beta_constraint_violations"],
                    results["bound_violations"])
    log.info(f"Constraint check (tolerance {tol:g}): max |sum(alpha) - 1| per site "
             f"{results['alpha_sum_residuals'].max():.3g}, max |sum(beta) - 1| per kinase "
             f"{results['beta_sum_residuals'].max():.3g}; violations: {len(a)} sites, {len(b)} kinases, "
             f"{len(bounds)} bounds")
    for index, value in a.items():
        log.info(f"  sum(alpha) - 1 = {value:.3g} at {index}")
    for index, value in b.items():
        log.info(f"  sum(beta) - 1 = {value:.3g} for {index}")
    for row in bounds.itertuples(index=False):
        log.info(f"  {row.parameter} {row.label} = {row.value:.6g} outside [{row.lower:g}, {row.upper:g}]")


def plot_constraint_residuals(results, out_dir):
    """Plot |Σα − 1| per site and |Σβ − 1| per kinase, with the tolerance line; residuals above it are red.

    Saves `constraint_residuals.png` in `out_dir`. Zero residuals are drawn at the tolerance floor of the
    logarithmic axis.

    Args:
        results (dict): The dictionary returned by `process_excel_results`.
        out_dir (str | Path): Directory to save the plot in.
    """
    tol = results["tolerance"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    for ax, key, title in ((axes[0], "alpha_sum_residuals", r"$|\sum_k \alpha - 1|$ per site"),
                           (axes[1], "beta_sum_residuals", r"$|\sum_j \beta - 1|$ per kinase")):
        res = results[key]
        labels = [" ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in res.index]
        values = np.maximum(res.to_numpy(dtype=float), tol * 1e-3)
        ax.bar(range(len(values)), values, color=["red" if v > tol else "dodgerblue" for v in values])
        ax.axhline(tol, color="black", linestyle="--", linewidth=1, label=f"tolerance {tol:g}")
        ax.set_yscale("log")
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(str(Path(out_dir) / "constraint_residuals.png"), dpi=300)
    plt.close(fig)


def plot_observed_range(observed_by_site, out_dir):
    """Plot the range (min to max) of the observed values per protein, with the mean marked.

    The per-site statistics are averaged over the phosphosites of each gene. Saves `observed_range.png` in
    `out_dir`.

    Args:
        observed_by_site (DataFrame): Columns 'GeneID', 'Psite', 'Observed Mean', 'Observed Max', 'Observed Min',
            as built by `process_excel_results`.
        out_dir (str | Path): Directory to save the plot in.
    """
    summary = observed_by_site.groupby("GeneID")[["Observed Mean", "Observed Max", "Observed Min"]].mean()
    summary = summary.sort_values(by="Observed Mean", ascending=True)
    y = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(y, summary["Observed Max"] - summary["Observed Min"], left=summary["Observed Min"],
            color="lightgreen", label="min to max")
    ax.plot(summary["Observed Mean"], y, "o", color="dodgerblue", label="mean")
    ax.set_yticks(y)
    ax.set_yticklabels(summary.index)
    ax.set_xlabel("Observed value")
    ax.set_ylabel("Proteins")
    ax.legend()
    fig.tight_layout()
    fig.savefig(str(Path(out_dir) / "observed_range.png"), dpi=300)
    plt.close(fig)


def process_excel_results(file_path=None, beta_bounds=None, tol=CONSTRAINT_TOL, high_threshold=0.75):
    """Read the results workbook, check the constraints and summarize residuals and observed values.

    Reads the sheets 'Alpha Values', 'Beta Values', 'Estimated' and 'Observed', then:

    - computes |Σα − 1| per ('Gene', 'Psite') and |Σβ − 1| per 'Kinase'; residuals above `tol` are violations;
    - checks 0 <= α <= 1 and, if `beta_bounds` is given, `lower <= β <= upper`, each within `tol`;
    - summarizes the residuals (observed minus estimated, time columns) and their
      gradient along time, and the observed values, and logs both as LaTeX tables;
    - lists the sites with an observed value >= `high_threshold` at any time point (each site once).

    Args:
        file_path (str | Path | None): Results workbook. Defaults to `OUT_FILE`.
        beta_bounds (tuple[float, float] | None): Bounds of β; if None, β bounds are not checked.
        tol (float): Tolerance for the sum and bound checks.
        high_threshold (float): Threshold for `sites_with_high_observed_values`.

    Returns:
        dict: Results with keys:

            - 'alpha_values', 'beta_values', 'estimated_values', 'observed_values' (DataFrame): the sheets read.
            - 'tolerance' (float): `tol`.
            - 'alpha_sum_residuals' (Series): Σα − 1 per ('Gene', 'Psite'), absolute value.
            - 'beta_sum_residuals' (Series): Σβ − 1 per 'Kinase', absolute value.
            - 'alpha_constraint_violations' (Series): Σα − 1 (signed) where |Σα − 1| > `tol`.
            - 'beta_constraint_violations' (Series): Σβ − 1 (signed) where |Σβ − 1| > `tol`.
            - 'bound_violations' (DataFrame): columns 'parameter', 'label', 'value', 'lower', 'upper'.
            - 'residual_summary' (dict): max/min/mean of the residuals and of their time gradient.
            - 'observed_summary' (dict): max/min/mean of the observed values.
            - 'observed_by_site' (DataFrame): per-site 'GeneID', 'Psite', 'Observed Mean', 'Observed Max',
              'Observed Min'.
            - 'sites_with_high_observed_values' (list[tuple]): (gene, phosphosite) pairs, each once.
    """
    file_path = constants.OUT_FILE if file_path is None else file_path
    alpha_values = pd.read_excel(file_path, sheet_name='Alpha Values')
    beta_values = pd.read_excel(file_path, sheet_name='Beta Values')
    estimated_values = pd.read_excel(file_path, sheet_name='Estimated')
    observed_values = pd.read_excel(file_path, sheet_name='Observed')

    alpha_dev = alpha_values.groupby(['Gene', 'Psite'], sort=False)['Alpha'].sum() - 1.0
    beta_dev = beta_values.groupby(['Kinase'], sort=False)['Beta'].sum() - 1.0

    bound_rows = []
    for r in alpha_values.itertuples(index=False):
        if r.Alpha < -tol or r.Alpha > 1.0 + tol:
            bound_rows.append(("alpha", f"{r.Gene} {r.Psite} {r.Kinase}", r.Alpha, 0.0, 1.0))
    if beta_bounds is not None:
        lower, upper = beta_bounds
        for r in beta_values.itertuples(index=False):
            if r.Beta < lower - tol or r.Beta > upper + tol:
                psite = "(protein)" if pd.isna(r.Psite) else r.Psite
                bound_rows.append(("beta", f"{r.Kinase} {psite}", r.Beta, lower, upper))
    bound_violations = pd.DataFrame(bound_rows, columns=["parameter", "label", "value", "lower", "upper"])

    observed_matrix = observed_values[time_columns(observed_values.columns, what="Observed")].values
    estimated_matrix = estimated_values[time_columns(estimated_values.columns, what="Estimated")].values
    residuals = observed_matrix - estimated_matrix
    gradients = np.gradient(residuals, axis=1)
    residual_summary = {
        "Max Residual": round(np.max(residuals), 2),
        "Min Residual": round(np.min(residuals), 2),
        "Mean Residual": round(np.mean(residuals), 2),
        "Max Residual Gradient": round(np.max(gradients), 2),
        "Min Residual Gradient": round(np.min(gradients), 2),
        "Mean Residual Gradient": round(np.mean(gradients), 2)
    }
    observed_summary = {
        "Max Observed": round(np.max(observed_matrix), 2),
        "Min Observed": round(np.min(observed_matrix), 2),
        "Mean Observed": round(np.mean(observed_matrix), 2)
    }
    logger.info(generate_latex_table(residual_summary, "Residual Summary"))
    logger.info(generate_latex_table(observed_summary, "Observed Value Summary"))

    observed_by_site = pd.DataFrame({
        "GeneID": observed_values.iloc[:, 0],
        "Psite": observed_values.iloc[:, 1],
        "Observed Mean": observed_matrix.mean(axis=1),
        "Observed Max": np.max(observed_matrix, axis=1),
        "Observed Min": np.min(observed_matrix, axis=1)
    })
    high_rows = np.unique(np.where(observed_matrix >= high_threshold)[0])
    high_sites = [(observed_values.iloc[i, 0], observed_values.iloc[i, 1]) for i in high_rows]

    return {
        "alpha_values": alpha_values,
        "beta_values": beta_values,
        "estimated_values": estimated_values,
        "observed_values": observed_values,
        "tolerance": tol,
        "alpha_sum_residuals": alpha_dev.abs(),
        "beta_sum_residuals": beta_dev.abs(),
        "alpha_constraint_violations": alpha_dev[alpha_dev.abs() > tol],
        "beta_constraint_violations": beta_dev[beta_dev.abs() > tol],
        "bound_violations": bound_violations,
        "residual_summary": residual_summary,
        "observed_summary": observed_summary,
        "observed_by_site": observed_by_site,
        "sites_with_high_observed_values": high_sites,
    }


def post_optimization_results(file_path=None, out_dir=None, beta_bounds=None):
    """Check the constraints of a results workbook, save the plots and log the results.

    Calls `process_excel_results`, saves `constraint_residuals.png` and `observed_range.png`, and logs the
    constraint check.

    Args:
        file_path (str | Path | None): Results workbook. Defaults to `OUT_FILE`.
        out_dir (str | Path | None): Folder for the plots. Defaults to `OUT_DIR`.
        beta_bounds (tuple[float, float] | None): Bounds of β to check; if None, β bounds are not checked.

    Returns:
        dict: The dictionary returned by `process_excel_results`.
    """
    out_dir = constants.OUT_DIR if out_dir is None else out_dir
    results = process_excel_results(file_path, beta_bounds=beta_bounds)
    plot_constraint_residuals(results, out_dir)
    plot_observed_range(results["observed_by_site"], out_dir)
    log_constraint_check(results)
    return results
