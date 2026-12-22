"""Excel workbook and parameter archive export for kinopt.local."""

import numpy as np
import pandas as pd
from kinopt.local.config import constants
from kinopt.local.exporter.helpers import build_genes_data
from kinopt.local.exporter.plotout import *
from kinopt.local.config.logconf import LazyLogger
from kinopt.local.utils.timecols import format_time
from kinopt.inputs.ids import site_id

logger = LazyLogger()


def output_results(P_initial, P_init_dense, P_estimated, residuals, alpha_values, beta_values,
                   result, mse, rmse, mae, mape, r_squared, loss_type="weighted", out_file=None, out_dir=None,
                   time_points=None, plots=True, summary_extra=None, genes=None, conditional=None,
                   beta_status=None, baseline=None, high_baseline=None):
    """Log the fit, draw the per-gene plots and write the results workbook.

    Writes ``OUT_FILE`` with the sheets "Alpha Values", "Beta Values", "Summary", "Observed",
    "Estimated" and "Residuals", and saves fit and residual plots for each gene to ``OUT_DIR``.
    The Summary sheet holds the objective value of the selected loss (``result.fun``) in the row
    "Objective (<loss_type>)", and the unweighted sum of squared residuals in the row "SSE".

    Args:
        P_initial (dict): Site data keyed by ``(gene, psite)``, in row order.
        P_init_dense (ndarray): Observed series, shape (n_sites, n_time).
        P_estimated (ndarray): Estimated series, shape (n_sites, n_time).
        residuals (ndarray): Observed minus estimated, shape (n_sites, n_time).
        alpha_values (dict): Maps ``(gene, psite)`` to ``{kinase: alpha}``.
        beta_values (dict): Maps ``(kinase, psite)`` to beta.
        result (object): Optimizer result with ``success``, ``message``, ``nit``, ``nfev`` and ``fun``
            (SciPy ``OptimizeResult`` or the JAXopt result object of ``run_optimization``).
        mse (float): Mean squared error.
        rmse (float): Root mean squared error.
        mae (float): Mean absolute error.
        mape (float): Mean absolute percentage error, in percent.
        r_squared (float): Coefficient of determination.
        loss_type (str): Loss used for the objective; names the "Objective (<loss_type>)" row.
        out_file (str | Path | None): Results workbook; defaults to ``OUT_FILE`` from config.toml.
        out_dir (str | Path | None): Folder for the per-gene plots; defaults to ``OUT_DIR`` from config.toml.
        time_points (array | None): Times in minutes, for the plots and the column headers of the series sheets;
            defaults to ``TIME_POINTS`` from config.toml.
        genes (dict | None): Gene symbol per accession, written next to the ids for display.
        conditional (set | None): ``(gene, psite)`` of the sites that lost a kinase without data; the "Conditional"
            column of "Alpha Values" is true for their weights.
        beta_status (dict | None): Per kinase, how its beta came about (``fitted``, ``fixed_single_series`` or
            ``declared_drive``): the "Status" column of "Beta Values".
        baseline (dict | None): Baseline share per ``(gene, psite)``: the columns "Baseline Share" and "Baseline High" of
            "Alpha Values"; None: not fitted, no such columns.
        high_baseline (set | None): The sites whose baseline share is flagged as high.
        plots (bool): Draw the per-gene plots.
        summary_extra (dict | None): Further Summary rows (metric name -> value), e.g. the prediction transform.
    """
    out_file = constants.OUT_FILE if out_file is None else out_file
    out_dir = constants.OUT_DIR if out_dir is None else out_dir
    time_points = constants.TIME_POINTS if time_points is None else time_points
    genes = genes or {}
    conditional = conditional or set()
    beta_status = beta_status or {}
    logger.info("Optimized Alpha values:")
    for (gene, psite), kinases in alpha_values.items():
        logger.info(f"Protein {gene}, Psite {psite}:")
        for kinase, value in kinases.items():
            logger.info(f"  Kinase {kinase}: {value:.2f}")
    logger.info("Optimized Beta values:")
    for (kinase, psite), value in beta_values.items():
        logger.info(f"Kinase {kinase}, Psite {psite}: {value:.2f}")
    logger.info("--- Optimization Summary ---")
    logger.info(f"Success: {'Success' if result.success else 'Failure'}")
    logger.info(f"Message: {result.message}")
    logger.info(f"Iterations: {result.nit}")
    logger.info(f"Function Evaluations: {result.nfev}")
    logger.info(f"Objective value: {result.fun:.6g}")
    logger.info("--- Error Metrics ---")
    logger.info(f"MSE: {mse:.2f}")
    logger.info(f"RMSE: {rmse:.2f}")
    logger.info(f"MAE: {mae:.2f}")
    logger.info(f"MAPE: {mape:.2f}%")
    logger.info(f"R-squared: {r_squared:.2f}")

    genes_data = build_genes_data(P_initial, P_init_dense, P_estimated, residuals)

    # For each gene, call the plotting functions.
    for gene, data in genes_data.items():
        if not plots:
            break
        plot_fits_for_gene(gene, data, time_points, out_dir=out_dir)
        plot_cumulative_residuals(gene, data, time_points, out_dir=out_dir)
        plot_autocorrelation_residuals(gene, data, time_points, out_dir=out_dir)
        plot_histogram_residuals(gene, data, time_points, out_dir=out_dir)
        plot_qqplot_residuals(gene, data, time_points, out_dir=out_dir)

    # Write results to Excel.
    output_file = out_file
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        alpha_list = []
        for (gene, psite), kinases in alpha_values.items():
            for kinase, value in kinases.items():
                alpha_list.append({'Gene': gene, 'Psite': psite, 'Kinase': kinase, 'Alpha': value,
                                   'Site ID': site_id(gene, psite), 'Gene Symbol': genes.get(gene),
                                   'Kinase Symbol': genes.get(kinase), 'Conditional': (gene, psite) in conditional,
                                   **({} if baseline is None else {
                                       'Baseline Share': baseline[(gene, psite)],
                                       'Baseline High': (gene, psite) in (high_baseline or set())})})
        pd.DataFrame(alpha_list).to_excel(writer, sheet_name="Alpha Values", index=False)

        beta_list = []
        for (kinase, psite), value in beta_values.items():
            beta_list.append({'Kinase': kinase, 'Psite': psite, 'Beta': value, 'Site ID': site_id(kinase, psite),
                              'Kinase Symbol': genes.get(kinase), 'Status': beta_status.get(kinase)})
        pd.DataFrame(beta_list).to_excel(writer, sheet_name="Beta Values", index=False)

        summary = {
            'Metric': ["Success", "Message", "Iterations", "Function Evaluations", f"Objective ({loss_type})", "SSE",
                       "MSE", "RMSE", "MAE", "MAPE", "R-squared"],
            'Value': [("Success" if result.success else "Failure"), result.message, result.nit, result.nfev, result.fun,
                      float(np.sum(np.asarray(residuals, dtype=float) ** 2)), mse, rmse, mae, mape, r_squared]
        }
        for metric, value in (summary_extra or {}).items():
            summary['Metric'].append(metric)
            summary['Value'].append(value)
        pd.DataFrame(summary).to_excel(writer, sheet_name="Summary", index=False)

        # Time columns are named by their time in minutes.
        timepoints = [format_time(t) for t in time_points]
        ids_df = pd.DataFrame({'Site ID': [site_id(g, p) for g, p in P_initial],
                               'Gene Symbol': [genes.get(g) for g, _ in P_initial]})

        # The Observed sheet keys rows by "GeneID"; Estimated and Residuals use "Gene".
        observed_keys_df = pd.DataFrame(list(P_initial.keys()), columns=["GeneID", "Psite"])
        observed_df = pd.DataFrame(P_init_dense, columns=timepoints)
        observed_df = pd.concat([observed_keys_df, observed_df, ids_df], axis=1)
        observed_df.to_excel(writer, sheet_name="Observed", index=False)

        estimated_keys_df = pd.DataFrame(list(P_initial.keys()), columns=["Gene", "Psite"])
        estimated_df = pd.DataFrame(P_estimated, columns=timepoints)
        estimated_df = pd.concat([estimated_keys_df, estimated_df, ids_df], axis=1)
        estimated_df.to_excel(writer, sheet_name="Estimated", index=False)

        residuals_keys_df = pd.DataFrame(list(P_initial.keys()), columns=["Gene", "Psite"])
        residuals_df = pd.DataFrame(residuals, columns=timepoints)
        residuals_df = pd.concat([residuals_keys_df, residuals_df, ids_df], axis=1)
        residuals_df.to_excel(writer, sheet_name="Residuals", index=False)


def export_params_npz(outcomes, path, params=None, baseline_share=None):
    """Save the parameters of all multistart runs to a compressed ``.npz`` file.

    The archive holds ``params`` (n_starts, n_params), ``fun``, ``seed`` and ``start_id`` (one entry per
    start, in the order of ``outcomes``).

    Args:
        outcomes (list): ``StartOutcome`` objects from ``multistart_run_optimization``.
        path (str | Path): Output file path.
        params (ndarray | None): Parameters to save instead of the fitted vectors: with a baseline, the reported α and β,
            so that the columns are those of the workbook's sheets.
        baseline_share (ndarray | None): Baseline share per start and site, saved as ``baseline_share``.
    """
    np.savez_compressed(
        path,
        params=np.stack([o.optimized_params for o in outcomes]) if params is None else params,
        **({} if baseline_share is None else {"baseline_share": baseline_share}),
        fun=np.array([o.fun for o in outcomes]),
        seed=np.array([o.seed for o in outcomes]),
        start_id=np.array([o.start_id for o in outcomes])
    )
