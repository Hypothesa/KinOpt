"""Post-fit analysis pipeline for the KinOpt results workbook.

`optimization_performance` is called at the end of `kinopt.local`, and by `python -m kinopt.fitanalysis` on an
existing results folder.
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler

from kinopt.fitanalysis.helpers.postfit import goodnessoffit, reshape_alpha_beta, perform_pca, plot_pca, perform_tsne, \
    additional_plots, create_sankey_from_network, important_connections
from kinopt.local.config import constants


def optimization_performance(file_path=None, out_dir=None):
    """Run the post-fit analysis on the results workbook and write plots and tables.

    Reads the sheets 'Alpha Values', 'Beta Values', 'Estimated', 'Observed' and 'Residuals' from `OUT_FILE`,
    then writes to `OUT_DIR`:

    - goodness-of-fit and KL-divergence plots (`goodnessoffit`);
    - per-gene PCA and t-SNE plots of the standardized α and β values (`plot_pca`);
    - parameter distribution and residual plots (`additional_plots`);
    - `kinase_substrate.csv` with columns KinaseID, TargetID, KinaseActivity (the α value) and
      PhosphoSiteID (the phosphosite with underscores removed), and the canonical 'Site ID' with the gene symbols;
    - `sankey.html`, a Sankey diagram of kinase to substrate α weights (`create_sankey_from_network`);
    - `top_connections.csv`, the 20 largest α connections (`important_connections`).

    Args:
        file_path (str | Path | None): Results workbook; defaults to ``OUT_FILE`` from config.toml.
        out_dir (str | Path | None): Folder for the outputs; defaults to ``OUT_DIR`` from config.toml.
    """

    file_path = constants.OUT_FILE if file_path is None else file_path
    output_dir = constants.OUT_DIR if out_dir is None else out_dir
    alpha_values = pd.read_excel(file_path, sheet_name='Alpha Values')
    beta_values = pd.read_excel(file_path, sheet_name='Beta Values')
    estimated_df = pd.read_excel(file_path, sheet_name='Estimated')
    observed_df = pd.read_excel(file_path, sheet_name='Observed')
    residuals_df = pd.read_excel(file_path, sheet_name='Residuals')
    goodnessoffit(estimated_df, observed_df, out_dir=output_dir)
    df = reshape_alpha_beta(alpha_values, beta_values)
    result_df_sorted = perform_pca(df)
    plot_pca(result_df_sorted, 'PCA', out_dir=output_dir)
    numeric_df = df[['Value']].copy()
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(numeric_df)
    tsne_result_df_sorted = perform_tsne(scaled_data, df)
    plot_pca(tsne_result_df_sorted, 'tSNE', out_dir=output_dir)
    additional_plots(df, scaled_data, alpha_values, beta_values, residuals_df, out_dir=output_dir)
    combined_alpha = alpha_values.rename(columns={'Gene': 'Target', 'Kinase': 'Source', 'Alpha': 'Value'})
    combined_alpha['Type'] = 'Alpha'
    data = combined_alpha.dropna(subset=['Source', 'Target'])
    ks = data.rename(columns={
        'Source': 'KinaseID',
        'Target': 'TargetID',
        'Value': 'KinaseActivity',
        'Psite': 'PhosphoSiteID'
    })
    # Removing underscores in the 'PhosphoSiteID' column
    ks['PhosphoSiteID'] = ks['PhosphoSiteID'].str.replace('_', '', regex=False)
    ks = ks[['KinaseID', 'TargetID', 'KinaseActivity', 'PhosphoSiteID', 'Site ID', 'Gene Symbol', 'Kinase Symbol']]
    ks.to_csv(f'{output_dir}/kinase_substrate.csv')
    create_sankey_from_network(output_dir, data, "Phosphorylation Connections")
    important_connections(output_dir, data)

