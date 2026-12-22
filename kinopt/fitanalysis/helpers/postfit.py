"""Plots and tables for the post-fit analysis of the KinOpt results workbook.

The functions take DataFrames read from the results workbook (sheets 'Alpha Values', 'Beta Values',
'Estimated', 'Observed', 'Residuals') and save figures to `OUT_DIR`; `create_sankey_from_network` and
`important_connections` write to the directory passed to them. Time columns are named by their time in
minutes. Importing the module sets the non-interactive Matplotlib backend 'Agg'.
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.cm as cm
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import entropy
from adjustText import adjust_text
import adjustText
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from kinopt.local.config import constants
from kinopt.local.utils.timecols import time_columns

matplotlib.use('Agg')


def goodnessoffit(estimated, observed, out_dir=None):
    """Plot fitted against observed values and the per-gene Kullback-Leibler divergence.

    Merges the two tables on gene and phosphosite and saves two figures in `OUT_DIR`:

    - `Goodness_of_Fit.png`: fitted against observed values for every site and time point, coloured by gene,
      with the line y = x and bands at ±1.96 and ±2.576 standard deviations of all observed values (labelled
      95% CI and 99% CI). A gene is labelled at its first point outside the ±1.96 band.
    - `kld.png`: KL divergence KL(observed || fitted) per site, with each time series scaled to sum to 1,
      averaged per gene and sorted.

    Args:
        estimated (DataFrame): 'Estimated' sheet with columns 'Gene', 'Psite' and the time columns (minutes).
        observed (DataFrame): 'Observed' sheet with columns 'GeneID', 'Psite' and the time columns (minutes).
        out_dir (str | Path | None): Folder for the output files; defaults to ``OUT_DIR`` from config.toml.
    """
    out_dir = constants.OUT_DIR if out_dir is None else out_dir
    merged_data = estimated.rename(columns={"Gene": "GeneID"}).merge(observed, on=['GeneID', 'Psite'],
                                                                     suffixes=('_est', '_obs'))
    times = time_columns(observed.columns, what="Observed")
    obs_cols, est_cols = [f"{t}_obs" for t in times], [f"{t}_est" for t in times]
    merged_data['Observed_Mean'] = merged_data[obs_cols].mean(axis=1)
    merged_data['Estimated_Mean'] = merged_data[est_cols].mean(axis=1)
    min_val = min(merged_data[obs_cols].values.min(),
                  merged_data[est_cols].values.min())
    max_val = max(merged_data[obs_cols].values.max(),
                  merged_data[est_cols].values.max())
    colors = cm.tab20(range(len(merged_data)))

    ci_color_95 = 'red'
    ci_color_99 = 'gray'
    diagonal_color = 'gray'

    unique_genes_list = merged_data['GeneID'].unique()

    # tab20 has 20 colours; with more genes, colours repeat.
    palette = sns.color_palette("tab20", len(unique_genes_list))

    gene_color_map = {gene: palette[i % len(palette)] for i, gene in enumerate(unique_genes_list)}

    # Band width from the spread of all observed values, not from the residuals.
    overall_std = merged_data[obs_cols].values.std()

    # Normal quantiles for two-sided 95% and 99%.
    ci_offset_95 = 1.96 * overall_std
    ci_offset_99 = 2.576 * overall_std

    plt.figure(figsize=(10, 10))

    plotted_genes = set()
    text_annotations = []  # Never filled, so adjust_text below moves nothing.
    for i, (gene, psite, obs_vals, est_vals) in enumerate(zip(merged_data['GeneID'],
                                                              merged_data['Psite'],
                                                              merged_data[obs_cols].values,
                                                              merged_data[est_cols].values)):
        sorted_indices = np.argsort(obs_vals)
        obs_vals_sorted = obs_vals[sorted_indices]
        est_vals_sorted = est_vals[sorted_indices]

        plt.scatter(obs_vals_sorted, est_vals_sorted, color=gene_color_map[gene], alpha=0.5, s=100, edgecolor='black')

        # Label each gene once, at its first point outside the 95% band.
        for obs, est in zip(obs_vals_sorted, est_vals_sorted):
            if gene not in plotted_genes and (est > obs + ci_offset_95 or est < obs - ci_offset_95):
                plt.text(obs, est, gene, fontsize=8, color=gene_color_map[gene],
                         fontweight='bold', ha='center', va='center',
                         bbox=dict(facecolor='white', edgecolor='black', boxstyle='round'))
                plotted_genes.add(gene)

    adjust_text(text_annotations, arrowprops=dict(arrowstyle='->', color='gray', lw=0.5))

    # Line y = x.
    plt.plot([min_val, max_val], [min_val, max_val], color=diagonal_color, linestyle='-', linewidth=1.5)

    plt.plot([min_val, max_val], [min_val + ci_offset_95, max_val + ci_offset_95], color=ci_color_95, linestyle='--',
             linewidth=1, label='95% CI')
    plt.plot([min_val, max_val], [min_val - ci_offset_95, max_val - ci_offset_95], color=ci_color_95, linestyle='--',
             linewidth=1)
    plt.plot([min_val, max_val], [min_val + ci_offset_99, max_val + ci_offset_99], color=ci_color_99, linestyle='--',
             linewidth=1, label='99% CI')
    plt.plot([min_val, max_val], [min_val - ci_offset_99, max_val - ci_offset_99], color=ci_color_99, linestyle='--',
             linewidth=1)

    # Pad the axis limits by 10% of the data range on each side.
    x_min = merged_data[obs_cols].values.min() - 0.1 * (
            merged_data[obs_cols].values.max() - merged_data[obs_cols].values.min())
    x_max = merged_data[obs_cols].values.max() + 0.1 * (
            merged_data[obs_cols].values.max() - merged_data[obs_cols].values.min())
    y_min = merged_data[est_cols].values.min() - 0.1 * (
            merged_data[est_cols].values.max() - merged_data[est_cols].values.min())
    y_max = merged_data[est_cols].values.max() + 0.1 * (
            merged_data[est_cols].values.max() - merged_data[est_cols].values.min())
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)

    plt.xlabel("Observed")
    plt.ylabel("Fitted")
    plt.title("")
    # plt.legend(loc='best', fontsize='small', ncol=2)
    plt.grid(True, alpha=0.1)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/Goodness_of_Fit.png", dpi=300)
    plt.close()

    # KL divergence: scale each site's series to sum to 1; entropy(p, q) gives KL(p || q).
    normalized_obs = merged_data[obs_cols].div(merged_data[obs_cols].sum(axis=1),
                                                                axis=0)
    normalized_est = merged_data[est_cols].div(merged_data[est_cols].sum(axis=1),
                                                                axis=0)
    kl_divergence = normalized_obs.apply(lambda row: entropy(row, normalized_est.loc[row.name]), axis=1)

    kl_divergence_df = merged_data[['GeneID', 'Psite']].copy()
    kl_divergence_df['KL'] = kl_divergence.values
    kl_divergence_by_gene = kl_divergence_df.groupby('GeneID')['KL'].mean().sort_values()

    plt.figure(figsize=(8, 8))

    indices = kl_divergence_by_gene.index.tolist()
    values = kl_divergence_by_gene.values

    plt.scatter(indices, values, marker='s', linestyle='-', color='blue', label=r"$\bar{x}$")
    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Entropy")
    plt.title('')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{out_dir}/kld.png', dpi=300)
    plt.close()


def reshape_alpha_beta(alpha_values, beta_values):
    """Stack α and β values into one long table with a parameter label per row.

    The label is `α_<Gene>_<Psite>_<Kinase>` for α rows and `β_<Kinase>_<Psite>` for β rows. The name
    columns of both inputs are converted to `str` in place.

    Args:
        alpha_values (DataFrame): 'Alpha Values' sheet with columns 'Gene', 'Psite', 'Kinase' and 'Alpha'.
        beta_values (DataFrame): 'Beta Values' sheet with columns 'Kinase', 'Psite' and 'Beta'.

    Returns:
        DataFrame: Columns 'GeneID' (gene for α, kinase for β), 'Psite', 'Value' and 'Parameter', with α rows
        first and a new 0-based index.
    """
    alpha_values['Gene'] = alpha_values['Gene'].astype(str)
    alpha_values['Psite'] = alpha_values['Psite'].astype(str)
    alpha_values['Kinase'] = alpha_values['Kinase'].astype(str)

    beta_values['Kinase'] = beta_values['Kinase'].astype(str)
    beta_values['Psite'] = beta_values['Psite'].astype(str)

    alpha_values_reshaped = alpha_values[['Gene', 'Psite', 'Alpha']].rename(
        columns={'Gene': 'GeneID', 'Alpha': 'Value'})
    alpha_values_reshaped['Parameter'] = 'α_' + alpha_values['Gene'] + '_' + alpha_values['Psite'] + '_' + \
                                         alpha_values['Kinase']

    beta_values_reshaped = beta_values[['Kinase', 'Psite', 'Beta']].rename(
        columns={'Kinase': 'GeneID', 'Beta': 'Value'})
    beta_values_reshaped['Parameter'] = 'β_' + beta_values['Kinase'] + '_' + beta_values['Psite']

    return pd.concat([alpha_values_reshaped, beta_values_reshaped], ignore_index=True)


def infer_parameter_type(x):
    """Classify a parameter label as α or β from its prefix.

    Args:
        x (str): Parameter label, e.g. `α_GENE_S10_KIN`.

    Returns:
        str: 'Alpha' if the label starts with 'α' or 'alpha', 'Beta' if it starts with 'β' or 'beta'
        (case-insensitive for the words, after stripping whitespace), otherwise 'Unknown'. Non-strings
        give 'Unknown'.
    """
    if not isinstance(x, str):
        return "Unknown"

    x = x.strip()

    if x.startswith("α") or x.lower().startswith("alpha"):
        return "Alpha"

    if x.startswith("β") or x.lower().startswith("beta"):
        return "Beta"

    return "Unknown"


def perform_pca(df):
    """Project the standardized parameter values onto one principal component.

    PCA runs on the single column 'Value' after standardization, so the component equals the standardized
    value up to sign.

    Args:
        df (DataFrame): Output of `reshape_alpha_beta`, with columns 'Parameter' and 'Value' and a 0-based
            index.

    Returns:
        DataFrame: Columns 'Parameter', 'PCA', 'Type' ('Alpha', 'Beta' or 'Unknown') and 'Gene_Psite',
        sorted by 'Gene_Psite' then 'Type'. Despite its name, 'Gene_Psite' holds the gene name for α
        rows and the kinase name for β rows (the text after the first underscore, up to the next one).
    """
    numeric_df = df[['Value']].copy()
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(numeric_df)

    pca = PCA(n_components=1)
    pca_result = pca.fit_transform(scaled_data)

    pca_df = pd.DataFrame(pca_result, columns=['PCA'])
    result_df = pd.concat([df[['Parameter']], pca_df], axis=1)
    result_df["Type"] = result_df["Parameter"].apply(infer_parameter_type)
    result_df['Gene_Psite'] = result_df['Parameter'].str.extract(r'α_(.*?)_|β_(.*)')[0].combine_first(
        result_df['Parameter'].str.extract(r'β_(.*?)_')[0]
    )
    return result_df.sort_values(by=['Gene_Psite', 'Type'])


def plot_pca(result_df_sorted, y_axis_column, out_dir=None):
    """Save one scatter plot of PCA or t-SNE values per 'Gene_Psite' group.

    α points use an upward triangle and β points a downward triangle. Each point is labelled with up to three
    underscore-separated fields of its parameter label (from the third field for α, from the second for β),
    and the labels are spread with adjustText. Each figure is saved as `<y_axis_column>_<Gene_Psite>.png` in `OUT_DIR`.

    Args:
        result_df_sorted (DataFrame): Output of `perform_pca` or `perform_tsne`.
        y_axis_column (str): Column to plot on the y axis, 'PCA' or 'tSNE'.
        out_dir (str | Path | None): Folder for the output files; defaults to ``OUT_DIR`` from config.toml.
    """

    out_dir = constants.OUT_DIR if out_dir is None else out_dir
    for gene_psite, group in result_df_sorted.groupby('Gene_Psite'):
        plt.figure(figsize=(8, 8))
        alpha_marker = '^'
        beta_marker = 'v'

        texts = []
        for param_type, marker in [('Alpha', alpha_marker), ('Beta', beta_marker)]:
            subset = group[group['Type'] == param_type]
            if not subset.empty:
                plt.scatter(subset['Parameter'], subset[y_axis_column], alpha=0.7, marker=marker, label=param_type)
                for _, row in subset.iterrows():
                    if param_type == 'Alpha':
                        label = "_".join(row['Parameter'].split('_')[2:5])
                    else:
                        label = "_".join(row['Parameter'].split('_')[1:4])
                    texts.append(plt.text(row['Parameter'], row[y_axis_column], label, fontsize=8, alpha=0.7))

        adjustText.adjust_text(
            texts, arrowprops=dict(arrowstyle="-", color='gray', alpha=0.5, lw=0.5, shrinkA=5, shrinkB=5)
        )
        plt.title(f'{gene_psite}', fontsize=12)
        plt.ylabel(y_axis_column, fontsize=8)
        plt.xticks([])
        plt.legend(title='Type', fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{out_dir}/{y_axis_column}_{gene_psite}.png', format='png', dpi=300)
        plt.close()


def perform_tsne(scaled_data, df):
    """Embed the scaled parameter values in one dimension with t-SNE.

    Uses scikit-learn `TSNE` with one component, perplexity 30 (at most the number of rows minus one, which
    t-SNE requires for small problems), 1000 iterations and `random_state=42`. Values that are all equal are
    placed at 0.

    Args:
        scaled_data (ndarray): Standardized 'Value' column of `df`, shape (n, 1).
        df (DataFrame): Output of `reshape_alpha_beta`, row-aligned with `scaled_data` and with a 0-based
            index.

    Returns:
        DataFrame: Columns 'Parameter', 'tSNE', 'Type' and 'Gene_Psite' (as in `perform_pca`), sorted by
        'Gene_Psite' then 'Type'.
    """
    if np.ptp(scaled_data) == 0:  # one value, or all equal: nothing to embed, and scikit-learn crashes on it
        tsne_result = np.zeros((len(scaled_data), 1))
    else:
        tsne = TSNE(n_components=1, perplexity=min(30, len(scaled_data) - 1), max_iter=1000, random_state=42)
        tsne_result = tsne.fit_transform(scaled_data)

    tsne_df = pd.DataFrame(tsne_result, columns=['tSNE'])
    tsne_result_df = pd.concat([df[['Parameter']], tsne_df], axis=1)
    tsne_result_df["Type"] = tsne_result_df["Parameter"].apply(infer_parameter_type)
    tsne_result_df['Gene_Psite'] = tsne_result_df['Parameter'].str.extract(r'α_(.*?)_|β_(.*)')[0].combine_first(
        tsne_result_df['Parameter'].str.extract(r'β_(.*?)_')[0]
    )
    return tsne_result_df.sort_values(by=['Gene_Psite', 'Type'])


def additional_plots(df, scaled_data, alpha_values, beta_values, residuals_df, out_dir=None):
    """Save distribution plots of α and β and summary plots of the residuals.

    Writes these files to `OUT_DIR`:

    - `distribution_parameters.png`: KDE of α and β values.
    - `boxplot_parameters.png`: box plot of α and β values.
    - `cdf_parameters.png`: empirical CDF of α and β values.
    - `violin_parameters.png`: split violin plot of α (by gene) and β (by kinase).
    - `time_residuals.png`: heatmap of residuals, gene by time point.
    - `variance_residuals.png`: residual variance per time point, top 5 highlighted.
    - `error_trends.png`: mean absolute residual per time point, 3 highest and 3 lowest marked.
    - `residual_profiles.png`: summed residuals per gene, sorted, top 5 and bottom 5 coloured.

    Args:
        df (DataFrame): Output of `reshape_alpha_beta`.
        scaled_data (ndarray): Unused.
        alpha_values (DataFrame): 'Alpha Values' sheet with columns 'Gene' and 'Alpha'.
        beta_values (DataFrame): 'Beta Values' sheet with columns 'Kinase' and 'Beta'.
        residuals_df (DataFrame): 'Residuals' sheet with column 'Gene' and the time columns (minutes).
        out_dir (str | Path | None): Folder for the output files; defaults to ``OUT_DIR`` from config.toml.
    """
    out_dir = constants.OUT_DIR if out_dir is None else out_dir
    alpha_df = df[df['Parameter'].str.startswith('α')]
    beta_df = df[df['Parameter'].str.startswith('β')]

    plt.figure(figsize=(8, 8))
    sns.kdeplot(alpha_df['Value'], color='blue', label='α', fill=True)
    sns.kdeplot(beta_df['Value'], color='green', label='β', fill=True)
    plt.title('')
    plt.xlabel('Value')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{out_dir}/distribution_parameters.png', format='png', dpi=300)
    plt.close()

    # Box plot grouped by the first character of the label (α or β).
    plt.figure(figsize=(8, 8))
    sns.boxplot(
        x='Type',
        y='Value',
        data=pd.concat([alpha_df, beta_df]).assign(Type=lambda df: df['Parameter'].str[0])
    )
    plt.title('')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/boxplot_parameters.png', format='png', dpi=300)
    plt.close()

    plt.figure(figsize=(8, 8))
    sns.ecdfplot(alpha_df['Value'], color='blue', label='α')
    sns.ecdfplot(beta_df['Value'], color='green', label='β')
    plt.title('')
    plt.xlabel('Value')
    plt.ylabel('CDF')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{out_dir}/cdf_parameters.png', format='png', dpi=300)
    plt.close()

    alpha_data = alpha_values[['Gene', 'Alpha']].rename(columns={'Gene': 'Group', 'Alpha': 'Value'})
    alpha_data['Parameter'] = r'$\alpha$'
    beta_data = beta_values[['Kinase', 'Beta']].rename(columns={'Kinase': 'Group', 'Beta': 'Value'})
    beta_data['Parameter'] = r'$\beta$'
    combined_data = pd.concat([alpha_data, beta_data])
    sorted_data = combined_data.sort_values(by='Value')

    plt.figure(figsize=(8, 8))
    sns.violinplot(data=sorted_data, y='Group', x='Value', hue='Parameter', split=True, palette='tab20', orient='h')
    plt.yticks(rotation=0)
    plt.title("")
    plt.xlabel("Estimated Values")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{out_dir}/violin_parameters.png', format='png', dpi=300)
    plt.close()

    time_cols = time_columns(residuals_df.columns, what="Residuals")
    residuals_df = residuals_df.rename(columns={c: str(c) for c in time_cols})  # category axes, not numbers
    time_cols = [str(c) for c in time_cols]

    heatmap_data = residuals_df.set_index('Gene')[time_cols]

    # Heatmap of residuals, gene by time point.
    plt.figure(figsize=(8, 8))
    sns.heatmap(
        heatmap_data,
        cmap='viridis',
        annot=False,
        cbar_kws={'label': 'Magnitude'}
    )
    plt.title("")
    plt.xlabel("Time (min)")
    plt.ylabel("Group")
    plt.tight_layout()
    plt.savefig(f'{out_dir}/time_residuals.png', format='png', dpi=300)
    plt.close()

    # Variance of residuals across genes, per time point.
    time_point_variance = residuals_df.set_index('Gene')[time_cols].var(axis=0)

    top_5_variances = time_point_variance.nlargest(5)

    plt.figure(figsize=(8, 8))
    bars = plt.bar(time_point_variance.index, time_point_variance, color='lightblue', edgecolor='black')
    for time_point in top_5_variances.index:
        bars[time_point_variance.index.get_loc(time_point)].set_color('coral')

    plt.title("")
    plt.xlabel("Time (min)")
    plt.ylabel(r"$\mathrm{Var}(\text{residuals})$")
    plt.xticks(rotation=45)

    for time_point, variance in top_5_variances.items():
        plt.text(time_point_variance.index.get_loc(time_point), variance + 0.01, f"{variance:.2f}",
                 ha='center', va='bottom', fontsize=8, color='black')

    plt.tight_layout()
    plt.savefig(f'{out_dir}/variance_residuals.png', format='png', dpi=300)
    plt.close()

    # Mean absolute residual across genes, per time point.
    mean_absolute_error = residuals_df[time_cols].abs().mean(axis=0)

    top_3_highest_mae = mean_absolute_error.nlargest(3)
    top_3_lowest_mae = mean_absolute_error.nsmallest(3)

    plt.figure(figsize=(8, 8))
    plt.plot(mean_absolute_error.index, mean_absolute_error, marker='o', color='lightblue', linestyle='-')

    # Highest 3: red upward triangles; lowest 3: green downward triangles.
    for time_point, value in top_3_highest_mae.items():
        plt.scatter(mean_absolute_error.index.get_loc(time_point), value, color='red', s=100, marker='^', zorder=5)
    for time_point, value in top_3_lowest_mae.items():
        plt.scatter(mean_absolute_error.index.get_loc(time_point), value, color='green', s=100, marker='v', zorder=5)

    plt.title("")
    plt.xlabel("Time (min)")
    plt.ylabel("MAE")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{out_dir}/error_trends.png', format='png', dpi=300)
    plt.close()

    # Signed residuals summed over time points, per gene.
    residual_profiles = residuals_df.set_index('Gene')[time_cols].sum(axis=1)

    sorted_residual_profiles = residual_profiles.sort_values(ascending=False)
    top_5_residuals = sorted_residual_profiles.head(5)
    bottom_5_residuals = sorted_residual_profiles.tail(5)

    plt.figure(figsize=(8, 8))

    top_colors = ['red', 'blue', 'green', 'orange', 'purple']
    bottom_colors = ['cyan', 'magenta', 'yellow', 'brown', 'pink']
    default_color = 'teal'

    for index, (gene, value) in enumerate(sorted_residual_profiles.items()):
        if gene in top_5_residuals.index:
            color_index = top_5_residuals.index.tolist().index(gene)
            plt.bar(index, value, color=top_colors[color_index], edgecolor='black',
                    label=gene if gene not in plt.gca().get_legend_handles_labels()[1] else None)
        elif gene in bottom_5_residuals.index:
            color_index = bottom_5_residuals.index.tolist().index(gene)
            plt.bar(index, value, color=bottom_colors[color_index], edgecolor='black',
                    label=gene if gene not in plt.gca().get_legend_handles_labels()[1] else None)
        else:
            plt.bar(index, value, color=default_color, edgecolor='black')

    # Only the top 5 and bottom 5 bars carry a label, so the legend lists just those genes.
    plt.legend(title="Protein")

    plt.xticks([], [])
    plt.title("")
    plt.ylabel("Cumulative Residuals")
    plt.tight_layout()
    plt.savefig(f'{out_dir}/residual_profiles.png', format='png', dpi=300)
    plt.close()


def create_sankey_from_network(output_dir, data, title):
    """Save a Plotly Sankey diagram of source-to-target connections as `sankey.html`.

    Each row of `data` becomes one link with width |Value| x 100. Source nodes are green if their label
    contains 'Kinase' and red otherwise; target nodes are gray. Link colours come from the tab20 colormap,
    and a Viridis colour bar for |Value| is added beside the diagram.

    Args:
        output_dir (str | Path): Directory to write `sankey.html` to.
        data (DataFrame): Connections with columns 'Source' (e.g. kinase), 'Target' (e.g. substrate gene)
            and 'Value' (e.g. α).
        title (str): Diagram title.
    """
    nodes = []
    links = []

    # Node label -> position in `nodes`.
    node_indices = {}
    index = 0

    # The colormap is normalized on |Value|, but it is applied to |Value| x 100 below, so most links get
    # the colour at the top of the range. The colour bar uses Viridis, not tab20.
    cmap = plt.cm.tab20
    norm = mcolors.Normalize(vmin=data['Value'].abs().min(), vmax=data['Value'].abs().max())

    for _, row in data.iterrows():
        source = row['Source']
        target = row['Target']
        value = abs(row['Value']) * 100  # Absolute value scaled by 100 as the link width

        if source not in node_indices:
            nodes.append({"label": source, "color": "green" if "Kinase" in source else "red"})
            node_indices[source] = index
            index += 1
        if target not in node_indices:
            nodes.append({"label": target, "color": "gray"})
            node_indices[target] = index
            index += 1

        flow_color = mcolors.rgb2hex(cmap(norm(value)))

        links.append({
            "source": node_indices[source],
            "target": node_indices[target],
            "value": value,
            "color": flow_color
        })

    fig = go.Figure(go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=[node["label"] for node in nodes],
            color=[node["color"] for node in nodes]
        ),
        link=dict(
            source=[link["source"] for link in links],
            target=[link["target"] for link in links],
            value=[link["value"] for link in links],
            color=[link["color"] for link in links]
        )
    ))
    # An empty scatter trace whose marker colour bar shows the |Value| range.
    colorbar = go.Scatter(
        x=[None],
        y=[None],
        mode='markers',
        marker=dict(
            colorscale='Viridis',
            cmin=data['Value'].abs().min(),
            cmax=data['Value'].abs().max(),
            colorbar=dict(
                title="Edge Value"
            )
        ),
        hoverinfo='none'
    )
    fig.add_trace(colorbar)
    fig.update_layout(xaxis_visible=False, yaxis_visible=False)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(title_text=title, font_size=10)
    fig.write_html(f"{output_dir}/sankey.html")


def important_connections(output_dir, data, top_n=20):
    """Save the `top_n` connections with the largest |Value| to `top_connections.csv`.

    Rows are sorted by absolute value, largest first; only 'Source', 'Target' and 'Value' are written,
    without the index.

    Args:
        output_dir (str | Path): Directory to write `top_connections.csv` to.
        data (DataFrame): Connections with columns 'Source', 'Target' and 'Value'.
        top_n (int): Number of connections to keep.
    """

    sorted_edges = data.sort_values(by="Value", key=abs, ascending=False).head(top_n)
    important_connections = sorted_edges[["Source", "Target", "Value"]]
    important_connections.to_csv(f"{output_dir}/top_connections.csv", index=False)
