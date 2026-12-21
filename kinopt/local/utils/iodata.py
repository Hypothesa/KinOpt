"""Input loading and scaling, output file organization and the HTML report for kinopt.local."""

import os, re, shutil
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from kinopt.local.config import constants
from kinopt.local.utils.timecols import time_columns


def format_duration(seconds):
    """Format a duration as seconds, minutes or hours with two decimals.

    Args:
        seconds (float): Duration in seconds.

    Returns:
        str: ``"<x> sec"`` below 60 s, ``"<x> min"`` below 3600 s, ``"<x> hr"`` otherwise.
    """
    if seconds < 60:
        return f"{seconds:.2f} sec"
    elif seconds < 3600:
        return f"{seconds / 60:.2f} min"
    else:
        return f"{seconds / 3600:.2f} hr"


def copy_workbook_to_ode_data_dir(out_file, ode_data_dir, requested):
    """Copy the results workbook into ``ode_data_dir`` if requested.

    An existing workbook with the same name there is overwritten.

    Args:
        out_file (str | Path): Path of the results workbook.
        ode_data_dir (str | Path): Destination directory.
        requested (bool): Whether to copy at all.

    Returns:
        Path | None: Path of the copy, or ``None`` when not requested.
    """
    if not requested:
        return None
    Path(ode_data_dir).mkdir(parents=True, exist_ok=True)
    dest = Path(ode_data_dir) / Path(out_file).name
    shutil.copy(out_file, dest)
    return dest


def load_and_scale_data(estimate_missing, scaling_method, split_point, seg_points, input1=None, input2=None):
    """Read input1 and input2, scale the input1 time series and parse the input2 kinase lists.

    The ``Kinase`` column of input2 (``{KIN1,KIN2}`` strings) becomes a list of names. When
    ``estimate_missing`` is false, input2 rows are dropped unless all their kinases appear as a GeneID
    of input1 (the first input1 row is not considered).

    Args:
        estimate_missing (bool): Keep input2 rows whose kinases have no input1 rows.
        scaling_method (str): Scaling method for the ``x1`` ... ``x14`` columns (see ``apply_scaling``).
        split_point (int): Split column index for ``temporal`` scaling.
        seg_points (list[int] | None): Segment boundaries for ``segmented`` scaling.
        input1 (str | Path | None): input1 CSV; defaults to ``INPUT1`` from config.toml.
        input2 (str | Path | None): input2 CSV; defaults to ``INPUT2`` from config.toml.

    Returns:
        tuple: ``(full_df, interaction_df, observed)``: scaled input1, input2 with parsed kinase lists,
        and the input1 rows of the input2 sites (inner merge on ``GeneID`` and ``Psite``).
    """
    full_hgnc_df = pd.read_csv(constants.INPUT1 if input1 is None else input1)
    time_series_cols = time_columns(full_hgnc_df.columns)
    full_hgnc_df = apply_scaling(full_hgnc_df, time_series_cols, scaling_method, split_point, seg_points)
    interaction_df = pd.read_csv(constants.INPUT2 if input2 is None else input2, header=0)
    if estimate_missing:
        observed = full_hgnc_df.merge(interaction_df.iloc[:, :2], on=["GeneID", "Psite"])
        interaction_df['Kinase'] = interaction_df['Kinase'].str.strip('{}').apply(
            lambda x: [k.strip() for k in x.split(',')])
    else:
        interaction_df = interaction_df[interaction_df['Kinase'].apply(
            lambda k: all(kinase in set(full_hgnc_df['GeneID'][1:]) for kinase in k.strip('{}').split(',')))]
        interaction_df['Kinase'] = interaction_df['Kinase'].str.strip('{}').apply(
            lambda x: [k.strip() for k in x.split(',')])
        observed = full_hgnc_df.merge(interaction_df.iloc[:, :2], on=["GeneID", "Psite"])
    return full_hgnc_df, interaction_df, observed


def apply_scaling(df, cols, method, split_point, seg_points):
    """Scale the time-series columns of a DataFrame in place.

    Methods:

    - ``"min_max"``: each row (series) scaled to [0, 1].
    - ``"log"``: natural logarithm of each value.
    - ``"temporal"``: ``cols[:split_point]`` and ``cols[split_point:]`` min-max scaled separately, each
      column across rows.
    - ``"segmented"``: each segment ``cols[seg_points[i]:seg_points[i + 1]]`` min-max scaled, each column
      across rows.
    - ``"slope"``: first differences along time (first column 0), each column min-max scaled across rows.
    - ``"cumulative"``: cumulative sums along time, each column min-max scaled across rows.

    Any other method (including ``"none"``) leaves the data unchanged.

    Args:
        df (DataFrame): Data to scale; modified in place.
        cols (list[str]): Time-series column names, in time order.
        method (str): Scaling method (see above).
        split_point (int): Split column index for ``"temporal"``.
        seg_points (list[int] | None): Segment boundaries (column indices) for ``"segmented"``.

    Returns:
        DataFrame: ``df``.

    Raises:
        ValueError: ``method`` is ``"segmented"`` and ``seg_points`` is empty or ``None``.
    """
    if method == 'min_max':
        scaler = MinMaxScaler()
        df[cols] = pd.DataFrame(
            df[cols].apply(lambda r: scaler.fit_transform(r.values.reshape(-1, 1)).flatten(), axis=1).tolist(),
            index=df.index)
    elif method == 'log':
        df[cols] = df[cols].applymap(np.log)
    elif method == 'temporal':
        first, second = cols[:split_point], cols[split_point:]
        scaler1, scaler2 = MinMaxScaler(), MinMaxScaler()
        df[first] = scaler1.fit_transform(df[first])
        df[second] = scaler2.fit_transform(df[second])
    elif method == 'segmented':
        if not seg_points:
            raise ValueError("Segment points must be provided.")
        for seg in [cols[seg_points[i]:seg_points[i + 1]] for i in range(len(seg_points) - 1)]:
            df[seg] = MinMaxScaler().fit_transform(df[seg])
    elif method == 'slope':
        df[cols] = MinMaxScaler().fit_transform(df[cols].diff(axis=1).fillna(0))
    elif method == 'cumulative':
        df[cols] = MinMaxScaler().fit_transform(df[cols].cumsum(axis=1))
    return df


def create_report(results_dir: str, output_file: str = "report.html"):
    """Write one HTML report covering every subfolder of the results directory.

    Each subfolder except ``General`` and ``logs`` gets a section (in sorted order) with its PNG plots in a
    grid of 500 x 500 px cells, four per row, followed by its XLSX files rendered as tables.

    Args:
        results_dir: Results directory (as organized by ``organize_output_files``).
        output_file: File name of the report, written inside ``results_dir``.
    """
    # Gene folders: every subfolder except "General" and "logs"
    gene_folders = [
        d for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d)) and d not in ("General", "logs")
    ]

    html_parts = [
        "<html>",
        "<head>",
        "<meta charset='UTF-8'>",
        "<title>Estimation Report</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; margin: 20px; }",
        "h1 { color: #333; }",
        "h2 { color: #555; font-size: 1.8em; border-bottom: 1px solid #ccc; padding-bottom: 5px; }",
        "h3 { color: #666; font-size: 1.4em; margin-top: 10px; margin-bottom: 10px; }",
        # Plot grid: four 500 x 500 px cells per row
        ".plot-container {",
        "  display: grid;",
        "  grid-template-columns: repeat(4, 500px);",
        "  column-gap: 20px;",
        "  row-gap: 40px;",
        "  justify-content: left;",
        "  margin-bottom: 20px;",
        "}",
        ".plot-item {",
        "  width: 500px;",
        "  height: 500px;",
        "}",
        "img, iframe {",
        "  width: 100%;",
        "  height: 100%;",
        "  object-fit: contain;",
        "  border: none;",
        "}",
        # Data tables: one per row, half the page width
        ".data-table {",
        "  width: 50%;",
        "  margin-bottom: 20px;",
        "}",
        "table {",
        "  border-collapse: collapse;",
        "  width: 100%;",
        "  margin-top: 10px;",
        "}",
        "th, td {",
        "  border: 1px solid #ccc;",
        "  padding: 8px;",
        "  text-align: left;",
        "}",
        "</style>",
        "</head>",
        "<body>",
        "<h1>Kinase Optimization Report</h1>"
    ]

    for gene in sorted(gene_folders):
        gene_folder = os.path.join(results_dir, gene)
        html_parts.append(f"<h2>Protein Group: {gene}</h2>")

        html_parts.append('<div class="plot-container">')
        files = sorted(os.listdir(gene_folder))
        for filename in files:
            file_path = os.path.join(gene_folder, filename)
            if os.path.isfile(file_path):
                if filename.endswith(".png"):
                    rel_path = os.path.join(gene, filename)
                    html_parts.append(
                        f'<div class="plot-item"><h3>{filename}</h3><img src="{rel_path}" alt="{filename}"></div>'
                    )
        html_parts.append('</div>')  # End of plot container

        # Data tables: XLSX files of the folder, one per row
        for filename in files:
            file_path = os.path.join(gene_folder, filename)
            if os.path.isfile(file_path) and filename.endswith(".xlsx"):
                try:
                    df = pd.read_excel(file_path)
                    table_html = df.to_html(index=False, border=0)
                    html_parts.append(f'<div class="data-table"><h3>Data Table: {filename}</h3>{table_html}</div>')
                except Exception as e:
                    html_parts.append(
                        f'<div class="data-table"><h3>Data Table: {filename}</h3><p>Error reading {filename}: {e}</p></div>'
                    )

    html_parts.append("</body>")
    html_parts.append("</html>")

    output_path = os.path.join(results_dir, output_file)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))


def organize_output_files(*directories, genes=None, keep=()):
    """Sort the files of each directory into per-gene folders and a ``General`` folder.

    A file named ``<gene>_...`` for one of ``genes`` is moved to the folder ``<gene>`` (e.g. ``ABL2_fit_.png`` to
    ``ABL2/``). Files named in ``keep`` stay where they are; all other files go to ``General``. Subdirectories
    are not touched; a path that is not a directory is skipped with a printed warning.

    Args:
        *directories (str | Path): Directories to organize.
        genes (Iterable[str] | None): Gene names that get their own folder. If None, no file is filed by gene.
        keep (Iterable[str]): File names left in place (e.g. the results workbook).
    """
    # Longest names first, so that a gene whose name extends another's is matched to the right folder.
    gene_names = sorted(set(genes or ()), key=len, reverse=True)
    keep = set(keep)

    for directory in directories:
        if not os.path.isdir(directory):
            print(f"Warning: '{directory}' is not a valid directory. Skipping.")
            continue

        general_folder = os.path.join(directory, "General")
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            if not os.path.isfile(file_path) or filename in keep:
                continue
            gene = next((g for g in gene_names if filename.startswith(f"{g}_")), None)
            target = os.path.join(directory, gene) if gene else general_folder
            os.makedirs(target, exist_ok=True)
            shutil.move(file_path, os.path.join(target, filename))
