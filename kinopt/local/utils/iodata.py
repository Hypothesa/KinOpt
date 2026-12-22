"""Input scaling, output file organization and the HTML report for kinopt.local."""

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


def load_and_scale_data(scaling_method, split_point, seg_points, prepared):
    """Scale the prepared time series and select the observed rows of the fitted sites.

    Args:
        scaling_method (str): Scaling method for the time columns (see ``apply_scaling``).
        split_point (int): Split column index for ``temporal`` scaling.
        seg_points (list[int] | None): Segment boundaries for ``segmented`` scaling.
        prepared (kinopt.inputs.PreparedInputs): The inputs from ``kinopt.inputs.prepare_inputs``.

    Returns:
        tuple: ``(full_df, interaction_df, observed)``: the scaled series, the sites with their kinase lists,
        and the series rows of the sites (inner merge on ``GeneID`` and ``Psite``).
    """
    full_df = prepared.series.copy()
    full_df = apply_scaling(full_df, time_columns(full_df.columns), scaling_method, split_point, seg_points)
    interaction_df = prepared.interactions.copy()
    observed = full_df.merge(interaction_df.iloc[:, :2], on=["GeneID", "Psite"])
    return full_df, interaction_df, observed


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
        ValueError: ``method`` is ``"segmented"`` and ``seg_points`` does not run from 0 to the number of columns,
            or ``method`` is ``"temporal"`` and ``split_point`` leaves one part empty.
    """
    if method == 'min_max':
        scaler = MinMaxScaler()
        df[cols] = pd.DataFrame(
            df[cols].apply(lambda r: scaler.fit_transform(r.values.reshape(-1, 1)).flatten(), axis=1).tolist(),
            index=df.index)
    elif method == 'log':
        df[cols] = df[cols].map(np.log)
    elif method == 'temporal':
        if not 0 < split_point < len(cols):
            raise ValueError(f"split_point {split_point} does not split the {len(cols)} time points of input1")
        first, second = cols[:split_point], cols[split_point:]
        scaler1, scaler2 = MinMaxScaler(), MinMaxScaler()
        df[first] = scaler1.fit_transform(df[first])
        df[second] = scaler2.fit_transform(df[second])
    elif method == 'segmented':
        if not seg_points:
            raise ValueError("Segment points must be provided.")
        if seg_points[0] != 0 or seg_points[-1] != len(cols) or any(a >= b for a, b in zip(seg_points, seg_points[1:])):
            raise ValueError(f"segment_points {list(seg_points)} must increase from 0 to {len(cols)}, the number of "
                             "time points of input1")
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
