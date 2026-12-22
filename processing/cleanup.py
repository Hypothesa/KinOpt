"""Build the KinOpt input CSV files from raw data files.

Raw files are read from `processing/raw/` (not tracked in git): `CollecTRI.csv`, `input2.csv`
(kinase-phosphosite interactions), `MS_Gaussian_updated_09032023.csv` (phosphoproteomics time series) and
`Rout_LimmaTable.csv` (mRNA time series). Outputs are written only to the configured output folder,
`[paths] data_dir` of config.toml (see `output_dir`), or to the `out_dir` given to each function:

- `input1.csv`: phosphosite time series (fold change), columns `GeneID, Psite` and one per time, named by the time
  in minutes (`[processing] ms_times` in config.toml).
- `input1_wstd.csv`: the same with standard deviations `<time>_std`.
- `input2.csv`: copy of the raw kinase-phosphosite interaction file (legacy: `kinopt convert-input2` makes the
  network folder a run reads).
- `input3.csv`: mRNA time series (fold change), columns `GeneID` and one per time, named by the time in minutes.
- `input4.csv`: TF-mRNA interactions, columns `Source, Target`.

Run as a script (`python -m processing.cleanup`) to build all files in the configured output folder and replace
gene IDs with symbols via MyGene.info (network access needed). Importing the module has no side effects.
"""
import os
import re
import shutil
import pandas as pd
import numpy as np
import mygene, os, concurrent.futures
from tqdm import tqdm
from pathlib import Path
import config_loader
from config.logconf import LazyLogger
from kinopt.local.utils.timecols import format_time

logger = LazyLogger(name=__name__)
 

BASE = Path(__file__).parent  # …/processing

# Raw input files (not tracked in git).
base_dir = BASE / "raw"


def output_dir() -> Path:
    """Return the configured output folder: `[paths] data_dir` of config.toml, where `kinopt.local` reads its inputs.

    Resolved when called (not on import), relative to the project root found by `config_loader`.
    """
    paths = config_loader.load("local", "kinopt").get("_paths", {}) or {}
    return Path(config_loader._project_root()) / paths.get("data_dir", "data")


def _out(out_dir) -> Path:
    """Return `out_dir` (or the configured output folder if None), creating it if needed."""
    folder = Path(out_dir) if out_dir is not None else output_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def process_collecttri(out_dir=None):
    """Build the TF-mRNA interaction table `input4.csv` from CollecTRI.

    Reads `raw/CollecTRI.csv`, drops TF complexes (sources starting with `COMPLEX`), keeps the gene symbol
    columns as `Source` (TF) and `Target` (mRNA), removes empty and duplicate rows, and keeps only targets that
    appear in the `GeneID` column of `raw/input2.csv`. Writes `input4.csv` and copies `raw/input2.csv` to
    `input2.csv` in the output folder.

    Args:
        out_dir (str | Path | None): Output folder; defaults to the configured output folder (`output_dir()`).
    """

    df = pd.read_csv(os.path.join(base_dir, "CollecTRI.csv"))

    # The model has no TF complexes, only single TFs.
    df = df[~df['source'].str.startswith('COMPLEX')]

    df_readable = df[['source_genesymbol', 'target_genesymbol']].rename(
        columns={'source_genesymbol': 'Source', 'target_genesymbol': 'Target'}
    )
    df_readable = df_readable.dropna()
    df_readable = df_readable[df_readable['Source'].str.strip() != '']
    df_readable = df_readable[df_readable['Target'].str.strip() != '']
    df_readable = df_readable.drop_duplicates()

    # Genes of the kinase-phosphosite interaction file.
    df_genes = pd.read_csv(os.path.join(base_dir, "input2.csv"))
    df_genes = df_genes[['GeneID']].rename(columns={'GeneID': 'Target'})
    df_genes = df_genes.dropna()
    df_genes = df_genes[df_genes['Target'].str.strip() != '']
    df_genes = df_genes.drop_duplicates()

    # Keep only interactions where Target (mRNAs) is present in input2.csv
    df_readable = df_readable[df_readable['Target'].isin(df_genes['Target'])]

    out = _out(out_dir)
    df_readable.to_csv(out / "input4.csv", index=False)

    shutil.copy(os.path.join(base_dir, "input2.csv"), out / "input2.csv")

    logger.info("Saved TF-mRNA interactions to input4.csv")


def ms_times() -> list:
    """The times of the MS table's `unit_time` indices 0, 1, ..., in minutes: `[processing] ms_times` in config.toml.

    The raw table numbers its time points; which times they are is not in the file, so it is declared.

    Raises:
        ValueError: The key is missing.
    """
    with (Path(config_loader._project_root()) / "config.toml").open("rb") as f:
        times = (config_loader.tomllib.load(f).get("processing") or {}).get("ms_times")
    if not times:
        raise ValueError("config.toml has no [processing] ms_times: list the time in minutes of each unit_time index of "
                         "the MS table")
    return times


def time_names(pivot) -> dict:
    """Map the `unit_time` columns of a pivot table to headers that are the times in minutes.

    Raises:
        ValueError: `ms_times` does not list one time per index.
    """
    indices = [c for c in pivot.columns if not isinstance(c, str)]
    times = ms_times()
    if sorted(indices) != list(range(len(times))):
        raise ValueError(f"[processing] ms_times has {len(times)} times, the MS table has the indices {sorted(indices)}")
    return {i: format_time(times[int(i)]) for i in indices}


def format_site(site):
    """Upper-case the residue part of a phosphosite label.

    For labels with an underscore (for example `s_15`), only the part before the first underscore is
    upper-cased (`S_15`); other labels are upper-cased completely.

    Args:
        site (str): Phosphosite label, or NaN.

    Returns:
        str: The formatted label, or an empty string for NaN or empty input.
    """
    if pd.isna(site) or site == '':
        return ''
    if '_' in site:
        before, after = site.split('_', 1)
        return before.upper() + '_' + after
    else:
        return site.upper()


def process_msgauss(out_dir=None):
    """Build the phosphosite time series `input1.csv` from the MS Gaussian table.

    Reads `raw/MS_Gaussian_updated_09032023.csv`, converts `predict_mean` (log2 fold change) to fold change
    `2**predict_mean`, and pivots to one row per `(GeneID, Psite)` with time points `unit_time` as
    columns named by their time in minutes (`ms_times()`). Keeps rows whose site starts with `Y_`, `S_` or `T_`, or has no site (protein level),
    and writes them to `input1.csv`.

    Args:
        out_dir (str | Path | None): Output folder; defaults to the configured output folder (`output_dir()`).
    """

    df = pd.read_csv(os.path.join(base_dir, "MS_Gaussian_updated_09032023.csv"))

    df['Psite'] = df['site'].fillna('').astype(str)

    # Fold change from log2 fold change.
    df['predict_trans'] = 2 ** df['predict_mean']

    # To keep log2 fold change instead:
    # df['predict_trans'] = df['predict_mean']

    # Pivot so that each (GeneID, Psite) pair has time series values per unit_time (0-13)
    pivot_df = df.pivot_table(
        index=['GeneID', 'Psite'],
        columns='unit_time',
        values='predict_trans',
        aggfunc='first'
    ).reset_index()

    # Name the time columns by their time and format the Psite column
    pivot_df.rename(columns=time_names(pivot_df), inplace=True)
    pivot_df['Psite'] = pivot_df['Psite'].apply(format_site)

    # Unfiltered table; overwritten by the filtered one below.
    out = _out(out_dir)
    pivot_df.to_csv(out / "input1.csv", index=False)

    # Filter to keep only rows where 'Psite' starts with Y_, S_, T_, or is empty
    kinopt_df = pivot_df[
        pivot_df['Psite'].str.startswith(('Y_', 'S_', 'T_')) | (pivot_df['Psite'] == '')]

    # Save the filtered time series to input1.csv
    kinopt_df.to_csv(out / "input1.csv", index=False)

    logger.info("Saved MS Gaussian (predict_mean) time series to input1.csv")


def process_msgauss_std(out_dir=None):
    """Build `input1_wstd.csv`: phosphosite fold changes with their standard deviations.

    Reads `raw/MS_Gaussian_updated_09032023.csv`, converts `predict_mean` to fold change `2**predict_mean`
    and propagates `predict_std` to the fold-change scale. Writes one row per `(GeneID, Psite)` with columns
    named by the time and `<time>_std`, keeping the same sites as `process_msgauss`.

    Args:
        out_dir (str | Path | None): Output folder; defaults to the configured output folder (`output_dir()`).
    """
    df = pd.read_csv(os.path.join(base_dir, "MS_Gaussian_updated_09032023.csv"))
    df['Psite'] = df['site'].fillna('').astype(str)

    # Fold change from log2 fold change.
    df['predict_trans'] = 2 ** df['predict_mean']

    # To keep log2 fold change instead:
    # df['predict_trans'] = df['predict_mean']

    # Error propagation: sigma_y = 2^(x) * ln(2) * sigma_x
    df['predict_trans_std'] = df['predict_trans'] * np.log(2) * df['predict_std']

    # Pivot for the transformed means
    pivot_trans = df.pivot_table(
        index=['GeneID', 'Psite'],
        columns='unit_time',
        values='predict_trans',
        aggfunc='first'
    ).reset_index()

    names = time_names(pivot_trans)
    pivot_trans = pivot_trans.rename(columns=names)

    # Pivot for the transformed standard deviations
    pivot_std = df.pivot_table(
        index=['GeneID', 'Psite'],
        columns='unit_time',
        values='predict_trans_std',
        aggfunc='first'
    ).reset_index()
    pivot_std = pivot_std.rename(columns={i: f'{t}_std' for i, t in names.items()})

    # Merge the two pivot tables and format Psite
    result = pd.merge(pivot_trans, pivot_std, on=['GeneID', 'Psite'])
    result['Psite'] = result['Psite'].apply(format_site)

    # Filter to keep only rows where 'Psite' starts with Y_, S_, T_, or is empty
    result = result[result['Psite'].str.startswith(('Y_', 'S_', 'T_')) | (result['Psite'] == '')]

    result.to_csv(_out(out_dir) / "input1_wstd.csv", index=False)

    logger.info("Saved MS Gaussian time-series with standard deviations to input1_wstd.csv")


def process_routlimma(out_dir=None):
    """Build the mRNA time series `input3.csv` from the Rout limma table.

    Reads `raw/Rout_LimmaTable.csv`, keeps `GeneID` and the nine contrasts from 4 min to 16 h against control,
    names them by their time in minutes, converts the log2 fold changes to fold changes `2**value`, and writes `input3.csv`.

    Args:
        out_dir (str | Path | None): Output folder; defaults to the configured output folder (`output_dir()`).
    """

    df = pd.read_csv(os.path.join(base_dir, "Rout_LimmaTable.csv"))
    selected_cols = [
        'GeneID',
        'Min4vsCtrl', 'Min8vsCtrl', 'Min15vsCtrl', 'Min30vsCtrl',
        'Hr1vsCtrl', 'Hr2vsCtrl', 'Hr4vsCtrl', 'Hr8vsCtrl', 'Hr16vsCtrl'
    ]
    df_new = df[selected_cols]

    # Name the condition columns by their time in minutes, read from the contrast's own name (Min4vsCtrl, Hr1vsCtrl)
    rename_mapping = {}
    for col in selected_cols[1:]:
        unit, value = re.match(r"(Min|Hr)(\d+)vsCtrl", col).groups()
        rename_mapping[col] = str(int(value) * (60 if unit == "Hr" else 1))
    df_new = df_new.rename(columns=rename_mapping)

    # Fold change from log2 fold change.
    for col in rename_mapping.values():

        df_new[col] = 2 ** df_new[col]

        # To keep log2 fold change instead:
        # df_new[col] = df_new[col]

    df_new.to_csv(_out(out_dir) / "input3.csv", index=False)

    logger.info("Saved Rout Limma time series - mRNA to input3.csv")


def update_gene_symbols(filename):
    """Replace the gene IDs in a CSV file's `GeneID` column with gene symbols, in place.

    Queries MyGene.info for human genes (scopes Ensembl gene, Entrez gene and symbol; network access needed).
    IDs without a hit are kept unchanged. The file is overwritten.

    Args:
        filename (str | Path): Path to a CSV file with a `GeneID` column.
    """
    df = pd.read_csv(filename)
    df['GeneID'] = df['GeneID']
    unique_gene_ids = list(df["GeneID"].unique())

    # One bulk query for all unique IDs.
    mg = mygene.MyGeneInfo()
    query_results = mg.querymany(unique_gene_ids,
                                 scopes='ensembl.gene,entrezgene,symbol',
                                 species='human',
                                 as_dataframe=True)

    # The 'notfound' column only exists when some IDs had no hit.
    if 'notfound' in query_results.columns:
        query_results = query_results[query_results['notfound'] != True]

    # Query results are indexed by the queried ID as a string.
    mapping = query_results['symbol'].to_dict()

    def map_geneid(geneid):
        """Map one gene ID to its symbol.

        Args:
            geneid: Gene ID to look up.

        Returns:
            The gene symbol, or `geneid` unchanged if there was no hit.
        """
        return mapping.get(str(geneid), geneid)

    with concurrent.futures.ThreadPoolExecutor() as executor:
        results = list(tqdm(executor.map(map_geneid, df["GeneID"]), total=len(df["GeneID"]),
                            desc=f"Processing {filename}"))

    df["GeneID"] = results
    df.to_csv(filename, index=False)
    logger.info(f"Updated gene symbols in {filename}")


if __name__ == "__main__":
    out = output_dir()

    # 1. Process CollecTRI - TF interactions with mRNA
    process_collecttri(out)

    # 2. Process MS Gaussian - Time series data with proteins and its phosphorylation sites
    process_msgauss(out)

    # 3. Process MS Gaussian to keep standard deviation data for each time point
    # Possible Usage: Plotting error bars, error propagation, etc.
    process_msgauss_std(out)

    # 4. Process Rout Limma - Time series data mRNA
    process_routlimma(out)

    # 5. Replace gene IDs with symbols; input2.csv and input4.csv already use symbols.
    for file in ["input1.csv", "input1_wstd.csv", "input3.csv"]:
        update_gene_symbols(out / file)

    # 6. Log file:// links to the output files
    logger.info(f"[Output files in {out}]")
    for name in ["input1.csv", "input1_wstd.csv", "input2.csv", "input3.csv", "input4.csv"]:
        if (out / name).exists():
            logger.info(f"  {(out / name).as_uri()}")

""" 
These IDs, cannot be converted to Symbols in MS Gaussian:

4 input query terms found no hit:	['55747', '283331', '729269', '100133171']   
 
Latest:

6 input query terms found no hit:       ['55747', '283331', '377711', '649055', '729269', '100133171']
"""
