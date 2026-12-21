"""Construction of the local optimization problem.

Builds the observed site matrix and the kinase series matrix from input1/input2, the index maps into the
flat parameter vector (alpha values, then beta values), starting values and bounds, time weights, and the
sum-to-one constraints. Also checks which input2 kinases have data in input1.
"""
import csv
from collections import defaultdict

import numpy as np
import jax.numpy as jnp
from scipy.optimize import LinearConstraint
from scipy.sparse import csr_matrix
from typing import Tuple
from numpy.typing import NDArray

from kinopt.local.config import constants
from kinopt.local.utils.timecols import time_columns

from kinopt.local.config.logconf import LazyLogger

logger = LazyLogger()


def _build_P_initial(full_df, interact_df):
    """Collect the observed series and kinase list of each site listed in input2.

    Sites keep the row order of ``interact_df``; this is the row order of all site arrays downstream.

    Args:
        full_df (DataFrame): input1 data with columns ``GeneID``, ``Psite`` and ``x1`` ... ``x14``.
        interact_df (DataFrame): input2 data with columns ``GeneID``, ``Psite`` and ``Kinase`` (a list
            of kinase names per row).

    Returns:
        tuple: ``(P_initial, P_array)``. ``P_initial`` maps ``(gene, psite)`` to
        ``{'Kinases': list[str], 'TimeSeries': ndarray}``; ``P_array`` is the (n_sites, 14) array of
        observed series.

    Raises:
        ValueError: A site of input2 has no row in input1, or input2 lists a site more than once.
    """
    time = time_columns(full_df.columns)
    P_initial = {}
    P_list = []
    for _, row in interact_df.iterrows():
        gene, psite, kinases = row['GeneID'], row['Psite'], row['Kinase']
        kinases = [k.strip() for k in kinases]
        # First input1 row with this (gene, psite)
        match = full_df[(full_df['GeneID'] == gene) & (full_df['Psite'] == psite)]
        if match.empty:
            raise ValueError(f"input2 site ({gene}, {psite}) has no time series in input1")
        if (gene, psite) in P_initial:
            raise ValueError(f"input2 lists site ({gene}, {psite}) more than once")
        ts = match.iloc[0][time].values.astype(np.float64)
        P_list.append(ts)
        P_initial[(gene, psite)] = {'Kinases': kinases, 'TimeSeries': ts}
    return P_initial, np.array(P_list)


def _kinase_order(kinase_lists):
    """Return the kinase order shared by the K rows, the beta offsets, the alpha kinase indices and the beta labels.

    Args:
        kinase_lists (iterable): Kinase lists, one per phosphosite.

    Returns:
        list: Sorted unique kinase names (whitespace stripped).
    """
    return sorted({k.strip() for kinases in kinase_lists for k in kinases})


def _build_K_data(full_df, interact_df, estimate_missing):
    """Collect the series of each kinase: every input1 row whose GeneID is the kinase.

    These are the kinase's protein row and its phosphosite rows; each row gets one beta value.
    Kinases are processed in ``_kinase_order``. A kinase without input1 rows raises an error when
    ``estimate_missing`` is true and is skipped otherwise.

    Args:
        full_df (DataFrame): input1 data with columns ``GeneID``, ``Psite`` and ``x1`` ... ``x14``.
        interact_df (DataFrame): input2 data with a ``Kinase`` column of kinase lists.
        estimate_missing (bool): Whether kinases missing from input1 are expected to be estimated.

    Returns:
        tuple: ``(K_index, K_array, beta_counts)``. ``K_index`` maps a kinase to its list of
        ``(psite, series)`` rows in input1 order; ``K_array`` is the (n_kinase_rows, 14) array of these
        rows, kinase by kinase; ``beta_counts`` maps each row index of ``K_array`` to 1.

    Raises:
        ValueError: ``estimate_missing`` is true and a kinase has no row in input1.
    """
    time = time_columns(full_df.columns)

    K_index = {}
    K_list = []
    beta_counts = {}

    # K rows are laid out kinase by kinase in _kinase_order, the order the beta offsets assume
    for kinase in _kinase_order(interact_df['Kinase']):
        kinase_df = full_df[full_df['GeneID'] == kinase]
        if not kinase_df.empty:
            for _, row in kinase_df.iterrows():
                psite = row['Psite']
                ts = np.array(row[time].values, dtype=np.float64)
                idx = len(K_list)
                K_list.append(ts)
                K_index.setdefault(kinase, []).append((psite, ts))
                beta_counts[idx] = 1
        # Without input1 rows the kinase is skipped unless estimate_missing is set
        elif estimate_missing:
            # A kinase without any input1 row has no protein series either; the old code reused another
            # kinase's series (or failed with an unbound variable).
            raise ValueError(f"Kinase {kinase} has no time series in input1 (no protein or site rows)")

    K_array = np.array(K_list)

    return K_index, K_array, beta_counts


def _convert_to_sparse(K_array):
    """Convert the kinase series matrix to CSR format.

    Args:
        K_array (ndarray): Dense kinase series, shape (n_kinase_rows, n_time).

    Returns:
        tuple: ``(K_sparse, data, indices, indptr)``: the ``csr_matrix`` and its data, column-index and
        row-pointer arrays.
    """
    K_sparse = csr_matrix(K_array)
    return K_sparse, K_sparse.data, K_sparse.indices, K_sparse.indptr


def _precompute_mappings(P_initial, K_index):
    """Build the index maps between sites, kinases and the flat parameter vector.

    The parameter vector holds one alpha value per (site, kinase) pair, site by site, followed by one
    beta value per kinase row of ``K_index``, kinase by kinase in ``_kinase_order``.

    Args:
        P_initial (dict): Site data keyed by ``(gene, psite)`` with a ``'Kinases'`` list per site.
        K_index (dict): Maps a kinase to its list of ``(psite, series)`` rows, in ``_kinase_order``.

    Returns:
        tuple: ``(unique_kinases, gene_kinase_counts, gene_alpha_starts, gene_kinase_idx, total_alpha,
        kinase_beta_counts, kinase_beta_starts)``:

        - ``unique_kinases`` (list): kinases in ``_kinase_order``.
        - ``gene_kinase_counts`` (ndarray, int32): number of kinases per site.
        - ``gene_alpha_starts`` (ndarray, int32): offset of each site's first alpha value.
        - ``gene_kinase_idx`` (ndarray, int32): index into ``unique_kinases`` of each alpha value.
        - ``total_alpha`` (int): number of alpha values.
        - ``kinase_beta_counts`` (ndarray, int32): number of beta values per kinase (0 if not in ``K_index``).
        - ``kinase_beta_starts`` (ndarray, int32): offset of each kinase's first beta value, counted
          from ``total_alpha``.

    Raises:
        ValueError: The kinases of ``K_index`` are not in ``_kinase_order``.
    """
    unique_kinases = _kinase_order(P_initial[key]['Kinases'] for key in P_initial)
    kinase_to_idx = {k: i for i, k in enumerate(unique_kinases)}
    # The beta offsets below assume the K rows follow the same kinase order (defect K1 when they do not)
    k_rows_order = list(K_index)
    if k_rows_order != [k for k in unique_kinases if k in K_index]:
        raise ValueError("Kinase rows of K_index are not laid out in the kinase order used for the beta offsets: "
                         f"{k_rows_order} vs {unique_kinases}")
    # Number of sites (rows of P_initial)
    n_gene = len(P_initial)
    gene_kinase_counts = np.empty(n_gene, dtype=np.int32)
    gene_alpha_starts = np.empty(n_gene, dtype=np.int32)
    gene_kinase_idx_list = []
    # Running alpha offset
    cum = 0
    for i, key in enumerate(P_initial.keys()):
        kinases = P_initial[key]['Kinases']
        count = len(kinases)
        gene_kinase_counts[i] = count
        gene_alpha_starts[i] = cum
        for k in kinases:
            gene_kinase_idx_list.append(kinase_to_idx[k])
        cum += count
    gene_kinase_idx = np.array(gene_kinase_idx_list, dtype=np.int32)
    total_alpha = cum

    n_kinase = len(unique_kinases)
    kinase_beta_counts = np.empty(n_kinase, dtype=np.int32)
    kinase_beta_starts = np.empty(n_kinase, dtype=np.int32)
    # Running beta offset (one beta per input1 row of the kinase)
    cum = 0
    for i, k in enumerate(unique_kinases):
        cnt = len(K_index[k]) if k in K_index else 0
        kinase_beta_counts[i] = cnt
        kinase_beta_starts[i] = cum
        cum += cnt

    return (unique_kinases, gene_kinase_counts, gene_alpha_starts, gene_kinase_idx, total_alpha,
            kinase_beta_counts, kinase_beta_starts)


def _init_parameters(
        total_alpha: int,
        lb: float,
        ub: float,
        kinase_beta_counts: list[int],
        seed: int | None = None
) -> Tuple[NDArray[np.float64], list[tuple[float, float]]]:
    """Draw random starting values and build the parameter bounds.

    Alpha values are drawn uniformly from [0, 1) and bounded to [0, 1]; beta values are drawn uniformly
    from [lb, ub) and bounded to [lb, ub]. The starting values are not normalized to sum to 1.

    Args:
        total_alpha: Number of alpha values.
        lb: Lower bound of the beta values.
        ub: Upper bound of the beta values.
        kinase_beta_counts: Number of beta values per kinase.
        seed: Seed of the random generator (config ``[kinopt] start_seed``).

    Returns:
        A tuple ``(params_initial, bounds)``: the starting vector (alpha values, then beta values) and
        one ``(low, high)`` pair per parameter.
    """
    n_beta = int(sum(kinase_beta_counts))
    bounds = [(0.0, 1.0)] * total_alpha + [(lb, ub)] * n_beta
    rng = np.random.default_rng(seed)
    alpha_initial: NDArray[np.float64] = rng.random(total_alpha)
    beta_initial: NDArray[np.float64] = (
        rng.random(n_beta) if (lb == 0 and ub == 1)
        else rng.uniform(lb, ub, size=n_beta)
    )
    params_initial: NDArray[np.float64] = np.concatenate([alpha_initial, beta_initial])
    return params_initial, bounds


def _compute_time_weights(P_array, loss_type):
    """Return the number of time points, the observed data as float64 and the time weights.

    For ``loss_type == "weighted"`` the weight of time point ``t`` is ``1 / (var_t + 1e-8)``, with
    ``var_t`` the variance of column ``t`` across sites; otherwise all weights are 1.

    Args:
        P_array (ndarray): Observed site series, shape (n_sites, n_time).
        loss_type (str): Loss type name.

    Returns:
        tuple: ``(t_max, P_dense, time_weights)``: the number of time points, ``P_array`` as float64 and
        the (n_time,) weight array.
    """
    t_max = P_array.shape[1]
    P_dense = P_array.astype(np.float64)
    if loss_type == "weighted":
        time_weights = np.empty(t_max, dtype=np.float64)
        for t in range(t_max):
            var_t = np.var(P_dense[:, t])
            time_weights[t] = 1.0 / (var_t + 1e-8)
    else:
        time_weights = np.ones(t_max, dtype=np.float64)
    return t_max, P_dense, time_weights


class SumToOne:
    """Sum-to-one equality constraint on the parameter slice ``p[start:start + count]``.

    Calling it returns ``jnp.sum(p[start:start + count]) - 1``, which works on NumPy arrays (SciPy) and on traced
    JAX arrays (JAXopt penalty). ``start`` and ``count`` let the SciPy SLSQP path evaluate all constraints as one
    vector function (see ``kinopt.local.opt.optrun``).

    Args:
        start (int): Index of the first parameter of the group.
        count (int): Number of parameters in the group.
    """

    def __init__(self, start, count):
        self.start = int(start)
        self.count = int(count)

    def __call__(self, p):
        return jnp.sum(p[self.start: self.start + self.count]) - 1

    def __repr__(self):
        return f"SumToOne(start={self.start}, count={self.count})"


def _eq_constraint(s, c):
    """Return a sum-to-one equality constraint on the slice ``p[s:s + c]``.

    Args:
        s (int): Index of the first parameter of the group.
        c (int): Number of parameters in the group.

    Returns:
        SumToOne: Callable ``f(p) = sum(p[s:s + c]) - 1``; zero when the constraint holds.
    """
    return SumToOne(s, c)


def _build_constraints(opt_method, gene_kinase_counts, unique_kinases, total_alpha, kinase_beta_counts, n_params):
    """Build the sum-to-one constraints: alpha values per site and beta values per kinase.

    Args:
        opt_method (str): Optimization method name; ``"trust-constr"`` selects the matrix form.
        gene_kinase_counts (list[int]): Number of alpha values per site.
        unique_kinases (list): Kinases in ``_kinase_order``.
        total_alpha (int): Number of alpha values; the beta values start at this offset.
        kinase_beta_counts (list[int]): Number of beta values per kinase.
        n_params (int): Length of the parameter vector.

    Returns:
        list: For ``"trust-constr"``, a single SciPy ``LinearConstraint`` ``A @ p == 1`` with one row
        per site and per kinase. Otherwise SciPy-style dicts ``{'type': 'eq', 'fun': f}``, one per site
        followed by one per kinase.
    """
    if opt_method == "trust-constr":
        n_alpha = len(gene_kinase_counts)
        n_beta = len(unique_kinases)
        total = n_alpha + n_beta
        A = np.zeros((total, n_params))
        row = 0
        alpha_start = 0
        for count in gene_kinase_counts:
            A[row, alpha_start:alpha_start + count] = 1.0
            row += 1
            alpha_start += count
        beta_start = total_alpha
        for k in range(len(unique_kinases)):
            cnt = kinase_beta_counts[k]
            A[row, beta_start:beta_start + cnt] = 1.0
            row += 1
            beta_start += cnt
        return [LinearConstraint(A, lb=1, ub=1)]
    else:
        cons = []
        alpha_start = 0
        for count in gene_kinase_counts:
            cons.append({
                'type': 'eq',
                'fun': _eq_constraint(alpha_start, count)
            })
            alpha_start += count

        beta_start = total_alpha
        for bc in kinase_beta_counts:
            cons.append({
                'type': 'eq',
                'fun': _eq_constraint(beta_start, bc)
            })
            beta_start += bc

        return cons


def load_geneid_to_psites(input1_path=None):
    """Read the Psite values of each GeneID from input1.

    Args:
        input1_path (str | Path | None): Path to the input1 CSV (columns ``GeneID`` and ``Psite``); defaults to
            ``INPUT1`` from config.toml.

    Returns:
        defaultdict: Maps each GeneID to the set of its non-empty Psite values.
    """
    input1_path = constants.INPUT1 if input1_path is None else input1_path
    geneid_psite_map = defaultdict(set)
    with open(input1_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            geneid = row['GeneID'].strip()
            psite = row['Psite'].strip()
            if geneid and psite:
                geneid_psite_map[geneid].add(psite)
    return geneid_psite_map


def get_unique_kinases(input2_path=None):
    """Read the set of kinase names from input2.

    Args:
        input2_path (str | Path | None): Path to the input2 CSV (defaults to ``INPUT2`` from config.toml). Its
            ``Kinase`` column holds one name or a braced list such as ``{KIN1,KIN2}``.

    Returns:
        set: Unique kinase names.
    """
    input2_path = constants.INPUT2 if input2_path is None else input2_path
    kinases = set()
    with open(input2_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            kinase_raw = row['Kinase'].strip()
            if kinase_raw.startswith("{") and kinase_raw.endswith("}"):
                kinase_raw = kinase_raw[1:-1]
            # Split if it's a list like {KIN1,KIN2}
            for k in kinase_raw.split(","):
                k = k.strip()
                if k:
                    kinases.add(k)
    return kinases


def check_kinases(input1=None, input2=None):
    """Log which input2 kinases have rows in input1, with their Psites, and the found/missing counts.

    Args:
        input1 (str | Path | None): input1 CSV; defaults to ``INPUT1`` from config.toml.
        input2 (str | Path | None): input2 CSV; defaults to ``INPUT2`` from config.toml.
    """
    geneid_to_psites = load_geneid_to_psites(input1)
    kinases = get_unique_kinases(input2)

    logger.info("--- Kinase Check in input1.csv ---")
    for kinase in sorted(kinases):
        if kinase in geneid_to_psites:
            psites = sorted(geneid_to_psites[kinase])
            logger.info(f"{kinase}: Found, Psites in input1 -> {psites}")
        else:
            logger.info(f"{kinase}: Missing")

    logger.info("--- Summary ---")
    found = sum(1 for k in kinases if k in geneid_to_psites)
    missing = len(kinases) - found
    logger.info(f"Total unique kinases: {len(kinases)}")
    logger.info(f"Found: {found}")
    logger.info(f"Missing: {missing}")
