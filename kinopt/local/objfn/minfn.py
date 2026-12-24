"""Prediction model and objective function of the local kinase-weight fit (JAX, float64)."""

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


#: Transforms applied to the summed prediction, in the objective and in Estimated alike (issue #4).
#: "none" (default from 0.11.0): x unchanged; a negative prediction is flagged after the fit (sheet "Prediction
#: Check"). "clip" (the default up to 0.10.0): max(0, x), whose gradient is 0 where x < 0, so a site predicted below
#: zero does not move; on the reference inputs this blocks the optimum that "none" reaches (where no prediction is
#: negative and clip has the identical objective). "softplus": log(1 + exp(x)), smooth and positive.
PREDICTION_TRANSFORMS = ("clip", "none", "softplus")
#: The default transform.
DEFAULT_PREDICTION_TRANSFORM = "none"


def apply_prediction_transform(pred, transform=DEFAULT_PREDICTION_TRANSFORM):
    """Apply the prediction transform to the summed prediction.

    Args:
        pred (jax.Array): Summed prediction ``sum_k alpha_ik * a_k(t)``.
        transform (str): One of ``PREDICTION_TRANSFORMS``.

    Returns:
        jax.Array: The transformed prediction.

    Raises:
        ValueError: ``transform`` is not one of ``PREDICTION_TRANSFORMS``.
    """
    if transform == "clip":
        return jnp.clip(pred, 0.0, None)
    if transform == "none":
        return pred
    if transform == "softplus":
        return jnp.logaddexp(0.0, pred)  # log(1 + exp(x)) without overflow
    raise ValueError(f"Unknown prediction_transform {transform!r}; choose from {', '.join(PREDICTION_TRANSFORMS)}")


def alpha_prior_penalty(params, mean, strength, n_sites):
    """Penalty of the optional prior on alpha: ``strength / n_sites * sum (alpha - mean)**2``.

    Args:
        params (array): Flat parameter vector, alpha values first.
        mean (ndarray): Prior mean per alpha value; NaN entries have no prior.
        strength (float): Weight of the penalty.
        n_sites (int): Number of fitted sites.

    Returns:
        jax.Array: The penalty.
    """
    idx = np.flatnonzero(np.isfinite(mean))  # host indices: the selection is fixed at trace time
    diff = jnp.asarray(params, dtype=jnp.float64)[idx] - jnp.asarray(np.asarray(mean)[idx], dtype=jnp.float64)
    return float(strength) * jnp.sum(diff * diff) / int(n_sites)


#: Scaling of the ``weighted`` loss. 2 (default): divided by ``n * sum_t w_t * var_t``. 1 (KinOpt 0.10.0 and 0.11.0):
#: divided by ``n * sum_t w_t``, kept only to reproduce old runs (KNOWN_ISSUES.md, KO1). Objective values of the two
#: versions are not comparable. The other losses are the same in both versions.
LOSS_VERSION = 2
LOSS_VERSIONS = (1, 2)
#: ``sum_t w_t * var_t`` at or below this value: the sites do not differ at any time (it is about the number of times
#: at which they do).
MIN_WEIGHTED_VARIANCE = 1e-12


def loss_record(loss_type, loss_version=LOSS_VERSION):
    """Return the record of the loss for run_config.json and the bundle: its type, version and formula."""
    formula = {"base": "sum(d^2) / n", "softl1": "sum(2 (sqrt(1 + d^2 / 2) - 1)) / n", "cauchy": "sum(log(1 + d^2 / 2)) / n",
               "arctan": "sum(arctan(d^2)) / n",
               "weighted": "sum(w_t d^2) / (n sum_t w_t)" if int(loss_version) == 1 else
                           "sum(w_t d^2) / (n sum_t w_t var_t)"}
    out = {"type": loss_type, "version": int(loss_version), "formula": formula[loss_type],
           "comparable": "objective values only with the same type and version"}
    if loss_type == "weighted":
        out["time_weights"] = "w_t = 1 / (var_t + 1e-8), var_t the variance over the sites at time t"
    return out


def weighted_loss_sums(P, time_weights):
    """Return ``(sum_t w_t, sum_t w_t * var_t)`` as floats, with ``var_t`` the variance over the sites at time ``t``.

    Args:
        P (ndarray): Observed site series, shape (n_sites, n_time).
        time_weights (array): The time weights ``w_t``.

    Raises:
        ValueError: All sites have the same value at every time, so the weighted loss is not defined.
    """
    w = np.asarray(time_weights, dtype=np.float64)
    explained = float(np.sum(w * np.var(np.asarray(P, dtype=np.float64), axis=0)))
    if not explained > MIN_WEIGHTED_VARIANCE:
        raise ValueError("the weighted loss needs sites that differ: all fitted sites have the same value at every time "
                         "point (or there is only one site). Use loss_type = \"base\"")
    return float(np.sum(w)), explained


def _as_int_array(x):
    """Return metadata/index arrays as host NumPy integers for Python indexing."""
    return np.asarray(x, dtype=np.int64)


def _objective(params, P_init, t_max, n,
               gene_alpha_starts, gene_kinase_counts, gene_kinase_idx,
               total_alpha, kinase_beta_starts, kinase_beta_counts,
               K_data, K_indices, K_indptr,
               time_weights, loss_flag, prediction_transform=DEFAULT_PREDICTION_TRANSFORM,
               loss_version=LOSS_VERSION):
    """Compute the loss between observed and predicted site series.

    The prediction for site ``i`` is ``clip(sum_k alpha_ik * sum_j beta_kj * X_kj(t), 0)``, where
    ``X_kj`` are the kinase rows of the CSR matrix. The arithmetic uses ``jax.numpy`` so the function can
    be traced and differentiated; the index arrays are host integers, so the Python loops are unrolled
    at trace time.

    Losses, with ``d = observed - predicted``:

    - 0 (base): ``sum(d**2) / n``
    - 1 (weighted): ``sum(w_t * d**2) / (n_sites * sum(w_t * var_t))``, with ``var_t`` the variance over the sites
      (``loss_version = 1``: divided by ``n_sites * sum(w_t)``)
    - 2 (softl1): ``sum(2 * (sqrt(1 + 0.5 * d**2) - 1)) / n``
    - 3 (cauchy): ``sum(log(1 + 0.5 * d**2)) / n``
    - 4 (arctan): ``sum(arctan(d**2)) / n``

    Any other flag uses the base loss.

    Args:
        params (array): Flat parameter vector: all alpha values, then all beta values.
        P_init (array): Observed site series, shape (n_sites, >= t_max).
        t_max (int): Number of time points used.
        n (int): Divisor of the non-weighted losses (the number of sites when called from
            ``_objective_wrapper``).
        gene_alpha_starts (array of int): Offset of each site's first alpha value.
        gene_kinase_counts (array of int): Number of kinases per site.
        gene_kinase_idx (array of int): Kinase index (in ``_kinase_order``) of each alpha value.
        total_alpha (int): Number of alpha values; beta values start at this offset.
        kinase_beta_starts (array of int): Offset of each kinase's first beta value (and first CSR row).
        kinase_beta_counts (array of int): Number of beta values (CSR rows) per kinase.
        K_data (array): CSR data of the kinase series matrix.
        K_indices (array of int): CSR column indices.
        K_indptr (array of int): CSR row pointers.
        time_weights (array): Per-time-point weights, used by the weighted loss.
        loss_flag (int): Integer loss selector (see above).
        prediction_transform (str): Transform of the summed prediction, one of ``PREDICTION_TRANSFORMS``.

    Returns:
        jax.Array: Scalar JAX array with the loss value.
    """
    params = jnp.asarray(params, dtype=jnp.float64)
    P_init = jnp.asarray(P_init, dtype=jnp.float64)
    K_data = jnp.asarray(K_data, dtype=jnp.float64)
    time_weights = jnp.asarray(time_weights, dtype=jnp.float64)

    t_max = int(t_max)
    n = int(n)
    total_alpha = int(total_alpha)
    loss_flag = int(loss_flag)

    gene_alpha_starts_np = _as_int_array(gene_alpha_starts)
    gene_kinase_counts_np = _as_int_array(gene_kinase_counts)
    gene_kinase_idx_np = _as_int_array(gene_kinase_idx)
    kinase_beta_starts_np = _as_int_array(kinase_beta_starts)
    kinase_beta_counts_np = _as_int_array(kinase_beta_counts)
    K_indices_np = _as_int_array(K_indices)
    K_indptr_np = _as_int_array(K_indptr)

    n_gene = int(P_init.shape[0])
    n_kinase = int(kinase_beta_starts_np.shape[0])

    # M[k, t] = sum_j beta_kj * X_kj(t): kinase activity, (n_kinase, t_max)
    M = jnp.zeros((n_kinase, t_max), dtype=jnp.float64)

    for k in range(n_kinase):
        start = int(kinase_beta_starts_np[k])
        count = int(kinase_beta_counts_np[k])

        for r in range(count):
            global_row = start + r
            beta_val = params[total_alpha + global_row]

            row_start = int(K_indptr_np[global_row])
            row_end = int(K_indptr_np[global_row + 1])

            if row_end > row_start:
                cols = K_indices_np[row_start:row_end]
                vals = K_data[row_start:row_end]
                M = M.at[k, cols].add(beta_val * vals)

    # pred[i, t] = sum_k alpha_ik * M[k, t], (n_sites, t_max)
    pred = jnp.zeros((n_gene, t_max), dtype=jnp.float64)

    for i in range(n_gene):
        start_alpha = int(gene_alpha_starts_np[i])
        count = int(gene_kinase_counts_np[i])

        for j in range(count):
            alpha_global_idx = start_alpha + j
            alpha_val = params[alpha_global_idx]
            kinase_idx = int(gene_kinase_idx_np[alpha_global_idx])
            pred = pred.at[i, :].add(alpha_val * M[kinase_idx, :])

    # Same transform as in _estimated_series (clip by default).
    pred = apply_prediction_transform(pred, prediction_transform)

    diff = P_init[:, :t_max] - pred

    if loss_flag == 0:
        loss_val = jnp.sum(diff * diff)
        return loss_val / n

    if loss_flag == 1:
        weighted = time_weights[:t_max][None, :] * diff * diff
        if int(loss_version) == 1:  # until 0.11.0: the time weights summed once per site row
            total_weight = jnp.sum(time_weights[:t_max]) * n_gene
        else:  # what the weighted loss is for a prediction equal to the site mean at every time
            total_weight = jnp.sum(time_weights[:t_max] * jnp.var(P_init[:, :t_max], axis=0)) * n_gene
        return jnp.sum(weighted) / total_weight

    if loss_flag == 2:
        loss_val = jnp.sum(2.0 * (jnp.sqrt(1.0 + 0.5 * diff * diff) - 1.0))
        return loss_val / n

    if loss_flag == 3:
        loss_val = jnp.sum(jnp.log(1.0 + 0.5 * diff * diff))
        return loss_val / n

    if loss_flag == 4:
        loss_val = jnp.sum(jnp.arctan(diff * diff))
        return loss_val / n

    # Unknown flag: base loss.
    loss_val = jnp.sum(diff * diff)
    return loss_val / n


def _estimated_series(params, t_max, n, gene_alpha_starts, gene_kinase_counts, gene_kinase_idx,
                      total_alpha, kinase_beta_starts, kinase_beta_counts,
                      K_data, K_indices, K_indptr, prediction_transform=DEFAULT_PREDICTION_TRANSFORM):
    """Predict the site time series from a parameter vector.

    Uses the same model as ``_objective``: ``transform(sum_k alpha_ik * sum_j beta_kj * X_kj(t))``, with the
    transform ``prediction_transform`` (default ``"none"``).

    Args:
        params (array): Flat parameter vector: all alpha values, then all beta values.
        t_max (int): Number of time points.
        n (int): Number of sites (rows of the prediction).
        gene_alpha_starts (array of int): Offset of each site's first alpha value.
        gene_kinase_counts (array of int): Number of kinases per site.
        gene_kinase_idx (array of int): Kinase index (in ``_kinase_order``) of each alpha value.
        total_alpha (int): Number of alpha values; beta values start at this offset.
        kinase_beta_starts (array of int): Offset of each kinase's first beta value (and first CSR row).
        kinase_beta_counts (array of int): Number of beta values (CSR rows) per kinase.
        K_data (array): CSR data of the kinase series matrix.
        K_indices (array of int): CSR column indices.
        K_indptr (array of int): CSR row pointers.
        prediction_transform (str): Transform of the summed prediction, one of ``PREDICTION_TRANSFORMS``.

    Returns:
        jax.Array: JAX array of shape (n, t_max) with the predicted series.
    """
    params = jnp.asarray(params, dtype=jnp.float64)
    K_data = jnp.asarray(K_data, dtype=jnp.float64)

    t_max = int(t_max)
    n = int(n)
    total_alpha = int(total_alpha)

    gene_alpha_starts_np = _as_int_array(gene_alpha_starts)
    gene_kinase_counts_np = _as_int_array(gene_kinase_counts)
    gene_kinase_idx_np = _as_int_array(gene_kinase_idx)
    kinase_beta_starts_np = _as_int_array(kinase_beta_starts)
    kinase_beta_counts_np = _as_int_array(kinase_beta_counts)
    K_indices_np = _as_int_array(K_indices)
    K_indptr_np = _as_int_array(K_indptr)

    n_gene = n
    n_kinase = int(kinase_beta_starts_np.shape[0])

    M = jnp.zeros((n_kinase, t_max), dtype=jnp.float64)

    for k in range(n_kinase):
        start = int(kinase_beta_starts_np[k])
        count = int(kinase_beta_counts_np[k])

        for r in range(count):
            global_row = start + r
            beta_val = params[total_alpha + global_row]

            row_start = int(K_indptr_np[global_row])
            row_end = int(K_indptr_np[global_row + 1])

            if row_end > row_start:
                cols = K_indices_np[row_start:row_end]
                vals = K_data[row_start:row_end]
                M = M.at[k, cols].add(beta_val * vals)

    pred = jnp.zeros((n_gene, t_max), dtype=jnp.float64)

    for i in range(n_gene):
        start_alpha = int(gene_alpha_starts_np[i])
        count = int(gene_kinase_counts_np[i])

        for j in range(count):
            alpha_global_idx = start_alpha + j
            alpha_val = params[alpha_global_idx]
            kinase_idx = int(gene_kinase_idx_np[alpha_global_idx])
            pred = pred.at[i, :].add(alpha_val * M[kinase_idx, :])

    return apply_prediction_transform(pred, prediction_transform)


def _objective_wrapper(params, P_init_dense, t_max, gene_alpha_starts, gene_kinase_counts,
                       gene_kinase_idx, total_alpha, kinase_beta_starts, kinase_beta_counts,
                       K_data, K_indices, K_indptr, time_weights, loss_type, prediction_transform=DEFAULT_PREDICTION_TRANSFORM,
                       alpha_prior=None, alpha_prior_strength=0.0, loss_version=LOSS_VERSION, penalties=None):
    """Evaluate the objective for a named loss type.

    Maps ``loss_type`` to the loss flag of ``_objective`` and uses the number of sites as divisor.

    Args:
        params (array): Flat parameter vector: all alpha values, then all beta values.
        P_init_dense (ndarray): Observed site series, shape (n_sites, n_time).
        t_max (int): Number of time points.
        gene_alpha_starts (array of int): Offset of each site's first alpha value.
        gene_kinase_counts (array of int): Number of kinases per site.
        gene_kinase_idx (array of int): Kinase index of each alpha value.
        total_alpha (int): Number of alpha values.
        kinase_beta_starts (array of int): Offset of each kinase's first beta value.
        kinase_beta_counts (array of int): Number of beta values per kinase.
        K_data (array): CSR data of the kinase series matrix.
        K_indices (array of int): CSR column indices.
        K_indptr (array of int): CSR row pointers.
        time_weights (array): Per-time-point weights (used only by ``"weighted"``).
        loss_type (str): One of ``"base"``, ``"weighted"``, ``"softl1"``, ``"cauchy"``, ``"arctan"``; any other
            value uses ``"base"``.
        prediction_transform (str): Transform of the prediction, one of ``PREDICTION_TRANSFORMS``.
        alpha_prior (ndarray | None): Prior mean per alpha value (NaN: no prior). None (default): no prior, the
            objective is the loss alone.
        alpha_prior_strength (float): Weight of the prior's penalty (see ``alpha_prior_penalty``).
        loss_version (int): Scaling of the ``weighted`` loss, 2 or 1 (see ``LOSS_VERSION``).
        penalties (Penalties | None): The optional penalties of ``kinopt.local.objfn.penalties``. None (default): none.

    Returns:
        jax.Array: Scalar JAX array with the loss value (plus the penalties, with a prior or ``penalties``).
    """
    mapping = {"base": 0, "weighted": 1, "softl1": 2, "cauchy": 3, "arctan": 4}
    flag = mapping.get(loss_type, 0)
    loss = _objective(params, P_init_dense, t_max, P_init_dense.shape[0],
                      gene_alpha_starts, gene_kinase_counts, gene_kinase_idx,
                      total_alpha, kinase_beta_starts, kinase_beta_counts,
                      K_data, K_indices, K_indptr, time_weights, flag, prediction_transform, loss_version)
    if alpha_prior is not None:
        loss = loss + alpha_prior_penalty(params, alpha_prior, alpha_prior_strength, P_init_dense.shape[0])
    if penalties is None:
        return loss
    pred = None
    if penalties.needs_prediction:  # the same prediction as in the loss; traced a second time only with this term
        pred = _estimated_series(params, t_max, P_init_dense.shape[0], gene_alpha_starts, gene_kinase_counts,
                                 gene_kinase_idx, total_alpha, kinase_beta_starts, kinase_beta_counts, K_data, K_indices,
                                 K_indptr, prediction_transform)
    return loss + penalties.total(params, pred)
