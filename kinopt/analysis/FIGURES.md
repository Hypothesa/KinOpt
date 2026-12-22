# Legacy figures and tables → `kinopt.analysis`

Every figure drawn by KinOpt 0.10's Streamlit app (`app/kinopt.py`) and every CSV written by its scripts
(`kinopt_network_readout.py`, `curve_similarity.py`), all removed in 0.11.0, with the function that now returns its
data.
All functions are in `kinopt.analysis` and return tidy `pandas.DataFrame`s; nothing is drawn.

Common arguments: `alpha` ("Alpha Values"), `beta` ("Beta Values"), `series` (input1, or the Observed sheet to
reproduce the script), `observed` ("Observed"), `time_points` (the run's, from its configuration). Column renames from
the legacy tables: `Gene` → `protein`, `Psite` → `psite`, `Kinase`/`KnockedKinase` → `kinase`,
`dominant_overall_share` → `fragility`, `dominant_overall` → `dominant_kinase`.

## App: Plotly figures (`fig_*`)

| Legacy figure (function, title) | Data | How to redraw |
|---|---|---|
| `fig_bar_kinase_control_load` — "Kinase control load (top)" | `kinase_load(...)` | horizontal bar of `total_load_auc_abs` per `kinase`, top 25 |
| `fig_scatter_breadth_vs_load` — "Kinase breadth vs control load" | `kinase_load(...)` | x `n_targets`, y `total_load_auc_abs`; label kinases with `total_load_auc_abs > 1.0` (app default threshold) |
| `fig_scatter_boundpressure_vs_load` — "Constraint pressure vs control load" | `kinase_load(...)` (or `bound_pressure(beta)` merged on `kinase`) | x `frac_beta_at_bound`, y `total_load_auc_abs` |
| `fig_target_dominance_distribution` — "Target control dominance distribution" | `target_fragility(...)` | histogram of `fragility`, 35 bins, probability density |
| `fig_fragile_targets_bar` — "Most fragile targets" | `target_fragility(...)` | horizontal bar of `fragility` per `protein psite`, top 25, x range [0, 1.05] |
| `fig_obs_vs_reconstructed` — "Observed vs reconstructed target magnitude" | `observed_vs_reconstructed(target_fragility(..., observed=obs))` | x `obs_auc_abs`, y `pred_auc_abs`; lines `y = x` and `y = x ± band_offset`; text for rows with `labelled` |
| `fig_knockout_distribution` — "Distribution of kinase knockout effects (ΔAUC)" | `knockouts(...)` | histogram of `delta_auc_abs`, 45 bins, density, vertical line at 0 |
| `fig_knockout_top_edges(direction="activating")` — "Strongest activating edges (top ΔAUC)" | `knockouts(...)` | 20 largest `delta_auc_abs`, label `protein psite ← kinase` |
| `fig_knockout_top_edges(direction="suppressing")` — "Strongest suppressing edges (most negative ΔAUC)" | `knockouts(...)` | 20 smallest `delta_auc_abs` |
| `fig_ko_heatmap` — "Kinase × TargetSite KO effect" | `knockout_matrix(knockouts(...), value_col="delta_auc_abs" or "delta_peak_abs")` | rows `kinase` ordered by `kinase_order`, columns (`protein`, `psite`) ordered by `target_order`, value `effect`, diverging scale symmetric around 0 (the app drew empty cells as 0; they are NaN here) |
| `fig_timeseries_kinase` — "Latent kinase activity A_j(t)" (kinase drilldown) | `kinase_activity(...)` | `activity` vs `time` for one `kinase` |
| `fig_timeseries_target_decomp` — "Target reconstruction and contributions" (target drilldown) | `reconstruction(..., observed=obs, transform="none")`, `contributions(...)`, `edge_load(...)` | `value_observed` and `value_reconstructed` vs `time`; plus `contribution` of the kinases with `rank_in_target <= 8` (app default top-k) |

The drilldown side tables: "β-site rows for selected kinase" = `kinase_site_detail(...)` filtered on `kinase`;
"Knockout effects for selected target" = `knockouts(...)` filtered on `protein`/`psite`, sorted by
`delta_auc_abs` descending.

## App: gravis networks

| Legacy graph | Data | How to redraw |
|---|---|---|
| "Alpha network (Kinase → Target)" (`build_alpha_network` + `render_gravis`) | `network_edges(alpha, ko, fragility, edge_mode=..., min_alpha=..., kinases=..., proteins=..., exclude_kinase=...)`, `network_nodes(edges)` | edge kinase → `target`; width `1 + 6 * weight / max(weight)`; edge colour by `sign` (green +, red −, grey 0/NaN); kinase nodes black if `is_dominant`; node size `12 + 2 * log1p(degree)` |
| "Activating edges" | `network_edges(...)` rows with `sign > 0` | as above |
| "Suppressing edges" | `network_edges(...)` rows with `sign < 0` | as above |
| "EGFR control logic DAG (Gene → site → kinase)" (`build_egfr_control_dag`) | `control_dag(knockouts(...), protein="<accession>", topk_per_site=17)` | edges `source` → `target`; width ~ `weight`; solid if `sign > 0` (activating), dashed if `sign < 0` (inhibitory) |

## App: tables and downloads

| Legacy table / download | Function |
|---|---|
| "Latent kinase activity summary" (`kinopt_latent_kinase_activity_summary.csv`) | `kinase_activity_summary(...)` |
| "Target dominant kinases" (`kinopt_target_dominant_kinases.csv`) | `target_dominance(...)` (window columns, long) + `target_fragility(..., observed=obs)` (the rest) |
| "Kinase load" (`kinopt_kinase_load.csv`) | `kinase_load(...)` |
| "Knockout effects" (`kinopt_knockout_effects.csv`) | `knockouts(...)` |
| "Download heatmap edges" (`ko_heatmap_edges_<metric>.csv`) | `knockout_matrix(...)` rows with `selected` |
| Overview metrics (edges, kinases, targets, knockout rows) | `len(alpha)`, `beta["Kinase"].nunique()`, `len(target_fragility(...))`, `len(knockouts(...))` |
| Dominance windows (sidebar "Early/Late window") | `time_windows(time_points, n_early=4, n_late=4)` |

## Scripts

| Script output | Function |
|---|---|
| `kinopt_network_readout.py` → `kinopt_latent_kinase_activity_summary.csv` | `kinase_activity_summary(beta, series)` |
| `kinopt_network_readout.py` → `kinopt_target_dominant_kinases.csv` | `target_dominance(...)` + `target_fragility(..., observed=obs)` |
| `kinopt_network_readout.py` → `kinopt_kinase_load.csv` | `kinase_load(...)` |
| `kinopt_network_readout.py` → `kinopt_knockout_effects.csv` | `knockouts(..., renormalize=True)` |
| `curve_similarity.py` → `frechet_kinopt.csv` | `curve_similarity(observed, estimated)` (and `frechet_distance(a, b)`) |

To reproduce the script exactly, pass the Observed sheet as `series` (the script read kinase sites from
"Observed"); the app read "Observed" (or "Estimated") first and input1 second
(`series=observed, fallback_series=input1`). The fitted model used input1 rows (`series=input1`).

The wide script table can be rebuilt with

```python
dom = target_dominance(alpha, beta, series)
wide = dom.pivot(index=["protein", "psite"], columns="window", values=["dominant_kinase", "share"])
```
