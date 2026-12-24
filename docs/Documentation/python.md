# Use it from Python

`kinopt.KinOpt` opens a PhosKinTime [study folder](inputs.md#study-folder) and gives the fit, its tables and its figures
in plain Python objects:

- **tables** are pandas DataFrames;
- **figures** are matplotlib Figures, made without pyplot, so they leave your backend and open figures alone;
- **sites and kinases** are KinOpt's ids: canonical site ids (`P12345-S-15-phospho`) and UniProt accessions.

```python
from kinopt import KinOpt

kin = KinOpt("my_study")             # opens results_kinopt/ if the folder already has a result
kin.fit(n_starts=8)                  # api.run_study, with any RunConfig setting
print(kin.results_dir, kin.bundle)

activity = kin.activity()            # kinase activity over time
site = kin.contributions()["site_id"].dropna().iloc[0]    # any fitted site
print(kin.contributions(site).head())
print(kin.fragile().sort_values("fragility", ascending=False).head())

kin.plot_activity(top=5).savefig("activity.png")
kin.plot_contributions(site).savefig("contributions.png")
kin.plot_knockouts().savefig("knockouts.png")
```

| Call | Returns | From |
|---|---|---|
| `KinOpt(study_folder, condition=None)` | the study, opened on its result if it has one (of that condition) | `results_kinopt/run_config.json` |
| `.fit(**settings)` | itself, after a new fit | `kinopt.api.run_study` |
| `.results_dir`, `.bundle` | the results folder and run bundle (Paths), or None before a fit | |
| `.activity()` | `kinase_activity` | `kinopt.analysis.readout.network_readout` |
| `.contributions(site=None)` | `contributions`, all sites or one | the same |
| `.knockouts()` | `knockout_matrix` | the same |
| `.fragile()` | `target_fragility` | the same |
| `.tables()` | every readout table, by name (as in the [run bundle](bundle.md)) | the same |
| `.plot_activity(top=10)` | activity of the `top` kinases with the largest `kinase_load` | the tables above |
| `.plot_contributions(site)` | each kinase's contribution to one site | `contributions` |
| `.plot_knockouts()` | heatmap of the selected rows of `knockout_matrix` | `knockout_matrix` |

More readout tables, each also a table of the run bundle:

| Call | Returns | From |
|---|---|---|
| `.load()` | signal each kinase carries (`kinase_load`) | `network_readout` |
| `.edge_load(site=None)`, `.dominant(site=None)` | signal per edge (`edge_load`); dominant kinase per site, overall and early, mid, late (`target_dominance`) | the same |
| `.windows()` | the early, mid and late windows | `kinopt.analysis.time_windows` on the run's times |
| `.effects()`, `.components(kinase)` | per kinase: size, peak, β at bounds (`kinase_activity_summary`); its series and β (`kinase_site_detail`) | `network_readout` |
| `.bounds()`, `.quality()`, `.similarity()` | `bound_pressure`, `observed_vs_reconstructed`, `curve_similarity` | the same |
| `.curves(site=None)` | observed and fitted series, long: `site_id`, `gene`, `time`, `observed`, `fitted` | the Observed and Estimated sheets |
| `.edges(min_alpha=None)`, `.dag(protein)` | signed kinase → site edges (`network_edges`); control graph of one protein | `network_edges`, `control_dag` |
| `.weights()`, `.starts()` | `{"alpha", "beta"}` sheets; one row per start | `kinopt.api.read_results` |
| `.checks()`, `.dropped()` | `constraint_checks`, `kkt_conditions`, `prediction_check`; `dropped_kinase_edges` | `kinopt.bundle.build.build_tables` |
| `.check()` | whether the study will run, before a fit | `kinopt.api.validate_study` |
| `.verify()` | whether the run bundle is valid and unaltered | `kinopt.bundle.check_bundle` |
| `.write_tables(folder)` | every readout table as CSV, the folder as a Path | `kinopt readout` |
| `.page()`, `.report_page()` | the run's `sankey.html` and `report.html` (Paths) | written with `fit_analysis` and `report` |
| `.figures()` | the figure files the run wrote, by path without `.png` | the run (`constraint_residuals` and `observed_range` always; the others with `plots` and `fit_analysis`) |

A file the run did not write raises an error that names the setting that writes it. The last three methods only find
files and import no plotting module.

Nothing is recomputed: the tables are those `kinopt readout` writes, and the figures are drawn from them. The command
line and `kinopt.api` work as before. The example on this page runs in the tests (`tests/test_docs_python.py`).
