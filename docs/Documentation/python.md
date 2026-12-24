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

Nothing is recomputed: the tables are those `kinopt readout` writes, and the figures are drawn from them. The command
line and `kinopt.api` work as before. The example on this page runs in the tests (`tests/test_docs_python.py`).
