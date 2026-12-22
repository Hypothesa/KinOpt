from kinopt import api
from kinopt.bundle import check_bundle
from kinopt.examples import write_example

# 1. Inputs: the synthetic example (or your own config.toml, input1.csv, ids.csv and network folder)
config_file = write_example("my-project")

# 2. Configure: config.toml plus overrides (or build api.RunConfig(input1=..., network=..., ...))
config = api.load_config(config_file, n_starts=4, plots=False)

# 3. Check the inputs
report = api.validate_config(config)
print(report.checks[["check", "status", "count"]])
if not report.ok:
    raise SystemExit("fix the inputs first")

# 4. Run (writes config.results_dir and the run bundle)
result = api.run(config, progress=lambda done, total, outcome: print(f"start {done}/{total}: {outcome.fun:.6g}"))
print("best objective", result.best_objective, "selected start", result.selected_start)
print(result.kkt.conditions)

# 5. Read the results
results = api.read_results(config.results_dir)
alpha = results.sheets["Alpha Values"]  # Gene, Psite, Kinase, Alpha
beta = results.sheets["Beta Values"]  # Kinase, Psite, Beta
print(alpha.head())
print("bundle ok:", check_bundle(result.bundle).ok)
