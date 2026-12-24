# Testing

---

## Running Tests

From the project root:

```bash
pixi run -e dev test
pixi run -e dev check-import
```

With coverage:

```bash
pixi run -e dev test-cov
```

The test configuration is in `pytest.ini`. The tests use small synthetic inputs and need no files from `data/`
(which is not tracked).

---

## Test files

| File | What it checks |
|---|---|
| `tests/test_k1_kinase_ordering.py` | Each kinase's activity uses only its own series; reordering the interactions changes no result; the written `Estimated` sheet reproduces with each kinase's own β; a mismatched kinase row layout is rejected (defect K1) |
| `tests/test_scipy_slsqp.py` | `scipy-slsqp` converges with constraint residuals ≤ 1e-10 and stays within the bounds |
| `tests/test_multistart_selection.py` | Multistart ranking: feasible and successful starts by objective; infeasible starts by violation |
| `tests/test_input_consistency.py` | Sites without input1 rows, duplicated sites and kinases without series raise errors |
| `tests/test_named_time_columns.py` | Named times and units, `x1..xN` refused, value types converted to linear fold changes |
| `tests/test_incomplete_kinase_data.py` | Kinases with incomplete data: one test per case, the declared drive, `beta_status` and the baseline share, on invented curves with known weights |
| `tests/test_penalties.py` | The optional penalties (uniform α, uniform β, time derivative): each term's formula, its scale, that smaller changes in the data give the same weights, the settings and their records |
| `tests/test_default_fit_unchanged.py` | A default fit gives the α, β, objective and bundle tables of 0.13.0, compared by value with `tests/data/default_fit_reference` (written by `tools/default_fit_reference.py`) |
| `tests/test_ecosystem_inputs.py` | Canonical ids, ptmweave's example network (`tests/data/example_network`, invented), the converter, the bundle and the opt-in prior |
| `tests/test_study_ptmcurve_bundle.py` | A study layer from a ptmcurve bundle: the same series as a sheet and as a bundle give the same input and the same fit; raw intensities, curves never read, refusals |
| `tests/test_facade.py` | `kinopt.KinOpt`: each method returns what `run_study` and `network_readout` return; figures without pyplot |
| `tests/test_docs_python.py` | The example of the page Use it from Python runs as written |
| `tests/test_ode_copy_option.py` | The workbook is copied into `ode_data_dir` only with `--copy_to_ode_data_dir` |
| `tests/test_start_seed.py` | The starting values come from `start_seed` |
| `tests/test_multistart_settings.py` | `n_starts` and `jitter_scale` reach the multistart |
| `tests/test_default_config.py` | The default method and multistart settings |
| `tests/test_gitignore.py` | The exclusions listed in `AGENTS.md` are ignored by git |

---

## Writing tests

Write the test first and see it fail. Use synthetic inputs (see `tests/test_k1_kinase_ordering.py` for a small
kinase/site layout) and `tmp_path` for files; do not depend on `data/` or on results folders.
