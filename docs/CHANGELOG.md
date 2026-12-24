# Changelog

All notable changes to **KinOpt** are documented here. Release notes for users are in
[`release-notes/`](https://github.com/bibymaths/KinOpt/tree/main/release-notes).

This changelog is generated from the Git history with [git-cliff](https://git-cliff.org).


## 0.14.0 - 2026-12-24


### Added

- Optional penalties towards uniform alpha and beta, and on the time derivative (#22)
  New settings, all off by default (not set; none has a default strength), in `config.toml`, the study's
  `kinopt.toml`, `kinopt.api` and the app: `alpha_uniform_strength` (`--alpha-uniform-strength`), `beta_uniform_strength`
  (`--beta-uniform-strength`) and `derivative_strength` (`--derivative-strength`). With all three off, fits are those of 0.13.0.

### Fixed

- **deps:** Accept pyarrow 26, for one environment with PhosKinTime 0.7.6

### Documentation

- Docs(citation): KinOpt 0.13.0's version DOI (10.5281/zenodo.25586485)
- Docs(release): 0.14.0 notes name issue #22's penalties and their settings

### Tests

- A default fit gives the values of 0.13.0 (alpha, beta, objective, every bundle table)

### Build and maintenance

- Chore(release): version 0.14.0 and its release notes
- Chore(release): version 0.14.0 in the changelog

## 0.13.0 - 2026-12-24


### Added

- **facade:** Kinopt.KinOpt, a study folder's fit, tables and figures from Python
- **study:** Read a study layer from a ptmcurve bundle (raw observations, PhosKinTime's read_ptmcurve rules)
- **facade:** Round 2, the rest of KinOpt's readout from kinopt.KinOpt

### Documentation

- Docs(citation): KinOpt 0.12.1's version DOI (10.5281/zenodo.25545500)
- Docs: Use it from Python, with an example that a test runs

### Tests

- Test(study): a missing ptmcurve bundle is reported as not found, no longer refused as a kind of source

### Build and maintenance

- Chore(release): version 0.13.0 and its release notes
- Chore(release): version 0.13.0 in the changelog

## 0.12.1 - 2026-12-22


### Added

- A declared kinase drive as series, beta_status, an optional baseline share (#22)

### Documentation

- Docs(citation): KinOpt 0.12.0's version DOI (10.5281/zenodo.25543471)
- Docs(release): kinopt-vis 0.12.0 shows the new parts of a 1.1 bundle
- Docs(inputs): kinases with incomplete data, both scenarios, declared drive and baseline share (#22)

### Build and maintenance

- Chore(release): version 0.12.1 in the changelog

## 0.12.0 - 2026-12-22


### Added

- Read input time columns named by their time, as well as positional x1..xN
- Read named times, declared values, canonical ids and ptmweave networks; bundle contract 1.1 (**breaking**)
- `kinopt run STUDY` reads a PhosKinTime study folder as its single input
- Fit settings from the study's kinopt.toml; stale ids refused; edges_file recorded
- Kinase_data_fallback: drop only a kinase without data by default; flag the conditional weights (**breaking**)
- The bundle records which data each kinase had (protein, phosphosites or both)
- The control graph's protein is a setting (control_protein); no EGFR default (**breaking**)

### Fixed

- **examples:** Use accessions that are not in UniProt; correct the kinopt-vis proposal
- **fitanalysis:** No crash when all weights are equal; add the study shared with TFOpt
- The weighted loss is divided by n * sum(w_t * var_t) (loss_version 2) (**breaking**)
- **bundle:** The symbol of a kinase without data in dropped_kinase_edges

### Documentation

- **citation:** KinOpt 0.11.0's version DOI (10.5281/zenodo.24686728)

### Tests

- Test: the second study shared with TFOpt (shared sites, kinases without data, a declared drive)
- An accepted start may be a worse KKT point, but its loss must show it

### Build and maintenance

- Remove the unused viz Pixi environment
- Prepare release 0.12.0

## 0.11.0 - 2026-11-30


### Added

- **analysis:** Network readouts and curve similarity as library functions
- **optimality:** KKT diagnostics module (#8)
- **objfn:** Prediction_transform clip | none | softplus (#4)
- **api:** Library API and `kinopt` command; prediction_transform setting; KKT in the workbook
- **bundle:** Run bundles (Parquet, contract 1.0) and `kinopt bundle` / `--check`
- **cli:** `kinopt readout` and `kinopt similarity` from a results folder
- **app:** Guided GUI `kinopt-app` (standard-library server, plain HTML/JS/CSS)
- **examples:** Generated synthetic example and the three use cases, tested
- **api:** Run(quiet=True); the GUI greys out disabled buttons
- **cli:** Kinopt run lists the allowed values of --method, --loss-type and --prediction-transform
- Default prediction_transform "none"; negative predictions are flagged per site (**breaking**)
- SLSQP converges to KKT points; a start is accepted only if it passes the KKT check (**breaking**)

### Fixed

- **exporter:** Label the objective row; add a true SSE row (#5)
- **api:** Config.toml without n_starts/jitter_scale keeps 10 and 0.20
- **app:** Log wraps inside the panel; the working folder shows as <workdir> in the log
- **optimality:** KKT multipliers by BVLS; the run also reports the estimated-multiplier verdict
- **optimality:** Dual-feasibility residual never shows as -0
- **notebooks:** Notebook 08 runs again and computes KKT conditions; new tutorial 10
- **local:** Kinopt-local --help works without a config.toml; a run without one gets a clear error
- **app:** A GUI run is quiet in the terminal and cleans up after itself
- **cli:** End the console commands with a clean exit; no abort in native teardown (#13)

### Changed

- No configuration read at import; explicit paths for library use
- Remove scripts/ and app/; maintainer tools move to tools/ (**breaking**)
- Remove the deprecated alias kinopt.optimality.KKT (**breaking**)
- No default time grid in the code; time points come only from the configuration (**breaking**)

### Performance

- **slsqp:** Evaluate the sum-to-one constraints as one compiled vector function (#6)

### Documentation

- **citation:** KinOpt's Zenodo DOI in CITATION.cff, README and docs
- Use cases, tutorials from the notebooks, GUI video, command line, run bundle schema
- **changelog:** 0.11.0
- **release-notes:** State the #5 change correctly: the "SSE" row changes meaning
- **metrics:** The Summary row name in code formatting (it rendered as an HTML tag)
- Prediction_transform none, convergence and acceptance, time points from the configuration
- **app:** Re-record the video tutorial for 0.11.0's GUI
- **release-notes:** 0.11.0 changes results: prediction_transform none, KKT acceptance, required time points
- **changelog:** 0.11.0 with the release branch's changes
- **release-notes:** The clean exit of the console commands (#13)
- **changelog:** 0.11.0 with the clean-exit fix

### Build and maintenance

- Current GitHub Actions majors; AGENTS.md without kinopt.evol; name disambiguation
- Add pyarrow (Parquet tables of the run bundle)
- **release:** Version 0.11.0 and its release notes

## 0.10.0 - 2026-11-30


### Added

- Integrated tfopt into package for SLSQP, pymoo remaining
- Added direct link to open file from CLI
- Add LateX result generation: integrate latexit utility into main processing flow and update function calls to include output directory.
- Initialize the repository from PhosKinTime
- Add AGENTS.md for Codex
- Add notebook for alpha/beta parameter layout and generate toy parameter values
- Add missing data scenarios explanation
- Add scipy-slsqp method: SciPy SLSQP with hard constraints
- **brand:** KinOpt logo, wordmarks and favicons in the BioVisForge style
- **brand:** Neutral second line in the wordmark
- **config:** Default to scipy-slsqp with 64 starts and jitter 0.10 (**breaking**)
- **config:** Find config.toml from the working directory when installed

### Fixed

- Result file neames fixes for tfopt and kinopt and minor fixes in io utils
- Silly mistake in residuals in kinopt - FIXED
- No optimization for synthetic placeholder in kinase and no imputation - FIXED
- Fix water fall plot
- Minor fix in path
- Preprocessing and data reading fixed - silly processing mistake
- Display the missing kinases in output before optimization in kinopt && working on some fixes - tfopt
- Fix audit findings: packaging, docs, changelog, CLI, logconf notes
- Fix local constraints and NSGA result compatibility regressions
- Fix CHANGELOG path in `mkdocs.yml` configuration
- Fix K1: lay out kinase rows in the order the beta offsets assume
- Rank feasible multistart starts by objective, not by violation
- Raise on unmappable inputs instead of reusing or misaligning series
- **opt:** Reject trust-constr; never drop a constraint silently
- Importing a module has no side effects
- **cli:** Method names match the optimizer; --help reads nothing; config.cli repaired
- **optimality:** Honest names, tolerance and correct arguments
- **fitanalysis:** Working entry point; organiser files only real genes
- Logger named "kinopt"; remove unused PhosKinTime classes
- **plots:** Use matplotlib.colormaps (cm.get_cmap is removed)
- **processing:** Write outputs only to the configured output folder

### Changed

- Matching plots to tfopt for kinopt and change in plotting colors, lines and markers
- Added docstrings - kinopt.local, models and kinopt.powell
- Refactor optimization methods: change default method to DE, enhance time series data handling, and improve parallel processing
- Refactor plotting functions in postfit.py: enhance aesthetics, adjust text labels, and save figures with improved dimensions; update sheetutils.py to change Excel sheet name for estimated values
- Refactor output logging in main.py and related files: replace print statements with logger.info for better logging consistency; adjust njit decorator in minfn.py and randmod.py to disable parallel execution.
- Update configuration and data handling: modify default loss function, adjust beta value bounds, and enhance data loading and result saving processes; add new results directory for output files.
- Comment out output file copy in main.py and clean up package import in powell.jl
- Refactor package imports in powell.jl and remove commented-out code in __main__.py; add Project.toml for dependency management
- Refactor function names and improve data handling in powell.jl; update README.md to remove outdated requirements and dependencies
- Enhance threading support and update parameter handling in powell.jl: set JULIA_NUM_THREADS, change default constraint type to nonlinear, and improve beta counts data structure; add detailed documentation for calculate_estimated_series function.
- Update threading configuration and improve residuals calculation in powell.jl; enhance README.md with instructions for running the Julia script directly.
- Remove powell module references from README.md and update usage instructions
- Simplify transformations by removing unnecessary power calculations and update constraints for beta parameter handling
- Refactor optimization workflows: add multi-start support, enhance constraint handling, and improve result export.
- Refactor configuration handling: integrate `config_loader`, remove hardcoded paths, simplify constants, and enhance CLI default handling.
- Update optimizer configuration: switch method to DE, clean up optrun.py, and streamline imports
- Refactor optimization: replace DE with GA, enhance tournament selection, clip negative values, and clean up unused operations
- Refactor optimization problem: accelerate with Numba, improve loss calculations, and simplify constraint handling. Revise `config_loader` to robustly identify project root and adjust directory setup logic.
- Update optimization: switch to NSGA-II, replace GA with DE in optrun.py, adjust termination criteria, and refine algorithm configuration
- Refactor optimization pipeline: replace NSGA-II with UNSGA-III, add Das-Dennis partition heuristic, refactor objective evaluation with Numba, enhance population evaluation, and update loss configuration.
- Refactor and document: enhance type annotations and docstrings across optimization and plotting modules, streamline multistart fitting logic, clarify heuristic for Das-Dennis partitions, and improve readability in initialization and constraint handling functions.
- Move all modules into the `protwise` namespace (phoskintime#43)
- (phoskintime#43) Migrate `global_model` to `networkmodel` namespace and update imports and paths project-wide. Adjust asset paths, rename files, and update documentation for consistency.
- Complete kinopt.evol runtime migration away from pymoo imports
- Enforce alpha/beta group constraints in evolutionary optimization
- Copy the workbook into ode_data_dir only with --copy_to_ode_data_dir
- Seed the starting values from config (`[kinopt] start_seed`)
- Align .gitignore with the exclusions in AGENTS.md
- Read multistart n_starts and jitter_scale from config (optional keys)
- **optimality:** Rename kinopt.optimality.KKT to kinopt.optimality.checks (**breaking**)

### Removed

- Remove evolutionary optimization submodule `kinopt.evol`.

### Performance

- Optimize Numba JIT compilation: enable caching for objective function and set matplotlib backend to 'Agg' for plotting

### Documentation

- Added docstrings - config, kinopt.evol, kinopt.fitanalysis
- Added docstrings - tfopt.evol, utils
- Updated metadata, README's of tfopt and its modules
- Update cleanup.py and README.md: clarify comments, enhance data processing descriptions, and improve module structure
- Update mkdocs.yml and README.md: enhance documentation structure, add markdown extensions, and clarify usage instructions
- Update README.md and PYPI_README.md: enhance command-line usage instructions, clarify module descriptions, and add new plotting module documentation
- Enhance documentation: add argument and return descriptions for functions across multiple files
- Enhance documentation: add argument and return descriptions for functions across multiple files
- Enhance documentation: update parameter descriptions to use 'Args' and 'Returns' format across multiple files
- Enhance documentation: update function return descriptions and add missing 'Args' sections across multiple files
- Add CHANGELOG.md and git-cliff configuration for automated changelog generation
- Update changelog task paths to use `docs/CHANGELOG.md` location
- Correct the documentation to the current code
- **readme:** Wordmark, badges, model, install and defaults
- **license:** LICENSE, documentation license, third-party notices
- Zensical.toml replaces mkdocs.yml; automatic API reference
- **api:** Clean Google-style docstrings and comments in every module
- **optimality:** Link the KKT diagnostics issue (#8)
- Remove the background page and its figures
- **release:** "Breaking changes" section in the 0.10.0 release notes

### Tests

- Run main() on synthetic inputs in the multistart-settings test
- Compare the SLSQP objective with a relative tolerance

### Build and maintenance

- Add non-psite time series to K_array and clean up commented code in construct.py; adjust docstring formatting in filter.py
- Format YAML and Python files: standardize spacing and remove unnecessary newlines for improved readability
- Clean up formatting across modules and documentation
- Remove Dockerfile and the stale kinopt-evol task
- **changelog:** Group the mixed commit history in cliff.toml
- **changelog:** Headings without brackets; quote config section names
- **release:** Tag-triggered GitHub release instead of PyPI publishing
- **release:** 0.10.0
- **release:** Publish the kinopt package to PyPI (trusted publishing)
- **release:** Refresh the 0.10.0 changelog and release notes
- Test workflow on push and pull requests; Pages build and deploy as separate jobs
- **release:** Regenerate the 0.10.0 changelog
- **release:** Regenerate the 0.10.0 changelog
- **pypi:** Dependency bounds at the validated versions
- **release:** Regenerate the 0.10.0 changelog

