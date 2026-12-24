<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bibymaths/KinOpt/main/docs/assets/brand/wordmark-dark.svg">
    <img alt="KinOpt: kinase effects on phosphorylation" src="https://raw.githubusercontent.com/bibymaths/KinOpt/main/docs/assets/brand/wordmark-light.svg" width="520">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/kinopt/"><img alt="PyPI" src="https://img.shields.io/pypi/v/kinopt"></a>
  <a href="https://github.com/bibymaths/KinOpt/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/bibymaths/KinOpt?sort=semver"></a>
  <a href="https://github.com/bibymaths/KinOpt/actions/workflows/test.yml"><img alt="Tests" src="https://github.com/bibymaths/KinOpt/actions/workflows/test.yml/badge.svg"></a>
  <a href="https://github.com/bibymaths/KinOpt/actions/workflows/publish.yml"><img alt="Release workflow" src="https://github.com/bibymaths/KinOpt/actions/workflows/publish.yml/badge.svg"></a>
  <a href="https://github.com/bibymaths/KinOpt/actions/workflows/deploy-docs.yml"><img alt="Docs workflow" src="https://github.com/bibymaths/KinOpt/actions/workflows/deploy-docs.yml/badge.svg"></a>
  <a href="https://bibymaths.github.io/KinOpt/"><img alt="Documentation" src="https://img.shields.io/badge/docs-bibymaths.github.io%2FKinOpt-1f2a44"></a>
  <a href="https://pixi.sh"><img alt="Pixi" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3a8fd6">
  <a href="https://github.com/bibymaths/KinOpt/blob/main/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-c4692f"></a>
  <a href="https://doi.org/10.5281/zenodo.24676890"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24676890.svg"></a>
</p>

# KinOpt

KinOpt (kinase–substrate network optimisation for phosphoproteomics; not the chemical-kinetics package of the same name).

**Documentation:** <https://bibymaths.github.io/KinOpt/> · [Release notes](https://github.com/bibymaths/KinOpt/tree/main/release-notes) ·
[Changelog](https://github.com/bibymaths/KinOpt/blob/main/docs/CHANGELOG.md) · [Cite](https://github.com/bibymaths/KinOpt/blob/main/CITATION.cff) · [Security](https://github.com/bibymaths/KinOpt/blob/main/SECURITY.md) · [Terms of use](https://github.com/bibymaths/KinOpt/blob/main/TERMS_OF_USE.md)

KinOpt estimates the cumulative effect of kinases on the phosphorylation of their substrate sites from
phosphoproteomics time series, including the effect of a kinase's own phosphorylation on its activity. For every
site it fits how much each of its kinases contributes (α), and for every kinase how its protein and site series
combine into its activity (β):

$$\hat P_i(t) = \sum_k \alpha_{ik} \sum_j \beta_{kj} X_{kj}(t),\qquad
\sum_k \alpha_{ik} = 1,\ \alpha_{ik} \in [0, 1],\qquad \sum_j \beta_{kj} = 1$$

The default solver is SciPy SLSQP with these constraints and the bounds as hard constraints, run from 64 seeded
starts. KinOpt was split out of [PhosKinTime](https://github.com/bibymaths/phoskintime), which uses its results.

## Install and run

From PyPI:

```bash
pip install kinopt
kinopt-local                   # or: python -m kinopt.local
```

For exact reproduction of published results use pixi.lock; pip install gives compatible versions.

Run it from a project folder that contains a `config.toml` (copy the
[template from the repository](https://github.com/bibymaths/KinOpt/blob/main/config.toml)); KinOpt also takes its
input and output folders from there. From a clone of the repository, with [Pixi](https://pixi.sh):

```bash
pixi install
pixi run kinopt-local          # PYTHONPATH=. python -m kinopt.local
```

With a [PhosKinTime](https://github.com/bibymaths/phoskintime) study folder, that folder is the only input: `kinopt run my_study`.

Without one, a run reads three inputs from `data/` (or the folder set in `[paths]` of `config.toml`): `input1.csv` (time series, one
column per time, named by the time), `ids.csv` (canonical ids of its rows, from `ptmweave map --key`) and `network/` (a
[ptmweave](https://github.com/bibymaths/ptmweave) network, whose `enzyme->site` edges are fitted). Declare `time_unit` and
`value_type` in `config.toml`; nothing about the data is assumed. The
[Inputs page](https://bibymaths.github.io/KinOpt/Documentation/inputs.html) has the formats and how to convert files of
KinOpt 0.11. Results go to `paths.results_dir`: the
workbook `kinopt_results.xlsx` (α, β, summary, observed, estimated and residual series), the multistart
records, per-protein plots and `report.html`. Use a new results folder for each run.

Settings are in `config.toml` (see the [configuration reference](https://bibymaths.github.io/KinOpt/Documentation/configuration.html)):

| Setting | Default |
|---|---|
| `method` | `scipy-slsqp` (hard constraints). The JAXopt methods (`projected-gradient`, `lbfgsb`, …) are approximate options with penalty-enforced constraints |
| `n_starts`, `jitter_scale` | 64, 0.10 |
| `start_seed` | 20260115 |
| `loss_type` | `weighted` (check runs of 0.10.0 and 0.11.0 with it: [known issue KO1](https://github.com/bibymaths/KinOpt/blob/main/KNOWN_ISSUES.md)) |
| β bounds | −4, 4 |

A default run takes about 20 minutes on a machine with enough cores (one start takes several minutes).

## Development

```bash
pixi run -e dev test            # tests (synthetic inputs, no data needed)
pixi run -e dev check-import
pixi run -e docs docs-build     # documentation (Zensical)
pixi run check-release v0.13.0  # versions, changelog and release notes agree
```

Releases: see [release-notes/README.md](https://github.com/bibymaths/KinOpt/blob/main/release-notes/README.md).

## Citation

Cite KinOpt with the metadata in [CITATION.cff](https://github.com/bibymaths/KinOpt/blob/main/CITATION.cff):
[doi:10.5281/zenodo.24676890](https://doi.org/10.5281/zenodo.24676890) (all versions; resolves to the latest).
Each release is archived on Zenodo with its own DOI; 0.12.1 is
[doi:10.5281/zenodo.25545500](https://doi.org/10.5281/zenodo.25545500).

## License

- **Code:** BSD-3-Clause, see [LICENSE](https://github.com/bibymaths/KinOpt/blob/main/LICENSE).
- **Documentation:** CC BY 4.0, see [LICENSE-docs.md](https://github.com/bibymaths/KinOpt/blob/main/LICENSE-docs.md).
- **Third-party material** (wordmark font outlines under SIL OFL 1.1, dependencies):
  [THIRD_PARTY.md](https://github.com/bibymaths/KinOpt/blob/main/THIRD_PARTY.md).
- Research use and no warranty: [TERMS_OF_USE.md](https://github.com/bibymaths/KinOpt/blob/main/TERMS_OF_USE.md). Reporting vulnerabilities: [SECURITY.md](https://github.com/bibymaths/KinOpt/blob/main/SECURITY.md).
