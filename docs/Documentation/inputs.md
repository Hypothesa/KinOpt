# Inputs

KinOpt reads either a [study folder](#study-folder) or separate files. Nothing about the data is assumed.

## Study folder

A [PhosKinTime](https://github.com/bibymaths/phoskintime) study folder (0.7.2 or later) is enough on its own:

```bash
kinopt validate my_study
kinopt run my_study
```

| In the folder | What KinOpt takes from it |
|---|---|
| `config.toml` | the `[study]` table: names of the other files and `[study.sources]`. The rest is PhosKinTime's and is not used |
| `mechanism.toml` | which sheet feeds the `protein` and `phospho` layers (`[[observables]]` `sheet`, `where`); without the file, the sheets of these names |
| `data.xlsx` | those two sheets, and the `meta` sheet with their `time_unit`, `value_type` and `baseline` |
| `ids.csv` | the ids written by `phoskintime study map` |
| `network/` | the ptmweave network |
| `kinopt.toml` | optional: KinOpt's fit settings |

- **The study's files are only read.** Results go to `my_study/results_kinopt` (or `--results-dir`), which PhosKinTime does
  not count as part of the study. The tables KinOpt made are in its `study/` folder.
- **Times:** both sheets must have the same times, also when their units differ. KinOpt fits them together on one set of
  times, so other studies stop with an error; no time is interpolated or dropped.
- **Replicates** are averaged after their conversion to linear fold changes. If a replicate has no value at a time, the
  mean is that of the others; if none has one, the run stops.
- **Conditions:** a study with several needs `--condition NAME`.
- **Ids:** a row's `ptm_id`, else its id in `ids.csv`, else a UniProt accession in `protein`. Unresolved rows are listed and
  not fitted.
- **Not supported:** a layer from a ptmcurve bundle, a study without a network, and several `state`s of one entity.
- **A network by reference** must have been built in the folder. KinOpt shows the build command and never runs it, and its
  bundle does not copy such a network.
- **Stale ids:** if the sheets changed after `phoskintime study map`, the run stops and asks you to run it again.

### Fit settings

Put them in `my_study/kinopt.toml`, which is read automatically. Settings it does not name keep KinOpt's defaults:

```toml
[kinopt]
n_starts = 64
kinase_data_fallback = "drop"
```

`--config other.toml` replaces this file, and the command's options override both. It cannot name inputs: the study decides
them. The study's `config.toml` is PhosKinTime's, and KinOpt takes no fit settings from it.

`run_config.json` records the study under `study`: sheets, declarations, condition, replicates and the sha256 of the files.

## Separate files

A run on separate files reads three inputs and two declarations.

| Input | What it is |
|---|---|
| `input1` | Time series, CSV: a key column and one column per time |
| `ids` | The canonical id of every row of input1, written by `ptmweave map --key` |
| `network` | A [ptmweave](https://github.com/bibymaths/ptmweave) network folder (`ptmweave-network/1`) |
| `time_unit` | Unit of input1's time headers: `min`, `h` or `s` |
| `value_type` | What input1's values are (below) |

`kinopt validate` checks them with the code the run uses, and lists everything that would not be fitted.

## input1: named times

```text
site,0,0.5,4,24
KINA,1.0,1.3,1.9,1.1
SUBB_S8,1.0,1.1,2.2,1.6
```

- Each time column is named by its time in `time_unit`, sorted and without repeats; there are at least two. Any number of
  times is fine: KinOpt has no default time grid. Results are in minutes.
- Positional headers (`x1`, `x2`, …) are refused, because they do not say which time they are.
  `phoskintime convert-times` ([PhosKinTime 0.7.2](https://github.com/bibymaths/phoskintime/releases/tag/v0.7.2) or later) renames them from a list of times.
- One row per protein or phosphosite, including the kinases' own rows. Other columns are ignored; missing values are an
  error.
- `time_points` in `config.toml` (minutes) is an optional check of the headers.

## Value types

KinOpt fits **linear fold changes**. Declare what the values are; they are converted as follows:

| `value_type` | Conversion |
|---|---|
| `linear_fc` | used as given |
| `log2_fc` | 2^v |
| `intensity` | v / v(baseline), per row |
| `log2_intensity` | 2^v, then divided by the baseline |

Intensities need `baseline`: a time of input1, in `time_unit`, or `"first"`. A row without a value above zero at the
baseline is listed and not fitted. A negative value declared as `linear_fc` or `intensity` is an error.

## Canonical ids

Outputs name proteins by UniProt accession and sites by ptmweave id (`P04637-S-15-phospho`). Gene symbols are written next
to them for display only. The ids come from ptmweave, never from KinOpt:

```bash
ptmweave map entities.csv --key site -o ids.csv
```

`entities.csv` holds input1's key column (here `site`) and the columns ptmweave maps from (`uniprot` or `gene`, `residue`,
`position`, `ptm`). A row whose status is not `ok` (unknown, ambiguous gene, isoform, residue mismatch) is **listed and not
fitted**; KinOpt does not guess. Two rows with one id, or a row missing from `ids`, is an error.

## Network

KinOpt reads the network folder as ptmweave wrote it (`manifest.json`, `nodes`, `edges`; Parquet or CSV).

| Edge | Use |
|---|---|
| `enzyme->site`, sign +1, onto a phospho site with an input1 row | fitted |
| sign −1 (phosphatase) | reported, not fitted |
| sign 0 (unknown), another modification, a site without an input1 row | reported, not fitted |
| other edge types | counted |

- The reported edges are in `network_edges_not_fitted.csv` and the bundle table `excluded_edges`.
- **Scores are never weights.** Each source's `score_kind` is read from the manifest and recorded.
- The network's `input.sha256`, the sha256 of its edges file and its licence summary are written to `run_config.json`, the
  workbook's Metadata sheet and the bundle. `input.sha256` identifies the entity list the network was built for, not its
  edges; compare `edges_sha256` to know whether two networks have the same edges. That is the sha256 of `edges.parquet`, or of
  `edges.csv` if there is no parquet file; `edges_file` says which. PhosKinTime compares it with its study's network.
- Kinases without data: see [below](#kinases-without-data).

## Kinases without data

KinOpt builds a kinase's activity from the kinase's own series, so a kinase of the network needs at least one row in
input1: its protein or any of its phosphosites. `kinase_data_fallback` decides about the others. The name and the values
`drop` and `error` are PhosKinTime's.

| Value | A kinase without data |
|---|---|
| `drop` (default) | Only this kinase leaves the network. Its sites are fitted with their remaining kinases; a site left without a kinase is not fitted |
| `error` | The run stops and names the kinases |
| `drop_sites` | Every site of the kinase is dropped, with all its edges |

!!! warning "Weights of a site that lost a kinase are conditional"
    The α of a site always sum to 1. If a kinase is dropped, its share goes to the kinases that remain, so their weights can
    be too large. They are conditional on the drop: do not compare them with weights fitted to all kinases of the site.

Every run reports:

- the kinases without data and the edges they lost;
- the sites that lost at least one kinase, with their remaining kinases;
- the sites left without any kinase, which are not fitted (PhosKinTime gives such sites its basal rate).

This is in the log, in the workbook's sheet `Dropped Kinase Edges`, in `run_config.json` and in the
[bundle](bundle.md) (`kinase_data` in the manifest, table `dropped_kinase_edges`). The weights themselves are flagged too:
the column `Conditional` of the sheet `Alpha Values`, and `conditional` in the bundle's `edge_weights` and
`multistart_parameters`. The bundle also has the warnings `kinases_without_data` and `conditional_weights`.

This is the definition for the whole ecosystem: a kinase has data if its protein or any of its phosphosites is measured. The
bundle records which of the two each kinase had (`kinase_data.kinases_with_data`: `protein`, `phosphosites` or `both`) and
the dropped edges, so that PhosKinTime can check that it uses the same edges.

`estimate_missing_kinases` is the deprecated name of this setting. It is still read, with a warning: `true` is `error`,
`false` is `drop_sites`. A config or `run_config.json` that has it runs as before; one with neither name now gets `drop`.

## Optional prior on alpha

Off by default. With `alpha_prior` (a [ptmlink](https://github.com/bibymaths/ptmlink) bundle) and `alpha_prior_strength`,
the objective gets a penalty that pulls α towards the kinases' probabilities *p*:

$$
\frac{\lambda}{N} \sum_{i} \sum_{k} \Big(\alpha_{ik} - \frac{p_{ik}}{\sum_l p_{il}}\Big)^2
$$

with $\lambda$ the strength and *N* the number of fitted sites. The sum runs over the sites where every kinase has a
probability; other sites have no prior. The strength has no default. It is relative to the loss, so
a strength chosen for one `loss_type` or `loss_version` does not carry over to another.

- Only **calibrated probabilities** are accepted (`ptmlink score --calibration`). A percentile is a rank, not a
  probability, and is refused. ptmlink publishes no calibration; the prior has only been tested on invented data.
- ptmlink's scores are **CC BY-NC-SA** data. The licence is written to every output, and the result is non-commercial.
- The reported objective includes the penalty, which the Summary sheet also gives on its own.

## Open issues

- **ptmcurve bundles.** A study layer from a ptmcurve bundle is refused. To support it, KinOpt would read the rows of
  `observations.csv` with `used = true` and form fold changes at the bundle's reference time, as PhosKinTime does
  (`phoskintime/study/sources.py`).
- **Study folders in the app.** `kinopt-app` takes separate files. It should also accept a zipped study folder, as TFOpt's
  app does.

## Upgrading from KinOpt 0.11

| 0.11 | 0.12 |
|---|---|
| `x1` … `x14` and `time_points` | columns named by their time, and `time_unit` |
| fold changes assumed | `value_type` declared |
| `GeneID`, `Psite` | a key column and `ids.csv` |
| `input2.csv` | `network/` |
| `api.validate_inputs(input1, input2)` | `api.validate_config(config)` |

The best route is a new network from `ptmweave build`, which records its sources and licences. To keep an old `input2.csv`,
use the legacy converter:

```bash
phoskintime convert-times …                       # name input1's columns by their time
kinopt entities --input1 input1.csv --input2 input2.csv -o entities.csv
ptmweave map entities.csv --key entity -o ids.csv
kinopt convert-input2 input2.csv --ids ids.csv --evidence-class curated -o network
```

- The key `entity` is `GENE` or `GENE|S_15`. An input1 with `GeneID` and `Psite` columns can be used with it as it is.
- input2 does not record the evidence class, source, version or licence of its edges. You state the evidence class; the
  network says licence *unknown* and *no redistribution*, so its edges are not copied into bundles.
- Results folders of 0.11 are read by 0.11. Bundles of schema 1.0 can still be checked.
- 0.11 left the first row of input1 out when it looked for kinases without series; every row counts now. `scaling_method =
  "log"`, which failed with pandas 3, works again.
