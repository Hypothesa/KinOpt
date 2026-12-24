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
| `mechanism.toml` | which sheet or [ptmcurve bundle](#a-layer-from-a-ptmcurve-bundle) feeds the `protein` and `phospho` layers (`[[observables]]` `sheet` or `bundle`, `where`), and the [declared drive](#declared-drive) of kinases without data; without the file, the sheets of these names |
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
- **Not supported:** a study without a network, and several `state`s of one entity.
- **A network by reference** must have been built in the folder. KinOpt shows the build command and never runs it, and its
  bundle does not copy such a network.
- **Stale ids:** if the sheets changed after `phoskintime study map`, the run stops and asks you to run it again.

### A layer from a ptmcurve bundle

`bundle = "ptmcurve/phospho"` instead of `sheet` in a layer's `[[observables]]` reads that ptmcurve bundle folder. KinOpt
follows PhosKinTime 0.7.2's rules (`read_ptmcurve` in `phoskintime/study/sources.py`), and checks against PhosKinTime's own
bundle fixtures agree with it to rounding error:

- **Raw data only.** The rows of `observations.csv` with `used = true`. The smooth curves (`curves.csv`) and
  `series.csv` are never read; `sigma` and `noise_sd` are not used.
- **Formats** 2 and 3 (ptmcurve 0.4.0 to 0.5.x).
- **Ids:** format 3 gives each row's `ptm_id` (a protein layer: `protein`). Format 2 needs `ids.csv` in the bundle folder
  (`ptmweave map --key site_id`), or canonical ids as `site_id`. Rows without an id are left out and listed in the run's
  record (`site_ids_without_id`).
- **Units and values** come from `metadata.json` (`dataset.time_unit`, `dataset.value_type`). `[study.sources."<bundle>"]`
  may declare them too, and must agree.
- **Reference time** of intensities: `ref_time` in `contrasts.csv`, else `statistics.ref_time` in `metadata.json` (null:
  each series' first time).
- A technical replicate becomes the replicate `<replicate>.<tech_replicate>`. Replicates are then averaged as for a sheet.
- A layer has one source, so a sheet named as the layer refuses the bundle. Without sheet layers, the study needs no
  `data.xlsx`.
- **Not supported:** different reference times for different series (PhosKinTime allows them). One KinOpt fit has one
  reference time, so the run stops.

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
- Kinases without data: see [below](#kinases-with-incomplete-data).

## Kinases with incomplete data

KinOpt builds a kinase's activity from the kinase's own series, and decides per kinase, so different cases can occur in one
input:

| Series of the kinase | α | β | `beta_status` |
|---|---|---|---|
| protein and phosphosites | fitted | fitted | `fitted` |
| two or more phosphosites, no protein ([Scenario A](https://github.com/bibymaths/KinOpt/blob/main/docs/Scenario%20A.pdf)) | fitted | fitted | `fitted` |
| protein only ([Scenario B](https://github.com/bibymaths/KinOpt/blob/main/docs/Scenario%20B.pdf)), or one phosphosite only | fitted | 1, because β sums to 1 | `fixed_single_series` |
| none, but the study declares a [drive](#declared-drive) | fitted | 1 | `declared_drive` |
| none | [`kinase_data_fallback`](#kinases-without-data) | – | – |

A β of 1 with one series is not a result: `beta_status` (workbook: column `Status` of `Beta Values`) says so. Kinase sites
that were not measured get no β, and a target site without its own series is never fitted.

The two PDFs describe the ideas. KinOpt differs from them in four points:

- It fits all sites together, because β is shared by all sites of a kinase.
- The baseline is a [share](#baseline-share), not a free constant. A free one would make the prediction 1 + b at the reference
  time, where every fold change is 1.
- There is no entropy term. With the sign in the PDFs (−λ Σ α log α, in a loss that is minimized) it would favour a single
  kinase, the opposite of what their text says; the sign should be plus.
- The penalties on the time derivative and towards uniform weights are [optional](#optional-penalties) and off by default,
  and they are scaled to the data so that a strength means the same whatever the size of the changes.

!!! warning "What the data cannot tell"
    - Kinases of a site with nearly the same curve share their α arbitrarily, also when the fit is good. Compare the starts.
    - A kinase that acts on its own measured site can explain it with that site's own series. `kinopt validate`, the log and
      `kinase_data.own_site_edges` in the bundle list such edges.

### Declared drive

A study's `mechanism.toml` can declare the activity of a kinase that was not measured, and PhosKinTime uses it:

```toml
[[inputs]]
id = "kinase_drive"
kind = "table"            # expr, table or pchip
knots = [0, 30, 240]      # minutes
values = [1.0, 2.1, 1.4]
kinases = ["P04637"]      # accessions; without this key: every kinase
source = "where it comes from"
```

KinOpt takes the drive at its own times as the kinase's only series.

- **Scale:** the values are divided by the drive's value at the reference time of the sites, because the data are 1 there. A
  drive that is 0 there, or negative anywhere, stops the run.
- **Measured kinases keep their data.** PhosKinTime uses the drive for them, so KinOpt warns.
- **`kinopt_activity`** is computed from KinOpt's own β. If it covers a kinase without data, the run stops.
- Recorded in `kinase_data.declared_drives`: kind, source, scale factor and values.

The weights then depend on the declared curve, so they are only as good as it is. Separate input files have no drive.

### Kinases without data

A kinase has data if its protein or any of its phosphosites has a row in input1. This is the definition for the whole
ecosystem. `kinase_data_fallback` decides about a kinase with neither data nor a drive; the name and the values `drop` and
`error` are PhosKinTime's.

| Value | A kinase without data |
|---|---|
| `drop` (default) | Only this kinase leaves the network. Its sites are fitted with their remaining kinases; a site left without a kinase is not fitted |
| `error` | The run stops and names the kinases |
| `drop_sites` | Every site of the kinase is dropped, with all its edges |

!!! warning "Weights of a site that lost a kinase are conditional"
    The α of a site always sum to 1. If a kinase is dropped, its share goes to the kinases that remain, so their weights can
    be too large. They are conditional on the drop: do not compare them with weights fitted to all kinases of the site.

| Where | What is reported |
|---|---|
| log, `run_config.json` and bundle manifest (`kinase_data`) | the kinases without data, their edges, the sites that lost a kinase and the sites left without one (PhosKinTime gives those its basal rate) |
| sheet `Dropped Kinase Edges`, bundle table `dropped_kinase_edges` | every dropped edge |
| column `Conditional` of `Alpha Values`; `conditional` in `edge_weights` and `multistart_parameters` | the flag on the weights |

PhosKinTime compares the dropped edges with its own. `estimate_missing_kinases` is the deprecated name of this setting:
`true` is `error`, `false` is `drop_sites`.

## Baseline share

Off by default. With `baseline_share = true` (`--baseline-share`) every site also gets a part $b_i$ that does not change:

$$
\hat P_i(t) = b_i + (1 - b_i) \sum_k \alpha_{ik}\, a_k(t), \qquad \sum_k \alpha_{ik} = 1, \qquad 0 \le b_i \le 1
$$

The prediction stays 1 where every series is 1. α are the kinases' shares of the changing part, so readers such as
PhosKinTime find weights that sum to 1 as before. **PhosKinTime does not use $b_i$.**

- $b_i$ is in the column `Baseline Share` of `Alpha Values` and in `edge_weights.baseline_share`. That of every start is in
  `multistart_params.npz` (`baseline_share`).
- Above 0.95 the site hardly follows its kinases and their shares mean little: `Baseline High`, a warning and
  `baseline_share.high_sites` in the manifest.
- It needs `scaling_method = "none"` and cannot be combined with the prior on α.
- If a site lost a kinase, the baseline can take that kinase's share. It is then not a property of the site.
- It adds one parameter per site. With few times, compare the fit with and without it. It has only been tested on invented
  data.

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

## Optional penalties

Off by default; each needs its own strength, and none has a default. They are the regularization terms of the two PDFs
([issue #22](https://github.com/bibymaths/KinOpt/issues/22)). With all three off, a fit is that of 0.13.0. Turning one
on changes every site or kinase it covers, also those with complete data.

| Setting | Term added to the objective | Covers |
|---|---|---|
| `alpha_uniform_strength` $\lambda_\alpha$ | $\lambda_\alpha\, s\, \frac{1}{N} \sum_i \sum_k (\alpha_{ik} - 1/\lvert N(i)\rvert)^2$ | every α; where the [prior](#optional-prior-on-alpha) gives α a value, the prior's term applies instead |
| `beta_uniform_strength` $\lambda_\beta$ | $\lambda_\beta\, s\, \frac{1}{K} \sum_k \sum_j (\beta_{kj} - 1/\lvert S(k)\rvert)^2$ | the K kinases with several series; with one series β is 1 by its constraint |
| `derivative_strength` $\lambda_d$ | $\lambda_d\, s\, \overline{(\dot P - \dot{\hat P})^2} \,/\, v$ | every site: the slopes between successive times, observed against predicted |

- *N* is the number of fitted sites, $\lvert N(i)\rvert$ the number of kinases of site *i* and $\lvert S(k)\rvert$ the number
  of series of kinase *k*.
- **Scale *s*.** 1 with the `weighted` loss, which is relative already; with the other losses, the mean over the sites of
  the variance over time of their observed series (as in TFOpt 0.3.0). With the `base` loss and the `weighted` loss
  (version 2) every term then changes with the size of the changes in the data as the loss does, and the same strength
  gives the same weights whatever that size. `softl1`, `cauchy` and `arctan` follow the squared error only while the
  residuals are small. The [prior on α](#optional-prior-on-alpha) is not scaled, so with both on their balance depends on
  the size of the changes.
- **Slopes.** Time is taken as a fraction of the time span, so $\lambda_d$ has no unit, and *v* is the mean over the sites of
  the variance of their observed slopes. Short intervals give steep slopes and weigh more, as in the PDFs. It needs at least
  three time points and sites whose slope changes.
- `alpha_uniform_strength` cannot be combined with the [baseline share](#baseline-share): uniform α are shares without a
  baseline. The other two can.
- `beta_uniform_strength` has no effect if no kinase has several series; the log warns and its Summary row is 0.
- The strengths are in the configuration, and the scale, the strengths and the formulas in `loss.penalties` of
  `run_config.json` and of the bundle manifest. The Summary sheet gives each term's value at the fit. The reported objective
  includes them.
- A penalty pulls weights the data do not pin down towards uniform. That is a choice, not a finding: compare the fit
  with and without it. They have only been tested on invented data.

## Open issues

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
