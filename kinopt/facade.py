"""`KinOpt`: one study folder, its fit and its readout tables and figures, from Python.

Every method calls an existing function: `kinopt.api.run_study` for the fit and
`kinopt.analysis.readout.network_readout` for the tables. The figures are drawn from those tables; nothing is
recomputed. Tables are pandas DataFrames, figures matplotlib Figures (made without pyplot, so the backend and the open
figures of the caller are left alone). Sites and kinases are KinOpt's ids: canonical site ids such as
``P12345-S-15-phospho`` and UniProt accessions.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

#: The readout tables behind each method (names as in the run bundle's ``tables/``).
TABLES = {"activity": "kinase_activity", "contributions": "contributions", "knockouts": "knockout_matrix",
          "fragile": "target_fragility", "load": "kinase_load", "edge_load": "edge_load", "dominant": "target_dominance",
          "effects": "kinase_activity_summary", "components": "kinase_site_detail", "bounds": "bound_pressure",
          "quality": "observed_vs_reconstructed", "similarity": "curve_similarity", "edges": "network_edges"}
#: The checks of the fit among the bundle tables (`kinopt.bundle.build.build_tables`).
CHECKS = ("constraint_checks", "kkt_conditions", "prediction_check")
#: The files of the run that each setting writes (for the message when one is missing).
_WRITTEN_BY = {"page": "fit_analysis = true", "report_page": "report = true", "figures": "plots = true or fit_analysis = true"}


class KinOpt:
    """KinOpt on one PhosKinTime study folder.

    Opening the folder reads nothing but ``results_kinopt/run_config.json``: if the folder holds a result (of the same
    condition, when one is given), the tables and figures come from it until `fit` runs again.

    Args:
        study_folder (str | Path): The study folder.
        condition (str | None): The condition to fit; needed when the data have several.

    Attributes:
        folder (Path): The study folder.
        condition (str | None): The condition given.
        results_dir (Path | None): The results folder of the result shown, or None before a fit.
        bundle (Path | None): Its run bundle (zip), or None.
    """

    def __init__(self, study_folder, condition=None):
        from kinopt.inputs.study import RESULTS_FOLDER
        self.folder = Path(study_folder).expanduser().resolve()
        self.condition = condition
        self.results_dir = self.bundle = None
        self._tables = self._bundle_tables = None
        found = self.folder / RESULTS_FOLDER
        rc = found / "run_config.json"
        if rc.is_file():
            ran = (json.loads(rc.read_text()).get("study") or {}).get("condition")
            if condition is None or condition == ran:
                self._open(found)

    def __repr__(self) -> str:
        shown = self.results_dir if self.results_dir is not None else "no result yet"
        return f"KinOpt({str(self.folder)!r}, condition={self.condition!r}): {shown}"

    def _open(self, results_dir: Path, bundle: Path | None = None) -> None:
        self.results_dir = Path(results_dir)
        zips = sorted(self.results_dir.glob("*.kinopt.zip"))
        self.bundle = bundle if bundle is not None else (zips[0] if zips else None)
        self._tables = self._bundle_tables = None

    def fit(self, **settings) -> "KinOpt":
        """Fit the study with `kinopt.api.run_study`; the tables and figures then come from this fit.

        Args:
            **settings: Passed to `run_study` as they are: fit settings by `RunConfig` field name, and
                ``results_dir``, ``config``, ``progress``, ``quiet``.

        Returns:
            KinOpt: self.
        """
        from kinopt.api import run_study
        result = run_study(self.folder, self.condition, **settings)
        self._open(result.results_dir, result.bundle)
        return self

    def _need_result(self) -> Path:
        if self.results_dir is None:
            raise RuntimeError(f"{self.folder} has no KinOpt result yet (results_kinopt/run_config.json); call .fit() first")
        return self.results_dir

    def _readout(self) -> dict:
        if self.results_dir is None:
            raise RuntimeError(f"{self.folder} has no KinOpt result yet (results_kinopt/run_config.json); call .fit() first")
        if self._tables is None:
            from kinopt.analysis.readout import network_readout
            self._tables = network_readout(self.results_dir)
        return self._tables

    # ---------------------------------------------------------------------------------------------- tables

    def tables(self) -> dict:
        """Every readout table of the result (`network_readout`): name to DataFrame."""
        return {name: t.copy() for name, t in self._readout().items()}

    def activity(self) -> pd.DataFrame:
        """Kinase activity over time (``kinase_activity``): ``kinase``, ``time``, ``activity``."""
        return self._readout()[TABLES["activity"]].copy()

    def contributions(self, site=None) -> pd.DataFrame:
        """Each kinase's contribution to each site over time (``contributions``).

        Args:
            site (str | None): A canonical site id; None: every site.
        """
        table = self._readout()[TABLES["contributions"]]
        return (table if site is None else table[table["site_id"] == self._site(site, table)]).reset_index(drop=True)

    def knockouts(self) -> pd.DataFrame:
        """Effect of removing each kinase on each site (``knockout_matrix``)."""
        return self._readout()[TABLES["knockouts"]].copy()

    def fragile(self) -> pd.DataFrame:
        """How much each site depends on one kinase (``target_fragility``)."""
        return self._readout()[TABLES["fragile"]].copy()

    @staticmethod
    def _site(site, table: pd.DataFrame, column="site_id", what="fitted site", example="a canonical site id") -> str:
        known = list(pd.unique(table[column].dropna()))
        if site not in known:
            import difflib
            close = difflib.get_close_matches(str(site), known, n=5, cutoff=0.3) or known[:5]
            raise KeyError(f"{site!r} is not a {what} of this result; give {example} such as {', '.join(close)}")
        return site

    def _one(self, name: str, site=None) -> pd.DataFrame:
        table = self._readout()[TABLES[name]]
        return (table if site is None else table[table["site_id"] == self._site(site, table)]).reset_index(drop=True)

    # ------------------------------------------------------------------------------------- tables, round 2

    def load(self) -> pd.DataFrame:
        """How much signal each kinase carries over its targets (``kinase_load``, `kinopt.analysis.kinase_load`)."""
        return self._one("load")

    def edge_load(self, site=None) -> pd.DataFrame:
        """Signal routed through each kinase -> site edge (``edge_load``).

        Args:
            site (str | None): A canonical site id; None: every site.
        """
        return self._one("edge_load", site)

    def dominant(self, site=None) -> pd.DataFrame:
        """The dominant kinase of each site, overall and in the early, mid and late windows (``target_dominance``).

        Args:
            site (str | None): A canonical site id; None: every site.
        """
        return self._one("dominant", site)

    def windows(self) -> pd.DataFrame:
        """The early, mid and late windows of `dominant`: `kinopt.analysis.time_windows` on the run's times."""
        from kinopt.analysis import time_windows
        from kinopt.analysis.readout import load_run
        return time_windows(load_run(self._need_result()).time_points)

    def effects(self) -> pd.DataFrame:
        """Per kinase: size and peak of its activity, its β at the bounds (``kinase_activity_summary``)."""
        return self._one("effects")

    def components(self, kinase) -> pd.DataFrame:
        """What makes up one kinase's activity: its protein and site series with their β (``kinase_site_detail``).

        Args:
            kinase (str): The kinase's accession.
        """
        table = self._readout()[TABLES["components"]]
        kinase = self._site(kinase, table, "kinase", "kinase", "an accession")
        return table[table["kinase"] == kinase].reset_index(drop=True)

    def bounds(self) -> pd.DataFrame:
        """β at or near their bounds, per kinase (``bound_pressure``)."""
        return self._one("bounds")

    def quality(self) -> pd.DataFrame:
        """Observed against reconstructed size of each site (``observed_vs_reconstructed``)."""
        return self._one("quality")

    def similarity(self) -> pd.DataFrame:
        """Fréchet distance between the observed and fitted curve of each site (``curve_similarity``)."""
        return self._one("similarity")

    def curves(self, site=None) -> pd.DataFrame:
        """Observed and fitted series, long: ``site_id``, ``gene``, ``time`` (min), ``observed``, ``fitted``.

        The Observed and Estimated sheets of the workbook (`kinopt.analysis.readout.load_run`), reshaped.

        Args:
            site (str | None): A canonical site id; None: every site.
        """
        from kinopt.analysis.readout import load_run
        from kinopt.inputs import site_id
        run = load_run(self._need_result())
        genes = run.run_config.get("genes") or {}
        from kinopt.local.utils.timecols import parse_time_header
        def long(sheet, key, name):
            times = [c for c in sheet.columns if parse_time_header(c) is not None]
            out = sheet.melt(id_vars=[key, "Psite"], value_vars=times, var_name="time", value_name=name)
            return out.rename(columns={key: "protein"}).assign(time=lambda d: d["time"].astype(float))
        both = long(run.observed, "GeneID", "observed").merge(long(run.estimated, "Gene", "fitted"),
                                                              on=["protein", "Psite", "time"], how="outer", sort=False)
        both.insert(0, "site_id", [site_id(a, p) for a, p in zip(both["protein"], both["Psite"])])
        both.insert(1, "gene", [genes.get(a) for a in both["protein"]])
        both = both[["site_id", "gene", "time", "observed", "fitted"]]
        return (both if site is None else both[both["site_id"] == self._site(site, both)]).reset_index(drop=True)

    def edges(self, min_alpha=None) -> pd.DataFrame:
        """Signed kinase -> site edges with their α, knockout effect and fragility (``network_edges``).

        Args:
            min_alpha (float | None): Leave out edges with ``|alpha| < min_alpha`` (`kinopt.analysis.network_edges`);
                None: the readout table, every edge.
        """
        if min_alpha is None:
            return self._one("edges")
        from kinopt.analysis import network_edges
        from kinopt.analysis.readout import add_ids, load_run
        rt, run = self._readout(), load_run(self.results_dir)
        edges = network_edges(run.alpha, rt["knockouts"], rt["target_fragility"], min_alpha=min_alpha)
        return add_ids(edges, run.run_config.get("genes") or {})

    def dag(self, protein) -> pd.DataFrame:
        """Control graph protein -> site -> kinase of one protein (`kinopt.analysis.control_dag` on ``knockouts``).

        Args:
            protein (str): The protein's accession; it needs a fitted site.
        """
        from kinopt.analysis import control_dag
        from kinopt.analysis.readout import add_ids, load_run
        ko = self._readout()["knockouts"]
        protein = self._site(protein, ko, "protein", "protein with a fitted site", "an accession")
        return add_ids(control_dag(ko, protein=protein), load_run(self.results_dir).run_config.get("genes") or {})

    def weights(self) -> dict:
        """The fitted weights: ``{"alpha": Alpha Values, "beta": Beta Values}`` (`kinopt.api.read_results`)."""
        from kinopt.api import read_results
        sheets = read_results(self._need_result()).sheets
        return {"alpha": sheets["Alpha Values"], "beta": sheets["Beta Values"]}

    def starts(self) -> pd.DataFrame:
        """One row per multistart start, with its objective and verdicts (`kinopt.api.read_results` ``multistart``)."""
        from kinopt.api import read_results
        return read_results(self._need_result()).multistart

    def _bundled(self) -> dict:
        if self._bundle_tables is None:
            from kinopt.bundle.build import build_tables
            self._bundle_tables = build_tables(self._need_result())[0]
        return self._bundle_tables

    def checks(self) -> dict:
        """The checks of the fit: ``constraint_checks``, ``kkt_conditions`` and ``prediction_check``
        (`kinopt.bundle.build.build_tables`)."""
        return {name: self._bundled()[name].copy() for name in CHECKS}

    def dropped(self) -> pd.DataFrame:
        """The kinase -> site edges left out because the kinase has no data (``dropped_kinase_edges``)."""
        return self._bundled()["dropped_kinase_edges"].copy()

    def check(self) -> pd.DataFrame:
        """Whether the study will run, before a fit: the ``checks`` of `kinopt.api.validate_study`."""
        from kinopt.api import validate_study
        return validate_study(self.folder, self.condition).checks

    def verify(self):
        """Whether the run bundle is valid and unaltered: `kinopt.bundle.check_bundle` (``ok``, errors, warnings)."""
        from kinopt.bundle import check_bundle
        if self.bundle is None:
            raise RuntimeError(f"{self._need_result()} has no run bundle (*.kinopt.zip); fit with bundle = true")
        return check_bundle(self.bundle)

    def write_tables(self, folder) -> Path:
        """Write every readout table as CSV into ``folder``, as ``kinopt readout --out folder`` does.

        Returns:
            Path: The folder.
        """
        import argparse
        from kinopt.cli import _readout
        folder = Path(folder)
        _readout(argparse.Namespace(results_dir=self._need_result(), out=folder))
        return folder

    # ------------------------------------------------------------------------------------ files the run wrote

    def _written(self, pattern: str, what: str) -> list:
        root = self._need_result()
        hits = sorted(p for p in root.rglob(pattern) if not {"study", "logs"} & set(p.relative_to(root).parts[:1])
                      and ".kinopt" not in p.as_posix())
        if not hits:
            raise FileNotFoundError(f"{root} has no {pattern}: the run did not write it; fit with {_WRITTEN_BY[what]}")
        return hits

    def page(self) -> Path:
        """The interactive Sankey diagram of the α weights the run wrote (``sankey.html``), as a Path."""
        return self._written("sankey.html", "page")[0]

    def figures(self) -> dict:
        """The figure files the run wrote, by their path in the results folder without ``.png`` (``General/kld``)."""
        root = self.results_dir
        return {p.relative_to(root).with_suffix("").as_posix(): p for p in self._written("*.png", "figures")}

    def report_page(self) -> Path:
        """The run's own HTML report (``report.html``), as a Path."""
        return self._written("report.html", "report_page")[0]

    # --------------------------------------------------------------------------------------------- figures

    def plot_activity(self, top=10):
        """Activity over time of the ``top`` kinases with the largest control load (``kinase_load``).

        Returns:
            matplotlib.figure.Figure
        """
        from matplotlib.figure import Figure
        load = self._readout()["kinase_load"].sort_values("total_load_auc_abs", ascending=False)
        chosen = list(load["kinase"].head(top))
        act = self.activity()
        fig = Figure(figsize=(7, 4.5), layout="constrained")
        ax = fig.add_subplot()
        for kinase in chosen:
            rows = act[act["kinase"] == kinase].sort_values("time")
            gene = rows["kinase_gene"].dropna()
            ax.plot(rows["time"], rows["activity"], marker="o", ms=3,
                    label=f"{gene.iloc[0]} ({kinase})" if len(gene) else kinase)
        ax.set(xlabel="time (min)", ylabel="activity", title=f"Kinase activity, top {len(chosen)} by control load")
        ax.legend(fontsize="small", frameon=False)
        return fig

    def plot_contributions(self, site):
        """Each kinase's contribution to one site over time.

        Args:
            site (str): A canonical site id.

        Returns:
            matplotlib.figure.Figure
        """
        from matplotlib.figure import Figure
        rows = self.contributions(site)
        fig = Figure(figsize=(7, 4.5), layout="constrained")
        ax = fig.add_subplot()
        for kinase, part in rows.groupby("kinase", sort=False):
            part = part.sort_values("time")
            gene = part["kinase_gene"].dropna()
            ax.plot(part["time"], part["contribution"], marker="o", ms=3,
                    label=f"{gene.iloc[0]} ({kinase})" if len(gene) else kinase)
        gene = rows["gene"].dropna()
        ax.set(xlabel="time (min)", ylabel="contribution",
               title=f"Contributions to {site}" + (f" ({gene.iloc[0]})" if len(gene) else ""))
        ax.legend(fontsize="small", frameon=False)
        return fig

    def plot_knockouts(self):
        """Heatmap of the knockout effects (the ``selected`` rows of ``knockout_matrix``, in its order).

        Returns:
            matplotlib.figure.Figure
        """
        import numpy as np
        from matplotlib.figure import Figure
        ko = self.knockouts()
        ko = ko[ko["selected"].astype(bool)]
        rows = ko.sort_values("kinase_order").drop_duplicates("kinase")["kinase"].tolist()
        cols = ko.sort_values("target_order").drop_duplicates("site_id")["site_id"].tolist()
        grid = ko.pivot_table(index="kinase", columns="site_id", values="effect", aggfunc="first").reindex(index=rows,
                                                                                                         columns=cols)
        fig = Figure(figsize=(max(5, 0.35 * len(cols) + 3), max(3, 0.35 * len(rows) + 2)), layout="constrained")
        ax = fig.add_subplot()
        lim = float(np.nanmax(np.abs(grid.to_numpy()))) if grid.size and np.isfinite(grid.to_numpy()).any() else 1.0
        image = ax.imshow(grid.to_numpy(dtype=float), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize="x-small")
        ax.set_yticks(range(len(rows)), rows, fontsize="small")
        metric = ko["metric"].iloc[0] if len(ko) else "effect"
        ax.set_title(f"Knockout effect ({metric}); empty: no edge")
        fig.colorbar(image, ax=ax, label=metric)
        return fig
