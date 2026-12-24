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
          "fragile": "target_fragility"}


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
        self._tables = None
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
        self._tables = None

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
    def _site(site, table: pd.DataFrame) -> str:
        known = list(pd.unique(table["site_id"].dropna()))
        if site not in known:
            import difflib
            close = difflib.get_close_matches(str(site), known, n=5, cutoff=0.3) or known[:5]
            raise KeyError(f"{site!r} is not a fitted site of this result; give a canonical site id such as "
                           f"{', '.join(close)}")
        return site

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
