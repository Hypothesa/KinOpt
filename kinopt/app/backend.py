"""The GUI's backend: one session per ``kinopt-app`` start, bound to one working folder.

Everything the GUI does goes through `Session` and calls the library functions the command line uses
(``kinopt.api.validate_inputs``, ``kinopt.api.run``, the run bundle). Files are only read from and written to the
working folder: uploads go to ``<workdir>/inputs/`` (the network's files to ``inputs/network/``) and runs to ``<workdir>/runs/<run id>/``; paths from
the browser are resolved against the working folder and refused if they leave it.

A run executes in its own process (its own process group on POSIX), so it can be cancelled with its workers.
"""
from __future__ import annotations

import dataclasses
import io
import multiprocessing as mp
import os
import queue as queue_mod
import secrets
import signal
import threading
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

#: Roles of the uploaded files and their file name in ``<workdir>/inputs``.
UPLOAD_ROLES = {"input1": "input1.csv", "ids": "ids.csv"}
#: Valid stand-ins for reading a config.toml that does not declare these; never used for a run.
DECLARED = {"time_unit": "min", "value_type": "linear_fc"}
#: Files of a network folder (role ``network``), stored under their own names in ``<workdir>/inputs/network``. A new
#: file replaces its counterpart in the other format, so that a reader never sees two versions of a table.
NETWORK_FILES = {"manifest.json": None, "nodes.parquet": "nodes.csv", "edges.parquet": "edges.csv",
                 "nodes.csv": "nodes.parquet", "edges.csv": "edges.parquet"}
#: File types accepted for input1 and ids.
ALLOWED_SUFFIXES = {".csv"}
#: Default upload limit per file (bytes).
DEFAULT_MAX_UPLOAD_BYTES = 50 * 1024 * 1024

#: Settings shown first in the configuration step; the others are folded away as advanced options.
BASIC_SETTINGS = ["time_unit", "value_type", "baseline", "method", "n_starts", "prediction_transform", "loss_type", "lower_bound", "upper_bound"]
#: Settings the browser may not set: they name files or folders (the session chooses them inside the working folder).
LOCKED_SETTINGS = {"input1", "network", "ids", "results_dir", "out_file", "copy_to_ode_data_dir", "bundle", "alpha_prior",
                   "alpha_prior_strength"}
#: Choices of the settings with a fixed set of values.
CHOICES = {
    "time_unit": ["min", "h", "s"],
    "value_type": ["linear_fc", "log2_fc", "intensity", "log2_intensity"],
    "method": None,  # filled from kinopt.local.opt.methods.METHODS
    "prediction_transform": ["clip", "none", "softplus"],
    "loss_type": ["base", "weighted", "softl1", "cauchy", "arctan"],
    "kinase_data_fallback": ["drop", "error", "drop_sites"],
    "scaling_method": ["none", "min_max", "log", "temporal", "segmented", "slope", "cumulative"],
    "init_strategy": ["hybrid", "jitter", "uniform"],
}
_RESULT_TABLES = ["metrics", "convergence", "multistart", "constraint_checks", "edge_weights", "regulator_weights",
                  "kkt_conditions", "kkt_multipliers", "prediction_check"]


class PathError(ValueError):
    """A path from the browser leaves the working folder or names something not allowed."""


class UploadError(ValueError):
    """An upload is refused; ``status`` is the HTTP status to answer with."""

    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


def _run_worker(config: dict, events) -> None:
    """Run ``kinopt.api.run`` in a child process and report progress and the outcome on ``events``."""
    if hasattr(os, "setpgrp"):
        os.setpgrp()  # own process group: cancel stops the joblib workers too
    try:
        from kinopt import api
        cfg = api.RunConfig(**config)
        result = api.run(cfg, progress=lambda done, total, o: events.put(
            ("progress", int(done), int(total), int(o.start_id), float(o.fun))), quiet=True)  # log: in the GUI
        events.put(("done", float(result.best_objective), int(result.selected_start),
                    None if result.bundle is None else str(result.bundle)))
    except BaseException:  # report every failure to the GUI
        events.put(("failed", traceback.format_exc()))
    finally:
        # joblib keeps idle workers for 300 s and the process would wait for them at exit: stop them now, flush
        # the events, and exit normally (so joblib also removes its temporary memory-mapping folders).
        try:
            from joblib.externals.loky import get_reusable_executor
            get_reusable_executor().shutdown(wait=True, kill_workers=True)
        except Exception:
            pass
        events.close()
        events.join_thread()


@dataclasses.dataclass
class _Run:
    run_id: str
    folder: Path
    process: object
    events: object
    state: str = "running"
    done: int = 0
    total: int = 0
    best: float | None = None
    started: float = dataclasses.field(default_factory=time.time)
    finished: float | None = None
    error: str | None = None
    bundle: str | None = None
    selected_start: int | None = None


class Session:
    """State of one GUI session: the working folder, the token, the uploads and the runs.

    Args:
        workdir (str | Path): The working folder; created if missing. Nothing is written outside it.
        max_upload_bytes (int): Largest accepted upload.
        token (str | None): Session token; a random one by default.
        config (str | Path | None): config.toml whose settings pre-fill the configuration step (its paths are not
            used). Without one, the time unit and the value type must be chosen (KinOpt assumes neither).
    """

    def __init__(self, workdir, max_upload_bytes=DEFAULT_MAX_UPLOAD_BYTES, token=None, config=None):
        self.workdir = Path(workdir).expanduser().resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.max_upload_bytes = int(max_upload_bytes)
        self.token = token or secrets.token_urlsafe(32)
        self._runs: dict[str, _Run] = {}
        self._lock = threading.Lock()
        self._ctx = mp.get_context("spawn")
        self.config = None if config is None else Path(config).expanduser().resolve()
        self._config_values = {}
        if self.config is not None:
            from kinopt import api
            try:
                values = api.load_config(self.config).to_dict()
            except api.UndeclaredInputError as exc:  # the user declares them on the first step
                values = api.load_config(self.config, **{k: DECLARED[k] for k in exc.names}).to_dict()
                values.update(dict.fromkeys(exc.names))
            self._config_values = {k: v for k, v in values.items() if k not in LOCKED_SETTINGS}

    # ------------------------------------------------------------------------------------------ paths

    def resolve(self, relative) -> Path:
        """Resolve a path given by the browser inside the working folder.

        Raises:
            PathError: The path is absolute or leaves the working folder (``..``, symlinks).
        """
        rel = str(relative or "")
        if not rel or Path(rel).is_absolute() or "\\" in rel or "\x00" in rel:
            raise PathError(f"not a path inside the working folder: {rel!r}")
        path = (self.workdir / rel).resolve()
        if path != self.workdir and self.workdir not in path.parents:
            raise PathError(f"path leaves the working folder: {rel!r}")
        return path

    def _rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.workdir).as_posix()

    # ---------------------------------------------------------------------------------------- uploads

    def check_upload(self, role: str, filename: str, length: int) -> Path:
        """Check an upload before reading its body and return where it will be stored.

        Raises:
            UploadError: Unknown role (400), file type not allowed (415) or too large (413).
        """
        if role == "network":
            if str(filename) not in NETWORK_FILES:
                raise UploadError(f"{filename!r} is not a file of a ptmweave network ({', '.join(NETWORK_FILES)})", 415)
        elif role not in UPLOAD_ROLES:
            raise UploadError(f"unknown upload {role!r}; expected one of {', '.join(UPLOAD_ROLES)}, network", 400)
        elif Path(str(filename)).suffix.lower() not in ALLOWED_SUFFIXES:
            raise UploadError(f"{filename!r}: only {', '.join(sorted(ALLOWED_SUFFIXES))} files are accepted", 415)
        if length < 0 or length > self.max_upload_bytes:
            raise UploadError(f"upload of {length} bytes exceeds the limit of {self.max_upload_bytes} bytes", 413)
        return self.resolve(f"inputs/network/{filename}" if role == "network" else f"inputs/{UPLOAD_ROLES[role]}")

    def save_upload(self, role: str, filename: str, data: bytes) -> str:
        """Store an uploaded file under ``inputs/`` and return its path relative to the working folder."""
        target = self.check_upload(role, filename, len(data))
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        if role == "network" and NETWORK_FILES[filename]:
            target.with_name(NETWORK_FILES[filename]).unlink(missing_ok=True)
        return self._rel(target)

    def files(self) -> list:
        """The input files in the working folder's ``inputs/`` and ``inputs/network/`` (relative paths)."""
        folder = self.workdir / "inputs"
        found = [*folder.glob("*.csv"), *(folder / "network" / n for n in NETWORK_FILES)]
        return sorted(self._rel(p) for p in found if p.is_file())

    # ------------------------------------------------------------------------------------- validation

    def validate(self, settings: dict | None = None) -> dict:
        """Run ``kinopt.api.validate_config`` on the uploaded inputs with the browser's settings.

        Raises:
            PathError: An input has not been uploaded.
            ValueError: A setting is locked, unknown or invalid, or the unit or value type is not declared.
        """
        from kinopt import api
        cfg = self.run_config(settings)
        self._require_inputs(cfg)
        report = api.validate_config(cfg)
        return {"ok": report.ok, "checks": _records(report.checks), "coverage": report.coverage,
                "skipped": _records(report.skipped)}

    def _require_inputs(self, cfg) -> None:
        for p in (cfg.input1, cfg.ids, cfg.network / "manifest.json"):
            if not p.is_file():
                raise PathError(f"{self._rel(p)} does not exist")

    # -------------------------------------------------------------------------------------- settings

    def defaults(self) -> dict:
        """Default settings, grouped into basic and advanced: those of the session's config.toml, else those of
        ``kinopt.api.RunConfig`` (None where a setting has no default: ``time_unit``, ``value_type``)."""
        from kinopt.api import RunConfig
        fields = [f for f in dataclasses.fields(RunConfig)  # without the deprecated name of kinase_data_fallback
                  if f.name not in LOCKED_SETTINGS and f.name != "estimate_missing_kinases"]
        values = {}
        for f in fields:
            if f.name in self._config_values:
                values[f.name] = self._config_values[f.name]
            elif f.default_factory is not dataclasses.MISSING:
                values[f.name] = f.default_factory()
            else:
                values[f.name] = None if f.default is dataclasses.MISSING else f.default
        from kinopt.local.opt.methods import METHODS
        choices = dict(CHOICES, method=list(METHODS))
        return {"values": values, "basic": BASIC_SETTINGS,
                "advanced": [f.name for f in fields if f.name not in BASIC_SETTINGS], "choices": choices,
                "method_help": METHODS}

    def run_config(self, settings: dict, run_id=None):
        """Build the RunConfig of a run from the browser's settings (paths are chosen here, in the working folder).

        Raises:
            ValueError: A setting is locked, unknown or invalid.
        """
        from kinopt.api import RunConfig
        settings = dict(settings or {})
        locked = LOCKED_SETTINGS & set(settings)
        if locked:
            raise ValueError(f"settings not allowed from the GUI: {', '.join(sorted(locked))}")
        known = {f.name for f in dataclasses.fields(RunConfig)}
        unknown = set(settings) - known
        if unknown:
            raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
        run_id = run_id or "check"
        values = {**self._config_values, **settings}
        absent = [k for k in ("time_unit", "value_type") if not values.get(k)]
        if absent:
            raise ValueError(f"choose {' and '.join(absent)}: KinOpt does not assume what input1's times and values are")
        return RunConfig(input1=self.resolve("inputs/input1.csv"), ids=self.resolve("inputs/ids.csv"),
                         network=self.resolve("inputs/network"), results_dir=self.resolve(f"runs/{run_id}"), **values)

    # ------------------------------------------------------------------------------------------- runs

    def start_run(self, settings: dict) -> str:
        """Start a run in a child process and return its id (the folder name under ``runs/``)."""
        run_id = datetime.now().strftime("run-%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        cfg = self.run_config(settings, run_id=run_id)
        self._require_inputs(cfg)
        cfg.results_dir.mkdir(parents=True, exist_ok=False)
        events = self._ctx.Queue()
        proc = self._ctx.Process(target=_run_worker, args=(dataclasses.asdict(cfg), events), daemon=False)
        proc.start()
        run = _Run(run_id, cfg.results_dir, proc, events, total=cfg.n_starts)
        with self._lock:
            self._runs[run_id] = run
        threading.Thread(target=self._watch, args=(run,), daemon=True).start()
        return run_id

    def _watch(self, run: _Run) -> None:
        while True:
            try:
                ev = run.events.get(timeout=0.25)
            except queue_mod.Empty:
                if not run.process.is_alive():
                    try:  # events written just before exit
                        ev = run.events.get(timeout=1.0)
                    except queue_mod.Empty:
                        with self._lock:
                            if run.state == "running":
                                run.state, run.error = "failed", f"the run stopped (exit code {run.process.exitcode})"
                            run.finished = run.finished or time.time()
                        return
                else:
                    continue
            with self._lock:
                if ev[0] == "progress":
                    _, run.done, run.total, _, fun = ev
                    run.best = fun if run.best is None else min(run.best, fun)
                elif ev[0] == "done":
                    if run.state == "running":
                        run.state = "done"
                    run.best, run.selected_start, run.bundle = ev[1], ev[2], ev[3]
                    run.finished = time.time()
                elif ev[0] == "failed":
                    if run.state == "running":
                        run.state, run.error = "failed", ev[1]
                    run.finished = time.time()
            if ev[0] in ("done", "failed"):
                run.process.join(timeout=10)
                return

    def _get(self, run_id) -> _Run:
        with self._lock:
            run = self._runs.get(str(run_id))
        if run is None:
            raise KeyError(f"no run {run_id!r} in this session")
        return run

    def run_dir(self, run_id) -> Path:
        """The results folder of a run."""
        return self._get(run_id).folder

    def is_alive(self, run_id) -> bool:
        """True while the run's process is running."""
        return self._get(run_id).process.is_alive()

    def status(self, run_id, log_lines=200) -> dict:
        """State, progress, best objective so far and the end of the log of a run."""
        run = self._get(run_id)
        logs = sorted((run.folder / "logs").glob("*.log")) if (run.folder / "logs").exists() else []
        tail = []
        if logs:
            text = logs[-1].read_text(errors="replace").splitlines()
            # the working folder as <workdir>: shorter lines, and no local path on screen
            tail = [line.replace(str(self.workdir), "<workdir>") for line in text[-log_lines:]] if log_lines else []
        with self._lock:
            return {"run": run.run_id, "state": run.state, "done": run.done, "total": run.total, "best": run.best,
                    "elapsed_s": round((run.finished or time.time()) - run.started, 1), "error": run.error,
                    "selected_start": run.selected_start, "log": tail}

    def cancel(self, run_id) -> None:
        """Stop a running run and its worker processes."""
        run = self._get(run_id)
        with self._lock:
            if run.state != "running":
                return
            run.state, run.finished = "cancelled", time.time()
        pid = run.process.pid
        try:
            if hasattr(os, "killpg"):
                os.killpg(pid, signal.SIGTERM)
            else:  # pragma: no cover
                run.process.terminate()
        except ProcessLookupError:
            pass
        run.process.join(timeout=15)
        if run.process.is_alive() and hasattr(os, "killpg"):
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            run.process.join(timeout=5)

    def runs(self) -> list:
        """Every run of the session, newest first."""
        with self._lock:
            ids = list(self._runs)
        return [self.status(i, log_lines=0) for i in reversed(ids)]

    # ---------------------------------------------------------------------------------------- results

    def bundle_path(self, run_id) -> Path:
        """The run bundle (zip) of a finished run."""
        run = self._get(run_id)
        if run.state != "done" or not run.bundle:
            raise FileNotFoundError(f"run {run_id} has no bundle")
        path = Path(run.bundle).resolve()
        if self.workdir not in path.parents:
            raise PathError("bundle outside the working folder")
        return path

    def results(self, run_id) -> dict:
        """The result tables of a finished run, read from its bundle: objective and metrics, convergence, constraint
        checks, α, β and KKT."""
        import pyarrow.parquet as pq
        path = self.bundle_path(run_id)
        tables = {}
        with zipfile.ZipFile(path) as zf:
            names = {n.split("/tables/", 1)[1][:-len(".parquet")]: n for n in zf.namelist() if "/tables/" in n}
            for name in _RESULT_TABLES:
                if name in names:
                    df = pq.read_table(io.BytesIO(zf.read(names[name]))).to_pandas()
                    tables[name] = {"columns": list(df.columns), "rows": _records(df)}
        st = self.status(run_id, log_lines=0)
        return {"run": run_id, "best": st["best"], "selected_start": st["selected_start"],
                "bundle": path.name, "tables": tables}


def _records(df) -> list:
    """DataFrame rows as JSON-safe lists (NaN and NA as null)."""
    import math
    out = []
    for row in df.astype(object).itertuples(index=False):
        rec = []
        for v in row:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                rec.append(None)
            elif hasattr(v, "item"):
                v = v.item()
                rec.append(None if isinstance(v, float) and math.isnan(v) else v)
            else:
                rec.append(v if isinstance(v, (int, float, str, bool)) else str(v))
        out.append(rec)
    return out
