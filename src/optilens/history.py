"""Local, append-only experiment history for the deterministic solver."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import sqlite3

import numpy as np
import scipy

from .changes import model_changes
from .model import LinearModel
from .solver import solve


@dataclass(frozen=True)
class SolverConfig:
    """All solve options, including the effective default MILP gap."""
    time_limit: float | None = None
    mip_rel_gap: float = 0.0
    tol: float = 1e-6
    presolve: bool = True

    def __post_init__(self):
        for key in ("time_limit", "mip_rel_gap", "tol"):
            value = getattr(self, key)
            if value is None and key == "time_limit":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"{key} must be numeric")
            object.__setattr__(self, key, float(value))
        if not isinstance(self.presolve, bool):
            raise ValueError("presolve must be a boolean")


def _json(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _snapshot(model):
    data = model.to_dict()
    if not isinstance(model.name, str):
        raise ValueError("model name must be a string")
    # Normalize integer offsets and signed zeros in dense vectors.
    data["offset"] = float(data["offset"]) or 0.0
    for field in ("c", "row_lower", "row_upper", "var_lower", "var_upper"):
        data[field] = [0.0 if x == 0 else x for x in data[field]]
    return _json(data)


def model_id(model):
    """Canonical identity shared by the history store and experiment planner."""
    return _digest(_snapshot(model))


def _environment():
    try:
        version = metadata.version("optilens")
    except metadata.PackageNotFoundError:
        version = "source"
    return {"optilens": version, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "solver": "SciPy/HiGHS", "platform": platform.platform(),
            "source_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ("model.py", "solver.py", "changes.py", "history.py")}}


def _matches(old, new, tol):
    """Compare outcomes without requiring identical alternative optima or timing."""
    for key in ("objective", "best_bound", "mip_gap"):
        a, b = old[key], new[key]
        if a != b and (a is None or b is None or abs(a - b) > tol):
            return False
    for key, flag in (("feasibility", "feasible"), ("lp_certificate", "verified")):
        if (old[key] or {}).get(flag) != (new[key] or {}).get(flag):
            return False
    return old["status"] == new["status"]


_SCHEMA = """
CREATE TABLE models (
    model_id TEXT PRIMARY KEY,
    snapshot TEXT NOT NULL
);
CREATE TABLE runs (
    run_id INTEGER PRIMARY KEY,
    model_id TEXT NOT NULL REFERENCES models,
    model_name TEXT NOT NULL,
    parent_id INTEGER REFERENCES runs,
    replay_of INTEGER REFERENCES runs,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    objective REAL,
    details TEXT NOT NULL,
    checksum TEXT NOT NULL
);
PRAGMA application_id = 0x4F50544C;
PRAGMA user_version = 1;
"""


_PLANS = """
CREATE TABLE IF NOT EXISTS plans (
    plan_id INTEGER PRIMARY KEY,
    baseline_id INTEGER NOT NULL REFERENCES runs,
    created_at TEXT NOT NULL,
    report TEXT NOT NULL,
    checksum TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS run_lookup ON runs(parent_id, model_id, status);
"""


class ExperimentHistory:
    """Use as a context manager. Each successful write appends one run or replay pair."""

    def __init__(self, path):
        db = self._db = sqlite3.connect(path)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys = ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            app_id = db.execute("PRAGMA application_id").fetchone()[0]
            if not app_id and not version and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
                db.executescript("BEGIN;" + _SCHEMA + "COMMIT;")
            elif version != 1:
                raise ValueError(f"unsupported experiment history schema {version}")
            elif app_id != 0x4F50544C:
                raise ValueError("not an OptiLens history database")
            # Additive extension of v1. Old readers can still read and append runs.
            db.executescript(_PLANS)
        except Exception:
            db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._db.close()

    def list_runs(self):
        """Chronological summaries without loading solution vectors or models."""
        return [dict(row) for row in self._db.execute(
            "SELECT run_id, model_id, model_name, parent_id, replay_of, created_at, status, objective "
            "FROM runs ORDER BY run_id")]

    def list_plans(self):
        return [dict(row) for row in self._db.execute(
            "SELECT plan_id, baseline_id, created_at FROM plans ORDER BY plan_id")]

    def _save_plan(self, report):
        data = _json(report)
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO plans (baseline_id, created_at, report, checksum) VALUES (?, ?, ?, ?)",
                (report["baseline_id"], datetime.now(timezone.utc).isoformat(), data, _digest(data)))
            return self.get_plan(cursor.lastrowid)

    def get_plan(self, plan_id: int):
        row = self._db.execute("SELECT * FROM plans WHERE plan_id = ?", (plan_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown plan {plan_id}")
        if _digest(row["report"]) != row["checksum"]:
            raise ValueError(f"corrupt plan {plan_id}")
        return dict(json.loads(row["report"]), plan_id=row["plan_id"], created_at=row["created_at"])

    def matching_child(self, parent_id, snapshot_id, config):
        """Only reuse completed children with identical inputs and solver settings."""
        rows = self._db.execute(
            "SELECT run_id FROM runs WHERE parent_id = ? AND model_id = ? "
            "AND status = 'optimal' ORDER BY run_id DESC", (parent_id, snapshot_id))
        for row in rows:
            run = self._load(row["run_id"])
            if run["config"] == config:
                run.pop("snapshot")
                return run
        return None

    def get(self, run_id: int):
        row = self._db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run {run_id}")
        record = dict(row)
        checksum = record.pop("checksum")
        if _digest(_json(record)) != checksum:
            raise ValueError(f"corrupt run {run_id}")
        record.update(json.loads(record.pop("details")))
        return record

    def model(self, run_id: int) -> LinearModel:
        return LinearModel.from_json(self._load(run_id)["snapshot"])

    def _load(self, run_id):
        run = self.get(run_id)
        model_id = run["model_id"]
        row = self._db.execute("SELECT snapshot FROM models WHERE model_id = ?", (model_id,)).fetchone()
        if row is None or _digest(row[0]) != model_id:
            raise ValueError(f"missing or corrupt snapshot for run {run_id}")
        run["snapshot"] = row[0]
        return run

    def run(self, model: LinearModel, *, parent_id: int | None = None,
            config: SolverConfig | None = None):
        """Solve a new root or branch. By default a branch inherits its parent's options."""
        parent = None if parent_id is None else self._load(parent_id)
        if config is None:
            config = SolverConfig(**parent["config"]) if parent else SolverConfig()
        experiment = self._prepare(_snapshot(model), config, parent)
        with self._db:
            return self._append(experiment, parent["run_id"] if parent else None)

    def change(self, run_id: int, row: str, *, lower=None, upper=None):
        """Reoptimize a row-bound counterfactual using only the saved experiment."""
        if lower is None and upper is None:
            raise ValueError("specify a lower and/or upper row bound")
        model = self.model(run_id)
        return self.run(model.with_row_bounds(row, lower=lower, upper=upper), parent_id=run_id)

    def replay(self, run_id: int):
        """Re-solve both sides of a comparison, atomically appending fresh evidence."""
        original = self._load(run_id)
        parent_id = original["parent_id"]
        baseline = None
        if parent_id is not None:
            baseline = self._repeat(self._load(parent_id))
        experiment = self._repeat(original, baseline)
        # Keep solver work outside the SQLite write lock. A fresh baseline is a
        # root with replay_of pointing to the original (possibly nested) parent.
        with self._db:
            if baseline is not None:
                parent_id = self._append(baseline, None)["run_id"]
            return self._append(experiment, parent_id)

    def _repeat(self, original, baseline=None):
        return self._prepare(original["snapshot"], SolverConfig(**original["config"]),
                             baseline, original)

    @staticmethod
    def _prepare(snapshot, config, parent=None, original=None):
        model = LinearModel.from_json(snapshot)
        options = asdict(config)
        result = solve(model, **options).to_dict()
        env = _environment()
        changes, delta = [], None
        if parent:
            prior = LinearModel.from_json(parent["snapshot"])
            changes = model_changes(prior, model)
            if parent["result"]["status"] == result["status"] == "optimal":
                delta = result["objective"] - parent["result"]["objective"]
        replay = None
        if original:
            replay = {"outcome_matches": _matches(original["result"], result, config.tol),
                      "environment_matches": original["environment"] == env}
            if parent:
                replay["baseline_matches"] = parent["replay"]["outcome_matches"]
                replay["baseline_environment_matches"] = parent["replay"]["environment_matches"]
        return {"snapshot": snapshot, "model_name": model.name, "config": options, "environment": env,
                "result": result, "changes": changes, "optimal_objective_change": delta,
                "replay_of": original["run_id"] if original else None, "replay": replay}

    def _append(self, experiment, parent_id):
        experiment = experiment.copy()
        snapshot = experiment.pop("snapshot")
        model_id = _digest(snapshot)
        db = self._db
        db.execute("INSERT INTO models VALUES (?, ?) ON CONFLICT(model_id) DO NOTHING",
                   (model_id, snapshot))
        stored = db.execute("SELECT snapshot FROM models WHERE model_id = ?", (model_id,)).fetchone()
        if stored[0] != snapshot:
            raise ValueError("corrupt model snapshot")
        result = experiment["result"]
        # The model insert above holds the write lock until both records commit.
        run_id = db.execute("SELECT COALESCE(MAX(run_id), 0) + 1 FROM runs").fetchone()[0]
        objective = result["objective"]
        record = dict(run_id=run_id, model_id=model_id, parent_id=parent_id,
                      model_name=experiment.pop("model_name"), replay_of=experiment.pop("replay_of"),
                      created_at=datetime.now(timezone.utc).isoformat(), status=result["status"],
                      objective=0.0 if objective == 0 else objective, details=_json(experiment))
        record["checksum"] = _digest(_json(record))
        db.execute(
            "INSERT INTO runs (run_id, model_id, model_name, parent_id, replay_of, created_at, status, "
            "objective, details, checksum) VALUES (:run_id, :model_id, :model_name, :parent_id, :replay_of, "
            ":created_at, :status, :objective, :details, :checksum)", record)
        return self.get(run_id)
