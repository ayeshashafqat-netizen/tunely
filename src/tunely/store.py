"""Experiment state in SQLite.

The engine (in the notebook process) writes here; the server (``tunely start``)
reads it and appends IC Ops commands that the engine's controller drains
between chunks. WAL mode lets both processes work at once.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import settings
from .metrics import MetricStats, RunStats

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    kind          TEXT NOT NULL,              -- evals | fit | custom
    status        TEXT NOT NULL,              -- created | running | completed | stopped | failed | budget_exhausted
    num_chunks    INTEGER NOT NULL DEFAULT 0,
    population    INTEGER,                    -- samples per full pass (for confidence ranges)
    budget_json   TEXT NOT NULL DEFAULT '{}',
    goals_json    TEXT NOT NULL DEFAULT '[]',
    spent_usd     REAL NOT NULL DEFAULT 0,
    elapsed_s     REAL NOT NULL DEFAULT 0,
    message       TEXT,
    created_at    REAL NOT NULL,
    started_at    REAL,
    ended_at      REAL,
    heartbeat_at  REAL,
    updated_at    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id   INTEGER NOT NULL REFERENCES experiments(id),
    config_json     TEXT NOT NULL,
    config_hash     TEXT NOT NULL,
    status          TEXT NOT NULL,           -- active | stopped | completed | failed | killed
    origin          TEXT NOT NULL DEFAULT 'user',   -- user | clone | agent
    parent_id       INTEGER,
    warm_start      INTEGER NOT NULL DEFAULT 0,
    chunks_done     INTEGER NOT NULL DEFAULT 0,
    in_flight       INTEGER NOT NULL DEFAULT 0,
    estimates_json  TEXT NOT NULL DEFAULT '{}',
    stats_json      TEXT NOT NULL DEFAULT '{}',
    cost_usd        REAL NOT NULL DEFAULT 0,
    seconds         REAL NOT NULL DEFAULT 0,
    error           TEXT,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_exp ON runs(experiment_id);

CREATE TABLE IF NOT EXISTS chunk_results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        INTEGER NOT NULL REFERENCES runs(id),
    chunk         INTEGER NOT NULL,          -- position in the run's schedule (0..)
    data_chunk    INTEGER NOT NULL,          -- which data chunk was used
    samples       INTEGER NOT NULL,
    stats_json    TEXT NOT NULL,             -- per-metric sufficient stats for this chunk
    estimates_json TEXT NOT NULL,            -- running estimates after this chunk
    cost_usd      REAL NOT NULL DEFAULT 0,
    seconds       REAL NOT NULL DEFAULT 0,
    worker        TEXT,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chunk_results_run ON chunk_results(run_id);

CREATE TABLE IF NOT EXISTS ic_ops (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    run_id        INTEGER,
    op            TEXT NOT NULL,             -- stop | resume | clone | delete | stop_experiment
    payload_json  TEXT NOT NULL DEFAULT '{}',
    source        TEXT NOT NULL DEFAULT 'user',   -- user | agent | code
    status        TEXT NOT NULL DEFAULT 'pending', -- pending | applied | rejected
    message       TEXT,
    result_run_id INTEGER,
    created_at    REAL NOT NULL,
    applied_at    REAL
);
CREATE INDEX IF NOT EXISTS ic_ops_pending ON ic_ops(experiment_id, status);

CREATE TABLE IF NOT EXISTS audit_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    actor         TEXT NOT NULL,             -- agent | user | system
    action        TEXT NOT NULL,
    run_id        INTEGER,
    reason        TEXT NOT NULL,
    details_json  TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_exp ON audit_log(experiment_id);

CREATE TABLE IF NOT EXISTS shared_work (
    experiment_id INTEGER NOT NULL,
    stage         TEXT NOT NULL,
    key           TEXT NOT NULL,
    builds        INTEGER NOT NULL DEFAULT 0,
    hits          INTEGER NOT NULL DEFAULT 0,
    seconds       REAL NOT NULL DEFAULT 0,
    description   TEXT,
    PRIMARY KEY (experiment_id, stage, key)
);
"""

TERMINAL_RUN_STATES = {"completed", "failed", "killed"}


def _now() -> float:
    return time.time()


def _row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    for key in list(d):
        if key.endswith("_json"):
            d[key[:-5]] = json.loads(d.pop(key) or "null")
    return d


class Store:
    def __init__(self, path: str | Path | None = None):
        self.path = str(path or settings.db_path())
        self._local = threading.local()
        self._write_lock = threading.RLock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    # ------------------------------------------------------------------ plumbing

    def _connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=30000")
            self._local.conn = conn
        return conn

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        yield self._connection()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._connection()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # ------------------------------------------------------------------ experiments

    def create_experiment(self, name: str, kind: str, num_chunks: int, population: int | None,
                          budget: dict, goals: list) -> int:
        t = _now()
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO experiments(name, kind, status, num_chunks, population, budget_json, goals_json,"
                " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (name, kind, "created", num_chunks, population, json.dumps(budget), json.dumps(goals), t, t),
            )
            return int(cur.lastrowid)

    def update_experiment(self, exp_id: int, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = _now()
        cols = []
        vals = []
        for k, v in fields.items():
            if k in ("budget", "goals"):
                k, v = k + "_json", json.dumps(v)
            cols.append(f"{k}=?")
            vals.append(v)
        with self._tx() as c:
            c.execute(f"UPDATE experiments SET {', '.join(cols)} WHERE id=?", (*vals, exp_id))

    def get_experiment(self, exp_id: int) -> dict | None:
        with self._conn() as c:
            return _row(c.execute("SELECT * FROM experiments WHERE id=?", (exp_id,)).fetchone())

    def list_experiments(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT e.*, (SELECT COUNT(*) FROM runs r WHERE r.experiment_id=e.id AND r.status!='killed')"
                " AS run_count FROM experiments e ORDER BY e.id DESC"
            ).fetchall()
            return [_row(r) for r in rows]

    # ------------------------------------------------------------------ runs

    def add_run(self, exp_id: int, config: dict, config_hash: str, origin: str = "user",
                parent_id: int | None = None, warm_start: bool = False) -> int:
        t = _now()
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO runs(experiment_id, config_json, config_hash, status, origin, parent_id, warm_start,"
                " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (exp_id, json.dumps(config), config_hash, "active", origin, parent_id, int(warm_start), t, t),
            )
            return int(cur.lastrowid)

    def get_run(self, run_id: int) -> dict | None:
        with self._conn() as c:
            return _row(c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())

    def list_runs(self, exp_id: int, include_killed: bool = False) -> list[dict]:
        q = "SELECT * FROM runs WHERE experiment_id=?"
        if not include_killed:
            q += " AND status!='killed'"
        with self._conn() as c:
            return [_row(r) for r in c.execute(q + " ORDER BY id", (exp_id,)).fetchall()]

    def update_run(self, run_id: int, **fields: Any) -> None:
        fields["updated_at"] = _now()
        cols, vals = [], []
        for k, v in fields.items():
            if k in ("estimates", "stats", "config"):
                k, v = k + "_json", json.dumps(v)
            cols.append(f"{k}=?")
            vals.append(v)
        with self._tx() as c:
            c.execute(f"UPDATE runs SET {', '.join(cols)} WHERE id=?", (*vals, run_id))

    def run_stats(self, run_id: int) -> RunStats:
        run = self.get_run(run_id)
        rs = RunStats(cost=run["cost_usd"], seconds=run["seconds"])
        stats = run.get("stats") or {}
        rs.samples = int(stats.pop("__samples__", 0)) if isinstance(stats, dict) else 0
        for name, d in (stats or {}).items():
            rs.metrics[name] = MetricStats.from_dict(d)
        return rs

    def record_chunk(self, run_id: int, chunk: int, data_chunk: int, samples: int, chunk_stats: dict,
                     run_stats: RunStats, estimates: dict, cost: float, seconds: float,
                     worker: str | None, final: bool) -> None:
        """Atomically store a chunk result and the run's new running estimates."""
        t = _now()
        stats_blob = {name: st.to_dict() for name, st in run_stats.metrics.items()}
        stats_blob["__samples__"] = run_stats.samples
        with self._tx() as c:
            c.execute(
                "INSERT INTO chunk_results(run_id, chunk, data_chunk, samples, stats_json, estimates_json,"
                " cost_usd, seconds, worker, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (run_id, chunk, data_chunk, samples, json.dumps(chunk_stats), json.dumps(estimates), cost,
                 seconds, worker, t),
            )
            status_sql = ", status=CASE WHEN status='active' THEN 'completed' ELSE status END" if final else ""
            c.execute(
                "UPDATE runs SET chunks_done=?, estimates_json=?, stats_json=?, cost_usd=?, seconds=?,"
                f" in_flight=0, updated_at=?{status_sql} WHERE id=?",
                (chunk + 1, json.dumps(estimates), json.dumps(stats_blob), run_stats.cost, run_stats.seconds,
                 t, run_id),
            )

    def chunk_history(self, run_id: int) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT chunk, data_chunk, samples, estimates_json, cost_usd, seconds, created_at"
                " FROM chunk_results WHERE run_id=? ORDER BY chunk", (run_id,)
            ).fetchall()
            return [_row(r) for r in rows]

    def experiment_history(self, exp_id: int) -> dict[int, list[dict]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT cr.run_id, cr.chunk, cr.estimates_json, cr.cost_usd, cr.seconds, cr.created_at"
                " FROM chunk_results cr JOIN runs r ON r.id=cr.run_id"
                " WHERE r.experiment_id=? AND r.status!='killed' ORDER BY cr.run_id, cr.chunk", (exp_id,)
            ).fetchall()
        out: dict[int, list[dict]] = {}
        for r in rows:
            d = _row(r)
            out.setdefault(d.pop("run_id"), []).append(d)
        return out

    # ------------------------------------------------------------------ IC Ops

    def enqueue_op(self, exp_id: int, op: str, run_id: int | None = None, payload: dict | None = None,
                   source: str = "user") -> int:
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO ic_ops(experiment_id, run_id, op, payload_json, source, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (exp_id, run_id, op, json.dumps(payload or {}), source, _now()),
            )
            return int(cur.lastrowid)

    def pending_ops(self, exp_id: int) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM ic_ops WHERE experiment_id=? AND status='pending' ORDER BY id", (exp_id,)
            ).fetchall()
            return [_row(r) for r in rows]

    def finish_op(self, op_id: int, status: str, message: str = "", result_run_id: int | None = None):
        with self._tx() as c:
            c.execute(
                "UPDATE ic_ops SET status=?, message=?, result_run_id=?, applied_at=? WHERE id=?",
                (status, message, result_run_id, _now(), op_id),
            )

    def get_op(self, op_id: int) -> dict | None:
        with self._conn() as c:
            return _row(c.execute("SELECT * FROM ic_ops WHERE id=?", (op_id,)).fetchone())

    def list_ops(self, exp_id: int, limit: int = 200) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM ic_ops WHERE experiment_id=? ORDER BY id DESC LIMIT ?", (exp_id, limit)
            ).fetchall()
            return [_row(r) for r in rows]

    # ------------------------------------------------------------------ audit log

    def audit(self, exp_id: int, actor: str, action: str, reason: str, run_id: int | None = None,
              details: dict | None = None) -> int:
        if not reason or not reason.strip():
            raise ValueError("every audit entry needs a reason")
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO audit_log(experiment_id, actor, action, run_id, reason, details_json, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (exp_id, actor, action, run_id, reason, json.dumps(details or {}, default=str), _now()),
            )
            return int(cur.lastrowid)

    def audit_log(self, exp_id: int, limit: int = 500) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM audit_log WHERE experiment_id=? ORDER BY id DESC LIMIT ?", (exp_id, limit)
            ).fetchall()
            return [_row(r) for r in rows]

    # ------------------------------------------------------------------ shared work

    def record_shared_work(self, exp_id: int, stage: str, key: str, built: bool, seconds: float = 0.0,
                           description: str | None = None, hits: int | None = None) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT INTO shared_work(experiment_id, stage, key, builds, hits, seconds, description)"
                " VALUES (?,?,?,?,?,?,?) ON CONFLICT(experiment_id, stage, key) DO UPDATE SET"
                " builds=builds+excluded.builds, hits=hits+excluded.hits, seconds=seconds+excluded.seconds,"
                " description=COALESCE(excluded.description, description)",
                (exp_id, stage, key, int(built), int(not built) if hits is None else hits, seconds, description),
            )

    def shared_work(self, exp_id: int) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT stage, key, builds, hits, seconds, description FROM shared_work"
                " WHERE experiment_id=? ORDER BY stage, key", (exp_id,)
            ).fetchall()
            return [dict(r) for r in rows]
