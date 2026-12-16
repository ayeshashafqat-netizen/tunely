"""Tunely server: REST API for the dashboard and IC Ops, plus the built dashboard itself.

The server never runs experiments; it reads the shared SQLite state and appends
IC Ops commands, which the engine (in the notebook process) applies between
tasks. That keeps the notebook in charge of user code (datasets, metric
functions) and lets either side restart independently.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..ranking import pareto_front, parse_goals, rank_runs
from ..store import Store

STATIC = Path(__file__).parent / "static"
LIVE_AFTER_S = 10.0


class OpRequest(BaseModel):
    op: Literal["stop", "resume", "clone", "delete", "stop_experiment"]
    run_id: int | None = None
    overrides: dict = Field(default_factory=dict)
    warm_start: bool = False


class GoalIn(BaseModel):
    metric: str
    direction: Literal["max", "min"] = "max"


class RankRequest(BaseModel):
    goals: list[GoalIn] = Field(default_factory=list)
    pareto: dict[str, Literal["max", "min"]] = Field(default_factory=dict)
    include_stopped: bool = True


def _live(exp: dict) -> bool:
    return exp["status"] == "running" and (time.time() - (exp.get("heartbeat_at") or 0)) < LIVE_AFTER_S


def _exp_view(exp: dict) -> dict:
    exp = dict(exp)
    exp["live"] = _live(exp)
    if exp["status"] == "running" and not exp["live"]:
        exp["status_note"] = "engine not responding (notebook kernel stopped?)"
    return exp


def create_app(store: Store | None = None) -> FastAPI:
    store = store or Store()
    app = FastAPI(title="Tunely", version=__version__)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                       allow_methods=["*"], allow_headers=["*"])

    def get_exp(exp_id: int) -> dict:
        exp = store.get_experiment(exp_id)
        if exp is None:
            raise HTTPException(404, f"experiment {exp_id} not found")
        return exp

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__, "db": store.path}

    @app.get("/api/experiments")
    def experiments():
        return [_exp_view(e) for e in store.list_experiments()]

    @app.get("/api/experiments/{exp_id}")
    def experiment(exp_id: int):
        exp = _exp_view(get_exp(exp_id))
        runs = store.list_runs(exp_id)
        metrics: list[str] = []
        for r in runs:
            r.pop("stats", None)
            for name in (r.get("estimates") or {}):
                if name not in metrics:
                    metrics.append(name)
        counts: dict[str, int] = {}
        for r in runs:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        return {"experiment": exp, "runs": runs, "metrics": metrics, "counts": counts}

    @app.get("/api/experiments/{exp_id}/history")
    def history(exp_id: int):
        get_exp(exp_id)
        return {str(k): v for k, v in store.experiment_history(exp_id).items()}

    @app.get("/api/experiments/{exp_id}/runs/{run_id}")
    def run(exp_id: int, run_id: int):
        r = store.get_run(run_id)
        if r is None or r["experiment_id"] != exp_id:
            raise HTTPException(404, "run not found")
        r.pop("stats", None)
        return {"run": r, "history": store.chunk_history(run_id)}

    @app.post("/api/experiments/{exp_id}/ops")
    def post_op(exp_id: int, req: OpRequest):
        exp = get_exp(exp_id)
        if not _live(exp):
            raise HTTPException(409, "this experiment is not running, so there is nothing to steer")
        if req.op != "stop_experiment":
            if req.run_id is None:
                raise HTTPException(422, "run_id is required")
            r = store.get_run(req.run_id)
            if r is None or r["experiment_id"] != exp_id:
                raise HTTPException(404, "run not found")
        payload = {}
        if req.op == "clone":
            payload = {"overrides": req.overrides, "warm_start": req.warm_start}
        op_id = store.enqueue_op(exp_id, req.op, req.run_id, payload, source="user")
        return {"op_id": op_id, "status": "pending"}

    @app.get("/api/ops/{op_id}")
    def get_op(op_id: int):
        op = store.get_op(op_id)
        if op is None:
            raise HTTPException(404, "op not found")
        return op

    @app.get("/api/experiments/{exp_id}/ops")
    def ops(exp_id: int):
        get_exp(exp_id)
        return store.list_ops(exp_id)

    @app.get("/api/experiments/{exp_id}/audit")
    def audit(exp_id: int):
        get_exp(exp_id)
        return store.audit_log(exp_id)

    @app.get("/api/experiments/{exp_id}/shared-work")
    def shared(exp_id: int):
        get_exp(exp_id)
        rows = store.shared_work(exp_id)
        return {"rows": rows,
                "builds": sum(r["builds"] for r in rows),
                "reuses": sum(r["hits"] for r in rows),
                "duplicate_builds": sum(max(0, r["builds"] - 1) for r in rows),
                "seconds_built": sum(r["seconds"] for r in rows)}

    @app.post("/api/experiments/{exp_id}/rank")
    def rank(exp_id: int, req: RankRequest):
        """Re-rank and compute the Pareto front from stored estimates — no re-running."""
        exp = get_exp(exp_id)
        runs = [r for r in store.list_runs(exp_id) if r["chunks_done"] > 0]
        if not req.include_stopped:
            runs = [r for r in runs if r["status"] != "stopped"]
        goals = parse_goals([g.model_dump() for g in req.goals] or exp.get("goals") or [])
        ranking = [r["id"] for r in rank_runs(runs, goals)] if goals else [r["id"] for r in runs]
        front = pareto_front(runs, req.pareto) if req.pareto else []
        return {"ranking": ranking, "front": front}

    # ------------------------------------------------------------------ dashboard

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        target = (STATIC / path).resolve()
        if path and target.is_file() and STATIC.resolve() in target.parents:
            return FileResponse(target)
        index = STATIC / "index.html"
        if index.is_file():
            return FileResponse(index)
        return HTMLResponse(
            "<h1>Tunely server is running</h1><p>The dashboard has not been built. "
            "Run <code>npm install &amp;&amp; npm run build</code> in <code>dashboard/</code>, "
            "or use the API at <a href='/docs'>/docs</a>.</p>"
        )

    return app
