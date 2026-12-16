"""Ranking and Pareto fronts over stored estimates — re-pick a winner without re-running."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

from .agent import Goal


def _mean(run: dict, metric: str) -> float | None:
    est = (run.get("estimates") or {}).get(metric) or {}
    return est.get("mean")


def rank_runs(runs: Iterable[dict], goals: list[Goal]) -> list[dict]:
    """Lexicographic ranking by goals (first goal most important). Runs missing a metric sort last."""
    def key(r: dict):
        out = []
        for g in goals:
            m = _mean(r, g.metric)
            out.append(math.inf if m is None else (-m if g.direction == "max" else m))
        return (*out, r["id"])

    return sorted(runs, key=key)


def pareto_front(runs: Iterable[dict], objectives: Mapping[str, str]) -> list[int]:
    """Ids of runs not dominated on ``objectives`` ({metric: "max"|"min"})."""
    pts = []
    for r in runs:
        vals = []
        for metric, direction in objectives.items():
            m = _mean(r, metric)
            if m is None:
                break
            vals.append(m if direction == "max" else -m)
        else:
            pts.append((r["id"], vals))
    front = []
    for i, (rid, a) in enumerate(pts):
        dominated = False
        for j, (_, b) in enumerate(pts):
            if i != j and all(y >= x for x, y in zip(a, b)) and any(y > x for x, y in zip(a, b)):
                dominated = True
                break
        if not dominated:
            front.append(rid)
    return front


def parse_goals(goals: Iterable) -> list[Goal]:
    out = []
    for g in goals or []:
        if isinstance(g, Goal):
            out.append(g)
        elif isinstance(g, Mapping):
            out.append(Goal(g["metric"], g.get("direction", "max"), g.get("target")))
        elif isinstance(g, str):
            direction = "min" if g.startswith("-") else "max"
            out.append(Goal(g.lstrip("+-"), direction))
    return out
