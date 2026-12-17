"""Ranking and Pareto fronts over stored estimates — re-pick a winner without re-running."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

from .agent import Goal


def _mean(run: dict, metric: str) -> float | None:
    est = (run.get("estimates") or {}).get(metric) or {}
    return est.get("mean")


def _est(run: dict, metric: str) -> dict:
    return (run.get("estimates") or {}).get(metric) or {}


def _bounds(run: dict, metric: str, direction: str) -> tuple[float, float] | None:
    """(low, high) on a "higher is better" scale; a missing range collapses to the mean."""
    e = _est(run, metric)
    m = e.get("mean")
    if m is None:
        return None
    lo = e.get("lo") if e.get("lo") is not None else m
    hi = e.get("hi") if e.get("hi") is not None else m
    return (lo, hi) if direction == "max" else (-hi, -lo)


def rank_runs(runs: Iterable[dict], goals: list[Goal]) -> list[dict]:
    """Rank by goals, first goal most important, honouring the ranges.

    On the first goal, the leading group is every run that could still be the best: no other
    run is clearly better (its range lies entirely above). Inside that group the data can't
    separate the runs on this goal, so the next goal decides, the same reasoning the agent
    uses to stop dominated runs. Then the next group follows, and so on. Without ranges this
    is a plain ordering by mean. Runs missing a metric sort last.
    """
    return _rank(list(runs), list(goals))


def _rank(runs: list[dict], goals: list[Goal]) -> list[dict]:
    if not goals:
        return sorted(runs, key=lambda r: r["id"])
    g, rest = goals[0], goals[1:]

    def key(r: dict):
        m = _mean(r, g.metric)
        return (math.inf if m is None else (-m if g.direction == "max" else m), r["id"])

    scored = sorted((r for r in runs if _mean(r, g.metric) is not None), key=key)
    missing = [r for r in runs if _mean(r, g.metric) is None]
    out: list[dict] = []
    while scored:
        best_low = max(_bounds(r, g.metric, g.direction)[0] for r in scored)
        group = [r for r in scored if _bounds(r, g.metric, g.direction)[1] >= best_low]
        out.extend(_rank(group, rest) if rest and len(group) > 1 else group)
        ids = {r["id"] for r in group}
        scored = [r for r in scored if r["id"] not in ids]
    out.extend(_rank(missing, rest) if rest else sorted(missing, key=lambda r: r["id"]))
    return out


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
