"""Automation agent: ranked goals, automatic stop / clone / launch, every decision explained.

The agent looks at the live leaderboard after every round of chunks and
proposes decisions. It never acts directly: the engine writes each decision to
the audit log *with its reason* and then applies it through the same IC Ops
path a user's click uses. Hard limits on time and spend are enforced below the
agent (see ``budget.py``), so a decision can never push the experiment over
them; the agent additionally avoids launching runs it cannot afford to finish.

Policy (deterministic, statistics-driven):

  1. **Stop clear losers.** Once a run has at least ``min_chunks`` chunks, it is
     stopped if its confidence range on the primary goal is entirely worse than
     the leader's (e.g. its upper bound < the leader's lower bound).
  2. **Stop dominated runs.** A run that is no better than the leader on the
     primary goal *and* clearly worse on a lower-ranked goal (e.g. cost) is
     stopped.
  3. **Explore around winners.** When runs are stopped and the budget allows,
     the top runs are cloned with one or two settings nudged within the user's
     search space (neighbouring option, or a numeric value scaled up/down).
  4. **Finish early.** If a goal has a ``target`` and the leader's whole
     confidence range has reached it, the experiment is stopped.

Plug in your own logic by subclassing ``AutoPilot`` and overriding ``decide``.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from . import spec as spec_mod


@dataclass
class Goal:
    metric: str
    direction: Literal["max", "min"] = "max"
    target: float | None = None

    def better(self, a: float, b: float) -> bool:
        return a > b if self.direction == "max" else a < b

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Decision:
    action: Literal["stop", "clone", "stop_experiment"]
    reason: str
    run_id: int | None = None
    payload: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)


def _fmt(x: float | None) -> str:
    if x is None:
        return "n/a"
    if abs(x) >= 100 or x == 0:
        return f"{x:.4g}"
    return f"{x:.4f}" if abs(x) < 1 else f"{x:.3f}"


def run_label(run: dict) -> str:
    return f"run #{run['id']}"


class AutoPilot:
    def __init__(
        self,
        goals: list[Goal] | Goal,
        min_chunks: int = 2,
        stop_losers: bool = True,
        stop_dominated: bool = True,
        explore: bool = True,
        max_new_runs: int = 8,
        clones_per_round: int = 2,
        max_live_runs: int | None = None,
        mutations_per_clone: int = 1,
        numeric_scale: float = 2.0,
        warm_start_clones: bool = True,
        confidence: float = 0.99,
        seed: int = 0,
    ):
        self.goals = [goals] if isinstance(goals, Goal) else list(goals)
        if not self.goals:
            raise ValueError("AutoPilot needs at least one goal")
        self.min_chunks = min_chunks
        self.stop_losers = stop_losers
        self.stop_dominated = stop_dominated
        self.explore = explore
        self.max_new_runs = max_new_runs
        self.clones_per_round = clones_per_round
        self.max_live_runs = max_live_runs
        self.mutations_per_clone = mutations_per_clone
        self.numeric_scale = numeric_scale
        self.warm_start_clones = warm_start_clones
        # Stored ranges are 95%; decisions compare many pairs every round, so they use a
        # stricter range (99% by default) to keep false stops rare.
        self.confidence = confidence
        self._scale = _z(confidence) / _z(0.95)
        self.rng = random.Random(seed)
        self.launched = 0

    def describe(self) -> dict:
        return {
            "goals": [g.to_dict() for g in self.goals],
            "min_chunks": self.min_chunks,
            "max_new_runs": self.max_new_runs,
            "explore": self.explore,
            "confidence": self.confidence,
        }

    # ------------------------------------------------------------------ ranking

    def sort_key(self, run: dict) -> tuple:
        key = []
        for g in self.goals:
            m = (run.get("estimates") or {}).get(g.metric, {}).get("mean")
            if m is None:
                key.append(math.inf)
            else:
                key.append(-m if g.direction == "max" else m)
        return tuple(key)

    def rank(self, runs: list[dict]) -> list[dict]:
        return sorted(runs, key=lambda r: (self.sort_key(r), r["id"]))

    # ------------------------------------------------------------------ decisions

    def _widen(self, est: dict | None) -> dict | None:
        if not est or est.get("mean") is None:
            return est
        m = est["mean"]
        out = dict(est)
        if est.get("lo") is not None:
            out["lo"] = m - (m - est["lo"]) * self._scale
        if est.get("hi") is not None:
            out["hi"] = m + (est["hi"] - m) * self._scale
        return out

    def decide(self, view: dict) -> list[Decision]:
        """``view`` keys: runs, total_positions, leaves, seen_hashes, budget, avg_chunk_cost."""
        runs = [r for r in view["runs"] if r["status"] in ("active", "completed")]
        pct = f"{self.confidence:.0%}"
        primary = self.goals[0]
        decisions: list[Decision] = []

        scored = [r for r in runs if r["chunks_done"] >= self.min_chunks
                  and (r.get("estimates") or {}).get(primary.metric, {}).get("mean") is not None]
        if not scored:
            return decisions
        ranked = self.rank(scored)
        leader = ranked[0]
        lead_est = self._widen(leader["estimates"][primary.metric])

        # 4. finish early
        if primary.target is not None:
            bound = lead_est["lo"] if primary.direction == "max" else lead_est["hi"]
            reached = bound is not None and (
                bound >= primary.target if primary.direction == "max" else bound <= primary.target
            )
            if reached:
                decisions.append(Decision(
                    "stop_experiment",
                    f"target reached: {run_label(leader)} {primary.metric} {pct} range "
                    f"[{_fmt(lead_est['lo'])}, {_fmt(lead_est['hi'])}] meets target {_fmt(primary.target)}",
                    run_id=leader["id"],
                    details={"metric": primary.metric, "estimate": lead_est, "target": primary.target},
                ))
                return decisions

        stopped_now: list[int] = []
        active_scored = [r for r in scored if r["status"] == "active" and r["id"] != leader["id"]]

        # 1. clear losers on the primary goal
        if self.stop_losers:
            for r in active_scored:
                est = self._widen(r["estimates"][primary.metric])
                if primary.direction == "max":
                    loses = est["hi"] is not None and lead_est["lo"] is not None and est["hi"] < lead_est["lo"]
                    cmp = (f"upper bound {_fmt(est['hi'])} < leader {run_label(leader)} lower bound "
                           f"{_fmt(lead_est['lo'])}")
                else:
                    loses = est["lo"] is not None and lead_est["hi"] is not None and est["lo"] > lead_est["hi"]
                    cmp = (f"lower bound {_fmt(est['lo'])} > leader {run_label(leader)} upper bound "
                           f"{_fmt(lead_est['hi'])}")
                if loses:
                    stopped_now.append(r["id"])
                    decisions.append(Decision(
                        "stop", f"{primary.metric}: {cmp} after {r['chunks_done']} chunks ({pct} ranges do not "
                        f"overlap)", run_id=r["id"],
                        details={"metric": primary.metric, "run": est, "leader": lead_est,
                                 "leader_id": leader["id"]},
                    ))

        # 2. dominated on a lower-ranked goal
        if self.stop_dominated and len(self.goals) > 1:
            for r in active_scored:
                if r["id"] in stopped_now:
                    continue
                est = r["estimates"][primary.metric]
                if est["mean"] is None or primary.better(est["mean"], lead_est["mean"]):
                    continue
                for g in self.goals[1:]:
                    re_ = self._widen((r.get("estimates") or {}).get(g.metric))
                    le = self._widen((leader.get("estimates") or {}).get(g.metric))
                    if not re_ or not le or re_.get("mean") is None or le.get("mean") is None:
                        continue
                    if g.direction == "max":
                        worse = re_["hi"] is not None and le["lo"] is not None and re_["hi"] < le["lo"]
                    else:
                        worse = re_["lo"] is not None and le["hi"] is not None and re_["lo"] > le["hi"]
                    if worse:
                        stopped_now.append(r["id"])
                        decisions.append(Decision(
                            "stop",
                            f"dominated: {primary.metric} {_fmt(est['mean'])} is no better than leader "
                            f"{run_label(leader)} ({_fmt(lead_est['mean'])}) and {g.metric} is clearly worse "
                            f"({_fmt(re_['mean'])} vs {_fmt(le['mean'])}, {pct} ranges do not overlap)",
                            run_id=r["id"],
                            details={"primary": primary.metric, "secondary": g.metric, "run": re_, "leader": le},
                        ))
                        break

        # 3. explore around winners
        if self.explore and stopped_now:
            decisions.extend(self._explore(view, ranked, stopped_now))
        return decisions

    def _explore(self, view: dict, ranked: list[dict], stopped_now: list[int]) -> list[Decision]:
        out: list[Decision] = []
        leaves: dict[str, Any] = view.get("leaves") or {}
        if not leaves or self.launched >= self.max_new_runs:
            return out
        live = sum(1 for r in view["runs"] if r["status"] == "active") - len(stopped_now)
        slots = len(stopped_now)
        if self.max_live_runs is not None:
            slots = min(slots, self.max_live_runs - live)
        slots = min(slots, self.clones_per_round, self.max_new_runs - self.launched)

        # Can we afford a whole new run?
        money_left = (view.get("budget") or {}).get("money_left")
        per_run = (view.get("avg_chunk_cost") or 0.0) * view["total_positions"]
        if money_left is not None and per_run > 0:
            affordable = int(money_left // per_run)
            if affordable < slots:
                slots = max(0, affordable)
        time_left = (view.get("budget") or {}).get("time_left")
        avg_chunk_s = view.get("avg_chunk_seconds") or 0.0
        if time_left is not None and avg_chunk_s * view["total_positions"] > time_left:
            return out  # a fresh run would not finish in the time left
        if slots <= 0:
            return out

        seen = set(view.get("seen_hashes") or [])
        parents = [r for r in ranked if r["id"] not in stopped_now][: max(1, slots)]
        for i in range(slots):
            parent = parents[i % len(parents)]
            child, changes = self._mutate(parent["config"], leaves, seen)
            if child is None:
                continue
            seen.add(spec_mod.config_hash(child))
            self.launched += 1
            est = (parent.get("estimates") or {}).get(self.goals[0].metric, {})
            change_txt = ", ".join(f"{k}: {_fmt_val(a)} → {_fmt_val(b)}" for k, (a, b) in changes.items())
            out.append(Decision(
                "clone",
                f"explore around {run_label(parent)} (rank {i % len(parents) + 1}, {self.goals[0].metric} "
                f"{_fmt(est.get('mean'))}) using a slot freed by stopped runs; change {change_txt}",
                run_id=parent["id"],
                payload={"overrides": {k: b for k, (a, b) in changes.items()},
                         "warm_start": self.warm_start_clones, "origin": "agent"},
                details={"changes": {k: [a, b] for k, (a, b) in changes.items()}},
            ))
        return out

    def _mutate(self, config: dict, leaves: dict[str, Any], seen: set[str]) -> tuple[dict | None, dict]:
        flat = spec_mod.flatten(config)
        candidates = [k for k in leaves if k in flat]
        for _attempt in range(20):
            if not candidates:
                return None, {}
            keys = self.rng.sample(candidates, k=min(self.mutations_per_clone, len(candidates)))
            changes: dict[str, tuple[Any, Any]] = {}
            for key in keys:
                new = self._neighbour(flat[key], leaves[key])
                if new is not None and new != flat[key]:
                    changes[key] = (flat[key], new)
            if not changes:
                continue
            child = spec_mod.merge(config, {k: b for k, (a, b) in changes.items()})
            if spec_mod.config_hash(child) not in seen:
                return child, changes
        return None, {}

    def _neighbour(self, current: Any, leaf: Any) -> Any:
        if isinstance(leaf, (list, spec_mod.Choice)):
            options = leaf.options if isinstance(leaf, spec_mod.Choice) else list(leaf)
            options = [o for o in options if not isinstance(o, dict)]
            if not options:
                return None
            numeric = all(isinstance(o, (int, float)) and not isinstance(o, bool) for o in options)
            if numeric and current in options:
                ordered = sorted(set(options))
                i = ordered.index(current)
                nbrs = [ordered[j] for j in (i - 1, i + 1) if 0 <= j < len(ordered)]
                return self.rng.choice(nbrs) if nbrs else None
            others = [o for o in options if o != current]
            return self.rng.choice(others) if others else None
        if isinstance(leaf, spec_mod.LogUniform) and isinstance(current, (int, float)):
            f = self.numeric_scale if self.rng.random() < 0.5 else 1 / self.numeric_scale
            return float(min(leaf.high, max(leaf.low, current * f)))
        if isinstance(leaf, spec_mod.IntUniform) and isinstance(current, int):
            step = max(1, round((leaf.high - leaf.low) * 0.25))
            return int(min(leaf.high, max(leaf.low, current + self.rng.choice((-step, step)))))
        if isinstance(leaf, spec_mod.Uniform) and isinstance(current, (int, float)):
            span = (leaf.high - leaf.low) * 0.25
            return float(min(leaf.high, max(leaf.low, current + self.rng.uniform(-span, span))))
        return None


def _z(confidence: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(0.5 + confidence / 2)


def _fmt_val(v: Any) -> str:
    if isinstance(v, float):
        return _fmt(v) if abs(v) >= 1e-3 else f"{v:.2e}"
    return str(v)
