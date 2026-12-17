"""The hyperparallel engine: chunk-based scheduler + controller.

    configs (C) × data chunks (K) → tasks (run, chunk)

Every run does chunk 1 before any run does chunk 2, and so on (runs that fall
behind — clones, resumed runs — catch up first). After every task the
controller records the chunk result and new running estimates, drains the IC
Ops queue (stop / resume / clone / delete, from the dashboard, from code or
from the automation agent), and lets the agent decide. Nothing is ever
dispatched unless the budget guard allows it.

Workers run in a ``WorkerPool``: ``LocalPool`` runs tasks in threads on this
machine (many at once for API-bound RAG, one at a time for a single GPU);
``tunely.distributed.RayPool`` spreads runs over several GPUs.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Sequence

from . import spec as spec_mod
from .agent import AutoPilot, Decision
from .budget import Budget, BudgetExhausted, BudgetGuard, Reservation, TaskMeter
from .cache import SharedCache
from .metrics import aggregate_chunk_values
from .ranking import rank_runs
from .store import Store
from .tracking import Tracker
from .worker import Chunk, ChunkResult, TaskCancelled, TaskContext, Worker

log = logging.getLogger("tunely")


# --------------------------------------------------------------------------- pools


class WorkerPool:
    """Where tasks run. Subclasses: ``LocalPool``, ``tunely.distributed.RayPool``."""

    capacity: int = 1
    name: str = "pool"

    def setup(self, experiment_id: int, cache: SharedCache) -> None: ...
    def free_slots(self) -> int: raise NotImplementedError
    def can_accept(self, run_id: int) -> bool: return self.free_slots() > 0
    def submit(self, ctx: TaskContext) -> Future: raise NotImplementedError
    def init_run(self, run_id: int, config: dict, parent_id: int | None, warm_start: bool) -> None: ...
    def release_run(self, run_id: int, final: bool) -> None: ...
    def can_warm_start(self, parent_config: dict, child_config: dict) -> bool: return False
    def affinity_key(self, config: dict) -> str: return ""
    def placement(self, run_id: int) -> str: return self.name
    def teardown(self) -> None: ...


class LocalPool(WorkerPool):
    def __init__(self, worker: Worker, concurrency: int | None = None):
        self.worker = worker
        self.capacity = max(1, concurrency or worker.max_parallel)
        self.name = f"local:{worker.name}"
        self._executor = ThreadPoolExecutor(max_workers=self.capacity, thread_name_prefix="tunely-worker")
        self._busy = 0
        self._lock = threading.Lock()

    def setup(self, experiment_id: int, cache: SharedCache) -> None:
        self.worker.setup(experiment_id, cache)

    def free_slots(self) -> int:
        with self._lock:
            return self.capacity - self._busy

    def submit(self, ctx: TaskContext) -> Future:
        with self._lock:
            self._busy += 1

        def _task():
            try:
                return self.worker.run_chunk(ctx)
            finally:
                with self._lock:
                    self._busy -= 1

        return self._executor.submit(_task)

    def init_run(self, run_id, config, parent_id, warm_start):
        self.worker.init_run(run_id, config, parent_id, warm_start)

    def release_run(self, run_id, final):
        self.worker.release_run(run_id, final)

    def can_warm_start(self, parent_config, child_config):
        return self.worker.can_warm_start(parent_config, child_config)

    def affinity_key(self, config):
        return self.worker.affinity_key(config)

    def teardown(self):
        try:
            self.worker.teardown()
        finally:
            self._executor.shutdown(wait=False, cancel_futures=True)


# --------------------------------------------------------------------------- engine


@dataclass
class _InFlight:
    run_id: int
    position: int
    data_chunk: int
    started: float
    cancel: threading.Event
    meter: TaskMeter
    compute_reservation: Reservation | None = None
    deadline: float | None = None


@dataclass
class EngineResult:
    experiment_id: int
    status: str
    message: str = ""
    extra: dict = field(default_factory=dict)


class Engine:
    def __init__(
        self,
        store: Store,
        experiment_id: int,
        pool: WorkerPool,
        chunks: Sequence[Sequence[Any]],
        total_positions: int,
        population: int,
        budget: Budget | None = None,
        agent: AutoPilot | None = None,
        tracker: Tracker | None = None,
        leaves: dict | None = None,
        poll_interval: float = 0.2,
        idle_wait: float = 0.0,
        verbose: bool = True,
    ):
        self.store = store
        self.exp_id = experiment_id
        self.pool = pool
        self.chunks = [list(c) for c in chunks]
        self.total_positions = total_positions
        self.population = population
        self.budget = budget or Budget()
        self.guard = BudgetGuard(self.budget)
        self.agent = agent
        self.tracker = tracker or Tracker()
        self.leaves = leaves or {}
        self.poll_interval = poll_interval
        self.idle_wait = idle_wait
        self.verbose = verbose
        self.cache = SharedCache(store, experiment_id)

        self._in_flight: dict[Future, _InFlight] = {}
        self._cancel_by_run: dict[int, threading.Event] = {}
        self._stop_requested = False
        self._stop_reason = ""
        self._budget_block = ""
        self._exhausted = ""  # sticky: a hard limit refused an action, start nothing new
        self._chunk_seconds: dict[int, list[float]] = {}
        self._last_affinity: str | None = None
        self._last_agent_marker: tuple | None = None
        self._last_heartbeat = 0.0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ public

    def add_runs(self, configs: Sequence[dict], origin: str = "user") -> list[int]:
        ids = []
        for cfg in configs:
            run_id = self.store.add_run(self.exp_id, cfg, spec_mod.config_hash(cfg), origin=origin)
            self.pool.init_run(run_id, cfg, None, False)
            self.tracker.start_run(run_id, cfg, {"origin": origin})
            ids.append(run_id)
        return ids

    def run(self) -> EngineResult:
        self.store.update_experiment(self.exp_id, status="running", started_at=time.time(),
                                     heartbeat_at=time.time())
        self.pool.setup(self.exp_id, self.cache)
        self._audit("system", "start",
                    f"experiment started with {len(self.store.list_runs(self.exp_id))} configs, "
                    f"{len(self.chunks)} data chunks, {self.total_positions} chunks per run, "
                    f"{self.pool.capacity} task slot(s) on {self.pool.name}",
                    details={"budget": self.budget.to_dict(),
                             "agent": self.agent.describe() if self.agent else None})
        status, message = "completed", ""
        idle_since: float | None = None
        try:
            while True:
                self._apply_ops()
                if self._stop_requested:
                    self._cancel_all()
                    self._drain(block=True)
                    status, message = "stopped", self._stop_reason
                    break
                self._dispatch()
                if not self._in_flight:
                    if self._has_work() and not self._budget_block:
                        continue
                    if self.idle_wait > 0 and not self._budget_block and self._has_resumable():
                        idle_since = idle_since or time.monotonic()
                        if time.monotonic() - idle_since < self.idle_wait:
                            self._heartbeat()
                            time.sleep(self.poll_interval)
                            continue
                    if self._budget_block:
                        status, message = "budget_exhausted", self._budget_block
                    break
                idle_since = None
                self._drain(block=False)
                self._maybe_agent()
                self._heartbeat()
                self.cache.flush()
        except KeyboardInterrupt:
            self._cancel_all()
            self._drain(block=True)
            status, message = "stopped", "interrupted"
        except Exception as exc:  # engine bug: record it, then re-raise
            self._cancel_all()
            status, message = "failed", f"{type(exc).__name__}: {exc}"
            self._finish(status, message)
            raise
        self._finish(status, message)
        return EngineResult(self.exp_id, status, message)

    # ------------------------------------------------------------------ scheduling

    def _runs(self) -> list[dict]:
        return self.store.list_runs(self.exp_id)

    def _in_flight_runs(self) -> set[int]:
        return {t.run_id for t in self._in_flight.values()}

    def _eligible(self) -> list[dict]:
        busy = self._in_flight_runs()
        runs = [r for r in self._runs()
                if r["status"] == "active" and r["id"] not in busy and r["chunks_done"] < self.total_positions]
        last = self._last_affinity

        def key(r):
            aff = self.pool.affinity_key(r["config"])
            return (r["chunks_done"], 0 if aff == last else 1, aff, r["id"])

        return sorted(runs, key=key)

    def _has_work(self) -> bool:
        return bool(self._eligible())

    def _has_resumable(self) -> bool:
        return any(r["status"] == "stopped" for r in self._runs())

    def _projected_seconds(self, run_id: int) -> float | None:
        own = self._chunk_seconds.get(run_id)
        if own:
            return sum(own[-3:]) / len(own[-3:])
        everything = [s for v in self._chunk_seconds.values() for s in v]
        if everything:
            everything.sort()
            return everything[len(everything) // 2]
        return None

    def _dispatch(self) -> None:
        self._budget_block = self._exhausted
        if self._exhausted:
            return
        for run in self._eligible():
            if self.pool.free_slots() <= 0:
                return
            if not self.pool.can_accept(run["id"]):
                continue  # its GPU is busy; another run may fit elsewhere
            projected = self._projected_seconds(run["id"])
            ok, why = self.guard.can_start(projected)
            if not ok:
                self._budget_block = why
                continue
            compute_res = None
            deadline = None
            rate = self.budget.compute_usd_per_hour
            if rate > 0:
                # reserve the compute this chunk may use; the chunk is cut at that time
                money = self.guard.money_left()
                time_left = self.guard.time_left()
                want_s = (projected * 1.5 + 1.0) if projected is not None else (time_left or 3600.0)
                if time_left is not None:
                    want_s = min(want_s, time_left)
                amount = rate * want_s / 3600.0
                if money is not None:
                    amount = min(amount, money)
                if amount <= 0:
                    self._exhausted = self._budget_block = "spend limit reached"
                    return
                try:
                    compute_res = self.guard.reserve(amount)
                except BudgetExhausted as exc:
                    self._exhausted = self._budget_block = str(exc)
                    return
                deadline = time.monotonic() + amount / rate * 3600.0
            self._submit(run, compute_res, deadline)

    def _submit(self, run: dict, compute_res: Reservation | None, deadline: float | None) -> None:
        position = run["chunks_done"]
        data_chunk = position % len(self.chunks)
        cancel = self._cancel_by_run.setdefault(run["id"], threading.Event())
        cancel.clear()
        meter = TaskMeter(self.guard)
        guard = self.guard

        def should_stop() -> bool:
            if cancel.is_set() or guard.out_of_time():
                return True
            return deadline is not None and time.monotonic() > deadline

        ctx = TaskContext(
            run_id=run["id"], config=run["config"], position=position, total_positions=self.total_positions,
            chunk=Chunk(index=data_chunk, data=self.chunks[data_chunk], population=self.population),
            budget=meter, cache=self.cache, should_stop=should_stop, experiment_id=self.exp_id,
        )
        fut = self.pool.submit(ctx)
        self._in_flight[fut] = _InFlight(run["id"], position, data_chunk, time.monotonic(), cancel, meter,
                                         compute_res, deadline)
        self._last_affinity = self.pool.affinity_key(run["config"])
        self.store.update_run(run["id"], in_flight=1)

    # ------------------------------------------------------------------ completions

    def _drain(self, block: bool) -> None:
        if not self._in_flight:
            return
        timeout = None if block else self.poll_interval
        done, _ = wait(list(self._in_flight), timeout=timeout,
                       return_when=ALL_COMPLETED if block else FIRST_COMPLETED)
        for fut in done:
            task = self._in_flight.pop(fut)
            self._complete(fut, task)

    def _complete(self, fut: Future, task: _InFlight) -> None:
        seconds = time.monotonic() - task.started
        compute_cost = 0.0
        if task.compute_reservation is not None:
            compute_cost = self.guard.settle(task.compute_reservation,
                                             self.budget.compute_usd_per_hour * seconds / 3600.0)
        try:
            result: ChunkResult = fut.result()
        except TaskCancelled:
            self.store.update_run(task.run_id, in_flight=0)
            if self.guard.out_of_time():
                self._exhausted = self._budget_block = "time limit reached"
            return
        except BudgetExhausted as exc:
            self.store.update_run(task.run_id, in_flight=0)
            first = not self._exhausted
            self._exhausted = self._budget_block = str(exc)
            if first:
                self._audit("system", "budget_block", f"chunk of run #{task.run_id} refused: {exc}",
                        run_id=task.run_id)
            return
        except Exception as exc:
            log.exception("run %s failed", task.run_id)
            self.store.update_run(task.run_id, in_flight=0, status="failed",
                                  error=f"{type(exc).__name__}: {exc}"[:2000])
            self._audit("system", "fail", f"run #{task.run_id} raised {type(exc).__name__}: {exc}"[:500],
                        run_id=task.run_id)
            self.pool.release_run(task.run_id, final=True)
            self.tracker.end_run(task.run_id, "failed")
            return

        run = self.store.get_run(task.run_id)
        if run is None or run["status"] == "killed":
            return
        cost = task.meter.spent + compute_cost
        if result.cost_usd and result.cost_usd > task.meter.spent + 1e-12:
            # A custom worker reported spend it did not meter through ctx.budget.
            extra = result.cost_usd - task.meter.spent
            self.guard.force_charge(extra)
            cost += extra
            self._audit("system", "unmetered_spend",
                        f"run #{task.run_id} reported ${extra:.4f} not reserved through ctx.budget; "
                        "use ctx.budget.metered(...) so spend limits can be guaranteed", run_id=task.run_id)
        run_stats = self.store.run_stats(task.run_id)
        run_stats.add_chunk(result.values, cost, seconds, result.samples)
        estimates = run_stats.estimates(self.population)
        final = task.position + 1 >= self.total_positions
        self.store.record_chunk(
            task.run_id, task.position, task.data_chunk, result.samples, aggregate_chunk_values(result.values),
            run_stats, estimates, cost, seconds, worker=self.pool.placement(task.run_id), final=final,
        )
        self._chunk_seconds.setdefault(task.run_id, []).append(seconds)
        self.tracker.log_chunk(task.run_id, task.position, estimates)
        if self.verbose:
            primary = self._primary_metric(estimates)
            est = estimates.get(primary, {}) if primary else {}
            if est.get("mean") is not None:
                lo, hi = est.get("lo"), est.get("hi")
                rng = f" [{lo:.3f}, {hi:.3f}]" if lo is not None and hi is not None else ""
                print(f"[tunely] run #{task.run_id} chunk {task.position + 1}/{self.total_positions} "
                      f"{primary}={est['mean']:.4f}{rng} ({seconds:.1f}s)", flush=True)
        if final:
            self.pool.release_run(task.run_id, final=True)
            self.tracker.end_run(task.run_id, "completed")

    def _primary_metric(self, estimates: dict) -> str | None:
        if self.agent:
            return self.agent.goals[0].metric
        for name in estimates:
            if name not in ("cost_per_sample", "seconds_per_sample"):
                return name
        return None

    def _cancel_all(self) -> None:
        for task in self._in_flight.values():
            task.cancel.set()

    # ------------------------------------------------------------------ IC Ops

    def _apply_ops(self) -> None:
        for op in self.store.pending_ops(self.exp_id):
            try:
                status, msg, new_id = self._apply(op["op"], op.get("run_id"), op.get("payload") or {},
                                                  op["source"])
            except Exception as exc:  # a bad op must not kill the experiment
                status, msg, new_id = "rejected", f"{type(exc).__name__}: {exc}", None
            self.store.finish_op(op["id"], status, msg, new_id)

    def _apply(self, op: str, run_id: int | None, payload: dict, source: str,
               reason: str | None = None) -> tuple[str, str, int | None]:
        actor = "agent" if source == "agent" else "user"
        if op == "stop_experiment":
            self._stop_requested = True
            self._stop_reason = reason or payload.get("reason") or f"stopped by {actor}"
            if source != "agent":
                self._audit(actor, "stop_experiment", self._stop_reason)
            return "applied", "experiment stopping", None

        run = self.store.get_run(run_id) if run_id is not None else None
        if run is None or run["experiment_id"] != self.exp_id:
            return "rejected", f"no run #{run_id} in this experiment", None

        if op == "stop":
            if run["status"] != "active":
                return "rejected", f"run #{run_id} is {run['status']}", None
            self._cancel_run(run_id)
            self.store.update_run(run_id, status="stopped", in_flight=0)
            self.pool.release_run(run_id, final=False)
            if source != "agent":
                self._audit(actor, "stop", reason or f"stopped by {actor} at chunk {run['chunks_done']}",
                            run_id=run_id)
            return "applied", "stopped", None

        if op == "resume":
            if run["status"] != "stopped":
                return "rejected", f"run #{run_id} is {run['status']}, only stopped runs can resume", None
            self.store.update_run(run_id, status="active")
            self._audit(actor, "resume", reason or f"resumed by {actor} from chunk {run['chunks_done']}",
                        run_id=run_id)
            return "applied", "resumed", None

        if op == "delete":
            if run["status"] == "killed":
                return "rejected", "already deleted", None
            self._cancel_run(run_id)
            self.store.update_run(run_id, status="killed", in_flight=0)
            self.pool.release_run(run_id, final=True)
            self.tracker.end_run(run_id, "killed")
            self._audit(actor, "delete", reason or f"deleted by {actor}", run_id=run_id)
            return "applied", "deleted", None

        if op == "clone":
            overrides = payload.get("overrides") or {}
            child = spec_mod.merge(run["config"], overrides)
            h = spec_mod.config_hash(child)
            for other in self.store.list_runs(self.exp_id):
                if other["config_hash"] == h:
                    return "rejected", f"identical config already exists as run #{other['id']}", None
            warm = bool(payload.get("warm_start"))
            note = ""
            if warm and run["chunks_done"] == 0:
                warm, note = False, " (cold start: parent has no trained state yet)"
            elif warm and not self.pool.can_warm_start(run["config"], child):
                warm, note = False, " (cold start: the change is not compatible with warm-starting)"
            origin = payload.get("origin") or ("agent" if source == "agent" else "clone")
            new_id = self.store.add_run(self.exp_id, child, h, origin=origin, parent_id=run_id, warm_start=warm)
            self.pool.init_run(new_id, child, run_id, warm)
            self.tracker.start_run(new_id, child, {"origin": origin, "parent": run_id, "warm_start": warm})
            if source != "agent":
                self._audit(actor, "clone",
                            reason or f"cloned from run #{run_id} with {overrides or 'no changes'}"
                            f"{', warm start' if warm else ''}{note}",
                            run_id=new_id, details={"parent": run_id, "overrides": overrides, "warm_start": warm})
            return "applied", f"created run #{new_id}{note}", new_id

        return "rejected", f"unknown op {op!r}", None

    def _cancel_run(self, run_id: int) -> None:
        ev = self._cancel_by_run.get(run_id)
        if ev is not None:
            ev.set()

    # ------------------------------------------------------------------ agent

    def _maybe_agent(self) -> None:
        if self.agent is None:
            return
        runs = self._runs()
        active = [r for r in runs if r["status"] == "active"]
        marker = (min((r["chunks_done"] for r in active), default=-1),
                  sum(1 for r in runs if r["status"] == "completed"))
        if marker == self._last_agent_marker:
            return
        self._last_agent_marker = marker
        all_secs = [s for v in self._chunk_seconds.values() for s in v]
        costs = [r["cost_usd"] / r["chunks_done"] for r in runs if r["chunks_done"]]
        view = {
            "runs": runs,
            "total_positions": self.total_positions,
            "leaves": self.leaves,
            "seen_hashes": [r["config_hash"] for r in self.store.list_runs(self.exp_id, include_killed=True)],
            "budget": {"money_left": self.guard.money_left(), "time_left": self.guard.time_left(),
                       **self.guard.snapshot()},
            "avg_chunk_cost": (sum(costs) / len(costs)) if costs else 0.0,
            "avg_chunk_seconds": (sum(all_secs) / len(all_secs) / max(1, self.pool.capacity)) if all_secs else 0.0,
        }
        try:
            decisions = self.agent.decide(view)
        except Exception as exc:
            log.exception("automation agent failed")
            self._audit("system", "agent_error", f"automation agent raised {type(exc).__name__}: {exc}")
            return
        for d in decisions:
            self._apply_decision(d)

    def _apply_decision(self, d: Decision) -> None:
        if not d.reason:
            raise ValueError("agent decisions must carry a reason")
        # Log first, then act: the audit trail never misses an automatic action.
        audit_id = self._audit("agent", d.action, d.reason, run_id=d.run_id, details=d.details)
        op_id = self.store.enqueue_op(self.exp_id, d.action, d.run_id, d.payload, source="agent")
        status, msg, new_id = self._apply(d.action, d.run_id, d.payload, "agent", reason=d.reason)
        self.store.finish_op(op_id, status, msg, new_id)
        if status != "applied" or new_id:
            with self.store._tx() as c:  # noqa: SLF001
                c.execute("UPDATE audit_log SET details_json=json_set(details_json, '$.outcome', ?,"
                          " '$.new_run_id', ?) WHERE id=?", (f"{status}: {msg}", new_id, audit_id))

    # ------------------------------------------------------------------ bookkeeping

    def _audit(self, actor: str, action: str, reason: str, run_id: int | None = None,
               details: dict | None = None) -> int:
        return self.store.audit(self.exp_id, actor, action, reason, run_id=run_id, details=details)

    def _heartbeat(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_heartbeat < 1.0:
            return
        self._last_heartbeat = now
        snap = self.guard.snapshot()
        self.store.update_experiment(self.exp_id, heartbeat_at=now, spent_usd=snap["spent_usd"],
                                     elapsed_s=snap["elapsed_s"])

    def _finish(self, status: str, message: str) -> None:
        self.cache.flush(force=True)
        for run in self._runs():
            fields = {"in_flight": 0} if run["in_flight"] else {}
            if run["status"] == "active":   # the experiment is over, so nothing is still running
                fields["status"] = "stopped"
            if fields:
                self.store.update_run(run["id"], **fields)
        snap = self.guard.snapshot()
        best = None
        if self.agent:
            scored = [r for r in self._runs() if r["chunks_done"] > 0]
            ranked = rank_runs(scored, self.agent.goals)   # same ranking as the leaderboard
            best = ranked[0] if ranked else None
        builds = self.cache.total_builds()
        dupes = self.cache.duplicate_builds()
        self.store.update_experiment(self.exp_id, status=status, message=message, ended_at=time.time(),
                                     spent_usd=snap["spent_usd"], elapsed_s=snap["elapsed_s"],
                                     heartbeat_at=time.time())
        detail = f"experiment {status}"
        if message:
            detail += f": {message}"
        detail += (f"; spent ${snap['spent_usd']:.4f} in {snap['elapsed_s']:.1f}s; "
                   f"shared work: {builds} builds, {dupes} duplicate")
        if best is not None:
            g = self.agent.goals[0]
            m = (best.get("estimates") or {}).get(g.metric, {}).get("mean")
            detail += f"; best run #{best['id']} ({g.metric}={m:.4f})" if m is not None else ""
        self._audit("system", "finish", detail, details={"budget": snap,
                                                          "best_run": best["id"] if best else None})
        self.tracker.end_experiment(status)
        self.pool.teardown()
        if self.verbose:
            print(f"[tunely] {detail}", flush=True)
