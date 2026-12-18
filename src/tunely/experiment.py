"""The notebook-facing API.

    from tunely import Experiment, GridSearch, Budget, AutoPilot, Goal

    exp = Experiment("fiqa-rag")
    results = exp.run_evals(configs, dataset, num_chunks=8,
                            budget=Budget(max_cost_usd=5, max_minutes=30),
                            automation=AutoPilot([Goal("ndcg@5"), Goal("cost_per_sample", "min")]))
    results.best()

Steer while it runs — from the dashboard (``tunely start``) or from code, by
running in the background:

    handle = exp.run_evals(..., background=True)
    exp.stop(3); exp.clone(5, {"top_k": 8}, warm_start=True); exp.resume(3)
    handle.wait()
"""

from __future__ import annotations

import random
import threading
import time
from typing import Any, Iterable, Sequence

from .agent import AutoPilot, Goal
from .budget import Budget
from .engine import Engine, LocalPool, WorkerPool
from .ranking import pareto_front, parse_goals, rank_runs
from .spec import ConfigSet, as_config_set, flatten
from .store import Store
from .tracking import make_tracker
from .worker import Worker


def make_chunks(data: Sequence[Any], num_chunks: int, shuffle: bool = True, seed: int = 0) -> list[list[Any]]:
    """Split ``data`` into ``num_chunks`` near-equal chunks (each config sees them in the same order)."""
    items = list(data)
    if not items:
        raise ValueError("dataset is empty")
    num_chunks = max(1, min(num_chunks, len(items)))
    if shuffle:
        random.Random(seed).shuffle(items)
    size, extra = divmod(len(items), num_chunks)
    chunks, start = [], 0
    for i in range(num_chunks):
        end = start + size + (1 if i < extra else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


class Results:
    """Read-only view of an experiment's runs and estimates (live while it runs)."""

    def __init__(self, store: Store, experiment_id: int, goals: Iterable | None = None):
        self.store = store
        self.experiment_id = experiment_id
        exp = store.get_experiment(experiment_id) or {}
        self.goals = parse_goals(goals if goals is not None else exp.get("goals") or [])

    @property
    def experiment(self) -> dict:
        return self.store.get_experiment(self.experiment_id)

    @property
    def status(self) -> str:
        return self.experiment["status"]

    def runs(self, include_killed: bool = False) -> list[dict]:
        return self.store.list_runs(self.experiment_id, include_killed=include_killed)

    def metrics(self) -> list[str]:
        names: list[str] = []
        for r in self.runs():
            for k in (r.get("estimates") or {}):
                if k not in names:
                    names.append(k)
        return names

    def _goals(self, goals) -> list[Goal]:
        g = parse_goals(goals) if goals is not None else self.goals
        if not g:
            first = next((m for m in self.metrics() if m not in ("cost_per_sample", "seconds_per_sample")), None)
            g = [Goal(first)] if first else []
        return g

    def leaderboard(self, goals: Iterable | None = None, top: int | None = None) -> list[dict]:
        goals_ = self._goals(goals)
        runs = [r for r in self.runs() if r["chunks_done"] > 0]
        ranked = rank_runs(runs, goals_) if goals_ else runs
        rows = []
        for i, r in enumerate(ranked[:top] if top else ranked, start=1):
            row = {"rank": i, "run_id": r["id"], "status": r["status"], "chunks": r["chunks_done"],
                   "origin": r["origin"]}
            for name, est in (r.get("estimates") or {}).items():
                row[name] = est.get("mean")
                if est.get("lo") is not None and name not in ("cost_per_sample", "seconds_per_sample"):
                    row[f"{name}_ci"] = (est["lo"], est["hi"])
            row["config"] = r["config"]
            rows.append(row)
        return rows

    def best(self, goals: Iterable | None = None) -> dict | None:
        board = self.leaderboard(goals, top=1)
        return board[0] if board else None

    def pareto(self, objectives: dict[str, str]) -> list[dict]:
        runs = [r for r in self.runs() if r["chunks_done"] > 0]
        ids = set(pareto_front(runs, objectives))
        return [r for r in runs if r["id"] in ids]

    def history(self, run_id: int) -> list[dict]:
        return self.store.chunk_history(run_id)

    def audit_log(self) -> list[dict]:
        return list(reversed(self.store.audit_log(self.experiment_id)))

    def shared_work(self) -> list[dict]:
        return self.store.shared_work(self.experiment_id)

    def to_pandas(self, goals: Iterable | None = None):
        import pandas as pd

        rows = []
        for row in self.leaderboard(goals):
            row = dict(row)
            cfg = row.pop("config")
            row.update({f"cfg.{k}": v for k, v in flatten(cfg).items()})
            rows.append(row)
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        exp = self.experiment
        board = self.leaderboard(top=10)
        lines = [f"Experiment #{self.experiment_id} {exp['name']!r} [{exp['status']}] — "
                 f"{len(self.runs())} runs, ${exp['spent_usd']:.4f}, {exp['elapsed_s']:.1f}s"]
        goals = self._goals(None)
        for row in board:
            parts = [f"#{row['run_id']:<4} {row['status']:<9} chunks={row['chunks']}"]
            for g in goals:
                v = row.get(g.metric)
                if v is not None:
                    ci = row.get(f"{g.metric}_ci")
                    parts.append(f"{g.metric}={v:.4f}" + (f" [{ci[0]:.3f},{ci[1]:.3f}]" if ci else ""))
            lines.append("  " + "  ".join(parts))
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        goals = self._goals(None)
        head = "".join(f"<th>{g.metric}</th>" for g in goals)
        body = []
        for row in self.leaderboard(top=25):
            cells = []
            for g in goals:
                v = row.get(g.metric)
                ci = row.get(f"{g.metric}_ci")
                cells.append(f"<td>{'' if v is None else f'{v:.4f}'}"
                             f"{'' if not ci else f' <small>[{ci[0]:.3f}, {ci[1]:.3f}]</small>'}</td>")
            body.append(f"<tr><td>{row['rank']}</td><td>#{row['run_id']}</td><td>{row['status']}</td>"
                        f"<td>{row['chunks']}</td>{''.join(cells)}<td><code>{row['config']}</code></td></tr>")
        exp = self.experiment
        return (f"<b>Experiment #{self.experiment_id} {exp['name']}</b> — {exp['status']}, "
                f"${exp['spent_usd']:.4f}, {exp['elapsed_s']:.1f}s"
                f"<table><tr><th>rank</th><th>run</th><th>status</th><th>chunks</th>{head}<th>config</th></tr>"
                f"{''.join(body)}</table>")


class RunHandle:
    """Returned by ``background=True`` runs."""

    def __init__(self, experiment: "Experiment", thread: threading.Thread):
        self.experiment = experiment
        self._thread = thread

    def done(self) -> bool:
        return not self._thread.is_alive()

    def wait(self, timeout: float | None = None) -> Results:
        self._thread.join(timeout)
        if self.experiment._error is not None:
            raise self.experiment._error
        return self.experiment.results()


class Experiment:
    def __init__(self, name: str, tracking: Any = "auto", store: Store | None = None, verbose: bool = True):
        self.name = name
        self.store = store or Store()
        self.tracking = tracking
        self.verbose = verbose
        self.id: int | None = None
        self._goals: list[Goal] = []
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    # ------------------------------------------------------------------ running

    def run(
        self,
        configs: ConfigSet | dict | Iterable[dict],
        worker: Worker | None = None,
        data: Sequence[Any] | None = None,
        num_chunks: int = 4,
        epochs: int = 1,
        budget: Budget | None = None,
        automation: AutoPilot | None = None,
        goals: Iterable | None = None,
        concurrency: int | None = None,
        pool: WorkerPool | None = None,
        background: bool = False,
        shuffle: bool = True,
        seed: int = 0,
        kind: str = "custom",
        idle_wait: float = 0.0,
    ) -> Results | RunHandle:
        """Run every config over ``data`` in chunks with ``worker`` (or a custom ``pool``)."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("this experiment is already running; wait() for it or create a new Experiment")
        cset = as_config_set(configs)
        if len(cset) == 0:
            raise ValueError("no configs to run")
        if data is None:
            raise ValueError("data is required")
        if pool is None:
            if worker is None:
                raise ValueError("pass a worker or a pool")
            pool = LocalPool(worker, concurrency)
        chunks = make_chunks(data, num_chunks, shuffle=shuffle, seed=seed)
        goal_list = automation.goals if automation else parse_goals(goals or [])
        self._goals = goal_list
        budget = budget or Budget()
        self.id = self.store.create_experiment(
            self.name, kind, num_chunks=len(chunks) * epochs, population=sum(len(c) for c in chunks),
            budget=budget.to_dict(), goals=[g.to_dict() for g in goal_list],
        )
        tracker = make_tracker(self.tracking)
        tracker.start_experiment(self.id, self.name, {"kind": kind})
        engine = Engine(
            self.store, self.id, pool, chunks, total_positions=len(chunks) * epochs,
            population=sum(len(c) for c in chunks), budget=budget, agent=automation, tracker=tracker,
            leaves=cset.leaves(), idle_wait=idle_wait, verbose=self.verbose,
        )
        engine.add_runs(list(cset))
        if self.verbose:
            print(f"[tunely] experiment #{self.id} {self.name!r}: {len(cset)} configs x {len(chunks)} chunks"
                  f"{f' x {epochs} epochs' if epochs > 1 else ''} — dashboard: tunely start", flush=True)
        self._error = None
        if background:
            def _target():
                try:
                    engine.run()
                except BaseException as exc:  # surfaced by RunHandle.wait()
                    self._error = exc

            self._thread = threading.Thread(target=_target, name=f"tunely-exp-{self.id}", daemon=True)
            self._thread.start()
            return RunHandle(self, self._thread)
        engine.run()
        return self.results()

    def run_evals(self, configs, dataset, num_chunks: int = 4, concurrency: int = 4,
                  llm_concurrency: int = 8, metric_fn=None, prompt_fn=None, **kwargs) -> Results | RunHandle:
        """RAG / context-engineering evals over a ``tunely.rag.RagDataset``.

        API models run on CPU; ``local/<model>`` generators run an open model on this machine
        (vLLM on a GPU, else Transformers). ``prompt_fn(question, passages, config) -> messages``
        and ``metric_fn(query, passages, answer, config, retrieved_docs) -> {name: number}`` let
        you build the prompt and add scores yourself.
        """
        from .rag import RagWorker

        if "worker" in kwargs:
            raise TypeError("run_evals builds its own RagWorker; pass metric_fn= / prompt_fn= here, "
                            "or call Experiment.run(configs, worker=..., data=dataset.queries, kind='evals')")
        worker = RagWorker(dataset, llm_concurrency=llm_concurrency, metric_fn=metric_fn, prompt_fn=prompt_fn)
        return self.run(configs, worker=worker, data=dataset.queries, num_chunks=num_chunks,
                        concurrency=concurrency, kind="evals", **kwargs)

    def run_fit(self, configs, train_dataset, eval_dataset=None, num_chunks: int = 4, epochs: int = 1,
                num_gpus: int | None = None, eval_fn=None, worker_options: dict | None = None,
                **kwargs) -> Results | RunHandle:
        """SFT / DPO / GRPO with LoRA. One GPU: configs take turns chunk by chunk. Several: Ray.

        ``worker_options`` go to ``FitWorker``, e.g. ``{"max_models_on_gpu": 2, "offload_optimizer": True,
        "eval_every": 2, "grpo_eval_max_tokens": 160}``.
        """
        from .fit import FitWorker

        if "worker" in kwargs:
            raise TypeError("run_fit builds its own FitWorker; pass its options as worker_options={...}")
        options = dict(worker_options or {})

        def factory():
            return FitWorker(eval_dataset=eval_dataset, eval_fn=eval_fn, **options)

        if num_gpus is None:
            try:
                import torch

                num_gpus = torch.cuda.device_count()
            except ImportError:
                num_gpus = 0
        if num_gpus and num_gpus > 1:
            from .distributed import RayPool

            pool = RayPool(factory, num_gpus=num_gpus)
            return self.run(configs, pool=pool, data=train_dataset, num_chunks=num_chunks, epochs=epochs,
                            kind="fit", **kwargs)
        return self.run(configs, worker=factory(), data=train_dataset, num_chunks=num_chunks, epochs=epochs,
                        concurrency=1, kind="fit", **kwargs)

    # ------------------------------------------------------------------ IC Ops from code

    def _op(self, op: str, run_id: int | None = None, payload: dict | None = None, wait: float = 10.0) -> dict:
        if self.id is None:
            raise RuntimeError("no experiment has been started yet")
        op_id = self.store.enqueue_op(self.id, op, run_id, payload, source="code")
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            row = self.store.get_op(op_id)
            if row["status"] != "pending":
                return row
            if self._thread is None or not self._thread.is_alive():
                break
            time.sleep(0.05)
        return self.store.get_op(op_id)

    def stop(self, run_id: int) -> dict:
        return self._op("stop", run_id)

    def resume(self, run_id: int) -> dict:
        return self._op("resume", run_id)

    def clone(self, run_id: int, overrides: dict | None = None, warm_start: bool = False) -> dict:
        return self._op("clone", run_id, {"overrides": overrides or {}, "warm_start": warm_start})

    def delete(self, run_id: int) -> dict:
        return self._op("delete", run_id)

    def stop_experiment(self) -> dict:
        return self._op("stop_experiment")

    # ------------------------------------------------------------------ results

    def results(self) -> Results:
        if self.id is None:
            raise RuntimeError("no experiment has been started yet")
        return Results(self.store, self.id, self._goals or None)

    def wait(self, timeout: float | None = None) -> Results:
        if self._thread is not None:
            self._thread.join(timeout)
        if self._error is not None:
            raise self._error
        return self.results()
