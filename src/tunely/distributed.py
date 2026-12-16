"""Multi-GPU execution with Ray: one worker actor per GPU.

Each run is pinned to one GPU for its lifetime (its adapter and optimizer live there). New runs go to
the GPU that already holds their base model and has the fewest runs; warm-started clones go to their
parent's GPU so the adapter can be copied in memory. Each GPU takes one task at a time, so N GPUs run
N chunks at once and configs take turns on each.

    exp.run_fit(configs, train, eval, num_gpus=4)        # uses RayPool automatically

Cancellation (stop / delete / time limit) reaches the actors through a tiny shared ``CancelBoard``
actor that the workers poll between training steps.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from typing import Callable

from .budget import Budget, BudgetGuard, TaskMeter
from .cache import SharedCache
from .engine import WorkerPool
from .worker import TaskContext, Worker


def _ray():
    try:
        import ray
    except ImportError as exc:  # pragma: no cover
        raise ImportError("multi-GPU runs need Ray: pip install 'tunely[multigpu]'") from exc
    return ray


class RayPool(WorkerPool):
    def __init__(self, worker_factory: Callable[[], Worker], num_gpus: int, ray_address: str | None = None,
                 gpus_per_worker: float = 1.0):
        ray = _ray()
        if not ray.is_initialized():
            ray.init(address=ray_address, ignore_reinit_error=True, log_to_driver=True)
        self.capacity = num_gpus
        self.name = f"ray:{num_gpus}xGPU"
        self._factory = worker_factory
        self._probe = worker_factory()  # local instance for affinity / warm-start rules only

        @ray.remote
        class CancelBoard:
            def __init__(self):
                self.cancelled: set[int] = set()

            def cancel(self, run_id: int):
                self.cancelled.add(run_id)

            def clear(self, run_id: int):
                self.cancelled.discard(run_id)

            def is_cancelled(self, run_id: int) -> bool:
                return run_id in self.cancelled

        @ray.remote(num_gpus=gpus_per_worker)
        class GpuWorker:
            def __init__(self, factory, board):
                self.worker = factory()
                self.board = board
                self.cache = SharedCache()

            def setup(self, experiment_id: int):
                self.worker.setup(experiment_id, self.cache)

            def init_run(self, run_id, config, parent_id, warm_start):
                self.worker.init_run(run_id, config, parent_id, warm_start)

            def release_run(self, run_id, final):
                self.worker.release_run(run_id, final)

            def run_chunk(self, spec: dict):
                last = {"t": 0.0, "v": False}

                def should_stop() -> bool:
                    if spec["deadline"] is not None and time.time() > spec["deadline"]:
                        return True
                    now = time.monotonic()
                    if now - last["t"] > 1.0:  # poll the board at most once a second
                        last["t"] = now
                        last["v"] = ray.get(self.board.is_cancelled.remote(spec["run_id"]))
                    return last["v"]

                ctx = TaskContext(
                    run_id=spec["run_id"], config=spec["config"], position=spec["position"],
                    total_positions=spec["total_positions"], chunk=spec["chunk"],
                    budget=TaskMeter(BudgetGuard(Budget())), cache=self.cache, should_stop=should_stop,
                    experiment_id=spec["experiment_id"],
                )
                return self.worker.run_chunk(ctx)

            def teardown(self):
                self.worker.teardown()

        self._board = CancelBoard.remote()
        self._actors = [GpuWorker.remote(worker_factory, self._board) for _ in range(num_gpus)]
        self._busy = [False] * num_gpus
        self._home: dict[int, int] = {}          # run -> actor index
        self._affinity_on: list[dict[str, int]] = [dict() for _ in range(num_gpus)]
        self._lock = threading.Lock()

    def setup(self, experiment_id, cache):
        ray = _ray()
        ray.get([a.setup.remote(experiment_id) for a in self._actors])

    def free_slots(self) -> int:
        with self._lock:
            return self._busy.count(False)

    def can_accept(self, run_id: int) -> bool:
        with self._lock:
            home = self._home.get(run_id)
            return home is not None and not self._busy[home]

    def _place(self, config: dict, parent_id: int | None, warm_start: bool) -> int:
        if warm_start and parent_id in self._home:
            return self._home[parent_id]
        key = self.affinity_key(config)
        load = [sum(d.values()) for d in self._affinity_on]
        holding = [i for i, d in enumerate(self._affinity_on) if d.get(key)]
        candidates = holding if holding and min(load[i] for i in holding) <= min(load) + 2 else range(len(load))
        return min(candidates, key=lambda i: (load[i], i))

    def init_run(self, run_id, config, parent_id, warm_start):
        ray = _ray()
        with self._lock:
            idx = self._place(config, parent_id, warm_start)
            self._home[run_id] = idx
            key = self.affinity_key(config)
            self._affinity_on[idx][key] = self._affinity_on[idx].get(key, 0) + 1
        ray.get(self._actors[idx].init_run.remote(run_id, config, parent_id, warm_start))

    def release_run(self, run_id, final):
        ray = _ray()
        idx = self._home.get(run_id)
        if idx is None:
            return
        self._board.cancel.remote(run_id)
        ray.get(self._actors[idx].release_run.remote(run_id, final))

    def submit(self, ctx: TaskContext) -> Future:
        ray = _ray()
        idx = self._home[ctx.run_id]
        with self._lock:
            self._busy[idx] = True
        ray.get(self._board.clear.remote(ctx.run_id))
        left = ctx.budget.time_left()
        spec = {"run_id": ctx.run_id, "config": ctx.config, "position": ctx.position,
                "total_positions": ctx.total_positions, "chunk": ctx.chunk, "experiment_id": ctx.experiment_id,
                "deadline": None if left is None else time.time() + left}
        fut = self._actors[idx].run_chunk.remote(spec).future()
        board, run_id = self._board, ctx.run_id

        # Forward local cancellation (user stop, engine deadline) to the actor.
        def watch():
            while not fut.done():
                if ctx.should_stop():
                    board.cancel.remote(run_id)
                    return
                time.sleep(0.25)

        threading.Thread(target=watch, daemon=True).start()

        def _free(_):
            with self._lock:
                self._busy[idx] = False

        fut.add_done_callback(_free)
        return fut

    def can_warm_start(self, parent_config, child_config):
        return self._probe.can_warm_start(parent_config, child_config)

    def affinity_key(self, config):
        return self._probe.affinity_key(config)

    def placement(self, run_id: int) -> str:
        idx = self._home.get(run_id)
        return f"gpu{idx}" if idx is not None else self.name

    def teardown(self):
        ray = _ray()
        try:
            ray.get([a.teardown.remote() for a in self._actors])
        finally:
            for a in self._actors:
                ray.kill(a)
            ray.kill(self._board)
