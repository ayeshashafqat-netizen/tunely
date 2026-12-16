"""A synthetic worker: realistic-looking metrics, timing and cost, no models needed.

Used by ``tunely demo``, the test suite and the scheduling benchmark. Each
config gets a hidden true quality; every sample is a Bernoulli draw from it,
so running estimates and confidence ranges behave like a real eval. With
``learning=True`` quality improves chunk by chunk like a training run, and
warm-started clones inherit the parent's progress.
"""

from __future__ import annotations

import random
import threading
import time
from typing import Callable

from .spec import config_hash
from .worker import ChunkResult, TaskContext, Worker


def default_quality(config: dict) -> float:
    h = int(config_hash(config)[:8], 16)
    return 0.35 + 0.5 * (h % 10_000) / 10_000


class SimulatedWorker(Worker):
    name = "simulated"

    def __init__(
        self,
        quality: Callable[[dict], float] = default_quality,
        seconds_per_sample: float = 0.002,
        cost_per_sample: float | Callable[[dict], float] = 0.0,
        latency_ms: Callable[[dict], float] | None = None,
        max_parallel: int = 8,
        learning: bool = False,
        shared_stage_seconds: float = 0.0,
        seed: int = 0,
    ):
        self.quality = quality
        self.seconds_per_sample = seconds_per_sample
        self.cost_per_sample = cost_per_sample
        self.latency_ms = latency_ms
        self.max_parallel = max_parallel
        self.learning = learning
        self.supports_warm_start = learning
        self.shared_stage_seconds = shared_stage_seconds
        self.seed = seed
        self._progress: dict[int, int] = {}
        self._lock = threading.Lock()

    def init_run(self, run_id, config, parent_id=None, warm_start=False):
        with self._lock:
            self._progress[run_id] = self._progress.get(parent_id, 0) if (warm_start and parent_id) else 0

    def _p(self, run_id: int, config: dict) -> float:
        q = self.quality(config)
        if self.learning:
            steps = self._progress.get(run_id, 0)
            q = q * (1 - 0.6 * 0.7 ** steps)  # rises towards q as training progresses
        return min(0.999, max(0.001, q))

    def run_chunk(self, ctx: TaskContext) -> ChunkResult:
        cfg = ctx.config
        if self.shared_stage_seconds:
            # e.g. building an index: shared by every config with the same "chunk_size"
            key = {k: cfg[k] for k in ("chunk_size", "embedding") if k in cfg}
            ctx.cache.get_or_build("index", key, lambda: time.sleep(self.shared_stage_seconds) or key)
        rng = random.Random(hash((self.seed, ctx.run_id, ctx.position)))
        p = self._p(ctx.run_id, cfg)
        cps = self.cost_per_sample(cfg) if callable(self.cost_per_sample) else self.cost_per_sample
        acc, lat = [], []
        for _ in ctx.chunk.data:
            ctx.check()
            if self.seconds_per_sample:
                time.sleep(self.seconds_per_sample)
            if cps:
                ctx.budget.metered(cps, lambda: None, lambda _r: cps)
            acc.append(1.0 if rng.random() < p else 0.0)
            base = self.latency_ms(cfg) if self.latency_ms else 400.0
            lat.append(max(1.0, rng.gauss(base, base * 0.15)))
        if self.learning:
            with self._lock:
                self._progress[ctx.run_id] = self._progress.get(ctx.run_id, 0) + 1
        return ChunkResult(values={"accuracy": acc, "latency_ms": lat}, samples=len(acc))
