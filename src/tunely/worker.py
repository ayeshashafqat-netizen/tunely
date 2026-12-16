"""The contract between the engine and the code that actually runs a config.

A worker is handed one task at a time: *(run, data chunk)*. It returns per-sample
metric values (so the engine can compute running estimates with confidence
ranges), the money it spent, and how many samples it processed. Per-run state
(an adapter, an optimizer) stays inside the worker between chunks.

Built-in workers:
  * ``tunely.rag.RagWorker``      — RAG / context-engineering evals (CPU + API models)
  * ``tunely.fit.FitWorker``      — SFT / DPO / GRPO with LoRA (GPU)
  * ``tunely.simulated.SimulatedWorker`` — synthetic, for demos, tests and benchmarks
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from .budget import BudgetGuard
    from .cache import SharedCache


class TaskCancelled(Exception):
    """Raised inside a worker when the task must stop early (deadline, run stopped)."""


@dataclass
class Chunk:
    index: int                # which data chunk (0..num_chunks-1)
    data: Sequence[Any]       # the samples in this chunk
    population: int           # samples in one full pass over the dataset


@dataclass
class TaskContext:
    run_id: int
    config: dict
    position: int             # how many chunks this run has already done
    total_positions: int      # chunks per run in total (num_chunks * epochs)
    chunk: Chunk
    budget: "BudgetGuard"
    cache: "SharedCache"
    should_stop: Callable[[], bool] = lambda: False
    experiment_id: int | None = None

    def check(self) -> None:
        """Call between samples: raises ``TaskCancelled`` if the task must stop."""
        if self.should_stop():
            raise TaskCancelled("task cancelled (time limit reached or run stopped)")

    @property
    def is_last(self) -> bool:
        return self.position + 1 >= self.total_positions


@dataclass
class ChunkResult:
    values: dict[str, list[float]]          # metric name -> per-sample values
    samples: int
    cost_usd: float = 0.0
    info: dict = field(default_factory=dict)


class Worker:
    """Base class. Override ``run_chunk``; the rest is optional."""

    #: how many tasks this worker can run at the same time (threads). RAG workers
    #: are I/O bound and can take many; a GPU training worker takes one.
    max_parallel: int = 1
    #: whether clone-with-warm-start is meaningful (there is state to copy)
    supports_warm_start: bool = False
    name: str = "worker"

    def setup(self, experiment_id: int, cache: "SharedCache") -> None:
        """Called once before the first task."""

    def init_run(self, run_id: int, config: dict, parent_id: int | None = None,
                 warm_start: bool = False) -> None:
        """Create per-run state. With ``warm_start`` copy it from ``parent_id``."""

    def release_run(self, run_id: int, final: bool) -> None:
        """Free per-run memory (stopped, completed or deleted). ``final`` = will not resume."""

    def can_warm_start(self, parent_config: dict, child_config: dict) -> bool:
        return self.supports_warm_start

    def affinity_key(self, config: dict) -> str:
        """Configs with the same key share expensive state (e.g. a base model on the GPU).
        The scheduler runs them back to back to avoid swapping."""
        return ""

    def run_chunk(self, ctx: TaskContext) -> ChunkResult:  # pragma: no cover - abstract
        raise NotImplementedError

    def teardown(self) -> None:
        """Called once after the experiment ends."""
