"""Shared-work optimisation: build each expensive artefact once per experiment.

Workers ask for an artefact by *stage* and by the subset of the config it
depends on:

    index = ctx.cache.get_or_build(
        "index", {"chunker": cfg["chunker"], "embedding": cfg["embedding_model"]},
        lambda: build_index(...),
    )

Two hundred configs that share six chunking settings build six chunk sets, not
two hundred. Concurrent requests for the same key wait for the first build
instead of duplicating it. Builds and reuses are recorded in the store, so
"no duplicate work" can be checked (and is shown on the dashboard).
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, TypeVar

from .spec import config_hash

T = TypeVar("T")


def _key(key: Any) -> str:
    if isinstance(key, str):
        return key
    return config_hash(key if isinstance(key, dict) else {"k": key})


class SharedCache:
    def __init__(self, store=None, experiment_id: int | None = None):
        self.store = store
        self.experiment_id = experiment_id
        self._lock = threading.Lock()
        self._items: dict[tuple[str, str], Any] = {}
        self._key_locks: dict[tuple[str, str], threading.Lock] = {}
        self._pending_hits: dict[tuple[str, str], int] = {}
        self.builds: dict[tuple[str, str], int] = {}
        self.hits: dict[tuple[str, str], int] = {}
        self._last_flush = time.monotonic()

    def get_or_build(self, stage: str, key: Any, builder: Callable[[], T],
                     description: str | None = None) -> T:
        k = (stage, _key(key))
        with self._lock:
            if k in self._items:
                self._hit(k)
                return self._items[k]
            klock = self._key_locks.setdefault(k, threading.Lock())
        with klock:
            with self._lock:
                if k in self._items:  # built by another thread while we waited
                    self._hit(k)
                    return self._items[k]
            t0 = time.perf_counter()
            value = builder()
            seconds = time.perf_counter() - t0
            with self._lock:
                self._items[k] = value
                self.builds[k] = self.builds.get(k, 0) + 1
            if description is None and not isinstance(key, str):
                description = json.dumps(key, sort_keys=True, default=str)[:300]
            if self.store is not None and self.experiment_id is not None:
                self.store.record_shared_work(self.experiment_id, stage, k[1], built=True, seconds=seconds,
                                              description=description)
            return value

    def get(self, stage: str, key: Any) -> Any | None:
        with self._lock:
            return self._items.get((stage, _key(key)))

    def put(self, stage: str, key: Any, value: Any) -> None:
        with self._lock:
            self._items[(stage, _key(key))] = value

    def drop(self, stage: str, key: Any) -> None:
        with self._lock:
            self._items.pop((stage, _key(key)), None)

    def _hit(self, k: tuple[str, str]) -> None:
        # caller holds self._lock
        self.hits[k] = self.hits.get(k, 0) + 1
        self._pending_hits[k] = self._pending_hits.get(k, 0) + 1

    def flush(self, force: bool = False) -> None:
        """Write accumulated reuse counts to the store (throttled)."""
        if self.store is None or self.experiment_id is None:
            return
        now = time.monotonic()
        if not force and now - self._last_flush < 2.0:
            return
        with self._lock:
            pending, self._pending_hits = self._pending_hits, {}
            self._last_flush = now
        for (stage, key), n in pending.items():
            self.store.record_shared_work(self.experiment_id, stage, key, built=False, hits=n)

    def total_builds(self) -> int:
        return sum(self.builds.values())

    def duplicate_builds(self) -> int:
        return sum(n - 1 for n in self.builds.values() if n > 1)
