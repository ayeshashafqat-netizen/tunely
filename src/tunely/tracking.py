"""Experiment tracking. Every run is mirrored to MLflow when it is installed.

One MLflow experiment per Tunely experiment, one MLflow run per config. Params
are the flattened config; metrics are the running estimates (mean and the 95%
range bounds), logged with ``step`` = chunk number.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from . import settings
from .spec import flatten

log = logging.getLogger("tunely")


class Tracker:
    """No-op tracker (also the interface)."""

    def start_experiment(self, exp_id: int, name: str, info: dict) -> None: ...
    def start_run(self, run_id: int, config: dict, tags: dict) -> None: ...
    def log_chunk(self, run_id: int, step: int, estimates: dict) -> None: ...
    def end_run(self, run_id: int, status: str) -> None: ...
    def end_experiment(self, status: str) -> None: ...


class MlflowTracker(Tracker):
    def __init__(self, tracking_uri: str | None = None):
        from mlflow.tracking import MlflowClient  # noqa: F401 - import check

        self.uri = tracking_uri or settings.mlflow_uri()
        self.client = MlflowClient(tracking_uri=self.uri)
        self._runs: dict[int, str] = {}
        self._exp: str | None = None
        self._lock = threading.Lock()

    def start_experiment(self, exp_id: int, name: str, info: dict) -> None:
        mlflow_name = f"tunely/{exp_id}-{name}"
        existing = self.client.get_experiment_by_name(mlflow_name)
        self._exp = existing.experiment_id if existing else self.client.create_experiment(
            mlflow_name, tags={"tunely.experiment_id": str(exp_id), "tunely.kind": str(info.get("kind"))}
        )

    def start_run(self, run_id: int, config: dict, tags: dict) -> None:
        if self._exp is None:
            return
        try:
            run = self.client.create_run(
                self._exp, run_name=f"run-{run_id}",
                tags={"tunely.run_id": str(run_id), **{f"tunely.{k}": str(v) for k, v in tags.items()}},
            )
            with self._lock:
                self._runs[run_id] = run.info.run_id
            from mlflow.entities import Param

            params = [Param(k[:250], str(v)[:500]) for k, v in flatten(config).items()]
            for i in range(0, len(params), 100):
                self.client.log_batch(run.info.run_id, params=params[i:i + 100])
        except Exception as exc:  # tracking must never break an experiment
            log.warning("MLflow start_run failed: %s", exc)

    def log_chunk(self, run_id: int, step: int, estimates: dict) -> None:
        mlrun = self._runs.get(run_id)
        if not mlrun:
            return
        try:
            from mlflow.entities import Metric
            import time

            ts = int(time.time() * 1000)
            metrics = []
            for name, est in estimates.items():
                safe = _safe(name)
                for suffix, key in (("", "mean"), ("_lo", "lo"), ("_hi", "hi")):
                    v = est.get(key)
                    if v is not None:
                        metrics.append(Metric(safe + suffix, float(v), ts, step))
            if metrics:
                self.client.log_batch(mlrun, metrics=metrics)
        except Exception as exc:
            log.warning("MLflow log_chunk failed: %s", exc)

    def end_run(self, run_id: int, status: str) -> None:
        mlrun = self._runs.pop(run_id, None)
        if not mlrun:
            return
        try:
            mlstatus = {"completed": "FINISHED", "failed": "FAILED"}.get(status, "KILLED")
            self.client.set_tag(mlrun, "tunely.status", status)
            self.client.set_terminated(mlrun, status=mlstatus)
        except Exception as exc:
            log.warning("MLflow end_run failed: %s", exc)

    def end_experiment(self, status: str) -> None:
        for run_id in list(self._runs):
            self.end_run(run_id, status if status == "completed" else "stopped")


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-./ " else "_" for ch in name)


def make_tracker(tracking: Any) -> Tracker:
    """``"mlflow"`` (default: on if installed), ``None``/``False`` (off), or a ``Tracker``."""
    if isinstance(tracking, Tracker):
        return tracking
    if tracking in (None, False, "none"):
        return Tracker()
    try:
        return MlflowTracker(None if tracking in (True, "mlflow", "auto") else str(tracking))
    except ImportError:
        if tracking not in ("auto",):
            log.info("mlflow is not installed; tracking disabled (pip install 'tunely[tracking]')")
        return Tracker()
    except Exception as exc:  # tracking must never break an experiment
        log.warning("MLflow tracking disabled: %s", exc)
        return Tracker()
