"""Where Tunely keeps its state.

Everything lives under ``TUNELY_HOME`` (default ``~/.tunely``):

    tunely.db        experiment state (SQLite): experiments, runs, chunk results,
                     IC Ops queue, audit log, shared-work stats
    mlruns/          MLflow tracking store
    checkpoints/     adapter and optimizer states for resume / warm-start
    server.pid       pid of the running ``tunely start`` server

The notebook process (which runs the engine) and the server process (which
serves the dashboard) share this directory, so they only need to agree on it.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_PORT = 8851


def home() -> Path:
    path = Path(os.environ.get("TUNELY_HOME", Path.home() / ".tunely")).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return Path(os.environ.get("TUNELY_DB", home() / "tunely.db"))


def checkpoints_dir() -> Path:
    path = home() / "checkpoints"
    path.mkdir(parents=True, exist_ok=True)
    return path


def mlflow_uri() -> str:
    uri = os.environ.get("TUNELY_MLFLOW_URI") or os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        return uri
    # The default is a local folder store. MLflow 3.x refuses folder stores unless
    # this opt-out is set; it only applies to the default, never to a URI you give.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    return (home() / "mlruns").resolve().as_uri()
