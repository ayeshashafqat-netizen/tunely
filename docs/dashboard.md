# Dashboard and tracking

`tunely start` serves the dashboard at `http://localhost:8851`. In a notebook, `tn.panel(exp)` shows a
lighter version inside the notebook itself (leaderboard, spend and time, IC Ops buttons): see
[Quickstart](quickstart.md#in-a-notebook).

The dashboard has these parts:

- **Experiments** with live status, plus spend and time bars against the limits.
- **Leaderboard and IC Ops panel**: estimates with 95% ranges, progress, lineage (clone, agent, warm),
  and stop / resume / clone / delete buttons.
- **Live metric chart**: the running estimate per chunk, with range bands for the leading runs.
- **Pareto view**: any two metrics with max/min directions, with the frontier highlighted. Re-ranking by
  different goals uses the stored estimates, with no re-running.
- **Audit log**: every agent, user and system decision, with its reason.
- **Shared work**: what was built, how often it was reused, and whether anything was built twice.

The REST API behind it is documented at `/docs` (OpenAPI).

## MLflow

When `mlflow` is installed (`tunely[tracking]`), Tunely mirrors everything to it:

- every experiment becomes an MLflow experiment;
- every run becomes an MLflow run, with the flattened config as params;
- every running estimate (mean, `_lo`, `_hi`) becomes a metric, with `step` set to the chunk number.

`tunely[tracking]` installs `mlflow-skinny`, which records runs but has no web UI. To browse them, install
the full package and point it at Tunely's folder. MLflow 3.x needs `MLFLOW_ALLOW_FILE_STORE=true` to open a
folder store:

```bash
pip install mlflow
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ~/.tunely/mlruns       # macOS / Linux
```

```powershell
pip install mlflow
$env:MLFLOW_ALLOW_FILE_STORE = "true"; mlflow ui --backend-store-uri "$HOME\.tunely\mlruns"   # Windows
```

Then open http://127.0.0.1:5000. To send runs to an MLflow server you already use, set `TUNELY_MLFLOW_URI`
(or `MLFLOW_TRACKING_URI`). Pass `Experiment(name, tracking=None)` to turn tracking off. If MLflow can't
start, Tunely logs a warning and the experiment carries on without it.
