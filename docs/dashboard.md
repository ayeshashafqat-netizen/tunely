# Dashboard and tracking

`tunely start` serves the dashboard at `http://localhost:8851`. It has these parts:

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

Browse it with `mlflow ui --backend-store-uri ~/.tunely/mlruns`. Pass `Experiment(name, tracking=None)`
to turn it off.
