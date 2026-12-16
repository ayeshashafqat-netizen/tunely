# Interactive Control (IC Ops)

| Op | Effect |
|---|---|
| **stop** | The run gets no more chunks. A chunk in progress is cancelled and its partial results are discarded. |
| **resume** | A stopped run continues from the next chunk. |
| **clone** | A new run with the parent's config plus `overrides` (dotted keys allowed, e.g. `{"lora.r": 32}`). With `warm_start`, it starts from the parent's trained state. Identical configs are rejected. |
| **delete** | The run is removed from the leaderboard; for fine-tuning its adapter is saved and freed. |
| **stop experiment** | Every run stops and the experiment ends. |

From the dashboard, use the buttons on each row. From code, run the experiment in the background:

```python
handle = exp.run_evals(configs, ds, background=True)
exp.stop(3)
exp.clone(5, {"top_k": 8}, warm_start=False)
exp.resume(3)
results = handle.wait()
```

Ops go through a queue in the state database. The engine applies them between tasks (it polls every
200 ms), so they take effect within a second. Every op is written to the audit log.
