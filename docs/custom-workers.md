# Custom workers

Anything that can score a config on a batch of samples can run in Tunely:

```python
from tunely import Worker, ChunkResult

class MyWorker(Worker):
    max_parallel = 8                       # tasks at once (threads)

    def run_chunk(self, ctx):
        index = ctx.cache.get_or_build("index", {"k": ctx.config["k"]}, lambda: build(ctx.config["k"]))
        scores = []
        for sample in ctx.chunk.data:
            ctx.check()                    # honours stop / deadline
            out = ctx.budget.metered(max_cost=0.002, action=lambda: call_api(sample),
                                     cost_of=lambda r: r.cost)
            scores.append(score(out, sample))
        return ChunkResult({"accuracy": scores}, samples=len(scores))

Experiment("custom").run(configs, worker=MyWorker(), data=samples, num_chunks=8)
```

Optional hooks: `setup`, `init_run(run_id, config, parent_id, warm_start)`, `release_run(run_id, final)`,
`can_warm_start(parent, child)`, `affinity_key(config)` and `teardown`.

Route every paid action through `ctx.budget` (`metered`, or `reserve` + `settle`). Spend that bypasses it
is still recorded, but then the limit can't be guaranteed, and the audit log says so.
