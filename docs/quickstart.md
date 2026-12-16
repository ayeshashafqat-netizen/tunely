# Quickstart

```bash
pip install "tunely[rag,tracking] @ git+https://github.com/ayeshashafqat-netizen/tunely"
tunely start            # dashboard at http://localhost:8851 (add --detach to run in the background)
tunely demo             # in a second terminal: a simulated 162-config sweep, no keys needed
```

In a notebook, `import tunely.notebook as tn; tn.dashboard()` starts the server inside the kernel and
shows the dashboard inline. This also works in Colab.

## Your first sweep

```python
from tunely import Experiment, GridSearch, AutoPilot, Goal
from tunely.rag import toy_dataset            # or load_beir("fiqa") / load_beir("scifact")

ds = toy_dataset()
configs = GridSearch({
    "chunker": [{"method": "recursive", "chunk_size": s, "chunk_overlap": 20} for s in (150, 300)],
    "retriever": ["bm25", "dense", "hybrid"],
    "embedding": "hash",                       # offline; use a sentence-transformers model for real work
    "top_k": [2, 4],
    "generator": {"model": "mock/extractive"}, # offline stand-in; any LiteLLM model works
})
results = Experiment("first").run_evals(configs, ds, num_chunks=4,
                                        automation=AutoPilot([Goal("ndcg@10")]))
results                                         # leaderboard with 95% ranges
results.best()["config"]
```

## CLI

| Command | What it does |
|---|---|
| `tunely start [--port 8851] [--host] [--detach] [--no-open]` | Starts the API and dashboard |
| `tunely stop` | Stops a detached server |
| `tunely status` | Shows server state and recent experiments |
| `tunely demo` | Runs a simulated sweep with the automation agent |

State lives in `~/.tunely` (override with `TUNELY_HOME`).
