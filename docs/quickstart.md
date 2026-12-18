# Quickstart

```bash
pip install "tunely[rag,tracking] @ git+https://github.com/ayeshashafqat-netizen/tunely"
tunely start            # dashboard at http://localhost:8851 (add --detach to run in the background)
tunely demo             # in a second terminal: a simulated sweep of 64 setups (from 162 options), no keys needed
tunely doctor           # checks Python, extras, GPU, API keys (yes/no only) and the state folder
tunely init             # copies the five tutorial notebooks into ./tunely_tutorials
```

## In a notebook

Start the experiment with `background=True`, then show the control panel:

```python
import tunely.notebook as tn
handle = exp.run_evals(configs, dataset, num_chunks=8, background=True)
panel = tn.panel(exp)      # live leaderboard + Stop / Resume / Clone / Delete, refreshed every 2 s
results = handle.wait()
```

The panel is drawn with notebook widgets (`pip install "tunely[notebook]"`; preinstalled in Colab), so it
works in Colab and Jupyter without serving a web page. The run has to be in the background so the notebook
can handle button clicks while it runs. On your own machine, `tn.dashboard()` starts the server inside the
kernel and shows the full web dashboard inline.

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
| `tunely init [folder] [--force]` | Copies the tutorial notebooks (default folder `tunely_tutorials`) |
| `tunely doctor` | Checks the setup; exits with code 1 if something is broken |

State lives in `~/.tunely` (override with `TUNELY_HOME`).
