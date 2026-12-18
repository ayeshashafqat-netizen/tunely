# Tunely

**Run hundreds of RAG and fine-tuning configurations at once on the same hardware, steer them live, and get the best one back.**

Tunely is an open-source AI experimentation engine. From a notebook you define a search over RAG options
(chunking, retrieval, top-k, reranking, prompts, models) or training options (base model, LoRA settings,
learning rate, trainer). Tunely runs every config side by side on small chunks of data, scores each one
after every chunk with running estimates and confidence ranges, and lets you stop, resume or clone any run
while it trains. An automation agent prunes losers and explores around winners, and it never exceeds your
time and spend limits.

```bash
pip install "tunely[rag,tracking] @ git+https://github.com/ayeshashafqat-netizen/tunely"   # RAG on CPU
pip install "tunely[all] @ git+https://github.com/ayeshashafqat-netizen/tunely"            # + fine-tuning, multi-GPU
tunely start                                                                  # server + dashboard
tunely doctor                                                                 # check this machine
```

```python
from tunely import Experiment, GridSearch, Budget, AutoPilot, Goal
from tunely.rag import load_beir

fiqa = load_beir("fiqa", max_queries=200, max_docs=4000)
configs = GridSearch({
    "chunker":   [{"method": "recursive", "chunk_size": s, "chunk_overlap": 32} for s in (256, 512, 1024)],
    "retriever": ["bm25", "dense", "hybrid"],
    "top_k":     [3, 5, 8],
    "reranker":  [None, "cross-encoder/ms-marco-MiniLM-L-6-v2"],
    "generator": {"model": "anthropic/claude-opus-5-5", "max_tokens": 2048,
                  "pricing": {"input": 4.0, "output": 20.0}},
})                                                                   # 54 configs

results = Experiment("fiqa").run_evals(
    configs, fiqa, num_chunks=8,
    budget=Budget(max_cost_usd=5, max_minutes=30),
    automation=AutoPilot([Goal("ndcg@10"), Goal("cost_per_sample", "min")]),
)
results.best()
```

No API key or GPU? `tunely demo` runs a simulated sweep of 64 setups (sampled from 162 options) you can watch
and steer in the dashboard. In a notebook, start a run with `background=True` and call
`tunely.notebook.panel(exp)` for a live leaderboard with Stop / Resume / Clone / Delete buttons.

## What it does

| | |
|---|---|
| **Multi-config spec** | `GridSearch` / `RandomSearch` over nested dicts. Hundreds of configs take a few lines. |
| **RAG evals** (`run_evals`) | Chunking (LangChain splitters), BM25 + FAISS dense + hybrid fusion, cross-encoder rerankers, any LLM through LiteLLM or an open model on your own GPU (`local/<model>`, vLLM or Transformers), LLM-as-judge. Retrieval metrics (nDCG, recall, MRR) come from the answer key; add your own prompt and scores with `prompt_fn` / `metric_fn`. |
| **Fine-tuning** (`run_fit`) | SFT, DPO and GRPO with LoRA through Hugging Face TRL + PEFT. |
| **Hyperparallel engine** | The data is split into chunks, and every config runs chunk 1 before any config runs chunk 2. On a GPU, configs take turns: one base model stays loaded, each config has its own LoRA adapter inside it, and optimizer state follows each run. With several GPUs, Ray runs one worker per GPU. |
| **Shared work** | Chunking, indexes, embedding and reranker models, base models and tokenizers are built once per experiment and reused by every config that needs them. Reuse is counted and shown. |
| **Interactive Control** | Stop, resume, clone-with-changes or warm-start any run from the dashboard, the in-notebook panel, or code. Each op takes effect within a second. |
| **Automation agent** | Ranked goals, CI-based stopping of clear losers, exploration around winners, an optional target, and a reason for every decision in the audit log. Hard time and spend limits are enforced below the agent. |
| **Dashboard and tracking** | Live leaderboard with 95% ranges, an IC Ops panel, a Pareto view that re-ranks without re-running, the audit log and shared-work stats. Every run is mirrored to MLflow. |

## How the limits are guaranteed

Every paid action reserves its worst-case cost before it runs. For an LLM call that is a deliberately high
prompt-token estimate plus `max_tokens` at list price; for a GPU chunk it is the projected time at your
hourly rate. If the reservation doesn't fit, the action never starts. Afterwards the reservation is settled
at the real cost. No chunk starts unless its projected time fits in the time left, and running chunks are
cut at the deadline. Models without a known price are refused under a spend limit until you give
`"pricing"`.

## Tutorials (free Colab)

| Notebook | What it shows |
|---|---|
| [01 RAG on FiQA](notebooks/01_rag_fiqa.ipynb) | 100+ RAG pipelines, live steering, agent, Pareto view (CPU) |
| [02 SFT](notebooks/02_sft.ipynb) | 8 LoRA configs sharing one T4 |
| [03 DPO](notebooks/03_dpo.ipynb) | Preference tuning, warm start from SFT |
| [04 GRPO on GSM8K](notebooks/04_grpo_gsm8k.ipynb) | RL with verifiable rewards on maths problems |
| [05 Local model on a GPU](notebooks/05_local_model_gpu.ipynb) | RAG with Qwen2.5-0.5B on the Colab GPU, own prompt and metric, $0 |

`tunely init` copies all five into a local folder.

## Speed

`python benchmarks/speed.py` compares Tunely with running configs one by one. In a simulated RAG sweep
(40 configs, 160 questions, 10 ms per API call, 0.5 s index builds) Tunely picked a winner **~21× faster**.
The gain comes from three things: parallel API calls, building each index once instead of once per config,
and stopping clear losers early (30 of 40 were stopped). See [docs/benchmark.md](docs/benchmark.md) for
how to reproduce it and what it does and does not measure.

## Architecture

```
notebook ─► Experiment API ─► Engine (in the notebook process)
                               ├─ config builder (GridSearch / RandomSearch)
                               ├─ data chunker
                               ├─ shared-work cache
                               ├─ chunk scheduler ─► WorkerPool (threads | Ray, one actor per GPU)
                               │                     └─ RagWorker / FitWorker / your Worker
                               ├─ online aggregation (running means, 95% ranges)
                               └─ controller: IC Ops queue + AutoPilot + budget guard
                                        │
                     SQLite (~/.tunely/tunely.db) ◄──► tunely start: FastAPI + React dashboard
                                        │
                                     MLflow
```

The engine runs where your code is, so datasets and metric functions never need to be serialised. The
server only reads state and queues IC Ops commands, so either side can restart on its own.

## Development

```bash
python -m venv .venv && .venv/Scripts/pip install -e ".[dev,rag,tracking]"   # Windows (bin/ on Linux/macOS)
pytest
cd dashboard && npm install && npm run build      # builds into src/tunely/server/static
mkdocs serve                                      # docs
```

Apache 2.0.
