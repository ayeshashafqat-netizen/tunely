"""A self-contained demo experiment: a simulated RAG sweep with the automation agent.

No API keys, GPU or downloads needed. Run ``tunely demo`` next to
``tunely start`` to watch the dashboard fill in, stop / clone runs, and see the
agent's decisions in the audit log.
"""

from __future__ import annotations

from . import AutoPilot, Budget, Experiment, Goal, RandomSearch
from .simulated import SimulatedWorker

MODELS = {"small-llm": (0.00002, 350.0, 0.00), "medium-llm": (0.00012, 650.0, 0.05),
          "large-llm": (0.0006, 1400.0, 0.09)}


def quality(cfg: dict) -> float:
    q = 0.42
    q += {"bm25": 0.0, "dense": 0.06, "hybrid": 0.10}[cfg["retriever"]]
    q += {256: 0.03, 512: 0.05, 1024: 0.0}[cfg["chunk_size"]]
    q += {3: 0.0, 5: 0.03, 8: 0.02}[cfg["top_k"]]
    q += 0.07 if cfg["reranker"] else 0.0
    q += MODELS[cfg["model"]][2]
    return min(0.95, q)


def latency(cfg: dict) -> float:
    return MODELS[cfg["model"]][1] + (120.0 if cfg["reranker"] else 0.0) + 8.0 * cfg["top_k"]


def cost(cfg: dict) -> float:
    return MODELS[cfg["model"]][0] * (1 + cfg["top_k"] / 4)


def main(seconds_per_sample: float = 0.02, num_samples: int = 600, num_chunks: int = 8,
         num_configs: int = 64, max_cost_usd: float = 20.0, max_minutes: float = 15.0) -> None:
    # A random sample of the 162-config space, so the agent has unseen variants to explore.
    configs = RandomSearch({
        "chunk_size": [256, 512, 1024],
        "retriever": ["bm25", "dense", "hybrid"],
        "top_k": [3, 5, 8],
        "reranker": [None, "cross-encoder/ms-marco-MiniLM-L-6-v2"],
        "model": list(MODELS),
    }, n=num_configs, seed=0)
    worker = SimulatedWorker(quality=quality, latency_ms=latency, cost_per_sample=cost,
                             seconds_per_sample=seconds_per_sample, shared_stage_seconds=0.5,
                             max_parallel=16)
    agent = AutoPilot([Goal("accuracy", "max"), Goal("cost_per_sample", "min"), Goal("latency_ms", "min")],
                      min_chunks=2, max_new_runs=12)
    exp = Experiment("demo-rag-sweep", tracking=None)
    res = exp.run(configs, worker=worker, data=range(num_samples), num_chunks=num_chunks,
                  budget=Budget(max_cost_usd=max_cost_usd, max_minutes=max_minutes), automation=agent,
                  kind="evals", idle_wait=0.0)
    print(res)


if __name__ == "__main__":  # pragma: no cover
    main()
