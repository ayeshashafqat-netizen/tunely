"""Speed benchmark: Tunely vs. running configs one by one.

The question requirement 5 asks: in the same time, how many more configs can you compare? We measure
the wall-clock time each approach needs to evaluate N configs and pick a winner, and check that the
winner is as good.

  * **one by one** — the usual workflow: for each config, build what it needs (index, ...) and evaluate
    it on the whole eval set, one config at a time, one request at a time.
  * **Tunely** — all configs side by side, chunk by chunk; shared work (indexes) done once; API calls
    in parallel; the automation agent stops clear losers early.

    python benchmarks/speed.py                       # simulated API latency, 60 configs (~1-2 min)
    python benchmarks/speed.py --configs 120 --samples 300
    python benchmarks/speed.py --mode rag            # real RAG pipeline on the toy dataset (offline)

The simulated mode uses SimulatedWorker: each sample sleeps like an API call (``--latency``), each
config needs an index build shared by configs with the same chunk size (``--build``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from tunely import AutoPilot, Experiment, Goal, GridSearch
from tunely.simulated import SimulatedWorker
from tunely.store import Store


def simulated_configs(n: int):
    space = {"chunk_size": [256, 512, 1024], "top_k": [3, 5, 8, 12], "retriever": ["bm25", "dense", "hybrid"],
             "prompt": ["default", "concise", "cite", "cot"], "temperature": [0.0, 0.3]}
    return list(GridSearch(space))[:n]


def quality(cfg: dict) -> float:
    q = 0.40 + {"bm25": 0.0, "dense": 0.05, "hybrid": 0.09}[cfg["retriever"]]
    q += {256: 0.02, 512: 0.04, 1024: 0.0}[cfg["chunk_size"]]
    q += {3: 0.0, 5: 0.03, 8: 0.035, 12: 0.02}[cfg["top_k"]]
    q += {"default": 0.0, "concise": -0.01, "cite": 0.02, "cot": 0.05}[cfg["prompt"]]
    q -= 0.02 * cfg["temperature"]
    return q


def run_sequential(configs, data, latency: float, build: float, store: Store) -> tuple[float, dict]:
    t0 = time.perf_counter()
    best, best_q = None, -1.0
    for cfg in configs:
        w = SimulatedWorker(quality=quality, seconds_per_sample=latency, max_parallel=1,
                            shared_stage_seconds=build)
        exp = Experiment("baseline", tracking=None, store=store, verbose=False)
        res = exp.run(cfg, worker=w, data=data, num_chunks=1, concurrency=1)
        acc = res.runs()[0]["estimates"]["accuracy"]["mean"]
        if acc > best_q:
            best, best_q = cfg, acc
    return time.perf_counter() - t0, best


def run_tunely(configs, data, latency: float, build: float, store: Store, concurrency: int,
               chunks: int) -> tuple[float, dict, object]:
    w = SimulatedWorker(quality=quality, seconds_per_sample=latency, max_parallel=concurrency,
                        shared_stage_seconds=build)
    agent = AutoPilot([Goal("accuracy")], min_chunks=2, explore=False, confidence=0.99)
    t0 = time.perf_counter()
    res = Experiment("tunely", tracking=None, store=store, verbose=False).run(
        configs, worker=w, data=data, num_chunks=chunks, concurrency=concurrency, automation=agent)
    return time.perf_counter() - t0, res.best()["config"], res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["simulated", "rag"], default="simulated")
    ap.add_argument("--configs", type=int, default=60)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--latency", type=float, default=0.01, help="seconds per sample (API call)")
    ap.add_argument("--build", type=float, default=1.0, help="seconds to build a shared index")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--out", default=None, help="write the JSON report here")
    args = ap.parse_args(argv)

    home = tempfile.mkdtemp(prefix="tunely-bench-")
    os.environ["TUNELY_HOME"] = home
    store = Store(Path(home) / "bench.db")

    if args.mode == "rag":
        return rag_mode(args, store)

    configs = simulated_configs(args.configs)
    data = list(range(args.samples))
    print(f"{len(configs)} configs x {len(data)} samples; latency {args.latency}s/sample; "
          f"index build {args.build}s; Tunely concurrency {args.concurrency}, {args.chunks} chunks")
    true_best = max(quality(c) for c in configs)

    t_tunely, best_t, res = run_tunely(configs, data, args.latency, args.build, store, args.concurrency,
                                       args.chunks)
    print(f"Tunely:     {t_tunely:8.1f}s  winner quality {quality(best_t):.3f} (true best {true_best:.3f})")
    t_seq, best_s = run_sequential(configs, data, args.latency, args.build, store)
    print(f"One by one: {t_seq:8.1f}s  winner quality {quality(best_s):.3f}")

    speedup = t_seq / t_tunely
    runs = res.runs()
    samples_tunely = sum(r["chunks_done"] for r in runs) * (len(data) / args.chunks)
    report = {
        "mode": "simulated", "configs": len(configs), "samples": len(data), "latency_s": args.latency,
        "build_s": args.build, "concurrency": args.concurrency, "chunks": args.chunks,
        "seconds_one_by_one": round(t_seq, 2), "seconds_tunely": round(t_tunely, 2),
        "speedup": round(speedup, 2),
        "configs_per_hour_one_by_one": round(len(configs) / t_seq * 3600, 1),
        "configs_per_hour_tunely": round(len(configs) / t_tunely * 3600, 1),
        "winner_quality_tunely": round(quality(best_t), 4), "winner_quality_one_by_one": round(quality(best_s), 4),
        "true_best_quality": round(true_best, 4),
        "sample_evaluations_tunely": int(samples_tunely), "sample_evaluations_one_by_one": len(configs) * len(data),
        "stopped_early": sum(1 for r in runs if r["status"] == "stopped"),
    }
    print(json.dumps(report, indent=2))
    print(f"\n=> Tunely compared {len(configs)} configs {speedup:.1f}x faster "
          f"({'meets' if speedup >= 10 else 'below'} the >=10x target)")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 0


def rag_mode(args, store: Store) -> int:
    """Real retrieval pipeline (BM25 / hashing embeddings, mock generator) on the offline toy dataset."""
    from tunely.rag import RagWorker, toy_dataset

    ds = toy_dataset()
    configs = list(GridSearch({
        "chunker": [{"method": m, "chunk_size": s, "chunk_overlap": 0} for m in ("recursive", "fixed")
                    for s in (150, 300, 600)],
        "retriever": ["bm25", "dense", "hybrid"], "embedding": "hash", "top_k": [2, 4, 8],
        "generator": {"model": "mock/extractive"},
    }))[: args.configs]
    t0 = time.perf_counter()
    Experiment("rag-tunely", tracking=None, store=store, verbose=False).run_evals(
        configs, ds, num_chunks=args.chunks, concurrency=args.concurrency,
        automation=AutoPilot([Goal("ndcg@10")], explore=False))
    t_tunely = time.perf_counter() - t0
    t0 = time.perf_counter()
    for cfg in configs:
        Experiment("rag-seq", tracking=None, store=store, verbose=False).run(
            cfg, worker=RagWorker(ds, llm_concurrency=1), data=ds.queries, num_chunks=1, concurrency=1)
    t_seq = time.perf_counter() - t0
    print(json.dumps({"mode": "rag", "configs": len(configs), "seconds_tunely": round(t_tunely, 2),
                      "seconds_one_by_one": round(t_seq, 2), "speedup": round(t_seq / t_tunely, 2)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
