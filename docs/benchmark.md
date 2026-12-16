# Benchmark: Tunely vs. one by one

```bash
python benchmarks/speed.py --configs 60 --samples 200      # simulated API latency
python benchmarks/speed.py --mode rag                      # real retrieval pipeline, offline toy data
```

**What it measures.** The wall-clock time to evaluate N configs and pick a winner. The baseline is the
usual workflow: one config at a time, a fresh index build for each, one request at a time, over the whole
eval set. Tunely runs the same configs side by side with shared work, parallel requests and agent pruning.
The report also gives the true quality of each approach's winner, so you can check that the speed didn't
come from picking a worse config.

**Example run** (Windows laptop, simulated: 40 configs, 160 samples, 10 ms per call, 0.5 s index build,
concurrency 16, 8 chunks):

| | One by one | Tunely |
|---|---|---|
| Wall time | 91.2 s | 4.4 s (**20.8×**) |
| Sample evaluations | 6,400 | 4,940 (30 of 40 configs stopped early) |
| Winner's true quality (best possible 0.560) | 0.490 | 0.544 |

**What it does not measure.** Fine-tuning throughput: GPU turn-taking mostly buys earlier comparisons,
not raw speed. Real API rate limits, which cap how far parallel requests help. Run it against your own
provider and models before quoting a number.
