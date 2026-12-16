# Concepts

**Config.** A config is a plain dict that fully describes one pipeline or training run. `GridSearch` and
`RandomSearch` expand a *space* into configs. Inside a space, lists mean "choose one of these",
`LogUniform`, `Uniform` and `IntUniform` are ranges for random search, and `Fixed([...])` keeps a literal
list. Config sets combine with `+`.

**Run.** A run is one config being executed. Its status is `active`, `stopped`, `completed`, `failed` or
deleted. Clones remember their parent and whether they were warm-started.

**Chunks.** The dataset (questions for RAG, training rows for fine-tuning) is shuffled once and split into
`num_chunks` near-equal chunks. Every run sees the chunks in the same order. The scheduler always picks the
run with the fewest chunks done, so all runs move forward together: chunk 1 for everyone, then chunk 2.
With `epochs > 1` the chunks repeat.

**Running estimates.** Workers return per-sample metric values. After each chunk Tunely updates the mean
and a 95% range for every metric: Wilson intervals for 0/1 metrics and normal intervals otherwise. Because
evals use a fixed dataset, a finite-population correction narrows the range to zero once a run has seen
every question. `cost_per_sample` (USD) and `seconds_per_sample` are always available as objectives.

**Shared work.** Workers request expensive artefacts through `ctx.cache.get_or_build(stage, key, build)`.
The key is the part of the config the artefact depends on, so all configs with the same chunker share one
chunk set and one BM25 index. Concurrent requests for the same key wait for the first build instead of
starting their own.

**Budget.** `Budget(max_cost_usd, max_minutes, compute_usd_per_hour)` sets hard limits. Spend is reserved
before every paid action, and chunks only start if they fit in the time left. When a limit stops the
experiment, its status becomes `budget_exhausted`.

**State.** Everything goes to SQLite (`~/.tunely/tunely.db`): experiments, runs, chunk results, the IC Ops
queue, the audit log and shared-work stats. The engine (in your notebook) writes to it, the dashboard
reads it, and IC Ops commands from the dashboard are queued there.
