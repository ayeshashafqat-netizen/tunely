import threading
import time

import pytest

from tunely import AutoPilot, Budget, ChunkResult, ConfigSet, Experiment, Goal, GridSearch, Worker
from tunely.simulated import SimulatedWorker


def exp_(store, name="t"):
    return Experiment(name, tracking=None, store=store, verbose=False)


class RecordingWorker(Worker):
    max_parallel = 1

    def __init__(self):
        self.order = []
        self.lock = threading.Lock()

    def run_chunk(self, ctx):
        with self.lock:
            self.order.append((ctx.run_id, ctx.position))
        return ChunkResult({"score": [ctx.config["x"] / 10] * len(ctx.chunk.data)}, len(ctx.chunk.data))


def test_every_config_runs_chunk_k_before_chunk_k_plus_1(store):
    w = RecordingWorker()
    res = exp_(store).run(GridSearch({"x": [1, 2, 3, 4]}), worker=w, data=range(40), num_chunks=5)
    assert res.status == "completed"
    positions = [p for _, p in w.order]
    assert positions == sorted(positions)
    assert len(w.order) == 20
    assert all(r["status"] == "completed" and r["chunks_done"] == 5 for r in res.runs())
    assert res.best(["score"])["run_id"] == max(r["id"] for r in res.runs())


def test_epochs_cycle_data(store):
    w = RecordingWorker()
    res = exp_(store).run({"x": 1}, worker=w, data=range(10), num_chunks=2, epochs=3)
    assert res.runs()[0]["chunks_done"] == 6


def test_ic_ops_from_code_take_effect_within_seconds(store):
    e = exp_(store)
    w = SimulatedWorker(seconds_per_sample=0.01, max_parallel=2)
    handle = e.run(GridSearch({"x": [1, 2, 3]}), worker=w, data=range(300), num_chunks=10, background=True)
    time.sleep(0.3)
    t0 = time.monotonic()
    op = e.stop(1)
    assert op["status"] == "applied" and time.monotonic() - t0 < 2.0
    assert store.get_run(1)["status"] == "stopped"
    done_at_stop = store.get_run(1)["chunks_done"]
    op = e.clone(2, {"x": 9}, warm_start=True)
    assert op["status"] == "applied" and op["result_run_id"]
    child = store.get_run(op["result_run_id"])
    assert child["parent_id"] == 2 and child["config"]["x"] == 9
    assert e.clone(2, {"x": 9})["status"] == "rejected"  # identical config
    time.sleep(0.3)
    assert store.get_run(1)["chunks_done"] == done_at_stop  # stopped runs get no more chunks
    assert e.resume(1)["status"] == "applied"
    res = handle.wait(timeout=60)
    assert res.status == "completed"
    assert all(r["chunks_done"] == 10 for r in res.runs())
    actions = [a["action"] for a in res.audit_log()]
    assert {"stop", "clone", "resume"} <= set(actions)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_spend_limit_is_never_exceeded(store, seed):
    limit = 0.05
    w = SimulatedWorker(seconds_per_sample=0, cost_per_sample=lambda c: 0.0007 * c["x"], max_parallel=8, seed=seed)
    res = exp_(store, f"b{seed}").run(GridSearch({"x": [1, 2, 3, 4, 5]}), worker=w, data=range(200),
                                      num_chunks=4, budget=Budget(max_cost_usd=limit))
    exp = res.experiment
    assert exp["spent_usd"] <= limit + 1e-12
    assert exp["status"] == "budget_exhausted"
    assert sum(r["cost_usd"] for r in res.runs()) <= limit + 1e-9


def test_time_limit_is_never_exceeded(store):
    w = SimulatedWorker(seconds_per_sample=0.02, max_parallel=2)
    t0 = time.monotonic()
    res = exp_(store).run(GridSearch({"x": [1, 2, 3, 4]}), worker=w, data=range(400), num_chunks=4,
                          budget=Budget(max_minutes=1.5 / 60))
    wall = time.monotonic() - t0
    assert res.status == "budget_exhausted"
    assert res.experiment["elapsed_s"] <= 1.5 + 0.1
    assert wall < 4


def test_compute_spend_reserved_before_each_chunk(store):
    w = SimulatedWorker(seconds_per_sample=0.005, max_parallel=1)
    res = exp_(store).run(GridSearch({"x": [1, 2, 3]}), worker=w, data=range(60), num_chunks=6,
                          budget=Budget(max_cost_usd=0.0005, compute_usd_per_hour=2.0))
    assert res.experiment["spent_usd"] <= 0.0005 + 1e-12


def test_agent_stops_losers_explores_and_logs_reasons(store):
    quality = lambda c: {1: 0.2, 2: 0.4, 3: 0.6, 4: 0.85}[c["x"]]  # noqa: E731
    w = SimulatedWorker(quality=quality, seconds_per_sample=0, max_parallel=4)
    agent = AutoPilot([Goal("accuracy", "max"), Goal("latency_ms", "min")], min_chunks=2, max_new_runs=3)
    # start from a 4x2 grid, but let the agent explore y over 0..9
    configs = ConfigSet(GridSearch({"x": [1, 2, 3, 4], "y": [0, 1]}), spaces=[{"x": [1, 2, 3, 4],
                                                                               "y": list(range(10))}])
    res = exp_(store).run(configs, worker=w, data=range(800), num_chunks=8, automation=agent)
    log = res.audit_log()
    agent_entries = [a for a in log if a["actor"] == "agent"]
    assert agent_entries, "agent made no decisions"
    assert all(a["reason"].strip() for a in log)
    stopped = {a["run_id"] for a in agent_entries if a["action"] == "stop"}
    originals = {r["id"]: r["config"] for r in res.runs() if r["origin"] == "user"}
    assert {rid for rid, c in originals.items() if c["x"] < 4} <= stopped
    assert all(a["details"].get("leader_id") != a["run_id"] for a in agent_entries if a["action"] == "stop")
    assert any(a["action"] == "clone" for a in agent_entries)
    assert res.best()["config"]["x"] == 4
    # every agent op went through the IC Ops queue and was applied
    ops = store.list_ops(res.experiment_id)
    assert all(o["status"] in ("applied", "rejected") for o in ops)


def test_agent_target_finishes_early(store):
    w = SimulatedWorker(quality=lambda c: 0.95 if c["x"] == 1 else 0.3, seconds_per_sample=0)
    agent = AutoPilot([Goal("accuracy", "max", target=0.8)], min_chunks=2, explore=False)
    res = exp_(store).run(GridSearch({"x": [1, 2]}), worker=w, data=range(2000), num_chunks=10, automation=agent)
    assert res.status == "stopped"
    assert any(a["action"] == "stop_experiment" for a in res.audit_log())


def test_shared_work_done_once(store):
    w = SimulatedWorker(seconds_per_sample=0, shared_stage_seconds=0.05, max_parallel=8)
    configs = GridSearch({"chunk_size": [128, 256, 512], "top_k": [1, 3, 5, 8], "prompt": ["a", "b", "c"]})
    res = exp_(store).run(configs, worker=w, data=range(40), num_chunks=4)
    sw = res.shared_work()
    assert len(sw) == 3
    assert all(row["builds"] == 1 for row in sw)
    assert sum(row["hits"] for row in sw) == 36 * 4 - 3


def test_failing_run_does_not_stop_others(store):
    class Flaky(Worker):
        def run_chunk(self, ctx):
            if ctx.config["x"] == 2 and ctx.position == 1:
                raise RuntimeError("boom")
            return ChunkResult({"m": [1.0]}, 1)

    res = exp_(store).run(GridSearch({"x": [1, 2, 3]}), worker=Flaky(), data=range(4), num_chunks=4)
    statuses = {r["config"]["x"]: r["status"] for r in res.runs()}
    assert statuses == {1: "completed", 2: "failed", 3: "completed"}
    assert any(a["action"] == "fail" and "boom" in a["reason"] for a in res.audit_log())
