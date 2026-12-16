import time

from fastapi.testclient import TestClient

from tunely import AutoPilot, Experiment, Goal, GridSearch
from tunely.server import create_app
from tunely.simulated import SimulatedWorker


def test_api_reads_state_and_steers_a_live_experiment(store):
    client = TestClient(create_app(store))
    assert client.get("/api/health").json()["ok"]

    exp = Experiment("api", tracking=None, store=store, verbose=False)
    w = SimulatedWorker(seconds_per_sample=0.01, max_parallel=2, shared_stage_seconds=0.01)
    handle = exp.run(GridSearch({"x": [1, 2, 3], "chunk_size": [128]}), worker=w, data=range(200), num_chunks=10,
                     automation=AutoPilot([Goal("accuracy")], explore=False, stop_losers=False),
                     background=True)
    time.sleep(0.5)
    exps = client.get("/api/experiments").json()
    assert exps[0]["id"] == exp.id and exps[0]["live"]

    detail = client.get(f"/api/experiments/{exp.id}").json()
    assert len(detail["runs"]) == 3 and "accuracy" in detail["metrics"]

    r = client.post(f"/api/experiments/{exp.id}/ops", json={"op": "stop", "run_id": 1})
    op_id = r.json()["op_id"]
    for _ in range(50):
        if client.get(f"/api/ops/{op_id}").json()["status"] != "pending":
            break
        time.sleep(0.05)
    assert client.get(f"/api/ops/{op_id}").json()["status"] == "applied"

    r = client.post(f"/api/experiments/{exp.id}/ops",
                    json={"op": "clone", "run_id": 2, "overrides": {"x": 7}, "warm_start": False})
    assert r.status_code == 200
    assert client.post(f"/api/experiments/{exp.id}/ops", json={"op": "stop"}).status_code == 422

    handle.wait(timeout=60)
    assert client.post(f"/api/experiments/{exp.id}/ops", json={"op": "resume", "run_id": 1}).status_code == 409

    hist = client.get(f"/api/experiments/{exp.id}/history").json()
    assert len(hist["2"]) == 10
    audit = client.get(f"/api/experiments/{exp.id}/audit").json()
    assert any(a["action"] == "stop" and a["actor"] == "user" for a in audit)
    sw = client.get(f"/api/experiments/{exp.id}/shared-work").json()
    assert sw["builds"] == 1 and sw["duplicate_builds"] == 0

    ranked = client.post(f"/api/experiments/{exp.id}/rank",
                         json={"goals": [{"metric": "latency_ms", "direction": "min"}],
                               "pareto": {"accuracy": "max", "latency_ms": "min"}}).json()
    assert len(ranked["ranking"]) == 4 and ranked["front"]
    assert client.get("/").status_code == 200
