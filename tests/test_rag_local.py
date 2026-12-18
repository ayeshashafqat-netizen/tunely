"""Local generators, prompt_fn and metric_fn, with a stand-in model (no downloads)."""
import pytest

from tunely import Experiment, GridSearch
from tunely.rag import RagDataset, toy_dataset
from tunely.rag import local as local_mod
from tunely.rag import worker as worker_mod


class FakeModel:
    loads = 0

    def __init__(self, spec):
        FakeModel.loads += 1
        self.calls = []

    def generate(self, convs, max_tokens=256, temperature=None, top_p=None, seed=None):
        self.calls.append(len(convs))
        out = []
        for c in convs:
            text = c[-1]["content"]
            out.append(("yes" if "Reference answer" in text or "reference" in text.lower() else "an answer", 5, 2))
        return out


@pytest.fixture
def fake_local(monkeypatch):
    FakeModel.loads = 0
    monkeypatch.setattr(worker_mod, "load_local", FakeModel)
    return FakeModel


def small():
    ds = toy_dataset()
    return RagDataset(ds.name, ds.corpus, ds.queries[:6])


def test_local_generator_and_judge_share_one_model_and_cost_nothing(fake_local, tmp_path, monkeypatch):
    monkeypatch.setenv("TUNELY_HOME", str(tmp_path))
    spec = {"model": "local/some/model", "max_tokens": 16}
    configs = GridSearch({"retriever": ["bm25", "dense"], "embedding": "hash", "top_k": 2,
                          "generator": spec, "judge": spec})
    res = Experiment("local", tracking=None, verbose=False).run_evals(configs, small(), num_chunks=2)
    assert fake_local.loads == 1                      # loaded once for both configs and both roles
    assert {"answer_f1", "judge_correct"} <= set(res.metrics())
    assert all(r["cost_usd"] == 0 for r in res.runs())
    stages = {w["stage"]: w for w in res.shared_work()}
    assert stages["generator_model"]["builds"] == 1


def test_prompt_fn_and_metric_fn_through_run_evals(fake_local, tmp_path, monkeypatch):
    monkeypatch.setenv("TUNELY_HOME", str(tmp_path))
    seen = []

    def prompt_fn(question, passages, config):
        seen.append(question)
        return [{"role": "user", "content": f"Q: {question}\n" + "\n".join(passages)}]

    def metric_fn(query, passages, answer, config, retrieved_docs):
        return {"answer_words": len(answer.split())}

    configs = GridSearch({"retriever": "bm25", "top_k": 2, "generator": {"model": "local/x"}})
    res = Experiment("hooks", tracking=None, verbose=False).run_evals(
        configs, small(), num_chunks=1, prompt_fn=prompt_fn, metric_fn=metric_fn)
    assert len(seen) == 6
    assert res.best()["answer_words"] == 2.0


def test_metric_fn_must_return_numbers(fake_local, tmp_path, monkeypatch):
    monkeypatch.setenv("TUNELY_HOME", str(tmp_path))
    configs = GridSearch({"retriever": "bm25", "top_k": 2})
    res = Experiment("bad", tracking=None, verbose=False).run_evals(
        configs, small(), num_chunks=1, metric_fn=lambda **kw: {"x": [1, 2]})
    run = res.runs()[0]
    assert run["status"] == "failed" and "one number per score" in run["error"]


def test_run_evals_rejects_worker_with_a_clear_message():
    with pytest.raises(TypeError, match="metric_fn"):
        Experiment("w", tracking=None, verbose=False).run_evals(GridSearch({"top_k": 1}), small(), worker=object())


def test_backend_choice(monkeypatch):
    monkeypatch.setattr(local_mod, "_has_gpu", lambda: False)
    assert local_mod.pick_backend("auto") == "transformers"
    assert local_mod.pick_backend("vllm") == "vllm"
    with pytest.raises(ValueError):
        local_mod.pick_backend("tpu")
    assert local_mod.is_local("local/Qwen/Qwen2.5-0.5B-Instruct")
    assert local_mod.model_id("local/Qwen/Qwen2.5-0.5B-Instruct") == "Qwen/Qwen2.5-0.5B-Instruct"
    assert local_mod.load_key({"model": "local/m", "max_tokens": 5, "dtype": "half"}) == {"model": "local/m", "dtype": "half"}


def test_run_fit_passes_worker_options(monkeypatch, store):
    import tunely.fit as fit_mod
    from tunely import Experiment

    seen = {}

    class Fake:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(fit_mod, "FitWorker", Fake)
    exp = Experiment("fit-opts", tracking=None, store=store, verbose=False)
    monkeypatch.setattr(exp, "run", lambda *a, **k: k["worker"])
    exp.run_fit({"trainer": "sft"}, [{"x": 1}], num_gpus=1,
                worker_options={"max_models_on_gpu": 2, "offload_optimizer": True})
    assert seen["max_models_on_gpu"] == 2 and seen["offload_optimizer"] is True
    with pytest.raises(TypeError, match="worker_options"):
        exp.run_fit({"trainer": "sft"}, [{"x": 1}], worker=object())
