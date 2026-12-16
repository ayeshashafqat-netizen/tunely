import pytest

from tunely import AutoPilot, Budget, Experiment, Goal, GridSearch
from tunely.rag import split_documents, toy_dataset
from tunely.rag.data import Document
from tunely.rag.retrieval import BM25Index, fuse
from tunely.rag.scoring import ndcg_at, recall_at, token_f1


def test_chunkers():
    doc = Document("a", "First sentence here. Second one is longer than the first. Third. " * 20)
    for method in ("recursive", "fixed", "sentence"):
        ps = split_documents([doc], {"method": method, "chunk_size": 200, "chunk_overlap": 20})
        assert len(ps) > 3 and all(len(p.text) <= 220 for p in ps) and all(p.doc_id == "a" for p in ps)
    with pytest.raises(ValueError):
        split_documents([doc], {"chunk_size": 10, "chunk_overlap": 10})


def test_bm25_and_fusion():
    idx = BM25Index(["the cat sat on the mat", "dogs chase cats", "stock market index funds"])
    assert idx.search("index funds", 1)[0][0] == 2
    fused = fuse([[(0, 3.0), (1, 1.0)], [(1, 0.9), (2, 0.5)]])
    assert fused[0][0] == 1


def test_scoring():
    rel = {"d1": 1.0, "d2": 1.0}
    assert recall_at(["d1", "x", "d2"], rel, 2) == 0.5
    assert ndcg_at(["d1", "d2"], rel, 10) == pytest.approx(1.0)
    assert token_f1("The cat sat", "cat sat down") == pytest.approx(0.8)


CONFIGS = GridSearch({
    "chunker": [{"method": "recursive", "chunk_size": 200, "chunk_overlap": 20},
                {"method": "fixed", "chunk_size": 400, "chunk_overlap": 0}],
    "retriever": ["bm25", "dense", "hybrid"],
    "embedding": "hash",
    "top_k": [2, 4],
    "reranker": [None, "overlap"],
    "generator": {"model": "mock/extractive", "max_tokens": 64},
    "judge": {"model": "mock/judge"},
})


def test_run_evals_end_to_end_with_shared_work(store):
    ds = toy_dataset()
    exp = Experiment("rag", tracking=None, store=store, verbose=False)
    res = exp.run_evals(CONFIGS, ds, num_chunks=3, concurrency=4,
                        automation=AutoPilot([Goal("ndcg@10"), Goal("context_chars", "min")], explore=False))
    assert res.status == "completed"
    assert len(CONFIGS) == 24
    metrics = res.metrics()
    for m in ("ndcg@10", "recall@5", "mrr@10", "context_recall", "answer_f1", "judge_correct", "latency_s"):
        assert m in metrics
    best = res.best()
    assert best["ndcg@10"] > 0.5
    # shared work: 2 chunkings, 2 BM25 indexes, 1 embedding model, 2 dense indexes, 1 query embedding set,
    # 1 reranker — each built exactly once
    sw = res.shared_work()
    builds = {}
    for row in sw:
        builds[row["stage"]] = builds.get(row["stage"], 0) + row["builds"]
        assert row["builds"] == 1
    assert builds == {"chunking": 2, "bm25_index": 2, "embedding_model": 1, "dense_index": 2,
                      "query_embeddings": 1, "reranker_model": 1}


def test_llm_spend_limit_enforced(store):
    ds = toy_dataset()
    priced = GridSearch({"retriever": "bm25", "top_k": [2, 3, 4, 5],
                         "generator": {"model": "mock/extractive", "max_tokens": 64,
                                       "pricing": {"input": 50.0, "output": 150.0}}})
    exp = Experiment("rag-budget", tracking=None, store=store, verbose=False)
    res = exp.run_evals(priced, ds, num_chunks=3, budget=Budget(max_cost_usd=0.2))
    assert res.experiment["spent_usd"] <= 0.2
    assert res.status == "budget_exhausted"


def test_unknown_model_price_is_refused_under_a_limit(store):
    ds = toy_dataset(n_topics=6)
    cfg = {"retriever": "bm25", "generator": {"model": "someone/unknown-model-xyz"}}
    res = Experiment("x", tracking=None, store=store, verbose=False).run_evals(
        cfg, ds, num_chunks=1, budget=Budget(max_cost_usd=1.0))
    run = res.runs()[0]
    assert run["status"] == "failed" and "pricing" in run["error"]
