"""RagWorker: evaluates one RAG config on one chunk of questions.

Config keys (all optional except where noted):

    {
      "chunker":   {"method": "recursive", "chunk_size": 512, "chunk_overlap": 64},
      "retriever": "bm25" | "dense" | "hybrid",
      "embedding": "sentence-transformers/all-MiniLM-L6-v2" | "hash",   # dense / hybrid
      "fusion":    {"method": "rrf" | "weighted", "dense_weight": 0.5},  # hybrid
      "top_k":     5,                                    # passages given to the generator
      "reranker":  None | "cross-encoder/ms-marco-MiniLM-L-6-v2" | {"model": ..., "candidates": 20},
      "generator": None | {"model": "anthropic/claude-opus-5-5", "prompt": "default", "max_tokens": 1024,
                           "temperature": None, "pricing": {"input": 4.0, "output": 20.0}},
      "judge":     None | {"model": "gpt-4o-mini", "pricing": {...}},
    }

Shared work: chunking runs once per chunker setting, a BM25 index once per chunker setting, an
embedding model loads once per name, a dense index is built once per (chunker, embedding), query
embeddings once per embedding model, and a cross-encoder loads once per name — no matter how many
configs use them.

Metrics per question: ``ndcg@10``, ``recall@5``, ``recall@10``, ``mrr@10`` (document ranking against
the answer key), ``context_recall`` (answer-key documents inside the ``top_k`` passages the generator
sees), ``context_chars``, ``latency_s``; with a generator, ``answer_f1`` against the reference answer;
with a judge, ``judge_correct`` (0/1). Add your own with ``metric_fn``.

Local open models (``"model": "local/<hugging face id>"``, see ``tunely.rag.local``) answer a whole
chunk of questions in one batch; API models are called per question in parallel threads.

Custom hooks:

* ``prompt_fn(question, passages, config) -> messages`` builds the generator's chat messages
  (default: the config's ``prompt`` template).
* ``metric_fn(query, passages, answer, config, retrieved_docs) -> {name: number}`` adds scores,
  one number per score for each question.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from ..worker import ChunkResult, TaskContext, Worker
from .chunking import split_documents
from .data import Query, RagDataset
from .llm import LLMClient
from .local import is_local, load_key, load_local
from .retrieval import BM25Index, DenseIndex, embed, fuse, load_embedder, load_reranker
from .scoring import JUDGE_PROMPT, build_messages, mrr_at, ndcg_at, recall_at, token_f1

DEFAULT_EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"

MetricFn = Callable[..., dict]
PromptFn = Callable[[str, list, dict], list]


class RagWorker(Worker):
    name = "rag"
    max_parallel = 4

    def __init__(self, dataset: RagDataset, llm_concurrency: int = 8, metric_fn: MetricFn | None = None,
                 retrieve_depth: int = 50, eval_ks: tuple[int, ...] = (5, 10), llm: LLMClient | None = None,
                 prompt_fn: PromptFn | None = None):
        self.dataset = dataset
        self.llm_concurrency = llm_concurrency
        self.metric_fn = metric_fn
        self.prompt_fn = prompt_fn
        self.retrieve_depth = retrieve_depth
        self.eval_ks = eval_ks
        self.llm = llm or LLMClient()
        self._pool: ThreadPoolExecutor | None = None

    def setup(self, experiment_id, cache):
        self._pool = ThreadPoolExecutor(max_workers=self.llm_concurrency, thread_name_prefix="tunely-rag")

    def teardown(self):
        if self._pool:
            self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ shared work

    def _resources(self, cfg: dict, cache) -> dict:
        chunker = cfg.get("chunker") or {"method": "recursive", "chunk_size": 512, "chunk_overlap": 64}
        ck = {"chunker": chunker}
        passages = cache.get_or_build("chunking", ck, lambda: split_documents(self.dataset.corpus, chunker),
                                      description=f"split {len(self.dataset.corpus)} docs with {chunker}")
        retr = cfg.get("retriever", "bm25")
        if retr not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"unknown retriever {retr!r}")
        out: dict = {"passages": passages, "retriever": retr}
        if retr in ("bm25", "hybrid"):
            out["bm25"] = cache.get_or_build("bm25_index", ck, lambda: BM25Index([p.text for p in passages]),
                                             description=f"BM25 over {len(passages)} passages, {chunker}")
        if retr in ("dense", "hybrid"):
            name = cfg.get("embedding", DEFAULT_EMBEDDING)
            model = cache.get_or_build("embedding_model", name, lambda: load_embedder(name),
                                       description=f"load {name}")
            out["dense"] = cache.get_or_build(
                "dense_index", {**ck, "embedding": name},
                lambda: DenseIndex(embed(model, [p.text for p in passages])),
                description=f"embed {len(passages)} passages with {name}, {chunker}")
            qs = self.dataset.queries
            out["qvecs"] = cache.get_or_build(
                "query_embeddings", {"embedding": name},
                lambda: dict(zip([q.id for q in qs], embed(model, [q.text for q in qs]))),
                description=f"embed {len(qs)} questions with {name}")
        rr = cfg.get("reranker")
        if rr:
            rr = {"model": rr} if isinstance(rr, str) else dict(rr)
            out["rerank"] = cache.get_or_build("reranker_model", rr["model"], lambda: load_reranker(rr["model"]),
                                               description=f"load {rr['model']}")
            out["candidates"] = int(rr.get("candidates", 20))
        for role in ("generator", "judge"):
            spec = cfg.get(role)
            if spec and is_local(spec.get("model")):
                key = load_key(spec)
                out[f"local_{role}"] = cache.get_or_build(
                    "generator_model", key, lambda key=key: load_local(key),
                    description=f"load {spec['model']} ({spec.get('backend', 'auto')} backend)")
        return out

    # ------------------------------------------------------------------ one question

    def _retrieve(self, res: dict, cfg: dict, q: Query) -> list[int]:
        depth = max(self.retrieve_depth, res.get("candidates", 0), int(cfg.get("top_k", 5)), max(self.eval_ks))
        lists = []
        if "bm25" in res:
            lists.append(res["bm25"].search(q.text, depth))
        if "dense" in res:
            lists.append(res["dense"].search_vec(res["qvecs"][q.id], depth))
        if len(lists) == 1:
            ranked = lists[0]
        else:
            fusion = cfg.get("fusion") or {}
            w = float(fusion.get("dense_weight", 0.5))
            ranked = fuse(lists, method=fusion.get("method", "rrf"), weights=[1 - w, w])
        ids = [i for i, _ in ranked]
        if "rerank" in res:
            cand = ids[: res["candidates"]]
            scores = res["rerank"](q.text, [res["passages"][i].text for i in cand])
            reranked = [i for _, i in sorted(zip(scores, cand), key=lambda x: -x[0])]
            ids = reranked + ids[res["candidates"]:]
        return ids

    def _messages(self, gen: dict, q: Query, context: list[str], cfg: dict) -> list[dict]:
        if self.prompt_fn:
            return self.prompt_fn(q.text, context, cfg)
        return build_messages(gen.get("prompt"), q.text, context)

    def _prepare(self, ctx: TaskContext, res: dict, q: Query) -> dict:
        """Retrieval and retrieval metrics for one question."""
        ctx.check()
        cfg = ctx.config
        t0 = time.perf_counter()
        pids = self._retrieve(res, cfg, q)
        passages = res["passages"]
        docs: list[str] = []
        for i in pids:
            d = passages[i].doc_id
            if d not in docs:
                docs.append(d)
        top_k = int(cfg.get("top_k", 5))
        context = [passages[i].text for i in pids[:top_k]]
        context_docs = {passages[i].doc_id for i in pids[:top_k]}
        m: dict[str, float] = {}
        for k in self.eval_ks:
            m[f"recall@{k}"] = recall_at(docs, q.relevant, k)
        m["ndcg@10"] = ndcg_at(docs, q.relevant, 10)
        m["mrr@10"] = mrr_at(docs, q.relevant, 10)
        m["context_recall"] = (len(context_docs & set(q.relevant)) / len(q.relevant)) if q.relevant else 0.0
        m["context_chars"] = float(sum(len(c) for c in context))
        return {"q": q, "m": m, "docs": docs, "context": context, "answer": None, "verdict": None,
                "seconds": time.perf_counter() - t0}

    def _api_generate(self, ctx: TaskContext, item: dict) -> None:
        gen = ctx.config["generator"]
        ctx.check()
        t0 = time.perf_counter()
        r = self.llm.complete(ctx.budget, gen["model"], self._messages(gen, item["q"], item["context"], ctx.config),
                              max_tokens=int(gen.get("max_tokens", 1024)),
                              temperature=gen.get("temperature"), pricing=gen.get("pricing"))
        item["answer"] = r.text
        item["seconds"] += time.perf_counter() - t0

    def _judge_messages(self, item: dict) -> list[dict]:
        q = item["q"]
        return [{"role": "user", "content": JUDGE_PROMPT.format(question=q.text, reference=q.answer,
                                                                answer=item["answer"])}]

    def _api_judge(self, ctx: TaskContext, item: dict) -> None:
        judge = ctx.config["judge"]
        ctx.check()
        t0 = time.perf_counter()
        j = self.llm.complete(ctx.budget, judge["model"], self._judge_messages(item),
                              max_tokens=int(judge.get("max_tokens", 1024)), temperature=judge.get("temperature"),
                              pricing=judge.get("pricing"))
        item["verdict"] = j.text
        item["seconds"] += time.perf_counter() - t0

    def _finish(self, ctx: TaskContext, item: dict) -> dict[str, float]:
        cfg, q, m, answer = ctx.config, item["q"], item["m"], item["answer"]
        if answer is not None and q.answer:
            m["answer_f1"] = token_f1(answer, q.answer)
        if item["verdict"] is not None:
            verdict = item["verdict"].strip().lower().split()
            m["judge_correct"] = 1.0 if verdict and verdict[-1].strip(".!*'\"") == "yes" or (
                verdict and verdict[0].strip(".!*'\"") == "yes") else 0.0
        m["latency_s"] = item["seconds"]
        if self.metric_fn:
            extra = self.metric_fn(query=q, passages=item["context"], answer=answer, config=cfg,
                                   retrieved_docs=item["docs"])
            for k, v in (extra or {}).items():
                try:
                    m[k] = float(v)
                except (TypeError, ValueError) as exc:
                    raise TypeError(f"metric_fn must return one number per score for each question; "
                                    f"{k!r} was {type(v).__name__}") from exc
        return m

    def _one(self, ctx: TaskContext, res: dict, q: Query) -> dict[str, float]:
        """Whole pipeline for one question, with API models."""
        item = self._prepare(ctx, res, q)
        cfg = ctx.config
        if cfg.get("generator"):
            self._api_generate(ctx, item)
            if cfg.get("judge") and q.answer:
                self._api_judge(ctx, item)
        return self._finish(ctx, item)

    def _local_batch(self, ctx: TaskContext, model, spec: dict, items: list[dict], convs: list[list[dict]],
                     key: str) -> None:
        """One batched call to a local model; its time is shared out across the questions."""
        ctx.check()
        t0 = time.perf_counter()
        outs = model.generate(convs, max_tokens=int(spec.get("max_tokens", 256)),
                              temperature=spec.get("temperature"), top_p=spec.get("top_p"), seed=spec.get("seed"))
        share = (time.perf_counter() - t0) / max(1, len(items))
        for item, (text, _, _) in zip(items, outs):
            item[key] = text
            item["seconds"] += share

    def _gather(self, futures) -> list:
        out = []
        try:
            for f in futures:
                out.append(f.result())
        except BaseException:
            for f in futures:
                f.cancel()
            raise
        return out

    def run_chunk(self, ctx: TaskContext) -> ChunkResult:
        res = self._resources(ctx.config, ctx.cache)
        pool = self._pool or ThreadPoolExecutor(max_workers=self.llm_concurrency)
        cfg = ctx.config
        questions = list(ctx.chunk.data)
        if "local_generator" not in res and "local_judge" not in res:
            rows = self._gather([pool.submit(self._one, ctx, res, q) for q in questions])
        else:
            items = self._gather([pool.submit(self._prepare, ctx, res, q) for q in questions])
            gen = cfg.get("generator")
            if gen:
                if "local_generator" in res:
                    convs = [self._messages(gen, it["q"], it["context"], cfg) for it in items]
                    self._local_batch(ctx, res["local_generator"], gen, items, convs, "answer")
                else:
                    self._gather([pool.submit(self._api_generate, ctx, it) for it in items])
                judged = [it for it in items if cfg.get("judge") and it["q"].answer]
                if judged:
                    if "local_judge" in res:
                        convs = [self._judge_messages(it) for it in judged]
                        self._local_batch(ctx, res["local_judge"], cfg["judge"], judged, convs, "verdict")
                    else:
                        self._gather([pool.submit(self._api_judge, ctx, it) for it in judged])
            rows = [self._finish(ctx, it) for it in items]
        values: dict[str, list[float]] = {}
        for row in rows:
            for k, v in row.items():
                values.setdefault(k, []).append(v)
        return ChunkResult(values=values, samples=len(rows))
