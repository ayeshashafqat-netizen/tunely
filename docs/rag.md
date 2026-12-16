# RAG experiments

```python
results = Experiment("name").run_evals(configs, dataset, num_chunks=8, concurrency=4, llm_concurrency=8,
                                       budget=..., automation=..., background=False)
```

`dataset` is a `RagDataset`: a corpus, queries with graded relevant documents, and optional reference
answers. Loaders: `load_beir("fiqa" | "scifact" | "nfcorpus", max_queries=..., max_docs=...)` and
`toy_dataset()` (offline).

## Config keys

| Key | Values |
|---|---|
| `chunker` | `{"method": "recursive" / "fixed" / "sentence" / "none", "chunk_size": chars, "chunk_overlap": chars}` |
| `retriever` | `"bm25"`, `"dense"`, `"hybrid"` |
| `embedding` | a sentence-transformers model name, or `"hash"` (offline) |
| `fusion` | `{"method": "rrf" / "weighted", "dense_weight": 0.5}` for hybrid |
| `top_k` | passages given to the generator |
| `reranker` | `None`, a cross-encoder name, `{"model": ..., "candidates": 20}`, or `"overlap"` (offline) |
| `generator` | `{"model": <LiteLLM model>, "prompt": ..., "max_tokens": ..., "temperature": ..., "pricing": {"input": $/1M, "output": $/1M}}` |
| `judge` | `{"model": ..., "max_tokens": ..., "pricing": ...}`, which grades answers against the reference (yes/no) |

`prompt` is `"default"`, `"concise"`, `"cite"`, a template string with `{context}` and `{question}`, or
`{"system": ..., "user": ...}`.

Reasoning models spend part of `max_tokens` on thinking, so give them 1–2K. Current Claude models reject
non-default `temperature`, so leave it out for them. For models LiteLLM has no price for, add `pricing`;
otherwise they are refused under a spend limit.

## Metrics

- `ndcg@10`, `recall@5`, `recall@10`, `mrr@10`: the document ranking against the answer key.
- `context_recall`: the share of answer-key documents inside the passages the generator sees.
- `context_chars`, `latency_s`: reported for every config.
- With a generator, `answer_f1`: token F1 against the reference answer.
- With a judge, `judge_correct`: 0/1.

Add your own with `RagWorker(dataset, metric_fn=lambda query, passages, answer, config, retrieved_docs: {...})`.

## Shared work

These stages are built once per experiment: `chunking` (per chunker), `bm25_index` (per chunker),
`embedding_model` (per name), `dense_index` (per chunker × embedding), `query_embeddings` (per embedding)
and `reranker_model` (per name).
