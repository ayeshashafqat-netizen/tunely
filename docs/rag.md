# RAG experiments

```python
results = Experiment("name").run_evals(configs, dataset, num_chunks=8, concurrency=4, llm_concurrency=8,
                                       budget=..., automation=..., background=False,
                                       prompt_fn=None, metric_fn=None)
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
| `generator` | `{"model": <LiteLLM model> or "local/<Hugging Face id>", "prompt": ..., "max_tokens": ..., "temperature": ..., "pricing": {"input": $/1M, "output": $/1M}}` |
| `judge` | `{"model": ..., "max_tokens": ..., "pricing": ...}`, which grades answers against the reference (yes/no) |

`prompt` is `"default"`, `"concise"`, `"cite"`, a template string with `{context}` and `{question}`, or
`{"system": ..., "user": ...}`.

Reasoning models spend part of `max_tokens` on thinking, so give them 1–2K. Current Claude models reject
non-default `temperature`, so leave it out for them. For models LiteLLM has no price for, add `pricing`;
otherwise they are refused under a spend limit.

## Open models on your own GPU

Set the generator (or judge) model to `local/<Hugging Face model id>` to run it on this machine, with no API
key and no per-token cost:

```python
"generator": {"model": "local/Qwen/Qwen2.5-0.5B-Instruct", "max_tokens": 256, "temperature": 0.0,
              "backend": "auto", "dtype": "half", "gpu_memory_utilization": 0.5, "max_model_len": 2048}
```

- **`backend`**: `"auto"` (default) uses [vLLM](https://github.com/vllm-project/vllm) when it is installed
  and a GPU is visible, otherwise Hugging Face Transformers. Set `"vllm"` or `"transformers"` to force one.
- **`dtype`**: `"half"`, `"bfloat16"`, `"float32"` or `"auto"`. On CPU, `"auto"` means float32.
- **`gpu_memory_utilization`** and **`max_model_len`**: vLLM only. 0.5 leaves room for the embedding and
  reranker models on a 16 GB T4.

The model is loaded once per experiment and shared by every config that names the same model and load
settings (it appears as `generator_model` under shared work). Each chunk's questions go to it in one batch.
Local models cost $0 against `max_cost_usd`; `max_minutes` still applies. Install with
`pip install "tunely[rag,local]"`, plus `pip install vllm` on a GPU machine for speed.
[Tutorial 5](https://github.com/ayeshashafqat-netizen/tunely/blob/main/notebooks/05_local_model_gpu.ipynb)
runs this on a free Colab T4.

## Your own prompt

`prompt_fn(question, passages, config)` returns the chat messages the generator sees, replacing `prompt`:

```python
def prompt_fn(question, passages, config):
    context = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return [{"role": "system", "content": "Answer from the passages only. Cite them like [1]."},
            {"role": "user", "content": f"{context}\n\nQuestion: {question}"}]

exp.run_evals(configs, dataset, prompt_fn=prompt_fn)
```

## Metrics

- `ndcg@10`, `recall@5`, `recall@10`, `mrr@10`: the document ranking against the answer key.
- `context_recall`: the share of answer-key documents inside the passages the generator sees.
- `context_chars`, `latency_s`: reported for every config.
- With a generator, `answer_f1`: token F1 against the reference answer.
- With a judge, `judge_correct`: 0/1.

Add your own with `metric_fn(query, passages, answer, config, retrieved_docs) -> {name: number}`. It is
called once per question and must return one number per score; the scores get running estimates and ranges
like the built-in ones and can be used as goals.

```python
def metric_fn(query, passages, answer, config, retrieved_docs):
    return {"cites_a_passage": float("[" in answer), "answer_words": float(len(answer.split()))}

exp.run_evals(configs, dataset, metric_fn=metric_fn,
              automation=AutoPilot([Goal("ndcg@10"), Goal("cites_a_passage")]))
```

## Shared work

These stages are built once per experiment: `chunking` (per chunker), `bm25_index` (per chunker),
`embedding_model` (per name), `dense_index` (per chunker × embedding), `query_embeddings` (per embedding)
`reranker_model` (per name) and `generator_model` / `judge_model` (per local model and load settings).
