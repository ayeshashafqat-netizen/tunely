"""Generate the five Colab tutorials. Edit here, then: python notebooks/build_notebooks.py"""

from __future__ import annotations

import json
from pathlib import Path

REPO = "https://github.com/ayeshashafqat-netizen/tunely"
HERE = Path(__file__).parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook(cells: list[dict], gpu: bool) -> dict:
    meta = {"kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}, "colab": {"provenance": []}}
    if gpu:
        meta["accelerator"] = "GPU"
        meta["colab"]["gpuType"] = "T4"
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}


def badge(name: str) -> str:
    path = REPO.replace("https://github.com/", "")
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{path}/blob/main/notebooks/{name})")


PANEL_MD = md("""
## Watch and steer it live
The panel below refreshes every 2 seconds: one row per config, with its score so far and the 95% range,
spend and time against your limits. Pick a run and press **Stop**, **Resume**, **Delete**, or **Clone**
(type the changes as JSON, e.g. `{"lr": 1e-4}`, and tick *warm start* to continue from its weights).
Every press takes effect within a second and is written to the audit log.

*On your own machine you can also open the full web dashboard with `tn.dashboard()`.*
""")

PANEL = code("""
import tunely.notebook as tn
panel = tn.panel(exp)
""")

# --------------------------------------------------------------------------- RAG

rag = [
    md(f"""
# Tunely tutorial 1 — RAG on FiQA: compare 100+ pipelines at once

{badge("01_rag_fiqa.ipynb")}

We sweep chunking, retrieval (BM25 / dense / hybrid), top-k, reranking and the generator model over the
FiQA financial Q&A benchmark. Every config is scored after each chunk of questions with running estimates
and 95% ranges; the automation agent stops clear losers and explores around winners, without ever passing
the time and spend limits.

**Runtime:** CPU is enough (a GPU makes embeddings faster). **Cost:** set by `Budget(max_cost_usd=...)`.
"""),
    code(f"""
!pip install -q "tunely[rag,tracking] @ git+{REPO}"
"""),
    md("""
## API key
Add `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY`) to Colab secrets (🔑 in the sidebar). With an Anthropic key
the sweep compares Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5 as generators. Without a key the
tutorial still runs: it falls back to `mock/extractive`, a local stand-in generator, so you can try every
feature for free.
"""),
    code("""
import os
try:
    from google.colab import userdata
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        try:
            os.environ[k] = userdata.get(k)
        except Exception:
            pass
except ImportError:
    pass

# Prices in USD per 1M tokens, so spend limits can be enforced even for models LiteLLM's table lacks.
CLAUDE = {
    "anthropic/claude-opus-5-5":   {"input": 4.00, "output": 20.00},
    "anthropic/claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
    "anthropic/claude-haiku-5-5":  {"input": 0.10, "output": 0.50},
}
if os.environ.get("ANTHROPIC_API_KEY"):
    GENERATORS = [{"model": m, "pricing": p, "max_tokens": 2048} for m, p in CLAUDE.items()]
    JUDGE = {"model": "anthropic/claude-opus-5-5", "pricing": CLAUDE["anthropic/claude-opus-5-5"],
             "max_tokens": 1024}
elif os.environ.get("OPENAI_API_KEY"):
    GENERATORS = [{"model": "gpt-4o-mini", "max_tokens": 512, "temperature": 0.0}]
    JUDGE = {"model": "gpt-4o-mini", "max_tokens": 16, "temperature": 0.0}
else:
    GENERATORS = [{"model": "mock/extractive"}]
    JUDGE = {"model": "mock/judge"}
print("generators:", [g["model"] for g in GENERATORS])
"""),
    md("## Data — FiQA (questions, documents, answer key), trimmed to fit a free Colab"),
    code("""
from tunely.rag import load_beir
fiqa = load_beir("fiqa", max_queries=200, max_docs=4000)
fiqa
"""),
    md("""
## Define 100+ configs in a few lines
Lists are alternatives; everything else is fixed. Nested dicts work.
"""),
    code("""
from tunely import GridSearch

configs = GridSearch({
    "chunker": [{"method": "recursive", "chunk_size": 256, "chunk_overlap": 32},
                {"method": "recursive", "chunk_size": 512, "chunk_overlap": 64},
                {"method": "sentence",  "chunk_size": 1024, "chunk_overlap": 0}],
    "retriever": ["bm25", "dense", "hybrid"],
    "embedding": "sentence-transformers/all-MiniLM-L6-v2",
    "top_k": [3, 5, 8],
    "reranker": [None, {"model": "cross-encoder/ms-marco-MiniLM-L-6-v2", "candidates": 20}],
    "generator": [{**g, "prompt": p} for g in GENERATORS for p in ("default", "concise")],
    "judge": JUDGE,
})
len(configs)
"""),
    md("""
## Run — with limits and the automation agent
Goals are ranked: first maximise `judge_correct`, then minimise cost. Shared work (chunking, indexes,
embedding models, rerankers) is done once for all configs that need it.
"""),
    code("""
from tunely import Experiment, Budget, AutoPilot, Goal

exp = Experiment("fiqa-rag")
handle = exp.run_evals(
    configs, fiqa, num_chunks=8, concurrency=8, llm_concurrency=16,
    budget=Budget(max_cost_usd=3.0, max_minutes=30),
    automation=AutoPilot([Goal("judge_correct"), Goal("cost_per_sample", "min")], min_chunks=2, max_new_runs=12),
    background=True,   # keep the notebook free for the panel buttons and for code
)
"""),
    PANEL_MD,
    PANEL,
    md("""
## Or steer it from code
The same operations as the panel buttons.
"""),
    code("""
import time; time.sleep(30)
board = exp.results().leaderboard(top=5)
leader = board[0]["run_id"]
exp.clone(leader, {"top_k": 12})              # clone-modify the current leader
exp.stop(board[-1]["run_id"])                 # stop one by hand
exp.results()
"""),
    code("""
results = handle.wait()
results
"""),
    md("## Re-pick a winner without re-running"),
    code("""
print("best for accuracy then cost:", results.best()["run_id"])
print("best for latency:", results.best([{"metric": "latency_s", "direction": "min"}])["run_id"])
front = results.pareto({"judge_correct": "max", "cost_per_sample": "min"})
[(r["id"], r["estimates"]["judge_correct"]["mean"], r["estimates"]["cost_per_sample"]["mean"]) for r in front]
"""),
    code("""
for entry in results.audit_log()[-10:]:
    print(f"{entry['actor']:>6} {entry['action']:<15} run={entry['run_id']}  {entry['reason']}")
"""),
    code("""
results.to_pandas().head(10)
"""),
]

# --------------------------------------------------------------------------- SFT

SETUP_FIT = code(f"""
!pip install -q "tunely[fit,tracking] @ git+{REPO}"
import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU — Runtime > Change runtime type > T4")
""")

sft = [
    md(f"""
# Tunely tutorial 2 — SFT: 8 LoRA configs sharing one T4

{badge("02_sft.ipynb")}

Eight supervised fine-tuning configs (learning rate × LoRA rank × scheduler) train side by side on one
free Colab T4. The base model is loaded **once**; each config is its own LoRA adapter in that model, and
configs take turns chunk by chunk, so after every chunk you can compare them, stop the weak ones and
clone the strong ones.
"""),
    SETUP_FIT,
    code("""
from tunely.fit import load_sft
train, evals = load_sft("trl-lib/Capybara", n_train=480, n_eval=32)
len(train), len(evals)
"""),
    code("""
from tunely import GridSearch
configs = GridSearch({
    "trainer": "sft",
    "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "lora": {"r": [8, 32], "alpha": 32, "target_modules": "all-linear"},
    "lr": [5e-5, 2e-4],
    "lr_scheduler": ["cosine", "constant"],
    "batch_size": 8, "max_seq_len": 512,
})
len(configs)
"""),
    code("""
from tunely import Experiment, AutoPilot, Goal, Budget
exp = Experiment("sft-smollm2")
handle = exp.run_fit(configs, train, evals, num_chunks=6,
                     budget=Budget(max_minutes=40),
                     automation=AutoPilot([Goal("eval_loss", "min")], min_chunks=2, max_new_runs=4),
                     background=True)
"""),
    PANEL_MD,
    PANEL,
    code("""
results = handle.wait()   # returns when every run has finished, been stopped, or a limit is reached
results
"""),
    md("Adapters of finished runs are saved under `~/.tunely/checkpoints/`. Load the winner:"),
    code("""
import os
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
best = results.best()
path = os.path.expanduser(f"~/.tunely/checkpoints/exp-{results.experiment_id}/run-{best['run_id']}")
tok = AutoTokenizer.from_pretrained(best["config"]["base_model"])
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(best["config"]["base_model"]), path)
msgs = [{"role": "user", "content": "Give me three tips for writing clear documentation."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=120)[0][ids.shape[1]:], skip_special_tokens=True))
"""),
]

dpo = [
    md(f"""
# Tunely tutorial 3 — DPO: preference tuning, many configs at once

{badge("03_dpo.ipynb")}

Direct Preference Optimisation over a preference dataset (chosen vs rejected answers). We compare β,
learning rate and LoRA rank; the eval metric is **reward accuracy** — how often the tuned model prefers the
chosen answer over the rejected one more than the base model does.
"""),
    SETUP_FIT,
    code("""
from tunely.fit import load_dpo
train, evals = load_dpo("trl-lib/ultrafeedback_binarized", n_train=320, n_eval=48)
"""),
    code("""
from tunely import GridSearch
configs = GridSearch({
    "trainer": "dpo",
    "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "beta": [0.05, 0.1, 0.3],
    "lr": [5e-6, 2e-5],
    "lora": {"r": 16, "alpha": 32},
    "batch_size": 4, "grad_accum": 2, "max_seq_len": 512,
})
len(configs)
"""),
    code("""
from tunely import Experiment, AutoPilot, Goal, Budget
exp = Experiment("dpo-smollm2")
handle = exp.run_fit(configs, train, evals, num_chunks=4, budget=Budget(max_minutes=40),
                     automation=AutoPilot([Goal("reward_accuracy"), Goal("reward_margin")], min_chunks=2),
                     background=True)
"""),
    PANEL_MD,
    PANEL,
    code("""
results = handle.wait()
results
"""),
    md("""
**Warm start:** clone the best SFT adapter into DPO. In the panel (or dashboard), pick a finished SFT run,
type `{"trainer": "dpo", "beta": 0.1}`, tick *warm start* and press **Clone** — the DPO run starts from the
SFT weights. From code: `exp.clone(run_id, {"trainer": "dpo", "beta": 0.1}, warm_start=True)`.
"""),
]

grpo = [
    md(f"""
# Tunely tutorial 4 — GRPO on GSM8K maths problems

{badge("04_grpo_gsm8k.ipynb")}

Group Relative Policy Optimisation: the model samples several answers per problem and is rewarded for
correct final answers (`gsm8k_correct`) in the right format (`gsm8k_format`). We compare learning rate,
number of generations and LoRA rank on a free T4 with a 0.5B model. Eval = greedy accuracy on held-out
problems after every chunk.
"""),
    SETUP_FIT,
    code("""
from tunely.fit import load_gsm8k
train, evals = load_gsm8k(n_train=96, n_eval=48)
train[0]
"""),
    code("""
from tunely import GridSearch
configs = GridSearch({
    "trainer": "grpo",
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "reward_funcs": [["gsm8k_correct", "gsm8k_format"]],
    "lr": [5e-6, 2e-5],
    "num_generations": [4, 8],
    "lora": {"r": 16, "alpha": 32},
    "batch_size": 8, "max_completion_length": 160, "max_seq_len": 256,
})
len(configs)
"""),
    code("""
from tunely import Experiment, AutoPilot, Goal, Budget
exp = Experiment("grpo-gsm8k")
handle = exp.run_fit(configs, train, evals, num_chunks=3, budget=Budget(max_minutes=50),
                     worker_options={"grpo_eval_max_tokens": 160},
                     automation=AutoPilot([Goal("eval_gsm8k_correct")], min_chunks=2, explore=False),
                     background=True)
"""),
    PANEL_MD,
    PANEL,
    code("""
results = handle.wait()
results
"""),
    md("""
Custom rewards: register any function `f(completions, **columns) -> list[float]` with
`tunely.fit.register_reward("name")` and reference it by name in `reward_funcs`.
"""),
]

# --------------------------------------------------------------------------- local model

local = [
    md(f"""
# Tunely tutorial 5 — RAG with an open model on a free Colab GPU

{badge("05_local_model_gpu.ipynb")}

No API key and no bill: the answers come from **Qwen2.5-0.5B-Instruct running on the Colab GPU**. We
compare 2 chunk sizes × reranker on/off on a sample of FiQA, watch the scores fill in live, steer from
the panel, and read the audit log at the end.

The model is loaded **once** and shared by every config. With [vLLM](https://github.com/vllm-project/vllm)
installed it generates in large batches (fast); without it Tunely uses Hugging Face Transformers (works
everywhere, slower).

**Runtime:** Runtime → Change runtime type → **T4 GPU**. **Cost:** $0.
"""),
    code(f"""
!pip install -q "tunely[rag,local,notebook] @ git+{REPO}"
# Optional, for much faster generation (takes a few minutes to install):
# !pip install -q vllm
"""),
    code("""
!tunely doctor
"""),
    md("""
## Data — a sample of FiQA
`max_queries` is the sample you evaluate on: start small, then raise it once you like the setup.
"""),
    code("""
from tunely.rag import load_beir
fiqa = load_beir("fiqa", max_queries=100, max_docs=2000)
fiqa
"""),
    md("""
## Four configs: 2 chunk sizes × reranker on/off
`"local/<Hugging Face model id>"` runs the model on this machine. Add `"backend": "vllm"` or
`"transformers"` to choose; the default `"auto"` uses vLLM when it is installed and a GPU is present.
"""),
    code("""
from tunely import GridSearch

configs = GridSearch({
    "chunker": [{"method": "recursive", "chunk_size": 256, "chunk_overlap": 32},
                {"method": "recursive", "chunk_size": 128, "chunk_overlap": 16}],
    "retriever": "dense",
    "embedding": "sentence-transformers/all-MiniLM-L6-v2",
    "top_k": 5,
    "reranker": [None, {"model": "cross-encoder/ms-marco-MiniLM-L-6-v2", "candidates": 15}],
    "generator": {"model": "local/Qwen/Qwen2.5-0.5B-Instruct", "max_tokens": 256, "temperature": 0.0,
                  "dtype": "half", "gpu_memory_utilization": 0.5, "max_model_len": 2048},
    "judge": None,
})
len(configs)
"""),
    md("""
## Your own prompt and your own score (optional)
`prompt_fn` builds the messages the model sees. `metric_fn` returns extra scores per question; they
appear in the leaderboard and the agent can use them as goals.
"""),
    code("""
def prompt_fn(question, passages, config):
    context = "\\n\\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return [
        {"role": "system", "content": "Answer using only the numbered passages. Cite them like [1]."},
        {"role": "user", "content": f"{context}\\n\\nQuestion: {question}"},
    ]

def metric_fn(query, passages, answer, config, retrieved_docs):
    return {"cites_a_passage": float("[" in answer and "]" in answer),
            "answer_words": float(len(answer.split()))}
"""),
    md("""
## Run — with limits and the automation agent
The agent compares the configs after each chunk of questions, using 99% ranges, and stops a config only
when it is clearly behind. The run never passes the time limit.
"""),
    code("""
from tunely import Experiment, Budget, AutoPilot, Goal

exp = Experiment("fiqa-local-qwen")
handle = exp.run_evals(
    configs, fiqa, num_chunks=4, concurrency=2,
    prompt_fn=prompt_fn, metric_fn=metric_fn,
    budget=Budget(max_minutes=25),
    automation=AutoPilot([Goal("ndcg@10"), Goal("answer_f1")], min_chunks=2),
    background=True,
)
"""),
    PANEL_MD,
    PANEL,
    md("The first chunk includes downloading and loading the model; later chunks are much faster."),
    code("""
results = handle.wait()
results.leaderboard(top=4)
"""),
    md("## Which setting mattered?"),
    code("""
df = results.to_pandas()
settings = [c for c in df.columns if c.startswith("cfg.") and df[c].astype(str).nunique(dropna=False) > 1]
scores = ["ndcg@10", "context_recall", "answer_f1", "cites_a_passage", "latency_s"]
df[["run_id", "status", *settings, *scores]]
"""),
    md("## What the agent did, and why"),
    code("""
for entry in results.audit_log():
    print(f"{entry['actor']:>6} {entry['action']:<15} run={entry['run_id']}  {entry['reason']}")
"""),
    md("""
**Next:** raise `max_queries`, add `"top_k": [3, 5, 8]`, or try a bigger model such as
`local/Qwen/Qwen2.5-1.5B-Instruct` (fits a T4 in half precision).
"""),
]


def main() -> None:
    for name, cells, gpu in (("01_rag_fiqa.ipynb", rag, False), ("02_sft.ipynb", sft, True),
                             ("03_dpo.ipynb", dpo, True), ("04_grpo_gsm8k.ipynb", grpo, True),
                             ("05_local_model_gpu.ipynb", local, True)):
        (HERE / name).write_text(json.dumps(notebook(cells, gpu), indent=1), encoding="utf-8")
        print("wrote", name)


if __name__ == "__main__":
    main()
