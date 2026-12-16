"""RAG metrics: retrieval quality from the answer key, answer quality from references or a judge."""

from __future__ import annotations

import math
import re
from collections import Counter

PROMPTS = {
    "default": (
        "You are a helpful assistant. Answer the question using only the context. "
        "If the context does not contain the answer, say you don't know.",
        "Context:\n{context}\n\nQuestion: {question}",
    ),
    "concise": (
        "Answer in one or two sentences, using only the context below.",
        "Context:\n{context}\n\nQuestion: {question}",
    ),
    "cite": (
        "Answer the question from the numbered context passages. Cite passages like [2]. "
        "If the answer is not in the context, say so.",
        "Context:\n{context}\n\nQuestion: {question}",
    ),
}

JUDGE_PROMPT = (
    "You grade answers. Reply with exactly 'yes' if the answer is correct and consistent with the reference, "
    "otherwise 'no'.\n\nQuestion: {question}\n\nReference: {reference}\n\nAnswer: {answer}"
)


def build_messages(prompt, question: str, passages: list[str]) -> list[dict]:
    if isinstance(prompt, dict):
        system, user = prompt.get("system", ""), prompt["user"]
    elif isinstance(prompt, str) and prompt in PROMPTS:
        system, user = PROMPTS[prompt]
    elif isinstance(prompt, str):
        system, user = "", prompt
    else:
        system, user = PROMPTS["default"]
    context = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": user.format(context=context, question=question)})
    return msgs


# --------------------------------------------------------------------------- retrieval


def dcg(gains: list[float]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at(ranked: list[str], relevant: dict[str, float], k: int) -> float:
    gains = [relevant.get(d, 0.0) for d in ranked[:k]]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def recall_at(ranked: list[str], relevant: dict[str, float], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr_at(ranked: list[str], relevant: dict[str, float], k: int) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in relevant:
            return 1.0 / (i + 1)
    return 0.0


# --------------------------------------------------------------------------- answers

_WORD = re.compile(r"\w+")


def _norm_tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in {"a", "an", "the"}]


def token_f1(pred: str, ref: str) -> float:
    p, r = _norm_tokens(pred), _norm_tokens(ref)
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(r)
    return 2 * prec * rec / (prec + rec)
