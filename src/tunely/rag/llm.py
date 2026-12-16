"""LLM calls through LiteLLM (OpenAI, Anthropic, Gemini, local servers ...), always under the budget.

Before each call we reserve its worst-case cost: a deliberately high estimate of the prompt tokens plus
``max_tokens`` of output, at the model's list price. The call only goes out if that fits in the spend
limit; afterwards the reservation is settled at the cost of the tokens actually used.

Prices come from LiteLLM's price table, or from ``"pricing": {"input": $/1M tokens, "output": $/1M}``
in the config (needed for models LiteLLM does not know, when a spend limit is set).

Reasoning models (e.g. current Claude models, which always think) spend part of ``max_tokens`` on
thinking, so give them room (1-2K); the reservation still bounds spend because output tokens can never
exceed ``max_tokens``. Only send ``temperature`` if the model accepts it: current Claude models reject
non-default sampling parameters.

``mock/...`` models answer locally (no network, no cost) for tests and offline tutorials:
``mock/extractive`` returns the context sentence that best overlaps the question.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass

from ..budget import TaskMeter
from .retrieval import tokenize


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    seconds: float


class PricingUnknown(RuntimeError):
    pass


def _price(model: str, pricing: dict | None) -> tuple[float, float]:
    """USD per token (input, output)."""
    if pricing:
        return float(pricing.get("input", 0)) / 1e6, float(pricing.get("output", 0)) / 1e6
    if model.startswith("mock/"):
        return 0.0, 0.0
    try:
        import litellm

        info = litellm.get_model_info(model)
        return float(info.get("input_cost_per_token") or 0.0), float(info.get("output_cost_per_token") or 0.0)
    except Exception as exc:
        raise PricingUnknown(
            f"no price known for model {model!r}; add \"pricing\": {{\"input\": <$ per 1M tokens>, "
            f"\"output\": <$ per 1M tokens>}} to its config so spend limits can be enforced"
        ) from exc


def _prompt_tokens_upper_bound(model: str, messages: list[dict]) -> int:
    text = "".join(m.get("content", "") for m in messages)
    chars_bound = len(text) // 3 + 1  # ~4 chars/token in English; /3 is deliberately high
    counted = 0
    if not model.startswith("mock/"):
        try:
            import litellm

            counted = litellm.token_counter(model=model, messages=messages)
        except Exception:
            counted = 0
    return int(max(chars_bound, counted) * 1.1) + 8 * len(messages) + 32


_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _mock_answer(messages: list[dict]) -> str:
    user = messages[-1].get("content", "")
    context, _, question = user.rpartition("Question:")
    ctx = context or user
    q = set(tokenize(question))
    best, best_score = "", -1.0
    for sent in _SENTENCE.split(ctx):
        s = set(tokenize(sent))
        score = len(q & s) / (len(s) ** 0.5 or 1)
        if score > best_score:
            best, best_score = sent.strip(), score
    return best or "I don't know."


def _mock_judge(messages: list[dict]) -> str:
    content = messages[-1].get("content", "")
    ref = content.split("Reference:")[-1].split("Answer:")[0]
    ans = content.split("Answer:")[-1]
    a, r = set(tokenize(ans)), set(tokenize(ref))
    return "yes" if a and len(a & r) / len(a) >= 0.5 else "no"


class LLMClient:
    def __init__(self, timeout: float = 60.0, max_retries: int = 3):
        self.timeout = timeout
        self.max_retries = max_retries
        self._local = threading.local()

    def complete(self, meter: TaskMeter, model: str, messages: list[dict], max_tokens: int = 256,
                 temperature: float | None = None, pricing: dict | None = None, **extra) -> LLMResult:
        in_price, out_price = _price(model, pricing)
        worst = _prompt_tokens_upper_bound(model, messages) * in_price + max_tokens * out_price
        reservation = meter.reserve(worst)
        t0 = time.perf_counter()
        try:
            if model.startswith("mock/"):
                text = _mock_judge(messages) if model == "mock/judge" else _mock_answer(messages)
                pt = sum(len(tokenize(m.get("content", ""))) for m in messages)
                ct = min(max_tokens, len(tokenize(text)))
            else:
                text, pt, ct = self._litellm(model, messages, max_tokens, temperature, meter, **extra)
        except BaseException:
            meter.settle(reservation, 0.0)
            raise
        cost = pt * in_price + ct * out_price
        meter.settle(reservation, cost)
        return LLMResult(text, pt, ct, cost, time.perf_counter() - t0)

    def _litellm(self, model, messages, max_tokens, temperature, meter, **extra):
        import litellm

        delay = 1.0
        for attempt in range(self.max_retries + 1):
            left = meter.time_left()
            timeout = self.timeout if left is None else max(1.0, min(self.timeout, left))
            try:
                kwargs = dict(extra)
                if temperature is not None:  # current Claude models reject non-default sampling params
                    kwargs["temperature"] = temperature
                resp = litellm.completion(model=model, messages=messages, max_tokens=max_tokens,
                                          timeout=timeout, **kwargs)
                usage = resp.get("usage") or {}
                text = resp["choices"][0]["message"]["content"] or ""
                return text, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
            except (litellm.RateLimitError, litellm.APIConnectionError, litellm.Timeout,
                    litellm.ServiceUnavailableError, litellm.InternalServerError):
                if attempt >= self.max_retries:
                    raise
                time.sleep(delay)
                delay *= 2
        raise RuntimeError("unreachable")
