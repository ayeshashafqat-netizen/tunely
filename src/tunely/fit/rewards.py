"""Reward functions for GRPO, referenced by name in configs (configs must stay JSON).

    {"trainer": "grpo", "reward_funcs": ["gsm8k_correct", "gsm8k_format"], ...}

Register your own:

    from tunely.fit import register_reward

    @register_reward("short")
    def short(completions, **kwargs):
        return [1.0 if len(_text(c)) < 200 else 0.0 for c in completions]

Signature follows TRL: ``f(completions, **dataset_columns) -> list[float]``.
"""

from __future__ import annotations

import re
from typing import Callable

RewardFn = Callable[..., list[float]]
REWARDS: dict[str, RewardFn] = {}


def register_reward(name: str):
    def deco(fn: RewardFn) -> RewardFn:
        fn.__name__ = name  # TRL logs rewards by function name
        REWARDS[name] = fn
        return fn

    return deco


def get_rewards(names) -> list[RewardFn]:
    out = []
    for n in names or []:
        if callable(n):
            out.append(n)
        elif n in REWARDS:
            out.append(REWARDS[n])
        else:
            raise KeyError(f"unknown reward {n!r}; registered: {sorted(REWARDS)}")
    return out


def _text(completion) -> str:
    if isinstance(completion, list):  # conversational: [{"role": "assistant", "content": ...}]
        return "".join(m.get("content", "") for m in completion if isinstance(m, dict))
    return str(completion)


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_number(text: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    if m:
        nums = _NUM.findall(m.group(1))
        if nums:
            return nums[-1].replace(",", "").rstrip(".")
    nums = _NUM.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def _same(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return a.strip() == b.strip()


@register_reward("gsm8k_correct")
def gsm8k_correct(completions, answer=None, **kwargs) -> list[float]:
    answers = answer or [None] * len(completions)
    return [1.0 if _same(extract_number(_text(c)), extract_number(str(a))) else 0.0
            for c, a in zip(completions, answers)]


@register_reward("gsm8k_format")
def gsm8k_format(completions, **kwargs) -> list[float]:
    """Rewards ending with '#### <number>' (the GSM8K answer format)."""
    return [1.0 if re.search(r"####\s*-?[\d,]*\.?\d+\s*$", _text(c).strip()) else 0.0 for c in completions]


@register_reward("length_penalty")
def length_penalty(completions, **kwargs) -> list[float]:
    return [-min(1.0, len(_text(c)) / 2000.0) for c in completions]
