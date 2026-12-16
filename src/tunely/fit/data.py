"""Small, public fine-tuning datasets sized for a free Colab GPU.

Each loader returns ``(train, eval)`` as lists of dicts in the format TRL expects:

  * SFT:  {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}
  * DPO:  {"prompt": [...messages], "chosen": [...], "rejected": [...]}
  * GRPO: {"prompt": [...messages], "answer": "<gold answer>"}
"""

from __future__ import annotations

import random

GSM8K_SYSTEM = ("Solve the math problem. Think step by step, then give the final answer on the last line "
                "as '#### <number>'.")


def _split(rows: list[dict], n_train: int, n_eval: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:n_train], rows[n_train:n_train + n_eval]


def load_sft(name: str = "trl-lib/Capybara", n_train: int = 800, n_eval: int = 64, seed: int = 0):
    from datasets import load_dataset

    ds = load_dataset(name, split="train")
    ds = ds.shuffle(seed=seed).select(range(min(len(ds), n_train + n_eval)))
    rows = [{"messages": r["messages"]} for r in ds]
    return _split(rows, n_train, n_eval, seed)


def load_dpo(name: str = "trl-lib/ultrafeedback_binarized", n_train: int = 800, n_eval: int = 64,
             seed: int = 0):
    from datasets import load_dataset

    ds = load_dataset(name, split="train")
    ds = ds.shuffle(seed=seed).select(range(min(len(ds), n_train + n_eval)))
    rows = []
    for r in ds:
        chosen, rejected = r["chosen"], r["rejected"]
        if isinstance(chosen, list) and chosen and chosen[-1].get("role") == "assistant":
            prompt = chosen[:-1]
            rows.append({"prompt": prompt, "chosen": [chosen[-1]], "rejected": [rejected[-1]]})
        else:
            rows.append({"prompt": r.get("prompt"), "chosen": chosen, "rejected": rejected})
    return _split(rows, n_train, n_eval, seed)


def load_gsm8k(n_train: int = 800, n_eval: int = 64, seed: int = 0):
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")
    train = [{"prompt": [{"role": "system", "content": GSM8K_SYSTEM}, {"role": "user", "content": r["question"]}],
              "answer": r["answer"].split("####")[-1].strip()} for r in ds["train"]]
    test = [{"prompt": [{"role": "system", "content": GSM8K_SYSTEM}, {"role": "user", "content": r["question"]}],
             "answer": r["answer"].split("####")[-1].strip()} for r in ds["test"]]
    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(test)
    return train[:n_train], test[:n_eval]
