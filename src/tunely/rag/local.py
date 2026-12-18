"""Local open models for RAG generation and judging: no API key, no per-call cost.

Use a ``local/`` model name in the generator or judge config:

    "generator": {"model": "local/Qwen/Qwen2.5-0.5B-Instruct", "max_tokens": 128}

Backends, picked by ``"backend"`` (default ``"auto"``):

* ``"vllm"``: fast batched generation on an NVIDIA GPU. Used by ``auto`` when vLLM is
  installed and a GPU is visible (``pip install vllm``; it is preinstalled-friendly on Colab).
* ``"transformers"``: plain Hugging Face generation; works on GPU or CPU (slow on CPU).

A model is loaded once per experiment and shared by every config that names it (it appears in
the shared-work stats as ``generator_model``). Calls cost $0 against ``max_cost_usd``; GPU time
is charged through ``Budget(compute_usd_per_hour=...)`` like any other chunk.

Optional generator keys for local models: ``backend``, ``dtype`` (``"half"``, ``"bfloat16"``,
``"float32"``, ``"auto"``), ``gpu_memory_utilization`` (vLLM, default 0.5), ``max_model_len``
(vLLM, default 2048), ``temperature``, ``top_p``, ``seed``.
"""

from __future__ import annotations

import threading
from typing import Any

PREFIX = "local/"
LOAD_KEYS = ("backend", "dtype", "gpu_memory_utilization", "max_model_len")


def is_local(model: str | None) -> bool:
    return bool(model) and model.startswith(PREFIX)


def model_id(model: str) -> str:
    return model[len(PREFIX):]


def load_key(spec: dict) -> dict:
    """The part of a generator / judge spec that decides which loaded model it can share."""
    return {"model": spec["model"], **{k: spec[k] for k in LOAD_KEYS if k in spec}}


def _has_gpu() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def pick_backend(requested: str = "auto") -> str:
    if requested not in ("auto", "vllm", "transformers"):
        raise ValueError(f"unknown local backend {requested!r}: use 'auto', 'vllm' or 'transformers'")
    if requested != "auto":
        return requested
    if _has_gpu():
        try:
            import vllm  # noqa: F401

            return "vllm"
        except ImportError:
            pass
    return "transformers"


class LocalModel:
    """One loaded local model. ``generate`` takes a batch of chat conversations."""

    def __init__(self, spec: dict):
        self.name = model_id(spec["model"])
        self.backend = pick_backend(spec.get("backend", "auto"))
        self._lock = threading.Lock()  # neither backend is safe to call from several threads
        if self.backend == "vllm":
            self._init_vllm(spec)
        else:
            self._init_transformers(spec)

    # ------------------------------------------------------------------ loading

    def _init_vllm(self, spec: dict) -> None:
        from vllm import LLM

        self._llm = LLM(
            model=self.name,
            dtype=spec.get("dtype", "half"),
            gpu_memory_utilization=float(spec.get("gpu_memory_utilization", 0.5)),
            max_model_len=int(spec.get("max_model_len", 2048)),
            enforce_eager=True,
        )

    def _init_transformers(self, spec: dict) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = spec.get("dtype", "auto")
        torch_dtype = {"half": torch.float16, "float16": torch.float16, "bfloat16": torch.bfloat16,
                       "float32": torch.float32}.get(dtype, "auto")
        if torch_dtype == "auto" and self._device == "cpu":
            torch_dtype = torch.float32
        self._tok = AutoTokenizer.from_pretrained(self.name)
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        self._tok.padding_side = "left"
        self._model = AutoModelForCausalLM.from_pretrained(self.name, dtype=torch_dtype).to(self._device)
        self._model.eval()

    # ------------------------------------------------------------------ generation

    def generate(self, conversations: list[list[dict]], max_tokens: int = 256,
                 temperature: float | None = None, top_p: float | None = None,
                 seed: int | None = None) -> list[tuple[str, int, int]]:
        """Return ``(text, prompt_tokens, completion_tokens)`` for each conversation."""
        if not conversations:
            return []
        with self._lock:
            if self.backend == "vllm":
                return self._gen_vllm(conversations, max_tokens, temperature, top_p, seed)
            return self._gen_transformers(conversations, max_tokens, temperature, top_p, seed)

    def _gen_vllm(self, convs, max_tokens, temperature, top_p, seed):
        from vllm import SamplingParams

        params = SamplingParams(max_tokens=max_tokens,
                                temperature=0.0 if temperature is None else float(temperature),
                                top_p=1.0 if top_p is None else float(top_p), seed=seed)
        outs = self._llm.chat(convs, params, use_tqdm=False)
        return [(o.outputs[0].text, len(o.prompt_token_ids or []), len(o.outputs[0].token_ids or []))
                for o in outs]

    def _gen_transformers(self, convs, max_tokens, temperature, top_p, seed):
        import torch

        if seed is not None:
            torch.manual_seed(seed)
        prompts = [self._chat_text(c) for c in convs]
        enc = self._tok(prompts, return_tensors="pt", padding=True).to(self._device)
        sample = bool(temperature) and float(temperature) > 0
        kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "do_sample": sample,
                                  "pad_token_id": self._tok.pad_token_id}
        if sample:
            kwargs["temperature"] = float(temperature)
            if top_p is not None:
                kwargs["top_p"] = float(top_p)
        with torch.no_grad():
            out = self._model.generate(**enc, **kwargs)
        width = enc["input_ids"].shape[1]
        results = []
        for i in range(len(convs)):
            new = out[i][width:]
            text = self._tok.decode(new, skip_special_tokens=True)
            prompt_tokens = int(enc["attention_mask"][i].sum())
            completion = int((new != self._tok.pad_token_id).sum())
            results.append((text, prompt_tokens, completion))
        return results

    def _chat_text(self, conversation: list[dict]) -> str:
        if getattr(self._tok, "chat_template", None):
            return self._tok.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        # Base models without a chat template: plain "role: content" lines.
        lines = [f"{m['role']}: {m['content']}" for m in conversation]
        return "\n".join(lines) + "\nassistant:"


def load_local(spec: dict) -> LocalModel:
    return LocalModel(spec)
