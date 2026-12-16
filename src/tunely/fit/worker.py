"""FitWorker: SFT / DPO / GRPO with LoRA, many configs taking turns on one GPU.

How configs share a GPU
-----------------------
* **One base model per GPU, many adapters.** Each base model (e.g. SmolLM2-135M) is loaded once
  (shared work) and wrapped as a PEFT model. Every run gets its own LoRA adapter *inside that same
  model*; ``set_adapter`` switches between them in microseconds, and only the active adapter is
  trainable. Adapters are small (a few MB), so dozens fit next to one base model.
* **Optimizer state follows the run.** Each run owns an optimizer and LR scheduler created over its
  own adapter's parameters, with the schedule spanning the run's whole training (all chunks), so a
  run that trains chunk by chunk follows the same LR curve as one that trains in one go. Between
  turns the optimizer state can be parked in CPU memory (``offload_optimizer=True``).
* **Different base models swap.** When a config needs another base model and the GPU already holds
  ``max_models_on_gpu``, the least recently used base model moves to CPU (4-bit models are saved and
  dropped instead). The scheduler groups configs by base model to keep swaps rare.
* **Checkpoints.** After a run's last chunk (or when it is deleted) its adapter is saved under
  ``$TUNELY_HOME/checkpoints/<experiment>/run-<id>`` and freed. Stopped runs keep their adapter so
  they resume instantly.
* **Warm start.** A clone with ``warm_start`` starts from a copy of its parent's adapter weights
  (same base model and LoRA shape required; the trainer may differ, e.g. SFT → DPO).

Config
------
    {
      "trainer": "sft" | "dpo" | "grpo",
      "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
      "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"},
      "lr": 2e-4, "batch_size": 4, "grad_accum": 1, "max_seq_len": 512,
      "lr_scheduler": "cosine", "warmup_ratio": 0.05, "weight_decay": 0.0,
      "load_in_4bit": False,
      "beta": 0.1,                                   # DPO / GRPO KL weight
      "reward_funcs": ["gsm8k_correct", "gsm8k_format"],   # GRPO
      "num_generations": 4, "max_completion_length": 192,  # GRPO
      "trainer_args": {...},                          # any extra TRL config fields
    }

Metrics per chunk: ``train_loss`` (per optimizer step), and on the eval set: ``eval_loss`` (SFT,
per example), ``reward_accuracy`` / ``reward_margin`` (DPO), ``eval_reward`` and per-reward values
(GRPO, greedy generations). Add more with ``eval_fn(model, tokenizer, eval_rows, config) ->
{name: [per-example values]}``.
"""

from __future__ import annotations

import gc
import logging
import math
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable

from .. import settings
from ..worker import ChunkResult, TaskCancelled, TaskContext, Worker
from .rewards import get_rewards

log = logging.getLogger("tunely")

DEFAULT_BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_LORA = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"}
# The never-trained placeholder adapter is named "default" because TRL's DPOTrainer looks for an adapter of
# that name and copies it into a "ref" adapter for reference log-probs. A zero-initialised LoRA copy equals
# the base model, which is the right DPO reference.
PLACEHOLDER = "default"


def _lora(cfg: dict) -> dict:
    return {**DEFAULT_LORA, **(cfg.get("lora") or {})}


def _base_key(cfg: dict) -> str:
    return f"{cfg.get('base_model', DEFAULT_BASE)}|4bit={bool(cfg.get('load_in_4bit'))}"


@dataclass
class _Run:
    run_id: int
    adapter: str
    base_key: str
    config: dict
    optimizer: Any = None
    scheduler: Any = None
    steps_done: int = 0
    total_steps: int = 0
    pending_warm_from: int | None = None
    checkpoint: str | None = None


class _Base:
    def __init__(self, key: str, model, tokenizer, quantized: bool):
        self.key = key
        self.model = model          # PeftModel
        self.tokenizer = tokenizer
        self.quantized = quantized
        self.device = "cpu"


class FitWorker(Worker):
    name = "fit"
    max_parallel = 1           # one GPU: configs take turns
    supports_warm_start = True

    def __init__(self, eval_dataset: list[dict] | None = None, eval_fn: Callable | None = None,
                 eval_every: int = 1, max_models_on_gpu: int = 1, offload_optimizer: bool = False,
                 device: str | None = None, checkpoint_dir: str | Path | None = None,
                 eval_batch_size: int = 8, grpo_eval_max_tokens: int | None = None):
        self.eval_dataset = list(eval_dataset or [])
        self.eval_fn = eval_fn
        self.eval_every = max(1, eval_every)
        self.max_models_on_gpu = max_models_on_gpu
        self.offload_optimizer = offload_optimizer
        self._device = device
        self._ckpt_root = Path(checkpoint_dir) if checkpoint_dir else None
        self.eval_batch_size = eval_batch_size
        self.grpo_eval_max_tokens = grpo_eval_max_tokens
        self._bases: "OrderedDict[str, _Base]" = OrderedDict()
        self._runs: dict[int, _Run] = {}
        self._lock = threading.RLock()          # held while a chunk trains
        self._runs_lock = threading.Lock()      # guards the run table only
        self._exp_id: int | None = None
        self._cache = None
        self._population = 0

    # ------------------------------------------------------------------ lifecycle

    @property
    def device(self) -> str:
        if self._device is None:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._device

    def setup(self, experiment_id, cache):
        self._exp_id = experiment_id
        self._cache = cache
        root = self._ckpt_root or settings.checkpoints_dir()
        self._ckpt_dir = Path(root) / f"exp-{experiment_id}"
        self._ckpt_dir.mkdir(parents=True, exist_ok=True)

    def affinity_key(self, config):
        return _base_key(config)

    def can_warm_start(self, parent_config, child_config):
        a, b = _lora(parent_config), _lora(child_config)
        return (_base_key(parent_config) == _base_key(child_config)
                and a["r"] == b["r"] and a["target_modules"] == b["target_modules"])

    def init_run(self, run_id, config, parent_id=None, warm_start=False):
        # No GPU work here, so don't wait for the training lock: clones register instantly mid-chunk.
        with self._runs_lock:
            self._runs[run_id] = _Run(run_id, f"run_{run_id}", _base_key(config), config,
                                      pending_warm_from=parent_id if warm_start else None)

    def release_run(self, run_id, final):
        with self._lock:
            st = self._runs.get(run_id)
            if st is None:
                return
            base = self._bases.get(st.base_key)
            if final:
                if base is not None and st.adapter in base.model.peft_config:
                    st.checkpoint = self._save_adapter(base, st)
                    self._activate_adapter(base, PLACEHOLDER)
                    base.model.delete_adapter(st.adapter)
                st.optimizer = st.scheduler = None
                gc.collect()
                self._empty_cache()
            elif st.optimizer is not None and self.device != "cpu":
                _move_optimizer_state(st.optimizer, "cpu")

    def teardown(self):
        with self._lock:
            for st in list(self._runs.values()):
                base = self._bases.get(st.base_key)
                if base is not None and st.adapter in base.model.peft_config and st.steps_done:
                    try:
                        st.checkpoint = self._save_adapter(base, st)
                    except Exception as exc:  # pragma: no cover
                        log.warning("could not save adapter for run %s: %s", st.run_id, exc)
            self._bases.clear()
            self._runs.clear()
            gc.collect()
            self._empty_cache()

    # ------------------------------------------------------------------ models

    def _empty_cache(self):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    def _load_base(self, cfg: dict) -> _Base:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name = cfg.get("base_model", DEFAULT_BASE)
        tok = self._cache.get_or_build("tokenizer", name, lambda: _retry(AutoTokenizer.from_pretrained, name),
                                       description=f"tokenizer {name}") if self._cache else \
            AutoTokenizer.from_pretrained(name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        kwargs: dict = {}
        quantized = bool(cfg.get("load_in_4bit"))
        if quantized:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=_dtype(),
                bnb_4bit_use_double_quant=True)
            kwargs["device_map"] = {"": 0}
        else:
            kwargs["torch_dtype"] = _dtype() if self.device == "cuda" else torch.float32
        model = _retry(AutoModelForCausalLM.from_pretrained, name, **kwargs)
        model.config.use_cache = False
        if quantized:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        # A tiny never-trained adapter keeps the PEFT wrapper valid when run adapters come and go.
        peft_model = get_peft_model(model, LoraConfig(r=1, lora_alpha=1, target_modules="all-linear",
                                                      task_type="CAUSAL_LM"), adapter_name=PLACEHOLDER)
        base = _Base(_base_key(cfg), peft_model, tok, quantized)
        base.device = "cuda" if quantized else "cpu"
        return base

    def _activate_base(self, cfg: dict) -> _Base:
        key = _base_key(cfg)
        base = self._bases.get(key)
        if base is None:
            t0 = time.perf_counter()
            base = self._load_base(cfg)
            if self._cache is not None and self._exp_id is not None and self._cache.store is not None:
                self._cache.store.record_shared_work(self._exp_id, "base_model", key, built=True,
                                                     seconds=time.perf_counter() - t0,
                                                     description=f"load {cfg.get('base_model', DEFAULT_BASE)}")
            self._bases[key] = base
        elif self._cache is not None and self._cache.store is not None:
            self._cache._hit(("base_model", key))  # reuse counted for the dashboard
        self._bases.move_to_end(key)
        # evict least-recently-used bases from the GPU
        on_gpu = [b for b in self._bases.values() if b.device != "cpu" and b.key != key]
        while self.device != "cpu" and len(on_gpu) + 1 > self.max_models_on_gpu:
            victim = on_gpu.pop(0)
            self._evict(victim)
        if base.device != self.device and not base.quantized:
            base.model.to(self.device)
            for st in self._runs.values():
                if st.base_key == key and st.optimizer is not None:
                    _move_optimizer_state(st.optimizer, self.device)
            base.device = self.device
        return base

    def _evict(self, base: _Base) -> None:
        if base.quantized:
            for st in self._runs.values():
                if st.base_key == base.key and st.adapter in base.model.peft_config and st.steps_done:
                    st.checkpoint = self._save_adapter(base, st)
                    st.optimizer = st.scheduler = None  # cannot follow a dropped model
            del self._bases[base.key]
        else:
            base.model.to("cpu")
            for st in self._runs.values():
                if st.base_key == base.key and st.optimizer is not None:
                    _move_optimizer_state(st.optimizer, "cpu")
            base.device = "cpu"
        gc.collect()
        self._empty_cache()

    def _activate_adapter(self, base: _Base, name: str) -> None:
        base.model.set_adapter(name)

    def _ensure_adapter(self, base: _Base, st: _Run) -> None:
        from peft import LoraConfig

        model = base.model
        if st.adapter in model.peft_config:
            return
        lc = _lora(st.config)
        model.add_adapter(st.adapter, LoraConfig(
            r=int(lc["r"]), lora_alpha=int(lc["alpha"]), lora_dropout=float(lc["dropout"]),
            target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
        # Trainable adapter weights in fp32 (fp16 AMP on a T4 refuses fp16 master weights).
        for n, p in model.named_parameters():
            if f".{st.adapter}." in n and p.dtype != _float32():
                p.data = p.data.float()
        source = None
        if st.checkpoint:  # resumed after its base model was dropped
            source = ("path", st.checkpoint)
        elif st.pending_warm_from is not None:
            parent = self._runs.get(st.pending_warm_from)
            if parent is not None and parent.adapter in model.peft_config:
                source = ("adapter", parent.adapter)
            elif parent is not None and parent.checkpoint:
                source = ("path", parent.checkpoint)
        if source:
            from peft import get_peft_model_state_dict, set_peft_model_state_dict

            if source[0] == "adapter":
                sd = get_peft_model_state_dict(model, adapter_name=source[1])
            else:
                from safetensors.torch import load_file

                sd = load_file(str(Path(source[1]) / "adapter_model.safetensors"))
            set_peft_model_state_dict(model, sd, adapter_name=st.adapter)
        st.pending_warm_from = None

    def _save_adapter(self, base: _Base, st: _Run) -> str:
        out = self._ckpt_dir / f"run-{st.run_id}"
        tmp = Path(tempfile.mkdtemp(dir=self._ckpt_dir))
        base.model.save_pretrained(str(tmp), selected_adapters=[st.adapter])
        src = tmp / st.adapter if (tmp / st.adapter).exists() else tmp
        if out.exists():
            shutil.rmtree(out)
        shutil.move(str(src), str(out))
        shutil.rmtree(tmp, ignore_errors=True)
        return str(out)

    # ------------------------------------------------------------------ training

    def _steps_per_chunk(self, cfg: dict, n: int) -> int:
        """Optimizer steps needed for one pass over ``n`` rows of this chunk."""
        ga = int(cfg.get("grad_accum", 1))
        if cfg.get("trainer") == "grpo":
            # GRPO batches count completions: every prompt yields ``num_generations`` of them
            gens = int(cfg.get("num_generations", 4))
            return max(1, math.ceil(n * gens / (_grpo_batch(cfg) * ga)))
        return max(1, math.ceil(n / (int(cfg.get("batch_size", 4)) * ga)))

    def _make_optimizer(self, base: _Base, st: _Run, total_steps: int):
        import torch
        from transformers import get_scheduler

        params = [p for n, p in base.model.named_parameters() if f".{st.adapter}." in n]
        if not params:
            raise RuntimeError(f"adapter {st.adapter} has no parameters (check lora.target_modules)")
        cfg = st.config
        opt = torch.optim.AdamW(params, lr=float(cfg.get("lr", 2e-4)),
                                weight_decay=float(cfg.get("weight_decay", 0.0)))
        warmup = int(float(cfg.get("warmup_ratio", 0.0)) * total_steps)
        sched = get_scheduler(cfg.get("lr_scheduler", "cosine"), opt, num_warmup_steps=warmup,
                              num_training_steps=total_steps)
        return opt, sched

    def run_chunk(self, ctx: TaskContext) -> ChunkResult:
        with self._lock:
            return self._run_chunk(ctx)

    def _run_chunk(self, ctx: TaskContext) -> ChunkResult:
        cfg = ctx.config
        st = self._runs.get(ctx.run_id)
        if st is None:
            self.init_run(ctx.run_id, cfg)
            st = self._runs[ctx.run_id]
        ctx.check()
        base = self._activate_base(cfg)
        self._ensure_adapter(base, st)
        self._activate_adapter(base, st.adapter)

        rows = list(ctx.chunk.data)
        steps = self._steps_per_chunk(cfg, len(rows))
        if st.optimizer is None:
            # LR schedule spans the whole run: chunks are near-equal, so steps x chunks
            st.total_steps = max(1, steps * ctx.total_positions)
            st.optimizer, st.scheduler = self._make_optimizer(base, st, st.total_steps)
        elif self.device != "cpu":
            _move_optimizer_state(st.optimizer, self.device)

        trainer_kind = cfg.get("trainer", "sft")
        trainer = self._build_trainer(trainer_kind, base, st, rows, steps, ctx)
        t0 = time.perf_counter()
        try:
            trainer.train()
        finally:
            if "ref" in base.model.peft_config:  # TRL's DPO reference copy; recreated per trainer
                self._activate_adapter(base, st.adapter)
                base.model.delete_adapter("ref")
                self._activate_adapter(base, st.adapter)
        train_s = time.perf_counter() - t0
        st.steps_done += steps
        values: dict[str, list[float]] = {}
        for entry in trainer.state.log_history:
            for key in ("loss", "reward", "rewards/accuracies", "rewards/margins"):
                if key in entry and entry[key] is not None:
                    name = {"loss": "train_loss", "reward": "train_reward",
                            "rewards/accuracies": "train_reward_accuracy",
                            "rewards/margins": "train_reward_margin"}[key]
                    values.setdefault(name, []).append(float(entry[key]))
        del trainer
        if self.eval_dataset and (ctx.position % self.eval_every == 0 or ctx.is_last):
            ctx.check()
            values.update(self._evaluate(trainer_kind, base, st))
        if self.eval_fn is not None:
            extra = self.eval_fn(base.model, base.tokenizer, self.eval_dataset, cfg) or {}
            values.update({k: [float(x) for x in (v if isinstance(v, (list, tuple)) else [v])]
                           for k, v in extra.items()})
        if self.offload_optimizer and self.device != "cpu":
            _move_optimizer_state(st.optimizer, "cpu")
        values.setdefault("train_seconds", []).append(train_s)
        return ChunkResult(values=values, samples=len(rows),
                           info={"steps": steps, "steps_done": st.steps_done, "adapter": st.adapter})

    def _build_trainer(self, kind: str, base: _Base, st: _Run, rows: list[dict], steps: int, ctx: TaskContext):
        from datasets import Dataset
        from transformers import TrainerCallback

        cfg = st.config
        common = dict(
            output_dir=str(self._ckpt_dir / "tmp" / st.adapter),
            per_device_train_batch_size=int(cfg.get("batch_size", 4)),
            gradient_accumulation_steps=int(cfg.get("grad_accum", 1)),
            learning_rate=float(cfg.get("lr", 2e-4)),
            max_steps=steps,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            disable_tqdm=True,
            seed=int(cfg.get("seed", 0)),
            use_cpu=self.device == "cpu",
        )
        if self.device == "cuda":
            import torch

            common["bf16"] = torch.cuda.is_bf16_supported()
            common["fp16"] = not common["bf16"]
        max_len = int(cfg.get("max_seq_len", 512))
        ds = Dataset.from_list(rows)

        class _Stop(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                if ctx.should_stop():
                    control.should_training_stop = True
                    raise TaskCancelled("stopped mid-chunk")
                return control

        if kind == "sft":
            from trl import SFTConfig, SFTTrainer

            args = _make_config(SFTConfig, common, {"max_length": max_len, "max_seq_length": max_len,
                                                    "packing": False}, cfg.get("trainer_args"))
            return SFTTrainer(model=base.model, args=args, train_dataset=ds, processing_class=base.tokenizer,
                              optimizers=(st.optimizer, st.scheduler), callbacks=[_Stop()])
        if kind == "dpo":
            from trl import DPOConfig, DPOTrainer

            args = _make_config(DPOConfig, common, {"beta": float(cfg.get("beta", 0.1)), "max_length": max_len,
                                                    "max_prompt_length": max_len // 2},
                                cfg.get("trainer_args"))
            return DPOTrainer(model=base.model, ref_model=None, args=args, train_dataset=ds,
                              processing_class=base.tokenizer, optimizers=(st.optimizer, st.scheduler),
                              callbacks=[_Stop()])
        if kind == "grpo":
            from trl import GRPOConfig, GRPOTrainer

            gens = int(cfg.get("num_generations", 4))
            extra = {"num_generations": gens, "max_completion_length": int(cfg.get("max_completion_length", 192)),
                     "max_prompt_length": max_len, "beta": float(cfg.get("beta", 0.0)),
                     "per_device_train_batch_size": _grpo_batch(cfg)}
            args = _make_config(GRPOConfig, common, extra, cfg.get("trainer_args"))
            return GRPOTrainer(model=base.model, reward_funcs=get_rewards(cfg.get("reward_funcs") or
                                                                           ["gsm8k_correct", "gsm8k_format"]),
                               args=args, train_dataset=ds, processing_class=base.tokenizer,
                               optimizers=(st.optimizer, st.scheduler), callbacks=[_Stop()])
        raise ValueError(f"unknown trainer {kind!r} (use sft, dpo or grpo)")

    # ------------------------------------------------------------------ evaluation

    def _evaluate(self, kind: str, base: _Base, st: _Run) -> dict[str, list[float]]:
        import torch

        model, tok = base.model, base.tokenizer
        model.eval()
        try:
            with torch.no_grad():
                if kind == "sft":
                    return {"eval_loss": self._eval_sft(model, tok, st)}
                if kind == "dpo":
                    return self._eval_dpo(model, tok, st)
                if kind == "grpo":
                    return self._eval_grpo(model, tok, st)
        finally:
            model.train()
        return {}

    def _render(self, tok, messages, add_generation_prompt=False) -> str:
        if isinstance(messages, str):
            return messages
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)

    def _seq_logprob(self, model, tok, prompt_text: str, full_text: str, max_len: int) -> tuple[float, int]:
        """Sum log-prob and token count of the completion part of ``full_text``."""
        import torch

        p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        f_ids = tok(full_text, add_special_tokens=False)["input_ids"][:max_len]
        n_prompt = min(len(p_ids), len(f_ids) - 1)
        ids = torch.tensor([f_ids], device=model.device)
        logits = model(input_ids=ids).logits[0, :-1].float()
        logp = torch.log_softmax(logits, -1)
        tgt = ids[0, 1:]
        tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[max(0, n_prompt - 1):]
        return float(tok_lp.sum()), int(tok_lp.numel())

    def _eval_sft(self, model, tok, st: _Run) -> list[float]:
        max_len = int(st.config.get("max_seq_len", 512))
        out = []
        for row in self.eval_dataset:
            msgs = row.get("messages")
            if msgs:
                prompt = self._render(tok, msgs[:-1], add_generation_prompt=True)
                full = self._render(tok, msgs)
            else:
                prompt, full = "", row["text"]
            lp, n = self._seq_logprob(model, tok, prompt, full, max_len)
            if n:
                out.append(-lp / n)
        return out

    def _eval_dpo(self, model, tok, st: _Run) -> dict[str, list[float]]:
        max_len = int(st.config.get("max_seq_len", 512))
        beta = float(st.config.get("beta", 0.1))
        acc, margin = [], []
        for row in self.eval_dataset:
            prompt = self._render(tok, row["prompt"], add_generation_prompt=True) if not isinstance(
                row["prompt"], str) else row["prompt"]
            ch = prompt + (row["chosen"][-1]["content"] if isinstance(row["chosen"], list) else row["chosen"])
            rj = prompt + (row["rejected"][-1]["content"] if isinstance(row["rejected"], list) else row["rejected"])
            pc, _ = self._seq_logprob(model, tok, prompt, ch, max_len)
            pr, _ = self._seq_logprob(model, tok, prompt, rj, max_len)
            with model.disable_adapter():
                rc, _ = self._seq_logprob(model, tok, prompt, ch, max_len)
                rr, _ = self._seq_logprob(model, tok, prompt, rj, max_len)
            m = beta * ((pc - rc) - (pr - rr))
            margin.append(m)
            acc.append(1.0 if m > 0 else 0.0)
        return {"reward_accuracy": acc, "reward_margin": margin}

    def _eval_grpo(self, model, tok, st: _Run) -> dict[str, list[float]]:
        cfg = st.config
        rewards = get_rewards(cfg.get("reward_funcs") or ["gsm8k_correct", "gsm8k_format"])
        max_new = int(self.grpo_eval_max_tokens or cfg.get("max_completion_length", 192))
        out: dict[str, list[float]] = {"eval_reward": []}
        old_side, tok.padding_side = tok.padding_side, "left"  # the tokenizer is shared: restore after
        try:
            self._grpo_batches(model, tok, rewards, max_new, out)
        finally:
            tok.padding_side = old_side
        return out

    def _grpo_batches(self, model, tok, rewards, max_new: int, out: dict) -> None:
        rows = self.eval_dataset
        for i in range(0, len(rows), self.eval_batch_size):
            batch = rows[i:i + self.eval_batch_size]
            prompts = [self._render(tok, r["prompt"], add_generation_prompt=True) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            completions = [[{"role": "assistant", "content": t}] for t in texts]
            cols = {k: [r.get(k) for r in batch] for k in batch[0] if k != "prompt"}
            total = [0.0] * len(batch)
            for fn in rewards:
                vals = fn(completions, **cols)
                out.setdefault(f"eval_{fn.__name__}", []).extend(float(v) for v in vals)
                total = [a + float(b) for a, b in zip(total, vals)]
            out["eval_reward"].extend(total)


def _retry(fn, *args, attempts: int = 3, **kwargs):
    """Hub downloads fail transiently now and then; don't lose a run to one blip."""
    for i in range(attempts):
        try:
            return fn(*args, **kwargs)
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(2 * (i + 1))


def _grpo_batch(cfg: dict) -> int:
    """Completions per device batch: a multiple of num_generations."""
    gens = int(cfg.get("num_generations", 4))
    return max(gens, int(cfg.get("batch_size", gens)) // gens * gens)


def _dtype():
    import torch

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _make_config(cls, common: dict, specific: dict, user: dict | None):
    """Build a TRL config, keeping only fields this TRL version knows (names change between versions)."""
    known = {f.name for f in fields(cls)}
    merged = {**common, **specific, **(user or {})}
    dropped = [k for k in merged if k not in known]
    if dropped:
        log.debug("ignoring %s fields not in this TRL version: %s", cls.__name__, dropped)
    return cls(**{k: v for k, v in merged.items() if k in known})


def _move_optimizer_state(optimizer, device: str) -> None:
    import torch

    for state in optimizer.state.values():
        for k, v in list(state.items()):
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device, non_blocking=True)


def _float32():
    import torch

    return torch.float32
