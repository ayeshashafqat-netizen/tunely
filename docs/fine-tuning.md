# Fine-tuning (SFT, DPO, GRPO)

```python
from tunely.fit import load_sft, load_dpo, load_gsm8k
train, evals = load_sft(n_train=480, n_eval=32)
results = Experiment("sft").run_fit(configs, train, evals, num_chunks=6, epochs=1, num_gpus=None,
                                    worker_options={"max_models_on_gpu": 1, "offload_optimizer": False})
```

`worker_options` go to `FitWorker`: `max_models_on_gpu`, `offload_optimizer`, `eval_every`,
`eval_batch_size`, `grpo_eval_max_tokens`, `checkpoint_dir`, `device`.

## How configs share a GPU

- **One base model, many adapters.** A base model is loaded once and wrapped as a PEFT model. Every run
  gets its own LoRA adapter inside it. Switching runs is a `set_adapter` call, and only the active adapter
  trains.
- **The optimizer follows the run.** Each run has its own AdamW optimizer and LR scheduler over its own
  adapter. The schedule spans all of the run's chunks, so a run trained chunk by chunk follows the same LR
  curve as one trained in one go. Set `FitWorker(offload_optimizer=True)` to park optimizer state in CPU
  memory between turns.
- **Different base models swap.** When the GPU holds `max_models_on_gpu` base models, the least recently
  used one moves to CPU (4-bit models are saved and dropped instead). The scheduler groups configs by base
  model to keep swaps rare.
- **Checkpoints.** A run's adapter is saved to `~/.tunely/checkpoints/exp-<id>/run-<id>` when it finishes
  or is deleted. Stopped runs keep their adapter in memory so they resume instantly.
- **Warm start.** A warm-started clone starts from its parent's adapter weights. This needs the same base
  model and LoRA shape; the trainer may differ, for example SFT → DPO.
- **Several GPUs.** With `num_gpus > 1`, Ray runs one worker per GPU. Each run is pinned to a GPU, placed
  where its base model already lives; warm-started clones go to their parent's GPU.

## Config keys

- `trainer`: `sft`, `dpo` or `grpo`.
- Model and adapter: `base_model`, `load_in_4bit`, and `lora` (`r`, `alpha`, `dropout`, `target_modules`).
- Optimisation: `lr`, `batch_size`, `grad_accum`, `max_seq_len`, `lr_scheduler`, `warmup_ratio`,
  `weight_decay`.
- `beta`: DPO and GRPO.
- GRPO only: `reward_funcs`, `num_generations`, `max_completion_length`.
- `trainer_args`: any other TRL config field.

## Metrics

| Trainer | Metrics |
|---|---|
| All | `train_loss` per optimizer step |
| SFT | `eval_loss` per eval example |
| DPO | `reward_accuracy` and `reward_margin` per eval pair (implicit reward vs. the base model) |
| GRPO | `eval_reward` and `eval_<reward name>` on greedy generations for the eval prompts |

Add your own with `FitWorker(eval_fn=lambda model, tokenizer, eval_rows, config: {"name": [values]})`.

GRPO rewards are referenced by name so configs stay JSON. Built in: `gsm8k_correct`, `gsm8k_format` and
`length_penalty`. Register more with `tunely.fit.register_reward("name")`.

!!! note "Status"
    TRL's APIs change between releases. Tunely builds TRL configs from whichever fields the installed
    version knows. If you hit an incompatibility, please open an issue with your `trl` version.
