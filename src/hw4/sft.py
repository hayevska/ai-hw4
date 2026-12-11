"""S4: LoRA SFT with transformers + peft and a small custom training loop.

Frozen base weights in fp16, LoRA parameters in fp32, fp16 autocast with a
loss scaler, gradient checkpointing, loss only on the assistant answer.
Precision ``float16res`` (default) keeps Gemma 3's residual stream in fp32 to
avoid fp16 overflow (see ``hw4.backends``); ``bfloat16`` is the slow fallback.  The adapter is
saved after every epoch (``epoch<N>/``) and at the end (``final/``).
If the loss is non-finite for ``NAN_PATIENCE`` micro-batches in a row, or the
loss scaler skips ``OVERFLOW_PATIENCE`` optimizer steps in a row (inf gradients),
the run aborts with exit code 3 so the caller can retry with another precision.

Example: python -m hw4.sft --base mamay --data a.jsonl --out-dir adapters/A --precision float16
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hw4.config import MODELS, SEED, run_sizes, setup_logging
from hw4.prompts import sft_messages

log = logging.getLogger(__name__)
NAN_EXIT_CODE = 3
NAN_PATIENCE = 3
OVERFLOW_PATIENCE = 12
DENSE_LOG_STEPS = 20  # runs this short log every step
IGNORE_INDEX = -100
LORA_TARGETS = r"^(?!.*(vision|multi_modal)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


@dataclass(frozen=True)
class TrainConfig:
    base: str
    data: tuple[str, ...]
    out_dir: str
    precision: str = "float16res"
    epochs: int = 2
    max_steps: int | None = None
    time_cap_min: float = 120.0
    lr: float = 2e-4
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    micro_batch: int = 2
    grad_accum: int = 8
    max_len: int = 768
    warmup_ratio: float = 0.03
    log_every: int = 10
    seed: int = SEED


def read_examples(paths: tuple[str, ...]) -> list[dict]:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def tokenize_example(tokenizer: Any, row: dict, max_len: int) -> dict | None:
    """input_ids + labels masked to the assistant part; None if too long or misaligned."""
    prompt_msgs = sft_messages(row)
    full_msgs = [*prompt_msgs, {"role": "assistant", "content": row["target"]}]
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_len or full_ids[: len(prompt_ids)] != prompt_ids:
        return None
    labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "labels": labels}


def make_batches(examples: list[dict], micro_batch: int, rng: random.Random) -> list[list[dict]]:
    """Shuffle, then group similar lengths inside windows to reduce padding."""
    order = examples[:]
    rng.shuffle(order)
    window = micro_batch * 16
    batches = []
    for i in range(0, len(order), window):
        chunk = sorted(order[i : i + window], key=lambda e: len(e["input_ids"]))
        batches.extend(chunk[j : j + micro_batch] for j in range(0, len(chunk), micro_batch))
    rng.shuffle(batches)
    return batches


def _pad(seq: list[int], value: int, width: int) -> list[int]:
    return seq + [value] * (width - len(seq))


def collate(batch: list[dict], pad_id: int, with_token_types: bool, torch: Any) -> dict:
    """Right-padded tensors; Gemma 3 multimodal models also get all-text token_type_ids."""
    width = max(len(e["input_ids"]) for e in batch)
    out = {
        "input_ids": torch.tensor([_pad(e["input_ids"], pad_id, width) for e in batch]),
        "labels": torch.tensor([_pad(e["labels"], IGNORE_INDEX, width) for e in batch]),
        "attention_mask": torch.tensor([_pad([1] * len(e["input_ids"]), 0, width) for e in batch]),
    }
    if with_token_types:
        out["token_type_ids"] = torch.zeros_like(out["input_ids"])
    return out


def lr_factor(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def build_model(cfg: TrainConfig, torch: Any) -> tuple[Any, Any, bool]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    from hw4.backends import is_multimodal, load_causal_lm

    name = MODELS.get(cfg.base, cfg.base)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = load_causal_lm(name, cfg.precision, device_map={"": 0}, attn_implementation="eager")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout, target_modules=LORA_TARGETS,
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    return model, tokenizer, is_multimodal(name)


def train(cfg: TrainConfig) -> dict:
    import torch

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    start = time.monotonic()
    model, tokenizer, multimodal = build_model(cfg, torch)
    examples = [e for row in read_examples(cfg.data) if (e := tokenize_example(tokenizer, row, cfg.max_len))]
    if not examples:
        raise RuntimeError("no training examples left after tokenization")
    rng = random.Random(cfg.seed)
    steps_per_epoch = math.ceil(len(examples) / (cfg.micro_batch * cfg.grad_accum))
    total_steps = cfg.max_steps or steps_per_epoch * cfg.epochs
    log.info("examples %d, steps/epoch %d, total steps %d", len(examples), steps_per_epoch, total_steps)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    warmup = max(1, int(cfg.warmup_ratio * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, total_steps, warmup))
    use_scaler = cfg.precision in ("float16", "float16res")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    amp_dtype = torch.float16 if use_scaler else getattr(torch, cfg.precision)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out = Path(cfg.out_dir)
    state = {"step": 0, "epochs_done": 0, "losses": [], "bad": 0, "stopped": "completed", "tokens": 0,
             "skipped": 0, "skipped_in_row": 0}
    model.train()
    state["train_start"] = time.monotonic()
    log.info("model and data ready in %.0fs", state["train_start"] - start)

    for epoch in range(cfg.epochs):
        batches = make_batches(examples, cfg.micro_batch, rng)
        for i, batch in enumerate(batches):
            inputs = {k: v.to(model.device) for k, v in collate(batch, pad_id, multimodal, torch).items()}
            state["tokens"] += int(inputs["attention_mask"].sum())
            with torch.autocast("cuda", dtype=amp_dtype):
                loss = model(**inputs).loss / cfg.grad_accum
            if not torch.isfinite(loss):
                state["bad"] += 1
                optimizer.zero_grad(set_to_none=True)
                if state["bad"] >= NAN_PATIENCE:
                    state["stopped"] = "nan"
                    return _finish(model, tokenizer, out, cfg, state, start)
                continue
            state["bad"] = 0
            scaler.scale(loss).backward()
            state["losses"].append(loss.item() * cfg.grad_accum)
            if (i + 1) % cfg.grad_accum and i + 1 != len(batches):
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not _optimizer_step(optimizer, scaler, scheduler, state):
                if state["skipped_in_row"] >= OVERFLOW_PATIENCE:
                    state["stopped"] = "nan"
                    return _finish(model, tokenizer, out, cfg, state, start)
            state["step"] += 1
            _log_progress(state, cfg, total_steps, start, scheduler)
            if state["step"] >= total_steps:
                break
            if time.monotonic() - start > cfg.time_cap_min * 60:
                state["stopped"] = "time_cap"
                return _finish(model, tokenizer, out, cfg, state, start)
        state["epochs_done"] = epoch + 1
        model.save_pretrained(out / f"epoch{epoch + 1}")
        if state["step"] >= total_steps:
            break
    return _finish(model, tokenizer, out, cfg, state, start)


def _optimizer_step(optimizer: Any, scaler: Any, scheduler: Any, state: dict) -> bool:
    """One optimizer step through the loss scaler; False if it was skipped because of inf gradients."""
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    if scaler.is_enabled() and scaler.get_scale() < scale:
        state["skipped"] += 1
        state["skipped_in_row"] += 1
        return False
    state["skipped_in_row"] = 0
    scheduler.step()
    return True


def _log_progress(state: dict, cfg: TrainConfig, total: int, start: float, scheduler: Any) -> None:
    every = 1 if total <= DENSE_LOG_STEPS else cfg.log_every
    if state["step"] % every and state["step"] not in (1, total):
        return
    recent = state["losses"][-every * cfg.grad_accum :]
    elapsed = time.monotonic() - state["train_start"]
    log.info("step %d/%d loss %.4f lr %.2e skipped %d %.0fs %.0f tok/s", state["step"], total,
             sum(recent) / max(1, len(recent)), scheduler.get_last_lr()[0], state["skipped"], elapsed,
             state["tokens"] / max(elapsed, 1e-6))


def _finish(model: Any, tokenizer: Any, out: Path, cfg: TrainConfig, state: dict, start: float) -> dict:
    if state["stopped"] != "nan":
        model.save_pretrained(out / "final")
        tokenizer.save_pretrained(out / "final")
    tail = state["losses"][-50:]
    meta = {
        "config": asdict(cfg),
        "status": state["stopped"],
        "steps": state["step"],
        "epochs_done": state["epochs_done"],
        "final_loss": round(sum(tail) / len(tail), 4) if tail else None,
        "minutes": round((time.monotonic() - start) / 60, 1),
        "train_tokens": state["tokens"],
        "skipped_steps": state["skipped"],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT on teacher data.")
    parser.add_argument("--base", required=True, help="alias (gemma, mamay) or hub id")
    parser.add_argument("--data", required=True, nargs="+", help="teacher jsonl files")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--precision", choices=["float16", "float16res", "bfloat16"], default="float16res")
    parser.add_argument("--epochs", type=int, default=run_sizes().sft_epochs)
    parser.add_argument("--max-steps", type=int, default=run_sizes().sft_max_steps)
    parser.add_argument("--time-cap-min", type=float, default=120.0)
    args = parser.parse_args()
    setup_logging()
    cfg = TrainConfig(base=args.base, data=tuple(args.data), out_dir=args.out_dir, precision=args.precision,
                      epochs=args.epochs, max_steps=args.max_steps, time_cap_min=args.time_cap_min)
    meta = train(cfg)
    print(f"sft {args.out_dir}: {meta['status']} steps={meta['steps']} loss={meta['final_loss']}")
    if meta["status"] == "nan":
        sys.exit(NAN_EXIT_CODE)


if __name__ == "__main__":
    main()
