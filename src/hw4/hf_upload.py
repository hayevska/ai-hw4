"""S7: upload a LoRA adapter with its model card to the Hugging Face Hub.

Runs only if ``HF_TOKEN`` has write access; the repo is created private
(switch visibility on the Hub when ready).  Every failure is reported, never raised.
Training data counts are read from the teacher JSONL files named in ``train_meta.json``;
``--teacher-dir`` points to them when the paths there are not valid on this machine.

Example: python -m hw4.hf_upload --adapter adapters/sft_A/final --meta adapters/sft_A/train_meta.json \
    --base gemma --val-acc 0.98 --val-acc-sc 0.9767 --teacher-dir kaggle_out/s3_teacher
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

from hw4.config import MODELS, SC_TEMPERATURE, TEACHER_MODEL, run_sizes
from hw4.data import VAL_SEED, VAL_SIZE
from hw4.synth.generators import GENERATORS

CARD_TEMPLATE = """---
base_model: {base_id}
library_name: peft
license: gemma
language:
- uk
tags:
- lora
- math
- program-of-thought
---

# {repo_name}

LoRA adapter for `{base_id}` that solves Ukrainian grade-5 math word problems (course homework HW4,
Kaggle competition *ukrainian-school-math-slm-hw4-ucu-ai-2026*). The model writes a short Ukrainian
explanation followed by a Python program; the program is executed and its last printed value is
the answer.

## Usage
- Prompt: system and user messages below, Gemma chat template.
- Decoding: greedy, at most 320 new tokens.
- Answer: the last fenced Python block is run in a restricted sandbox (only `fractions`, `decimal`,
  `math` imports, 2 s CPU limit); its last printed line is normalized to an integer, a decimal with a
  dot, or a reduced fraction `a/b`.

System: "{system}"
User: "Тема: <skill title>\\nЗадача: <statement>"

## Training data
{data}

Teacher: `{teacher_id}` in non-thinking mode, temperature {teacher_t}, top-p {teacher_p},
at most 512 new tokens, prompted for the same output format. A teacher sample is kept only if its
executed program prints the known answer (rejection sampling); the shortest correct samples are kept.

## Training setup
{setup}

## Evaluation
Exact-match accuracy of the normalized answer on a fixed validation split of {val_size} rows from
train.csv (stratified by skill, seed {val_seed}; never used for training):
- greedy decoding: {val_acc}
- self-consistency (k={sc_k} samples, temperature {sc_t}, majority vote): {val_acc_sc}
"""


@dataclass(frozen=True)
class DataSource:
    name: str
    examples: int
    problems: int


def data_sources(meta: dict, teacher_dir: Path | None = None) -> list[DataSource]:
    """Example and problem counts of every training file named in the train meta."""
    sources = []
    for raw in meta.get("config", {}).get("data", []):
        path = teacher_dir / Path(raw).name if teacher_dir else Path(raw)
        if not path.exists():
            sources.append(DataSource(Path(raw).name, -1, -1))
            continue
        ids = [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        sources.append(DataSource(path.name, len(ids), len(set(ids))))
    return sources


def _count(value: int) -> str:
    return "n/a" if value < 0 else str(value)


def render_data(sources: list[DataSource]) -> str:
    sizes = run_sizes()
    lines = []
    for src in sources:
        counts = f"{_count(src.examples)} examples from {_count(src.problems)} problems"
        if "synth" in src.name:
            lines.append(
                f"- Synthetic ({src.name}, {counts}): problems from our own generators written from scratch "
                f"(src/hw4/synth) for {len(GENERATORS)} skills ({', '.join(sorted(GENERATORS))}), "
                f"{sizes.synth_per_skill} problems per skill; statements follow the wording style of the "
                "train statements of the same skill, numbers are random (seed 42), answers are computed "
                "with exact arithmetic (int / Fraction / Decimal) by our code; statements that occur in "
                f"train.csv are excluded. Teacher: {max(1, sizes.teacher_samples // 2)} samples per problem, "
                "1 kept."
            )
        else:
            lines.append(
                f"- Real ({src.name}, {counts}): train.csv of the competition minus the validation split; "
                f"gold answers from train.csv. Teacher: {sizes.teacher_samples} samples per problem, up to 2 kept."
            )
    if not any("synth" in s.name for s in sources):
        lines.append("- Synthetic: not used.")
    return "\n".join(lines)


def render_setup(meta: dict) -> str:
    config = meta.get("config", {})
    keys = ("rank", "alpha", "dropout", "lr", "warmup_ratio", "epochs", "micro_batch", "grad_accum", "max_len",
            "precision", "seed")
    lines = [f"- {k}: {config[k]}" for k in keys if k in config]
    lines += [
        "- LoRA targets: q/k/v/o and gate/up/down projections of the language model (vision tower frozen)",
        "- optimizer: AdamW (weight decay 0), linear warmup then cosine decay; loss on the assistant part only",
        "- precision float16res: fp16 weights and matmuls, fp32 residual stream (Kaggle T4)",
        (f"- optimizer steps: {meta.get('steps')} ({meta.get('skipped_steps', 0)} skipped by the fp16 loss scaler), "
         f"train tokens: {meta.get('train_tokens')}, final loss: {meta.get('final_loss')}, "
         f"status: {meta.get('status')}, minutes: {meta.get('minutes')} on one T4"),
    ]
    return "\n".join(lines)


def _acc(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


def render_card(repo_name: str, base: str, meta: dict, val_acc: float | None, val_acc_sc: float | None,
                sources: list[DataSource]) -> str:
    from hw4.prompts import SFT_SYSTEM
    from hw4.teacher import TEACHER_TEMPERATURE, TEACHER_TOP_P

    return CARD_TEMPLATE.format(
        base_id=MODELS.get(base, base), teacher_id=TEACHER_MODEL, repo_name=repo_name, system=SFT_SYSTEM,
        data=render_data(sources), teacher_t=TEACHER_TEMPERATURE, teacher_p=TEACHER_TOP_P,
        setup=render_setup(meta), val_size=VAL_SIZE, val_seed=VAL_SEED, val_acc=_acc(val_acc),
        sc_k=run_sizes().sc_k, sc_t=SC_TEMPERATURE, val_acc_sc=_acc(val_acc_sc),
    )


def upload(adapter: Path, card: str, repo_name: str) -> str:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        return "skipped: no HF_TOKEN"
    api = HfApi(token=token)
    info = api.whoami()
    role = info.get("auth", {}).get("accessToken", {}).get("role")
    if role == "read":
        return "skipped: token is read-only"
    repo_id = f"{info['name']}/{repo_name}"
    api.create_repo(repo_id, private=True, exist_ok=True)
    (adapter / "README.md").write_text(card, encoding="utf-8")
    api.upload_folder(folder_path=str(adapter), repo_id=repo_id, commit_message="Upload LoRA adapter")
    return f"uploaded: {repo_id} (private)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload a LoRA adapter to the HF Hub.")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--val-acc", type=float, default=None, help="greedy val accuracy")
    parser.add_argument("--val-acc-sc", type=float, default=None, help="self-consistency val accuracy")
    parser.add_argument("--teacher-dir", type=Path, default=None, help="folder of the teacher JSONL files")
    parser.add_argument("--repo-name", default="hw4-ukrainian-math-lora")
    parser.add_argument("--card-out", type=Path, default=None, help="also write the card here")
    parser.add_argument("--card-only", action="store_true", help="write --card-out and do not upload")
    args = parser.parse_args()
    meta = json.loads(args.meta.read_text())
    card = render_card(args.repo_name, args.base, meta, args.val_acc, args.val_acc_sc,
                       data_sources(meta, args.teacher_dir))
    if args.card_out:
        args.card_out.write_text(card, encoding="utf-8")
    if args.card_only:
        return
    try:
        print(upload(args.adapter, card, args.repo_name))
    except Exception as exc:  # upload is optional: report and continue
        print(f"upload failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
