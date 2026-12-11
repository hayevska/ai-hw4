---
base_model: google/gemma-3-4b-it
library_name: peft
license: gemma
language:
- uk
tags:
- lora
- math
- program-of-thought
---

# hw4-ukrainian-math-lora

LoRA adapter for `google/gemma-3-4b-it` that solves Ukrainian grade-5 math word problems (course homework HW4,
Kaggle competition *ukrainian-school-math-slm-hw4-ucu-ai-2026*). The model writes a short Ukrainian
explanation followed by a Python program; the program is executed and its last printed value is
the answer.

## Usage
- Prompt: system and user messages below, Gemma chat template.
- Decoding: greedy, at most 320 new tokens.
- Answer: the last fenced Python block is run in a restricted sandbox (only `fractions`, `decimal`,
  `math` imports, 2 s CPU limit); its last printed line is normalized to an integer, a decimal with a
  dot, or a reduced fraction `a/b`.

System: "Розв'яжи задачу з математики 5 класу: коротко поясни розв'язання українською (2–4 рядки), потім дай програму Python, яка друкує відповідь."
User: "Тема: <skill title>\nЗадача: <statement>"

## Training data
- Real (teacher_real.jsonl, 2264 examples from 1162 problems): train.csv of the competition minus the validation split; gold answers from train.csv. Teacher: 4 samples per problem, up to 2 kept.
- Synthetic: not used.

Teacher: `Qwen/Qwen3-4B` in non-thinking mode, temperature 0.7, top-p 0.8,
at most 512 new tokens, prompted for the same output format. A teacher sample is kept only if its
executed program prints the known answer (rejection sampling); the shortest correct samples are kept.

## Training setup
- rank: 16
- alpha: 32
- dropout: 0.05
- lr: 0.0002
- warmup_ratio: 0.03
- epochs: 2
- micro_batch: 2
- grad_accum: 8
- max_len: 768
- precision: float16res
- seed: 42
- LoRA targets: q/k/v/o and gate/up/down projections of the language model (vision tower frozen)
- optimizer: AdamW (weight decay 0), linear warmup then cosine decay; loss on the assistant part only
- precision float16res: fp16 weights and matmuls, fp32 residual stream (Kaggle T4)
- optimizer steps: 284 (4 skipped by the fp16 loss scaler), train tokens: 758508, final loss: 0.0984, status: completed, minutes: 30.6 on one T4

## Evaluation
Exact-match accuracy of the normalized answer on a fixed validation split of 300 rows from
train.csv (stratified by skill, seed 42; never used for training):
- greedy decoding: 0.9800
- self-consistency (k=5 samples, temperature 0.7, majority vote): 0.9767
