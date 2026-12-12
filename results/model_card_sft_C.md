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

# hw4-ukrainian-math-lora-c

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
- real (2118 examples from 1085 problems; 26 skills): teacher samples for train.csv minus the validation split, all skills except D-MUL10, F-MIXED, N-ROUND (round 1: 4 samples per problem, up to 2 kept)
- real_weak (162 examples from 94 problems; per skill: D-MUL10 54, F-MIXED 42, N-ROUND 66): teacher samples for the train problems of D-MUL10, F-MIXED, N-ROUND: round-1 samples merged with a new run of 16 samples per problem, up to 3 distinct programs per problem
- rational_real (66 examples from 36 problems; per skill: D-MUL10 11, F-MIXED 20, N-DIVREM 27, N-ROUND 3, P-PCT 5): rationalized samples for train problems the teacher never solved (all skills): the prompt contains the gold answer from train.csv; kept only if the executed program prints exactly that answer and does not write the answer (or its numerator) as a number absent from the statement, and the text does not mention a given answer
- targeted (1104 examples from 1104 problems; per skill: D-MUL10 422, F-MIXED 435, N-ROUND 247): targeted synthetic problems for D-MUL10, F-MIXED, N-ROUND from our own generators written from scratch (src/hw4/synth, seed 1042, 600 per skill; more wordings and place values, whole number : 10/100/1000 gives a fraction as in train.csv; answers computed with exact arithmetic by our code; problems with the same skill and numbers as a train row are excluded); teacher 2 samples per problem, 1 kept
- rational_targeted (405 examples from 405 problems; per skill: D-MUL10 178, F-MIXED 163, N-ROUND 64): rationalized samples (same filter as above) for targeted synthetic problems the teacher did not solve
- total: 3855 examples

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
- optimizer steps: 482 (4 skipped by the fp16 loss scaler), train tokens: 1368348, final loss: 0.1017, status: completed, minutes: 50.2 on one T4

## Evaluation
Exact-match accuracy of the normalized answer on a fixed validation split of 300 rows from
train.csv (stratified by skill, seed 42; never used for training):
- greedy decoding: 0.9867
- self-consistency (k=5 samples, temperature 0.7, majority vote): n/a

## Comparison with sft_A (round-1 adapter) and acceptance rule
- val, greedy: 296/300 vs sft_A 294/300; rows only sft_A right 3, only this adapter right 5
- weak-skill val rows (D-MUL10, F-MIXED, N-ROUND): 30/31 vs 25/31
- skills with fewer correct val rows than sft_A: N-DIVREM 8/11 vs 11/11
- synthetic held-out set (seed 2042, our generators; weaker evidence than val): 281/300 vs 193/300
- acceptance rule fixed before the run: rejected (failed check: no_skill_loses_more_than_1_row)
