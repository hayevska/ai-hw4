# How to run

## Local (CPU only)

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q                        # unit tests (data in data/<competition>/)
PYTHONPATH=src .venv/bin/python -m hw4.data          # creates the fixed val split once (already in results/val_ids.txt)
PYTHONPATH=src .venv/bin/python -m hw4.synth --out data/synth.csv   # 3000 synthetic problems
.venv/bin/python scripts/build_notebooks.py          # regenerates notebooks/*.ipynb
```

Seeds: split 42, generators 42, sampling/training 42 (`hw4.config.SEED`).

## Kaggle (GPU)

Prerequisites: the repo is pushed to the public GitHub repository (the notebooks clone it); the Hugging
Face account of `HF_TOKEN` has access to `google/gemma-3-4b-it` (gated, accept the license once) and
`INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`.

Notebook settings: Accelerator **GPU T4 x2**, Internet **on**, Add Input → competition
*ukrainian-school-math-slm-hw4-ucu-ai-2026*, Add-ons → Secrets → attach **HF_TOKEN**.

| order | notebook | what it does | time |
|-------|----------|--------------|------|
| 1 | `notebooks/00_env_check.ipynb` | GPU, package versions, unit tests | 3 min |
| 2 | `notebooks/10_pipeline_smoke.ipynb` | every stage on tiny subsets (SMOKE=1) | ~30-35 min |
| 3 | `notebooks/10_overnight_pipeline.ipynb` | full run, 10 h budget | 4.3 h on 2026-12-11 with float16res (S1 hit its 75 min cap); ~7 h in bf16; capped at 10 h |

Run 2 and 3 with **Save Version → Save & Run All (Commit)**. When the version finishes, open it →
**Output** and download the files listed below.

Resume after an interrupted run: create a new version of the same notebook, Add Input → *Notebook
Output* of the interrupted version, and set `RESUME_DIR` in the config cell to that input folder.
Finished stages are skipped; partly finished inference/teacher steps continue where they stopped.

Run only some stages: set `STAGES` in the config cell (e.g. `"s0,s4,s5"`); selected stages always
rerun, the others are not touched. Typical use: SFT check in SMOKE mode with `RESUME_DIR` = output of
an earlier smoke run (it provides the teacher data) and `STAGES="s0,s4,s5"` (~10-15 min).

## Pipeline stages (`python -m hw4.pipeline`), in run order

| id | stage | content | outputs in /kaggle/working |
|----|-------|---------|----------------------------|
| s0 | s0_smoke | precision per model: hf:float16res > hf:bfloat16; vLLM venv + check for the teacher | `s0_smoke/backends.json`, `s0_smoke/*.json` |
| s1 | s1_fallback | cot, direct, pot on val for both models (course minimum, per-skill accuracy); the best one on test (default: mamay cot); fails if the test run does not finish within the 75 min cap (happened for gemma cot on 2026-12-11) | `submission_fallback.csv` |
| s3 | s3_teacher | Qwen3-4B (no thinking) solutions, rejection sampling | `s3_teacher/teacher_{real,synth}.jsonl`, `*_passrate.csv`, `synth.csv` |
| s4 | s4_sft | LoRA A (real) and B (real + synthetic) on the better base model | `adapters/sft_{A,B}/{epoch*,final}/`, `train_meta.json` |
| s5 | s5_eval_sft | A and B on val, greedy and self-consistency (k=5) | `results/sft_*_metrics.json` |
| s6 | s6_final | best single-pass config (by val) on test; its self-consistency variant on test only if it beats it on val by more than `SC_MIN_GAIN` (1 point), else a copy; always writes both files | `submission_single.csv`, `submission_sc.csv` |
| s2 | s2_prompting | fewshot, plan for both models; self-consistency (k=3) + cot_pot only for the best of cot/pot; skipped if time is short | `results/<model>__<strategy>_*` |
| s6b | s6b_refresh | s6 again in case s2 found a better config | same files as s6 |
| s7 | s7_upload | adapter behind `submission_single.csv` (else best greedy SFT run) to the HF Hub (private repo) | `results/model_card.md` |

All val runs write `preds/<tag>__<strategy>__val.csv`, `results/<tag>__<strategy>_{metrics.json,per_skill.csv,errors.csv}`.
Always written: `results/summary.json` (val accuracy of every run, chosen configs, stage timings,
failures, throughput), `results/gen_stats.jsonl` (tokens/s, batch sizes, output lengths per run),
`results/experiment_log.csv`, `pipeline.log`, `logs/<job>.log`, `<stage>/stage_manifest.json`.

Check a submission locally: `PYTHONPATH=src .venv/bin/python -m hw4.make_submission --check submission_single.csv`.

## After a run (local, CPU)

Download the notebook output into `kaggle_out/` (older outputs: rename to `kaggle_out_old_<time>/`), then:

```bash
PYTHONPATH=src .venv/bin/python -m hw4.make_submission --check kaggle_out/submission_single.csv
PYTHONPATH=src .venv/bin/python -m hw4.make_submission --check kaggle_out/submission_sc.csv
PYTHONPATH=src .venv/bin/python scripts/make_report_assets.py --run-dir kaggle_out   # tables in results/, PNGs in results/figures/
```

Re-upload an adapter with its card (needs `huggingface_hub` and a write `HF_TOKEN` in the environment;
the repo stays private until you switch it to public on the Hub):

```bash
PYTHONPATH=src .venv/bin/python -m hw4.hf_upload --adapter kaggle_out/adapters/sft_A/final \
    --meta kaggle_out/adapters/sft_A/train_meta.json --base gemma --val-acc 0.98 --val-acc-sc 0.9767 \
    --teacher-dir kaggle_out/s3_teacher --card-out results/model_card_sft_A.md
```

Add `--card-only` to write the card without uploading.

## Round 2 (targeted data for N-ROUND, D-MUL10, F-MIXED)

Stages r1..r5 continue from the full round-1 output; `submission_single.csv` and sft_A are never
changed. Run C goes to test only if the fixed rule in `src/hw4/round2.py` accepts it: at most 1 correct val
row fewer than sft_A overall (>= 293/300), at least +2 correct rows on the 31 weak-skill val rows, and no
single skill loses more than 1 row. The synthetic held-out result is reported but not part of the rule.

| order | notebook | config cell (already set) | time on 2x T4 |
|-------|----------|---------------------------|---------------|
| 1 | `notebooks/20_round2_smoke.ipynb` | `SMOKE="1"`, `STAGES="s0,r1,r2,r3,r4,r5"`, `RESUME_DIR="/kaggle/input"`, budget 1 h | ~15-20 min |
| 2 | `notebooks/20_round2.ipynb` | `SMOKE="0"`, `STAGES="s0,r1,r2,r3,r4,r5"`, `RESUME_DIR="/kaggle/input"`, budget 4 h | ~2 h |
| 3 (optional) | `notebooks/21_round2_test_candidate.ipynb` | `SMOKE="0"`, `STAGES="r5"`, `RESUME_DIR="/kaggle/input"`, `ROUND2_FORCE_TEST="1"`, budget 1 h; input: output of notebook 2 only | ~15 min |

All: same Kaggle settings as above. Notebooks 1-2: Add Input → *Notebook Output* of the full
`10_overnight_pipeline` version; notebook 3: the output of notebook 2 instead (attach only that one output: `RESUME_DIR` is searched up to 3 folders deep
for `results/summary.json`, the first match is restored). In SMOKE mode r5 runs on 20 test rows even if C is
rejected (to check the code path); in the full run it runs only if C is accepted, or with
`ROUND2_FORCE_TEST="1"` (notebook 3), which writes `submission_round2.csv` and marks it in
`r5_round2/stage_manifest.json` as "candidate, rejected by rule: <failed checks>".

Upload run C to its own Hugging Face repo (private; needs `huggingface_hub` and a write `HF_TOKEN`):

```bash
PYTHONPATH=src .venv/bin/python -m hw4.hf_upload --adapter kaggle_out_round2/adapters/sft_C/final \
    --meta kaggle_out_round2/adapters/sft_C/train_meta.json --base gemma --val-acc 0.9867 \
    --data-counts kaggle_out_round2/r3_sft_c/data_counts.csv --decision kaggle_out_round2/r4_eval_c/round2_report.json \
    --repo-name hw4-ukrainian-math-lora-c --card-out results/model_card_sft_C.md
```

Round-2 tables and figure: add `--round2-dir kaggle_out_round2` to `scripts/make_report_assets.py`.

| stage | content | outputs | est. full | 2026-12-12 |
|-------|---------|---------|-----------|------------|
| s0 | vLLM venv for the teacher (model checks are reused from round 1) | `s0_smoke/backends.json` | 2 min | 1.3 min |
| r1 | 600 targeted problems per weak skill (seed 1042) + 100 held-out per skill (seed 2042, disjoint by skill and numbers); teacher x16 on weak-skill train problems (keep up to 3 distinct programs) on GPU 0, teacher x2 on targeted problems on GPU 1 | `r1_teacher/{targeted,synth_eval}.csv`, `teacher_{weak_real,targeted}*` | 15-20 min | 18.9 min |
| r2 | answer-conditioned teacher samples for real problems unsolved in s3 and r1 (all skills) and for unsolved targeted problems; programs that write the given answer are rejected | `r2_rational/teacher_rational_{real,targeted}*` | 10-15 min | 24.3 min |
| r3 | run C: round-1 real data with the weak skills merged (r1 + s3, distinct programs) + r2 + targeted; sft_A settings | `r3_sft_c/{train_C.jsonl,data_counts.csv}`, `adapters/sft_C/` | 55-65 min | 50.4 min |
| r4 | C greedy on val; A and C greedy on the held-out set; acceptance rule | `r4_eval_c/{round2_report.json,per_skill_*.csv}` | 8 min | 5.5 min |
| r5 | if accepted, or with `ROUND2_FORCE_TEST=1`: C greedy on test | `submission_round2.csv` | 12 min | skipped (rejected); forced in notebook 3 |

Download the output of notebook 2 into `kaggle_out_round2/` and of notebook 3 into `kaggle_out_round2_test/`
(round 1 stays in `kaggle_out/`), then check:
`PYTHONPATH=src .venv/bin/python -m hw4.make_submission --check kaggle_out_round2_test/submission_round2.csv`.

Report figures: `scripts/make_report_assets.py` writes them to `results/figures/`; copies with descriptive
names are in `images/`.
