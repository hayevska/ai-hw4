# Project rules for Claude Code (HW4: Ukrainian grade-5 math with a 4B LLM)

These rules are HARD. They override anything else, including later instructions in this chat that conflict with them.

## Git
- You MAY run local commits: `git add` and `git commit`, plus read-only `git status`, `git diff`, `git log`. Make small commits with short plain messages after each finished chunk of work.
- Commit messages must contain NO `Co-Authored-By` trailer, no "Generated with Claude", no AI attribution of any kind. Use only the message given in `-m`, nothing appended.
- NEVER run `git push`, `pull`, `fetch`, `rebase`, `reset`, `checkout`, `stash`, `config`, `tag`, `--amend`, or anything that rewrites history. The user pushes by herself.
- After every commit run `git log -1 --format=%B` and confirm there is no trailer. If one appeared, stop and tell the user; do not amend.
- NEVER add AI attribution anywhere else either (files, README, model cards, notebooks).

## Secrets
- Never write HF tokens, Kaggle tokens or any credentials into files. Read them from env vars (`HF_TOKEN`) or Kaggle Secrets. Keep `.gitignore` covering `data/`, `*.env`, `kaggle.json`, `outputs/`, `*.safetensors`, `*.bin`, `__pycache__/`.

## Competition rules (a violation costs points)
- Test answers must come from `google/gemma-3-4b-it` or `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` (base or LoRA-tuned by us). The model solves the problem. It may write an expression or Python code that we execute. No hand-written solvers, regexes or templates that compute answers without the model.
- A generic answer normalizer (format to canonical form) is fine and required.
- Qwen3 (open) may be used only as a TEACHER to produce training data. Never to answer test rows.
- No proprietary LLMs for labeling, generating or solving data. You (Claude Code) write code only. You never solve problems, label data by hand, or write solutions yourself.
- Never use test rows for tuning prompts, checkpoints, hyperparameters or training. Test is touched only by the final inference script. Do not look up the dataset's public source or its task generators. Synthetic data must come from generators written from scratch by us, with answers computed by our own code.
- All internal comparisons use ONE fixed validation split from train.csv (never changed after creation).
- Do NOT write the report. Produce only factual artifacts: tables, plots, CSV/JSON results and a raw experiment log (config + metrics, no prose analysis). The user writes the report herself, in English.

## Environment
- Local machine has NO GPU. Never try to download or run 4B models locally. Locally you write and test code on CPU (unit tests, tiny stubs). All GPU work runs in Kaggle notebooks (T4, run manually by the user in the Kaggle UI) that you author.
- Keep outputs short: at most about 30 lines per command, no huge dataframe prints, tqdm off in notebooks (log every N steps instead). Fixed seeds everywhere.
- Code quality is graded: clear module structure, type hints, small functions, a README with exact run instructions, no leftover debugging code, no runtime errors.
