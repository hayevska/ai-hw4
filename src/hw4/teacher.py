"""S3: teacher data from Qwen3-4B (no thinking) with rejection sampling.

For every problem the teacher samples solutions in the SFT target format
(short Ukrainian reasoning + a Python program).  A sample is kept only if the
executed program's canonical output equals the known answer; up to
``--keep`` shortest correct samples per problem are kept.

Sources: ``real`` = train minus val; ``synth`` = a CSV from ``hw4.synth``.
Outputs: ``teacher_<source>.jsonl``, ``teacher_<source>_status.csv`` (per problem,
used to resume) and ``teacher_<source>_passrate.csv`` (per skill, written at the end).

Example: python -m hw4.teacher --source real --backend hf:float16 --out-dir out/s3_teacher
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import pandas as pd

from hw4.backends import BackendSpec, GenParams, encode_chat, load_backend
from hw4.config import TEACHER_MODEL, run_sizes, setup_logging
from hw4.data import load_train, split_train_val
from hw4.prompts import teacher_messages
from hw4.sandbox import extract_program, run_many

log = logging.getLogger(__name__)
TEACHER_TEMPERATURE = 0.7
TEACHER_TOP_P = 0.8
CHUNK = 256
ROW_FIELDS = ("id", "skill", "skill_title", "statement", "answer")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_CODE_END_RE = re.compile(r"```(?:python|py)?[ \t]*\n.*?```", re.DOTALL | re.IGNORECASE)


def clean_target(text: str) -> str | None:
    """Reasoning plus the last code block; text after the code is dropped."""
    text = _THINK_RE.sub("", text).strip()
    blocks = list(_CODE_END_RE.finditer(text))
    if not blocks:
        return None
    reasoning = text[: blocks[-1].start()].strip()
    return f"{reasoning}\n{blocks[-1].group(0)}".strip() if reasoning else None


def select_samples(outputs: list[str], gold: str, keep: int) -> list[str]:
    """Correct, cleaned, de-duplicated samples, shortest first."""
    targets = [clean_target(t) for t in outputs]
    answers = run_many([extract_program(t) if t else None for t in targets])
    correct = {t for t, a in zip(targets, answers) if t and a == gold}
    return sorted(correct, key=lambda t: (len(t), t))[:keep]


def load_source(source: str, synth_csv: Path | None, limit: int | None) -> pd.DataFrame:
    if source == "real":
        rows, _ = split_train_val(load_train())
    else:
        if synth_csv is None:
            raise ValueError("--synth-csv is required for source=synth")
        rows = pd.read_csv(synth_csv, dtype=str, keep_default_na=False)
    rows = rows.sort_values("id").reset_index(drop=True)
    return rows.head(limit) if limit else rows


def build(rows: pd.DataFrame, spec: BackendSpec, samples: int, keep: int, out_dir: Path, source: str) -> pd.DataFrame:
    """Generate in chunks, appending kept samples and per-problem status; resumes from earlier chunks."""
    data_path = out_dir / f"teacher_{source}.jsonl"
    status_path = out_dir / f"teacher_{source}_status.csv"
    seen = set(pd.read_csv(status_path, dtype=str)["id"]) if status_path.exists() else set()
    todo = rows[~rows["id"].isin(seen)].to_dict("records")
    if todo:
        backend = load_backend(TEACHER_MODEL, spec)
        params = GenParams(max_new_tokens=512, temperature=TEACHER_TEMPERATURE, top_p=TEACHER_TOP_P, n=samples)
        for i in range(0, len(todo), CHUNK):
            chunk = todo[i : i + CHUNK]
            outputs = backend.generate([encode_chat(backend, teacher_messages(r)) for r in chunk], params)
            _append_chunk(chunk, outputs, keep, data_path, status_path)
            log.info("teacher %s: %d/%d problems", source, i + len(chunk), len(todo))
    status = pd.read_csv(status_path, dtype=str)
    status["solved"] = status["solved"] == "True"
    return (
        status.groupby("skill")["solved"].agg(n="size", solved="sum")
        .assign(pass_rate=lambda d: (d["solved"] / d["n"]).round(4)).reset_index()
    )


def _append_chunk(chunk: list[dict], outputs: list[list[str]], keep: int, data_path: Path, status_path: Path) -> None:
    kept, status = [], []
    for row, texts in zip(chunk, outputs):
        chosen = select_samples(texts, row["answer"], keep)
        kept.extend({**{k: row[k] for k in ROW_FIELDS}, "target": t} for t in chosen)
        status.append({"id": row["id"], "skill": row["skill"], "solved": bool(chosen)})
    with open(data_path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    pd.DataFrame(status).to_csv(status_path, mode="a", header=not status_path.exists(), index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Teacher generation with rejection sampling.")
    parser.add_argument("--source", choices=["real", "synth"], required=True)
    parser.add_argument("--synth-csv", type=Path, default=None)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--samples", type=int, default=run_sizes().teacher_samples)
    parser.add_argument("--keep", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    setup_logging()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_source(args.source, args.synth_csv, args.limit)
    per_skill = build(rows, BackendSpec.parse(args.backend), args.samples, args.keep, args.out_dir, args.source)
    per_skill.to_csv(args.out_dir / f"teacher_{args.source}_passrate.csv", index=False)
    print(f"teacher {args.source}: {int(per_skill['solved'].sum())}/{len(rows)} problems solved")


if __name__ == "__main__":
    main()
