"""S0: check that a (model, backend) pair produces sane output.

Runs greedy CoT on the first N val rows and writes a JSON verdict.  Gemma 3
can overflow in fp16 and then emits empty or garbled text; such a backend
fails the check and the pipeline tries the next candidate.

Example: python -m hw4.smoke --model gemma --backend hf:float16 --out smoke.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from hw4.answer import canonicalize
from hw4.backends import BackendSpec, GenParams, encode_chat, load_backend
from hw4.config import MODELS, run_sizes, setup_logging
from hw4.infer import load_split
from hw4.prompts import cot_messages

MIN_SANE_SHARE = 0.8
MIN_CORRECT_SHARE = 0.3


def looks_sane(text: str) -> bool:
    """Non-empty, mostly letters, not one repeated character, contains an answer."""
    stripped = text.strip()
    if len(stripped) < 3 or "<pad>" in stripped or "<unused" in stripped:
        return False
    letters = sum(ch.isalpha() for ch in stripped)
    top_share = Counter(stripped).most_common(1)[0][1] / len(stripped)
    return letters >= 0.3 * len(stripped) and top_share < 0.5 and canonicalize(stripped) is not None


def check(model: str, spec: BackendSpec, n: int) -> dict:
    start = time.monotonic()
    rows, _ = load_split("val", n)
    backend = load_backend(MODELS.get(model, model), spec)
    load_s = time.monotonic() - start
    prompts = [encode_chat(backend, cot_messages(r)) for r in rows.to_dict("records")]
    outputs = [texts[0] for texts in backend.generate(prompts, GenParams(max_new_tokens=256))]
    sane = sum(looks_sane(t) for t in outputs)
    correct = sum(canonicalize(t) == gold for t, gold in zip(outputs, rows["answer"]))
    return {
        "model": model,
        "backend": str(spec),
        "ok": sane >= MIN_SANE_SHARE * n and correct >= MIN_CORRECT_SHARE * n,
        "n": n,
        "sane": sane,
        "correct": correct,
        "load_seconds": round(load_s),
        "gen_seconds": round(time.monotonic() - start - load_s),
        "gen_stats": backend.last_stats.as_dict(),
        "examples": [t[:200] for t in outputs[:3]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity-check one model/backend pair.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=run_sizes().smoke_prompts)
    args = parser.parse_args()
    setup_logging()
    verdict = check(args.model, BackendSpec.parse(args.backend), args.n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(f"{args.model} {args.backend}: ok={verdict['ok']} sane={verdict['sane']} correct={verdict['correct']}")


if __name__ == "__main__":
    main()
