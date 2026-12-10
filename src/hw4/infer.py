"""Run prompting / SFT strategies for one model on val or test.

One model load serves all requested strategies.  Each strategy writes
``<out>/preds/<tag>__<strategy>__<split>.csv`` (id, prediction, samples,
output, prompt) and, on val, metrics into ``<out>/results``.  Existing
prediction files are reused, so reruns resume where they stopped.

Example: python -m hw4.infer --model mamay --backend vllm:float32:2 --split val --strategies cot,pot
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from hw4 import prompts
from hw4.answer import canonicalize
from hw4.backends import Backend, BackendSpec, GenParams, encode_chat, load_backend
from hw4.config import MAX_NEW_TOKENS, MODELS, SC_TEMPERATURE, SC_TOP_P, out_dir, run_sizes, setup_logging
from hw4.data import load_test, load_train, split_train_val
from hw4.evaluate import evaluate, save_results, score
from hw4.sandbox import extract_program, run_many

log = logging.getLogger(__name__)
SAMPLE_SEP = "\n<<<SAMPLE>>>\n"


@dataclass(frozen=True)
class Strategy:
    name: str
    messages: Callable[[pd.Series, prompts.FewShotPool], prompts.Messages]
    program: bool = False
    sampled: bool = False
    max_new_tokens: int = MAX_NEW_TOKENS


STRATEGIES = {
    s.name: s
    for s in [
        Strategy("direct", lambda r, p: prompts.direct_messages(r), max_new_tokens=48),
        Strategy("cot", lambda r, p: prompts.cot_messages(r)),
        Strategy("fewshot", lambda r, p: prompts.fewshot_messages(r, p.pick(r))),
        Strategy("plan", lambda r, p: prompts.plan_messages(r)),
        Strategy("pot", lambda r, p: prompts.pot_messages(r), program=True),
        Strategy("sc_cot", lambda r, p: prompts.cot_messages(r), sampled=True),
        Strategy("sc_pot", lambda r, p: prompts.pot_messages(r), program=True, sampled=True),
        Strategy("sft", lambda r, p: prompts.sft_messages(r), program=True),
        Strategy("sc_sft", lambda r, p: prompts.sft_messages(r), program=True, sampled=True),
    ]
}
DERIVED = {"cot_pot": ("cot", "pot", "sc_cot", "sc_pot")}
SINGLE_PASS = {"direct", "cot", "fewshot", "plan", "pot", "sft"}


def majority_vote(predictions: list[str | None]) -> str | None:
    """Most frequent non-None answer; ties go to the earliest one."""
    valid = [p for p in predictions if p]
    if not valid:
        return None
    counts = Counter(valid)
    best = max(counts.values())
    return next(p for p in valid if counts[p] == best)


def answers_from_outputs(outputs: list[str], program: bool) -> list[str | None]:
    if not program:
        return [canonicalize(text) for text in outputs]
    return run_many([extract_program(text) for text in outputs])


def run_strategy(backend: Backend, rows: pd.DataFrame, strategy: Strategy, pool: prompts.FewShotPool, k: int) -> pd.DataFrame:
    records = rows.to_dict("records")
    messages = [strategy.messages(r, pool) for r in records]
    token_ids = [encode_chat(backend.tokenizer, m) for m in messages]
    params = GenParams(
        max_new_tokens=strategy.max_new_tokens,
        temperature=SC_TEMPERATURE if strategy.sampled else 0.0,
        top_p=SC_TOP_P,
        n=k if strategy.sampled else 1,
    )
    outputs = backend.generate(token_ids, params)
    flat = answers_from_outputs([t for texts in outputs for t in texts], strategy.program)
    samples = [flat[i * params.n : (i + 1) * params.n] for i in range(len(records))]
    return pd.DataFrame(
        {
            "id": [r["id"] for r in records],
            "prediction": [majority_vote(s) or "" for s in samples],
            "samples": [json.dumps(s) for s in samples],
            "output": [SAMPLE_SEP.join(texts) for texts in outputs],
            "prompt": [m[-1]["content"] for m in messages],
        }
    )


def combine_cot_pot(frames: dict[str, pd.DataFrame | None]) -> pd.DataFrame:
    """Agreement of greedy CoT and PoT; on disagreement, majority over all available samples."""
    cot, pot = frames["cot"], frames["pot"]
    merged = cot[["id", "prediction"]].merge(pot[["id", "prediction"]], on="id", suffixes=("_cot", "_pot"))
    extra = [
        dict(zip(frame["id"], frame["samples"]))
        for frame in (frames.get("sc_cot"), frames.get("sc_pot"))
        if frame is not None
    ]
    predictions = []
    for row in merged.itertuples():
        if row.prediction_cot and row.prediction_cot == row.prediction_pot:
            predictions.append(row.prediction_cot)
            continue
        pool = [row.prediction_cot or None, row.prediction_pot or None]
        for samples in extra:
            pool.extend(json.loads(samples.get(row.id, "[]")))
        predictions.append(majority_vote(pool) or "")
    return pd.DataFrame({"id": merged["id"], "prediction": predictions})


def load_split(split: str, limit: int | None) -> tuple[pd.DataFrame, prompts.FewShotPool]:
    train_rest, val = split_train_val(load_train())
    rows = val if split == "val" else load_test()
    rows = rows.sort_values("id").reset_index(drop=True)
    return (rows.head(limit) if limit else rows), prompts.FewShotPool(train_rest)


def pred_path(root: Path, tag: str, strategy: str, split: str) -> Path:
    return root / "preds" / f"{tag}__{strategy}__{split}.csv"


def _save(frame: pd.DataFrame, path: Path, split: str, rows: pd.DataFrame, name: str, root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    if split == "val":
        result = evaluate(score(frame, rows))
        save_results(name, result, out_dir=root / "results")
        log.info("%s: val accuracy %.4f (%d/%d)", name, result.accuracy, result.correct, result.n)


def run(model: str, tag: str, spec: BackendSpec, split: str, names: list[str], k: int, limit: int | None, root: Path) -> None:
    rows, pool = load_split(split, limit)
    generated = [n for n in names if n in STRATEGIES and not pred_path(root, tag, n, split).exists()]
    if generated:
        backend = load_backend(MODELS.get(model, model), spec)
        for name in generated:
            log.info("running %s on %s (%d rows)", name, split, len(rows))
            frame = run_strategy(backend, rows, STRATEGIES[name], pool, k)
            _save(frame, pred_path(root, tag, name, split), split, rows, f"{tag}__{name}", root)
    for name in (n for n in names if n in DERIVED):
        path = pred_path(root, tag, name, split)
        sources = {s: _read_optional(pred_path(root, tag, s, split)) for s in DERIVED[name]}
        if path.exists() or sources["cot"] is None or sources["pot"] is None:
            continue
        _save(combine_cot_pot(sources), path, split, rows, f"{tag}__{name}", root)


def _read_optional(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strategies for one model.")
    parser.add_argument("--model", required=True, help="alias (gemma, mamay) or a local model path")
    parser.add_argument("--tag", help="name used in output files (default: model)")
    parser.add_argument("--backend", required=True, help="kind:dtype:gpus, e.g. vllm:float32:2")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--strategies", required=True, help="comma separated")
    parser.add_argument("--k", type=int, default=run_sizes().sc_k)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=out_dir())
    args = parser.parse_args()
    setup_logging()
    names = args.strategies.split(",")
    unknown = set(names) - set(STRATEGIES) - set(DERIVED)
    if unknown:
        parser.error(f"unknown strategies: {sorted(unknown)}")
    run(args.model, args.tag or args.model, BackendSpec.parse(args.backend), args.split, names, args.k, args.limit, args.out_dir)


if __name__ == "__main__":
    main()
