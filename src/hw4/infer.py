"""Run prompting / SFT strategies for one model on val or test.

One model load serves all requested strategies.  Each strategy writes
``<out>/preds/<tag>__<strategy>__<split>.csv`` (id, prediction, samples,
output, prompt) and, on val, metrics into ``<out>/results``.  Existing
prediction files are reused, so reruns resume where they stopped.

``--rows-csv`` runs on the rows of any CSV (id, skill, skill_title, statement[, answer]); the
split name then only names the output files (e.g. ``synth_eval``) and nothing is evaluated.

Example: python -m hw4.infer --model mamay --backend hf:float16 --split val --strategies cot,pot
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
from hw4.config import MODELS, SC_TEMPERATURE, SC_TOP_P, out_dir, run_sizes, setup_logging
from hw4.data import load_test, load_train, split_train_val
from hw4.evaluate import evaluate, save_results, score
from hw4.sandbox import extract_program, run_many

log = logging.getLogger(__name__)
SAMPLE_SEP = "\n<<<SAMPLE>>>\n"
# Output caps: a batch runs until its longest sequence stops, so a few runaway
# generations cost the whole batch; the caps are logged as "capped" in gen_stats.
TEXT_TOKENS = 384
PROGRAM_TOKENS = 320


@dataclass(frozen=True)
class Strategy:
    name: str
    messages: Callable[[pd.Series, prompts.FewShotPool], prompts.Messages]
    program: bool = False
    sampled: bool = False
    max_new_tokens: int = TEXT_TOKENS


STRATEGIES = {
    s.name: s
    for s in [
        Strategy("direct", lambda r, p: prompts.direct_messages(r), max_new_tokens=48),
        Strategy("cot", lambda r, p: prompts.cot_messages(r)),
        Strategy("fewshot", lambda r, p: prompts.fewshot_messages(r, p.pick(r))),
        Strategy("plan", lambda r, p: prompts.plan_messages(r)),
        Strategy("pot", lambda r, p: prompts.pot_messages(r), program=True, max_new_tokens=PROGRAM_TOKENS),
        Strategy("sc_cot", lambda r, p: prompts.cot_messages(r), sampled=True),
        Strategy("sc_pot", lambda r, p: prompts.pot_messages(r), program=True, sampled=True,
                 max_new_tokens=PROGRAM_TOKENS),
        Strategy("sft", lambda r, p: prompts.sft_messages(r), program=True, max_new_tokens=PROGRAM_TOKENS),
        Strategy("sc_sft", lambda r, p: prompts.sft_messages(r), program=True, sampled=True,
                 max_new_tokens=PROGRAM_TOKENS),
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
    token_ids = [encode_chat(backend, m) for m in messages]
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


def load_split(split: str, limit: int | None,
               rows_csv: Path | None = None) -> tuple[pd.DataFrame, prompts.FewShotPool]:
    train_rest, val = split_train_val(load_train())
    if rows_csv is not None:
        rows = pd.read_csv(rows_csv, dtype=str, keep_default_na=False)
    else:
        rows = val if split == "val" else load_test()
    rows = rows.sort_values("id").reset_index(drop=True)
    return (rows.head(limit) if limit else rows), prompts.FewShotPool(train_rest)


def pred_path(root: Path, tag: str, strategy: str, split: str, shard: tuple[int, int] = (0, 1)) -> Path:
    suffix = f".part{shard[0]}of{shard[1]}" if shard[1] > 1 else ""
    return root / "preds" / f"{tag}__{strategy}__{split}{suffix}.csv"


def _read_optional(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else None


def _save(frame: pd.DataFrame, path: Path, split: str, rows: pd.DataFrame, name: str, root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    if split == "val":
        result = evaluate(score(frame, rows))
        save_results(name, result, out_dir=root / "results")
        log.info("%s: val accuracy %.4f (%d/%d)", name, result.accuracy, result.correct, result.n)


@dataclass(frozen=True)
class RunConfig:
    model: str
    tag: str
    spec: BackendSpec
    split: str
    names: tuple[str, ...]
    k: int
    limit: int | None
    root: Path
    shard: tuple[int, int] = (0, 1)
    adapter: str | None = None
    rows_csv: Path | None = None


def generate(cfg: RunConfig) -> None:
    """Generate predictions for this shard for every pending (non-derived) strategy."""
    rows, pool = load_split(cfg.split, cfg.limit, cfg.rows_csv)
    rows = rows.iloc[cfg.shard[0] :: cfg.shard[1]].reset_index(drop=True)
    pending = [n for n in cfg.names if n in STRATEGIES and not _done(cfg, n)]
    if not pending:
        return
    backend = load_backend(MODELS.get(cfg.model, cfg.model), cfg.spec, cfg.adapter)
    for name in pending:
        log.info("running %s/%s on %s shard %s (%d rows)", cfg.tag, name, cfg.split, cfg.shard, len(rows))
        frame = run_strategy(backend, rows, STRATEGIES[name], pool, cfg.k)
        path = pred_path(cfg.root, cfg.tag, name, cfg.split, cfg.shard)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        record_stats(cfg, name, len(rows), backend.last_stats.as_dict())


def record_stats(cfg: RunConfig, strategy: str, rows: int, stats: dict) -> None:
    """Append one throughput record to results/gen_stats.jsonl (used for time estimates)."""
    record = {"tag": cfg.tag, "strategy": strategy, "split": cfg.split, "shard": f"{cfg.shard[0]}/{cfg.shard[1]}",
              "backend": str(cfg.spec), "k": cfg.k, "rows": rows, "max_new_tokens": STRATEGIES[strategy].max_new_tokens,
              **stats}
    path = cfg.root / "results" / "gen_stats.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    log.info("%s/%s: %s", cfg.tag, strategy, record)


def _done(cfg: RunConfig, name: str) -> bool:
    return pred_path(cfg.root, cfg.tag, name, cfg.split).exists() or pred_path(
        cfg.root, cfg.tag, name, cfg.split, cfg.shard
    ).exists()


def finalize(root: Path, tag: str, names: list[str], split: str, limit: int | None, n_shards: int = 1,
             rows_csv: Path | None = None) -> list[str]:
    """Merge shard files, build derived strategies, evaluate on val; return finished strategies."""
    rows, _ = load_split(split, limit, rows_csv)
    finished = []
    for name in names:
        path = pred_path(root, tag, name, split)
        if name in DERIVED:
            sources = {s: _read_optional(pred_path(root, tag, s, split)) for s in DERIVED[name]}
            if not path.exists() and sources["cot"] is not None and sources["pot"] is not None:
                _save(combine_cot_pot(sources), path, split, rows, f"{tag}__{name}", root)
        elif not path.exists() and n_shards > 1:
            parts = [_read_optional(pred_path(root, tag, name, split, (i, n_shards))) for i in range(n_shards)]
            if all(p is not None for p in parts):
                merged = pd.concat(parts).sort_values("id").reset_index(drop=True)
                _save(merged, path, split, rows, f"{tag}__{name}", root)
        if path.exists() and split == "val" and not metrics_path(root, tag, name).exists():
            _save(_read_optional(path), path, split, rows, f"{tag}__{name}", root)
        if path.exists():
            finished.append(name)
    return finished


def metrics_path(root: Path, tag: str, strategy: str) -> Path:
    return root / "results" / f"{tag}__{strategy}_metrics.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strategies for one model on one shard of a split.")
    parser.add_argument("--model", required=True, help="alias (gemma, mamay) or a model path / hub id")
    parser.add_argument("--tag", help="name used in output files (default: model)")
    parser.add_argument("--backend", required=True, help="kind:dtype, e.g. hf:float16 or vllm:float16")
    parser.add_argument("--adapter", default=None, help="LoRA adapter dir (hf backend only)")
    parser.add_argument("--split", required=True, help="val, test, or any name together with --rows-csv")
    parser.add_argument("--rows-csv", type=Path, default=None, help="run on the rows of this CSV")
    parser.add_argument("--strategies", required=True, help="comma separated")
    parser.add_argument("--k", type=int, default=run_sizes().sc_k)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard", default="0/1", help="i/n: process rows i, i+n, ...")
    parser.add_argument("--out-dir", type=Path, default=out_dir())
    args = parser.parse_args()
    setup_logging()
    names = args.strategies.split(",")
    unknown = set(names) - set(STRATEGIES) - set(DERIVED)
    if unknown:
        parser.error(f"unknown strategies: {sorted(unknown)}")
    if (args.split in ("val", "test")) == (args.rows_csv is not None):
        parser.error("--rows-csv is required for a split other than val/test and not allowed for them")
    index, total = (int(x) for x in args.shard.split("/"))
    cfg = RunConfig(
        model=args.model, tag=args.tag or args.model, spec=BackendSpec.parse(args.backend), split=args.split,
        names=tuple(names), k=args.k, limit=args.limit, root=args.out_dir, shard=(index, total), adapter=args.adapter,
        rows_csv=args.rows_csv,
    )
    generate(cfg)
    if total == 1:
        finalize(cfg.root, cfg.tag, names, cfg.split, cfg.limit, rows_csv=cfg.rows_csv)


if __name__ == "__main__":
    main()
