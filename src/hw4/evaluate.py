"""Exact-match evaluation on the fixed validation split.

Input: a predictions CSV with columns ``id, prediction`` and optionally
``prompt, output``.  Output in ``results/``: ``<name>_metrics.json``,
``<name>_per_skill.csv`` and ``<name>_errors.csv``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from hw4.data import REPO_ROOT, load_train, split_train_val

RESULTS_DIR = REPO_ROOT / "results"
_ERROR_COLUMNS = ["id", "skill", "statement", "answer", "prediction", "prompt", "output"]


@dataclass
class EvalResult:
    n: int
    correct: int
    per_skill: pd.DataFrame
    errors: pd.DataFrame

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0


def score(predictions: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Join predictions onto gold rows; a missing prediction counts as wrong."""
    extra = [c for c in ("prompt", "output") if c in predictions.columns]
    merged = gold[["id", "skill", "statement", "answer"]].merge(
        predictions[["id", "prediction", *extra]], on="id", how="left"
    )
    merged["prediction"] = merged["prediction"].fillna("").astype(str)
    merged["correct"] = merged["prediction"] == merged["answer"]
    return merged


def evaluate(scored: pd.DataFrame) -> EvalResult:
    per_skill = (
        scored.groupby("skill")["correct"]
        .agg(n="size", correct="sum")
        .assign(accuracy=lambda df: df["correct"] / df["n"])
        .reset_index()
        .sort_values(["accuracy", "skill"])
    )
    columns = [c for c in _ERROR_COLUMNS if c in scored.columns]
    errors = scored.loc[~scored["correct"], columns].reset_index(drop=True)
    return EvalResult(len(scored), int(scored["correct"].sum()), per_skill, errors)


def save_results(name: str, result: EvalResult, meta: dict | None = None, out_dir: Path = RESULTS_DIR) -> Path:
    """Write metrics JSON, per-skill CSV and error CSV; return the metrics path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "name": name,
        "n": result.n,
        "correct": result.correct,
        "accuracy": round(result.accuracy, 4),
        "per_skill": {r.skill: round(r.accuracy, 4) for r in result.per_skill.itertuples()},
        "meta": meta or {},
    }
    metrics_path = out_dir / f"{name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    result.per_skill.to_csv(out_dir / f"{name}_per_skill.csv", index=False)
    result.errors.to_csv(out_dir / f"{name}_errors.csv", index=False)
    return metrics_path


def evaluate_file(pred_path: Path, name: str, data_dir: str | None = None, out_dir: Path = RESULTS_DIR) -> EvalResult:
    predictions = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
    _, val = split_train_val(load_train(data_dir))
    result = evaluate(score(predictions, val))
    save_results(name, result, out_dir=out_dir)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate val predictions.")
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    result = evaluate_file(args.pred, args.name, args.data_dir, args.out_dir)
    print(f"{args.name}: accuracy {result.accuracy:.4f} ({result.correct}/{result.n})")


if __name__ == "__main__":
    main()
