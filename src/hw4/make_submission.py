"""Build and check ``submission.csv`` (id,answer) in sample_submission order.

Predictions come from a CSV with columns ``id, prediction``.  Missing or
unparseable predictions become ``0``.  ``--check FILE`` only validates a file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hw4.answer import canonicalize, is_canonical
from hw4.data import load_sample_submission

FALLBACK_ANSWER = "0"


def to_canonical(prediction: str | None) -> str:
    """Canonical answer for a raw prediction, or the fallback."""
    if prediction is None or pd.isna(prediction) or str(prediction).strip() == "":
        return FALLBACK_ANSWER
    text = str(prediction).strip()
    if is_canonical(text):
        return text
    return canonicalize(text) or FALLBACK_ANSWER


def build_submission(predictions: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    missing = {"id", "prediction"} - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions file lacks columns {sorted(missing)}")
    mapping = dict(zip(predictions["id"], predictions["prediction"]))
    answers = [to_canonical(mapping.get(row_id)) for row_id in sample["id"]]
    return pd.DataFrame({"id": sample["id"], "answer": answers})


def check_submission(submission: pd.DataFrame, sample: pd.DataFrame) -> list[str]:
    """List of format problems; empty means the file is valid."""
    problems: list[str] = []
    if list(submission.columns) != ["id", "answer"]:
        problems.append(f"columns must be ['id', 'answer'], got {list(submission.columns)}")
        return problems
    if submission["id"].duplicated().any():
        problems.append("duplicate ids")
    if submission["id"].tolist() != sample["id"].tolist():
        problems.append("ids differ from sample_submission (set or order)")
    bad = [a for a in submission["answer"] if not is_canonical(str(a))]
    if bad:
        problems.append(f"{len(bad)} non-canonical answers, e.g. {bad[:5]}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or check a Kaggle submission.")
    parser.add_argument("--pred", type=Path, help="CSV with columns id,prediction")
    parser.add_argument("--out", type=Path, default=Path("submission.csv"))
    parser.add_argument("--check", type=Path, help="only validate this submission file")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()
    sample = load_sample_submission(args.data_dir)
    if args.check:
        submission = pd.read_csv(args.check, dtype=str, keep_default_na=False)
    else:
        if args.pred is None:
            parser.error("--pred is required unless --check is given")
        predictions = pd.read_csv(args.pred, dtype=str, keep_default_na=False)
        submission = build_submission(predictions, sample)
    problems = check_submission(submission, sample)
    if problems:
        raise SystemExit("invalid submission: " + " | ".join(problems))
    if not args.check:
        submission.to_csv(args.out, index=False)
        n_zero = int((submission["answer"] == FALLBACK_ANSWER).sum())
        print(f"wrote {args.out}: {len(submission)} rows, {n_zero} rows with answer {FALLBACK_ANSWER}")
    else:
        print(f"{args.check}: OK, {len(submission)} rows")


if __name__ == "__main__":
    main()
