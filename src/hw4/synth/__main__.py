"""CLI: python -m hw4.synth --out synth.csv [--per-skill 200]

Statements that occur in train.csv (including the validation rows) are excluded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hw4.config import SEED, run_sizes
from hw4.data import load_train
from hw4.synth import generate_problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic problems.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-skill", type=int, default=run_sizes().synth_per_skill)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    problems = generate_problems(args.per_skill, args.seed, exclude=set(load_train()["statement"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    problems.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(problems)} problems, {problems['skill'].nunique()} skills")


if __name__ == "__main__":
    main()
