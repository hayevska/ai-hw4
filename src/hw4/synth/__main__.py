"""CLI: python -m hw4.synth --out synth.csv [--per-skill 200] [--targeted] [--exclude-csv other.csv]

Statements that occur in train.csv (including the validation rows) are excluded, and so are the
statements of ``--exclude-csv`` files (e.g. the targeted training set when building the held-out set).
``--targeted`` uses the round-2 generators of the weakest skills and also skips every problem with
the same skill and numbers as an excluded one (the same problem in other words).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hw4.config import SEED, run_sizes
from hw4.data import load_train
from hw4.synth import TARGETED_GENERATORS, generate_problems, number_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic problems.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-skill", type=int, default=run_sizes().synth_per_skill)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--targeted", action="store_true", help="round-2 generators of the weakest skills")
    parser.add_argument("--prefix", default=None, help="id prefix (default: syn, or tgt with --targeted)")
    parser.add_argument("--exclude-csv", type=Path, nargs="*", default=[], help="CSVs whose statements are skipped")
    args = parser.parse_args()
    known = pd.concat([load_train(), *(pd.read_csv(path, dtype=str) for path in args.exclude_csv)])
    exclude = set(known["statement"])
    if args.targeted:
        keys = {number_key(skill, statement) for skill, statement in zip(known["skill"], known["statement"])}
        problems = generate_problems(args.per_skill, args.seed, exclude, TARGETED_GENERATORS,
                                     args.prefix or "tgt", exclude_keys=keys)
    else:
        problems = generate_problems(args.per_skill, args.seed, exclude, prefix=args.prefix or "syn")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    problems.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(problems)} problems, {problems['skill'].nunique()} skills")


if __name__ == "__main__":
    main()
