"""Synthetic problems for the weaker skills (generators written from scratch)."""

from __future__ import annotations

import random

import pandas as pd

from hw4.synth.generators import GENERATORS, SKILL_TITLES

MAX_ATTEMPTS_FACTOR = 50


def generate_problems(per_skill: int, seed: int, exclude: set[str] | None = None) -> pd.DataFrame:
    """``per_skill`` unique problems per skill; statements in ``exclude`` are skipped."""
    taken = set(exclude or ())
    rows = []
    for skill in sorted(GENERATORS):
        rng = random.Random(f"{seed}-{skill}")
        made = 0
        for _ in range(per_skill * MAX_ATTEMPTS_FACTOR):
            if made == per_skill:
                break
            statement, answer = GENERATORS[skill](rng)
            if statement in taken:
                continue
            taken.add(statement)
            rows.append(
                {"id": f"syn-{skill}-{made:04d}", "skill": skill, "skill_title": SKILL_TITLES[skill],
                 "statement": statement, "answer": answer}
            )
            made += 1
    return pd.DataFrame(rows)
