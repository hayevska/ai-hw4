"""Synthetic problems for the weaker skills (generators written from scratch).

``GENERATORS`` built the round-1 data (S3); ``TARGETED_GENERATORS`` the round-2 data for the
weakest skills of sft_A (more wordings and place values, new F-MIXED generator).
"""

from __future__ import annotations

import random
import re

import pandas as pd

from hw4.synth.generators import GENERATORS, SKILL_TITLES, TARGETED_GENERATORS, Generator

__all__ = ["GENERATORS", "TARGETED_GENERATORS", "NumberKey", "generate_problems", "number_key"]

MAX_ATTEMPTS_FACTOR = 50
_NUMBER_RE = re.compile(r"\d+(?:,\d+)?")

NumberKey = tuple[str, tuple[str, ...]]


def number_key(skill: str, statement: str) -> NumberKey:
    """Skill and the numbers of a statement in order: equal keys = the same problem in other words."""
    return skill, tuple(_NUMBER_RE.findall(statement))


def generate_problems(per_skill: int, seed: int, exclude: set[str] | None = None,
                      generators: dict[str, Generator] | None = None, prefix: str = "syn",
                      exclude_keys: set[NumberKey] | None = None) -> pd.DataFrame:
    """``per_skill`` unique problems per skill.

    Skipped: statements in ``exclude`` and problems whose ``number_key`` is in ``exclude_keys``;
    with ``exclude_keys`` the generated problems also have pairwise distinct keys.
    """
    generators = GENERATORS if generators is None else generators
    taken = set(exclude or ())
    keys = set(exclude_keys) if exclude_keys is not None else None
    rows = []
    for skill in sorted(generators):
        rng = random.Random(f"{seed}-{skill}")
        made = 0
        for _ in range(per_skill * MAX_ATTEMPTS_FACTOR):
            if made == per_skill:
                break
            statement, answer = generators[skill](rng)
            key = number_key(skill, statement)
            if statement in taken or (keys is not None and key in keys):
                continue
            taken.add(statement)
            if keys is not None:
                keys.add(key)
            rows.append(
                {"id": f"{prefix}-{skill}-{made:04d}", "skill": skill, "skill_title": SKILL_TITLES[skill],
                 "statement": statement, "answer": answer}
            )
            made += 1
    return pd.DataFrame(rows)
