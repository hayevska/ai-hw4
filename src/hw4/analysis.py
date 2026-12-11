"""Pure helpers for run analysis: answer formats, confidence intervals, error types.

Used by ``scripts/make_report_assets.py``; no file I/O here.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from fractions import Fraction

import pandas as pd

from hw4.sandbox import execute, extract_program

Z95 = 1.959964
_OPEN_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n", re.IGNORECASE)
_LITERAL_CALLS = frozenset({"print", "Fraction", "Decimal", "int", "float", "str"})
_LITERAL_NODES = (ast.Module, ast.Expr, ast.Call, ast.Name, ast.Constant, ast.Load, ast.Import,
                  ast.ImportFrom, ast.alias, ast.UnaryOp, ast.USub)


def answer_kind(answer: str) -> str:
    """``int``, ``decimal``, ``fraction`` or ``other`` for a canonical answer string."""
    text = str(answer).strip()
    if re.fullmatch(r"-?\d+", text):
        return "int"
    if re.fullmatch(r"-?\d+\.\d+", text):
        return "decimal"
    if re.fullmatch(r"-?\d+/\d+", text):
        return "fraction"
    return "other"


def kind_shares(answers: pd.Series) -> dict[str, float]:
    """Share of each answer kind (keys always present)."""
    kinds = answers.map(answer_kind)
    return {k: round(float((kinds == k).mean()), 4) for k in ("int", "decimal", "fraction", "other")}


def to_fraction(answer: str) -> Fraction | None:
    try:
        return Fraction(str(answer).strip())
    except (ValueError, ZeroDivisionError):
        return None


def same_value(prediction: str, gold: str) -> bool:
    """True if both strings parse to the same number."""
    pred, ref = to_fraction(prediction), to_fraction(gold)
    return pred is not None and pred == ref


def wilson(correct: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    p = correct / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


@dataclass(frozen=True)
class Paired:
    """Counts of a paired comparison of runs A and B on the same rows."""

    both: int
    only_a: int
    only_b: int
    neither: int

    @property
    def n(self) -> int:
        return self.both + self.only_a + self.only_b + self.neither


def paired_counts(a: pd.Series, b: pd.Series) -> Paired:
    """Counts from two aligned boolean series (correct per row)."""
    a, b = a.astype(bool), b.astype(bool)
    return Paired(int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum()))


def paired_diff_ci(c: Paired, z: float = Z95) -> tuple[float, float, float]:
    """Accuracy difference A - B with Newcombe's (1998, method 10) interval for paired proportions."""
    n = c.n
    p1, p2 = (c.both + c.only_a) / n, (c.both + c.only_b) / n
    l1, u1 = wilson(c.both + c.only_a, n, z)
    l2, u2 = wilson(c.both + c.only_b, n, z)
    margins = [c.both + c.only_a, c.only_b + c.neither, c.both + c.only_b, c.only_a + c.neither]
    denom = math.sqrt(math.prod(margins))
    phi = (c.both * c.neither - c.only_a * c.only_b) / denom if denom else 0.0
    delta = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    diff = p1 - p2
    return diff, diff - delta, diff + eps


def mcnemar_exact_p(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on the discordant rows)."""
    m = only_a + only_b
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, i) for i in range(min(only_a, only_b) + 1)) / 2**m
    return min(1.0, 2 * tail)


def is_truncated(output: str) -> bool:
    """True if the output opens a code block that never closes."""
    text = str(output or "")
    opened = _OPEN_FENCE_RE.search(text)
    return bool(opened) and "```" not in text[opened.end():]


def prints_constant(code: str | None) -> bool:
    """True if the program only prints literals (no arithmetic, no variables)."""
    if not code:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, _LITERAL_NODES):
            return False
        if isinstance(node, ast.Name) and node.id not in _LITERAL_CALLS:
            return False
    return True


def error_type(prediction: str, gold: str, output: str) -> tuple[str, str]:
    """(failure type, program status) for one wrong greedy program answer.

    Types: ``truncation`` (unclosed code block), ``runtime_error`` (program crashed,
    timed out or was rejected by the sandbox), ``no_program``, ``no_output`` (ran but
    printed nothing), ``format`` (same value,
    other notation, e.g. 0.5 vs 1/2), ``wrong_value`` (program ran, value differs).
    """
    if is_truncated(output):
        return "truncation", "no_program"
    run = execute(extract_program(output))
    status = run.status
    if status in ("crashed", "timeout", "rejected"):
        return "runtime_error", status
    if status == "no_program":
        return "no_program", status
    if run.answer is None:
        return "no_output", status
    if same_value(prediction, gold):
        return "format", status
    return "wrong_value", status
