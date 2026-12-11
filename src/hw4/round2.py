"""Round 2: SFT data of run C and the fixed acceptance rule for using C on test (no GPU code).

Run C = real teacher data (round 1) with the weak skills re-sampled (up to ``weak_keep`` distinct
programs per problem) + answer-conditioned (rationalized) samples for unsolved real problems
+ targeted synthetic problems of the weak skills (teacher and rationalized samples).

Acceptance rule (fixed before the run, applied automatically): C goes to test only if
  1. C has at most 1 correct val row fewer than sft_A overall (with sft_A at 294/300: >= 293/300 = 0.9767),
  2. the weak-skill val rows gain at least 2 correct rows over sft_A,
  3. no single skill loses more than 1 correct val row.
The synthetic held-out set is reported (weaker evidence) but not part of the rule.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from hw4.analysis import mcnemar_exact_p, paired_counts, wilson
from hw4.config import WEAK_SKILLS
from hw4.teacher import program_key

MAX_TOTAL_LOSS = 1  # correct val rows C may lose overall vs sft_A
MIN_WEAK_GAIN = 2  # correct weak-skill val rows C must gain vs sft_A
MAX_SKILL_LOSS = 1  # correct val rows C may lose in any single skill
PARTS = ("real", "real_weak", "rational_real", "targeted", "rational_targeted")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(records: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def merge_samples(records: Iterable[dict], keep: int) -> list[dict]:
    """Per problem: distinct programs only, shortest target first, at most ``keep``."""
    by_id: dict[str, list[dict]] = {}
    for record in records:
        by_id.setdefault(record["id"], []).append(record)
    merged = []
    for problem_id in sorted(by_id):
        programs: set[str] = set()
        for record in sorted(by_id[problem_id], key=lambda r: (len(r["target"]), r["target"])):
            key = program_key(record["target"])
            if key not in programs and len(programs) < keep:
                programs.add(key)
                merged.append(record)
    return merged


def assemble_sft_c(sources: dict[str, list[dict]], weak_keep: int,
                   weak_skills: Iterable[str] = WEAK_SKILLS) -> tuple[list[dict], pd.DataFrame]:
    """Training records of run C and their counts per part and skill.

    ``sources`` keys: ``real`` (round-1 teacher data), ``weak_real`` (16-sample teacher run on the
    weak skills), ``rational_real``, ``targeted``, ``rational_targeted``.
    """
    weak = set(weak_skills)
    real = sources.get("real", [])
    parts = {
        "real": [r for r in real if r["skill"] not in weak],
        "real_weak": merge_samples([r for r in real if r["skill"] in weak] + sources.get("weak_real", []), weak_keep),
        "rational_real": sources.get("rational_real", []),
        "targeted": sources.get("targeted", []),
        "rational_targeted": sources.get("rational_targeted", []),
    }
    rows = [{"part": part, "skill": r["skill"], "id": r["id"]} for part in PARTS for r in parts[part]]
    table = pd.DataFrame(rows, columns=["part", "skill", "id"])
    counts = (table.groupby(["part", "skill"])["id"].agg(examples="size", problems="nunique").reset_index()
              if len(table) else pd.DataFrame(columns=["part", "skill", "examples", "problems"]))
    return [r for part in PARTS for r in parts[part]], counts


# ---------------------------------------------------------------- comparison and decision


def per_skill_counts(a: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    """Correct rows per skill for runs A and C (frames with id, skill, correct; same rows)."""
    both = a[["id", "skill", "correct"]].merge(c[["id", "correct"]], on="id", suffixes=("_a", "_c"))
    table = both.groupby("skill").agg(n=("id", "size"), a_correct=("correct_a", "sum"), c_correct=("correct_c", "sum"))
    table = table.astype(int).reset_index()
    table["c_minus_a"] = table["c_correct"] - table["a_correct"]
    return table.sort_values(["c_minus_a", "skill"]).reset_index(drop=True)


@dataclass
class Decision:
    accepted: bool
    checks: dict[str, bool]
    facts: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"accepted": self.accepted, "checks": self.checks, **self.facts}


def _accuracy(frame: pd.DataFrame) -> dict:
    n, correct = len(frame), int(frame["correct"].sum())
    lo, hi = wilson(correct, n)
    return {"n": n, "correct": correct, "accuracy": round(correct / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)]}


def _paired(a: pd.DataFrame, c: pd.DataFrame) -> dict:
    both = a[["id", "correct"]].merge(c[["id", "correct"]], on="id", suffixes=("_a", "_c"))
    counts = paired_counts(both["correct_a"], both["correct_c"])
    return {"rows": counts.n, "both_right": counts.both, "only_A_right": counts.only_a,
            "only_C_right": counts.only_b, "both_wrong": counts.neither,
            "mcnemar_exact_p": round(mcnemar_exact_p(counts.only_a, counts.only_b), 4)}


def decide(val_a: pd.DataFrame, val_c: pd.DataFrame, synth_a: pd.DataFrame | None, synth_c: pd.DataFrame | None,
           weak_skills: Iterable[str] = WEAK_SKILLS) -> Decision:
    """Apply the acceptance rule; frames hold id, skill, correct; A is restricted to C's rows."""
    weak = set(weak_skills)
    val_a = val_a[val_a["id"].isin(set(val_c["id"]))]
    skills = per_skill_counts(val_a, val_c)
    weak_a, weak_c = val_a[val_a["skill"].isin(weak)], val_c[val_c["skill"].isin(weak)]
    has_synth = synth_a is not None and synth_c is not None and len(synth_c) > 0
    if has_synth:
        synth_a = synth_a[synth_a["id"].isin(set(synth_c["id"]))]
    total_gain = int(val_c["correct"].sum()) - int(val_a["correct"].sum())
    weak_gain = int(weak_c["correct"].sum()) - int(weak_a["correct"].sum())
    checks = {
        "val_correct_C_at_least_A_minus_1": len(val_c) > 0 and total_gain >= -MAX_TOTAL_LOSS,
        "weak_rows_gain_at_least_2": weak_gain >= MIN_WEAK_GAIN,
        "no_skill_loses_more_than_1_row": bool((skills["c_minus_a"] >= -MAX_SKILL_LOSS).all()),
    }
    facts = {
        "rule": {"max_total_loss": MAX_TOTAL_LOSS, "min_weak_gain": MIN_WEAK_GAIN, "max_skill_loss": MAX_SKILL_LOSS},
        "val_gain_rows": total_gain,
        "weak_gain_rows": weak_gain,
        "val": {"A": _accuracy(val_a), "C": _accuracy(val_c), "paired": _paired(val_a, val_c)},
        "weak_val": {"skills": sorted(weak), "A": _accuracy(weak_a), "C": _accuracy(weak_c),
                     "paired": _paired(weak_a, weak_c)},
        "synthetic_holdout": None if not has_synth else {
            "note": "weaker evidence than val: our own generators, not the competition distribution",
            "A": _accuracy(synth_a), "C": _accuracy(synth_c), "paired": _paired(synth_a, synth_c)},
        "per_skill_val": skills.to_dict("records"),
    }
    return Decision(all(checks.values()), checks, facts)
