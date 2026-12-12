"""Tables and figures from one pipeline output folder (factual artifacts, no prose).

Reads the downloaded Kaggle output (``preds/``, ``results/``, ``s3_teacher/``,
``adapters/*/train_meta.json``, submissions) and the local competition data.
Writes into ``--out`` (default ``results/``):

  submission_check.json             format shares and fallbacks of both submission files
  <run>_per_skill.csv, <run>_errors.md/.csv   error analysis of the chosen config
  train_answer_kinds_by_skill.csv   answer notation per skill in train
  ablation_AB.csv / .md             run A vs run B with Wilson and paired intervals
  prompting_study.csv / .md, prompting_per_skill.csv
  figures/{strategy_comparison,per_skill_before_after,ablation_AB}.png

Usage: PYTHONPATH=src .venv/bin/python scripts/make_report_assets.py --run-dir kaggle_out
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from hw4.analysis import (
    answer_kind,
    error_type,
    kind_shares,
    mcnemar_exact_p,
    paired_counts,
    paired_diff_ci,
        wilson,
)
from hw4.data import load_sample_submission, load_test, load_train, split_train_val
from hw4.evaluate import score
from hw4.make_submission import FALLBACK_ANSWER, check_submission
from hw4.sandbox import extract_program, prints_constant

PROMPT_STRATEGIES = ["direct", "cot", "plan", "fewshot", "pot", "sc_cot", "cot_pot"]
PROMPT_MODELS = {"gemma": "Gemma-3-4B-IT", "mamay": "MamayLM-4B"}
SFT_RUNS = {"A": "sft_A", "B": "sft_B"}
DECODING = {"sft": "greedy", "sc_sft": "self-consistency"}
BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#9c9c9c", "#191919"
KIND_FLAG_POINTS = 5.0  # flag a submission/train share gap above this many percentage points


@dataclass
class Run:
    root: Path
    summary: dict
    gen_stats: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame

    def scored(self, name: str) -> pd.DataFrame:
        preds = pd.read_csv(self.root / "preds" / f"{name}__val.csv", dtype=str, keep_default_na=False)
        return score(preds, self.val).sort_values("id").reset_index(drop=True)

    def has_val(self, name: str) -> bool:
        return (self.root / "preds" / f"{name}__val.csv").exists()

    def stats(self, tag: str, strategy: str, split: str = "val") -> dict | None:
        rows = self.gen_stats[(self.gen_stats.tag == tag) & (self.gen_stats.strategy == strategy)
                              & (self.gen_stats.split == split)]
        return rows.iloc[-1].to_dict() if len(rows) else None


def load_run(root: Path) -> Run:
    summary = json.loads((root / "results" / "summary.json").read_text())
    stats_path = root / "results" / "gen_stats.jsonl"
    gen_stats = pd.read_json(stats_path, lines=True) if stats_path.exists() else pd.DataFrame(
        columns=["tag", "strategy", "split"])
    train = load_train()
    return Run(root, summary, gen_stats, train, split_train_val(train)[1])


def md_table(df: pd.DataFrame) -> str:
    cells = [["" if pd.isna(v) else str(v) for v in row] for row in df.itertuples(index=False)]
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in cells]
    return "\n".join(lines) + "\n"


def accuracy_row(scored: pd.DataFrame) -> dict:
    n, correct = len(scored), int(scored["correct"].sum())
    lo, hi = wilson(correct, n)
    return {"n": n, "correct": correct, "accuracy": round(correct / n, 4), "ci95_lo": round(lo, 4),
            "ci95_hi": round(hi, 4)}


# ---------------------------------------------------------------- 1. submissions

def submission_check(run: Run) -> dict:
    sample = load_sample_submission()
    train_shares = kind_shares(run.train["answer"])
    report: dict = {"train_answer_shares": train_shares}
    chosen = run.summary.get("chosen", {}).get("single", "")
    raw_path = run.root / "preds" / f"{chosen}__test.csv"
    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False) if raw_path.exists() else None
    for name in ("submission_single", "submission_sc"):
        sub = pd.read_csv(run.root / f"{name}.csv", dtype=str, keep_default_na=False)
        shares = kind_shares(sub["answer"])
        entry = {
            "rows": len(sub), "unique_ids": int(sub["id"].nunique()), "problems": check_submission(sub, sample),
            "answer_shares": shares, "answer_zero": int((sub["answer"] == FALLBACK_ANSWER).sum()),
            "answer_empty": int((sub["answer"].str.strip() == "").sum()),
            "flags": [f"{k}: {100 * shares[k]:.1f}% vs train {100 * train_shares[k]:.1f}%"
                      for k in shares if abs(shares[k] - train_shares[k]) * 100 > KIND_FLAG_POINTS],
        }
        if raw is not None:
            entry["raw_prediction_empty"] = int((raw["prediction"].str.strip() == "").sum())
            entry["raw_source"] = raw_path.name
        report[name] = entry
    report["train_answer_zero"] = int((run.train["answer"] == "0").sum())
    report["test_rows"] = len(load_test())
    report["files_identical"] = (run.root / "submission_single.csv").read_bytes() == (
        run.root / "submission_sc.csv").read_bytes()
    return report


# ---------------------------------------------------------------- 2. errors of the chosen config

def per_skill(scored: pd.DataFrame) -> pd.DataFrame:
    table = scored.groupby("skill")["correct"].agg(n="size", correct="sum").reset_index()
    table["accuracy"] = (table["correct"] / table["n"]).round(4)
    return table.sort_values(["accuracy", "skill"]).reset_index(drop=True)


def error_table(scored: pd.DataFrame) -> pd.DataFrame:
    wrong = scored[~scored["correct"]].copy()
    typed = [error_type(r.prediction, r.answer, r.output) for r in wrong.itertuples()]
    wrong["failure_type"] = [t for t, _ in typed]
    wrong["program_status"] = [s for _, s in typed]
    wrong["program_prints_constant"] = [prints_constant(extract_program(o)) for o in wrong["output"]]
    columns = ["id", "skill", "statement", "answer", "prediction", "program_status", "failure_type",
               "program_prints_constant"]
    return wrong[columns].rename(columns={"answer": "gold"}).sort_values(["skill", "id"]).reset_index(drop=True)


def train_kinds_by_skill(train: pd.DataFrame) -> pd.DataFrame:
    kinds = train.assign(kind=train["answer"].map(answer_kind))
    table = pd.crosstab(kinds["skill"], kinds["kind"])
    return table.reindex(columns=["int", "decimal", "fraction", "other"], fill_value=0).reset_index()


# ---------------------------------------------------------------- 3. ablation A vs B

def train_examples(path: Path) -> tuple[int, int]:
    """(examples, unique problems) of a teacher JSONL file."""
    ids = [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return len(ids), len(set(ids))


def ablation(run: Run) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for label, tag in SFT_RUNS.items():
        meta = json.loads((run.root / "adapters" / tag / "train_meta.json").read_text())
        examples = problems = 0
        for data in meta["config"]["data"]:
            e, p = train_examples(run.root / "s3_teacher" / Path(data).name)
            examples, problems = examples + e, problems + p
        for strategy, decoding in DECODING.items():
            name = f"{tag}__{strategy}"
            if not run.has_val(name):
                continue
            stats = run.stats(tag, strategy) or {}
            rows.append({"run": label, "decoding": decoding, "k": 1 if strategy == "sft" else stats.get("k"),
                         **accuracy_row(run.scored(name)), "train_examples": examples, "train_problems": problems,
                         "steps": meta["steps"], "skipped_fp16_steps": meta.get("skipped_steps"),
                         "train_tokens": meta.get("train_tokens"), "final_loss": meta.get("final_loss"),
                         "train_minutes": meta["minutes"], "val_infer_seconds": stats.get("seconds")})
    diffs = []
    for strategy, decoding in DECODING.items():
        a, b = (f"{SFT_RUNS[x]}__{strategy}" for x in ("A", "B"))
        if not (run.has_val(a) and run.has_val(b)):
            continue
        c = paired_counts(run.scored(a)["correct"], run.scored(b)["correct"])
        diff, lo, hi = paired_diff_ci(c)
        diffs.append({"decoding": decoding, "acc_A_minus_B": round(diff, 4), "ci95_lo": round(lo, 4),
                      "ci95_hi": round(hi, 4), "both_right": c.both, "only_A_right": c.only_a,
                      "only_B_right": c.only_b, "both_wrong": c.neither,
                      "mcnemar_exact_p": round(mcnemar_exact_p(c.only_a, c.only_b), 4)})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


# ---------------------------------------------------------------- 4. prompting study

def prompting_names(run: Run) -> list[tuple[str, str]]:
    names = [(m, s) for m in PROMPT_MODELS for s in PROMPT_STRATEGIES if run.has_val(f"{m}__{s}")]
    return names + [(tag, s) for tag in SFT_RUNS.values() for s in DECODING if run.has_val(f"{tag}__{s}")]


def prompting_study(run: Run) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, skills = [], {}
    for tag, strategy in prompting_names(run):
        name = f"{tag}__{strategy}"
        scored = run.scored(name)
        stats = run.stats(tag, strategy)
        sampled = strategy.startswith("sc_")
        row = {"model": tag, "strategy": strategy,
               "decoding": f"k={stats['k']} T=0.7" if sampled and stats else ("derived" if not stats else "greedy"),
               **accuracy_row(scored)}
        if stats:
            row.update(max_new_tokens=stats["max_new_tokens"], sequences=stats["sequences"], capped=stats["capped"],
                       capped_share=round(stats["capped"] / stats["sequences"], 4),
                       mean_new_tokens=stats["mean_new_tokens"], seconds=stats["seconds"])
        rows.append(row)
        skills[name] = scored.groupby("skill")["correct"].mean().round(4)
    study = pd.DataFrame(rows)
    counts = [c for c in ("max_new_tokens", "sequences", "capped") if c in study.columns]
    study[counts] = study[counts].astype("Int64")
    per_skill_table = pd.DataFrame(skills)
    per_skill_table.insert(0, "n", run.val.groupby("skill").size())
    return study, per_skill_table.rename_axis("skill").reset_index()


# ---------------------------------------------------------------- 5. figures

def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRAY)
    ax.tick_params(colors=INK, labelsize=8)
    ax.set_axisbelow(True)


def fig_strategies(study: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    width = 0.38
    for i, (model, label) in enumerate(PROMPT_MODELS.items()):
        color = (BLUE, ORANGE)[i]
        for x, strategy in enumerate(PROMPT_STRATEGIES):
            hit = study[(study.model == model) & (study.strategy == strategy)]
            pos = x + (i - 0.5) * width
            if hit.empty:
                ax.text(pos, 0.02, "not run", rotation=90, ha="center", va="bottom", fontsize=6.5, color=GRAY)
                continue
            r = hit.iloc[0]
            ax.bar(pos, r.accuracy, width - 0.04, color=color, label=label if x == 0 else None)
            ax.errorbar(pos, r.accuracy, yerr=[[r.accuracy - r.ci95_lo], [r.ci95_hi - r.accuracy]],
                        fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
            ax.text(pos, r.ci95_hi + 0.015, f"{r.accuracy:.2f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(PROMPT_STRATEGIES)), PROMPT_STRATEGIES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("val accuracy (n=300)", fontsize=8, color=INK)
    ax.set_title("Prompting strategies on val (95% Wilson CI)", fontsize=9, color=INK, loc="left")
    ax.yaxis.grid(color="#e6e6e6", linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_per_skill(table: pd.DataFrame, before: str, after: str, path: Path,
                  title: str = "Per-skill accuracy before and after SFT",
                  labels: tuple[str, str] | None = None) -> None:
    labels = labels or (f"before: {before} (best prompting)", f"after: {after}")
    data = table[["skill", "n", before, after]].sort_values([after, before], ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.0, 6.4), dpi=150)
    y = range(len(data))
    ax.hlines(y, data[before], data[after], color="#d0d0d0", linewidth=1.2, zorder=1)
    ax.scatter(data[before], y, s=22, color=ORANGE, label=labels[0], zorder=2)
    ax.scatter(data[after], y, s=22, color=BLUE, label=labels[1], zorder=3)
    ax.set_yticks(list(y), data["skill"], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.03)
    ax.set_xlabel(f"val accuracy per skill ({data.n.min()}-{data.n.max()} rows per skill)", fontsize=8, color=INK)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.xaxis.grid(color="#e6e6e6", linewidth=0.6)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_ablation(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 3.2), dpi=150)
    decodings = list(DECODING.values())
    for i, (label, color) in enumerate((("A", BLUE), ("B", ORANGE))):
        rows = table[table.run == label]
        xs = [decodings.index(d) + (i - 0.5) * 0.25 for d in rows.decoding]
        ax.errorbar(xs, rows.accuracy, yerr=[rows.accuracy - rows.ci95_lo, rows.ci95_hi - rows.accuracy],
                    fmt="o", color=color, ecolor=color, elinewidth=1.2, capsize=3, markersize=6,
                    label=f"run {label} ({'real' if label == 'A' else 'real + synthetic'})")
        for x, acc in zip(xs, rows.accuracy):
            ax.text(x + 0.05, acc, f"{acc:.3f}", fontsize=7, color=INK, va="center")
    ax.set_xticks(range(len(decodings)), ["greedy", "self-consistency (k=5)"])
    ax.set_xlim(-0.6, len(decodings) - 0.4)
    ax.set_ylim(0.90, 1.0)
    ax.set_ylabel("val accuracy (n=300)", fontsize=8, color=INK)
    ax.set_title("SFT run A vs B (95% Wilson CI; axis starts at 0.90)", fontsize=8.5, color=INK, loc="left")
    ax.yaxis.grid(color="#e6e6e6", linewidth=0.6)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- round 2 (sft_A vs run C)


def round2_changed_rows(run: Run, root: Path) -> pd.DataFrame:
    """Val rows where sft_A and C differ, plus rows both got wrong."""
    def scored(tag: str) -> pd.DataFrame:
        preds = pd.read_csv(root / "preds" / f"{tag}__sft__val.csv", dtype=str, keep_default_na=False)
        return score(preds, run.val)

    both = scored("sft_A").merge(scored("sft_C")[["id", "prediction", "correct"]], on="id", suffixes=("_A", "_C"))
    rows = both[(both["correct_A"] != both["correct_C"]) | ~both["correct_A"]].copy()
    rows["result"] = rows.apply(lambda r: "both wrong" if not (r.correct_A or r.correct_C)
                                else ("only A right" if r.correct_A else "only C right"), axis=1)
    columns = ["skill", "statement", "answer", "prediction_A", "prediction_C", "result"]
    return rows[columns].rename(columns={"answer": "gold"}).sort_values(["result", "skill"]).reset_index(drop=True)


def round2_assets(run: Run, root: Path, out: Path, figures: Path) -> None:
    """Tables and the per-skill figure of round 2 from a round-2 output folder."""
    report = json.loads((root / "r4_eval_c" / "round2_report.json").read_text())
    skills = pd.DataFrame(report["per_skill_val"]).sort_values(["c_minus_a", "skill"]).reset_index(drop=True)
    skills.to_csv(out / "round2_per_skill_val_A_vs_C.csv", index=False)
    holdout = pd.read_csv(root / "r4_eval_c" / "per_skill_synth_eval_A_vs_C.csv")
    holdout.to_csv(out / "round2_per_skill_holdout_A_vs_C.csv", index=False)
    changed = round2_changed_rows(run, root)
    changed.to_csv(out / "round2_changed_val_rows.csv", index=False)
    counts = pd.read_csv(root / "r3_sft_c" / "data_counts.csv")
    parts = counts.pivot_table(index="skill", columns="part", values="examples", aggfunc="sum", fill_value=0)
    parts.reset_index().to_csv(out / "round2_train_examples_by_part.csv", index=False)
    summary = pd.DataFrame([
        {"set": name, "A_correct": report[key]["A"]["correct"], "C_correct": report[key]["C"]["correct"],
         "n": report[key]["C"]["n"], "only_A_right": report[key]["paired"]["only_A_right"],
         "only_C_right": report[key]["paired"]["only_C_right"],
         "mcnemar_exact_p": report[key]["paired"]["mcnemar_exact_p"]}
        for key, name in (("val", "val"), ("weak_val", "val, weak skills"), ("synthetic_holdout", "synthetic held-out"))
        if report.get(key)
    ])
    checks = pd.DataFrame([{"check": k, "passed": v} for k, v in report["checks"].items()])
    (out / "round2_A_vs_C.md").write_text("\n".join(md_table(t) for t in (summary, checks, skills, holdout, changed)))
    accuracy = skills.assign(sft_A=skills["a_correct"] / skills["n"], sft_C=skills["c_correct"] / skills["n"])
    fig_per_skill(accuracy, "sft_A", "sft_C", figures / "round2_per_skill_A_vs_C.png",
                  title="Per-skill val accuracy: sft_A vs run C (round 2)",
                  labels=("sft_A (round 1)", "run C (round 2)"))


# ---------------------------------------------------------------- driver

def best_prompting(run: Run) -> str:
    accs = {k: v for k, v in run.summary["val_accuracy"].items() if not k.startswith("sft_")}
    return max(sorted(accs), key=accs.get)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tables and figures from a pipeline output folder.")
    parser.add_argument("--run-dir", type=Path, default=Path("kaggle_out"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--round2-dir", type=Path, default=None, help="round-2 output folder (optional)")
    args = parser.parse_args()
    matplotlib.use("Agg")
    out, figures = args.out, args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    run = load_run(args.run_dir)

    check = submission_check(run)
    (out / "submission_check.json").write_text(json.dumps(check, indent=2))

    chosen = run.summary["chosen"]["single"]
    scored = run.scored(chosen)
    per_skill(scored).to_csv(out / f"{chosen}_per_skill.csv", index=False)
    errors = error_table(scored)
    errors.to_csv(out / f"{chosen}_errors.csv", index=False)
    (out / f"{chosen}_errors.md").write_text(md_table(errors) + "\n" + md_table(
        errors["failure_type"].value_counts().rename_axis("failure_type").reset_index()))
    train_kinds_by_skill(run.train).to_csv(out / "train_answer_kinds_by_skill.csv", index=False)

    runs, diffs = ablation(run)
    runs.to_csv(out / "ablation_AB.csv", index=False)
    diffs.to_csv(out / "ablation_AB_paired.csv", index=False)
    (out / "ablation_AB.md").write_text(md_table(runs) + "\n" + md_table(diffs))

    study, skills = prompting_study(run)
    study.to_csv(out / "prompting_study.csv", index=False)
    skills.to_csv(out / "prompting_per_skill.csv", index=False)
    (out / "prompting_study.md").write_text(md_table(study) + "\n" + md_table(skills))

    before = best_prompting(run)
    fig_strategies(study, figures / "strategy_comparison.png")
    fig_per_skill(skills, before, chosen, figures / "per_skill_before_after.png")
    fig_ablation(runs, figures / "ablation_AB.png")
    if args.round2_dir:
        round2_assets(run, args.round2_dir, out, figures)
    print(f"wrote tables to {out} and figures to {figures}")


if __name__ == "__main__":
    main()
