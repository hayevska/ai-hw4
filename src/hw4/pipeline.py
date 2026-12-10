"""Overnight pipeline S0..S7 for one unattended Kaggle session.

The orchestrator itself is CPU-only.  Every GPU step runs as a subprocess
pinned to one GPU (``CUDA_VISIBLE_DEVICES``), so memory is always released and
time caps are enforced with timeouts.  Two GPUs = two parallel lanes.

Stages (each writes ``<out>/<stage>/stage_manifest.json``; a stage marked done
is skipped on rerun):
  s0_smoke     backend choice per model: vllm:float16 > hf:float16 > hf:bfloat16
  s1_fallback  val CoT for both models, test CoT with the better one -> submission_fallback.csv
  s2_prompting 8 strategies on val for both models
  s3_teacher   Qwen3-4B teacher data (real + synthetic), rejection sampling
  s4_sft       LoRA runs A (real) and B (real + synthetic) on the better base model
  s5_eval_sft  A and B on val (greedy + self-consistency)
  s6_final     best single-pass and best self-consistency config on test
  s7_upload    best adapter to the HF Hub (optional)
Selection always uses val accuracy, never test.

Usage: python -m hw4.pipeline [--budget-hours 10]   (SMOKE=1 for the small run)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from hw4.config import MODELS, SC_TEMPERATURE, TEACHER_MODEL, RunSizes, is_smoke, out_dir, run_sizes
from hw4.data import REPO_ROOT, VAL_SIZE, load_sample_submission
from hw4.infer import DERIVED, SINGLE_PASS, finalize, pred_path
from hw4.make_submission import build_submission, check_submission

log = logging.getLogger("pipeline")
TIMEOUT_RC = -999
NAN_RC = 3
PROMPT_STRATEGIES = ["direct", "cot", "fewshot", "plan", "pot", "sc_cot", "sc_pot", "cot_pot"]
SFT_STRATEGIES = ["sft", "sc_sft"]
SMOKE_CHECK_CAP_MIN = (15, 8)
VLLM_VENV = Path(os.environ.get("HW4_VLLM_VENV", "/tmp/vllm-env"))


@dataclass(frozen=True)
class StageSpec:
    name: str
    run: Callable[["Ctx"], dict]
    est_min: tuple[float, float]  # (full, smoke) expected duration
    cap_min: tuple[float, float]  # (full, smoke) hard cap


@dataclass
class Ctx:
    root: Path
    sizes: RunSizes
    smoke: bool
    deadline: float
    gpus: int
    stage_deadline: float = 0.0
    summary: dict = field(default_factory=dict)

    def remaining_min(self, until: float | None = None) -> float:
        return ((until or self.deadline) - time.monotonic()) / 60

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)


# ---------------------------------------------------------------- subprocesses


def run_job(ctx: Ctx, name: str, args: list[str], gpu: int | None, python: str = sys.executable,
            cap_min: float | None = None) -> int:
    """Run ``python -m <args>`` with output to logs/<name>.log; return code or TIMEOUT_RC.

    The timeout is the rest of the stage budget, or ``cap_min`` if that is shorter.
    """
    timeout = max(60.0, ctx.stage_deadline - time.monotonic())
    if cap_min is not None:
        timeout = min(timeout, cap_min * 60)
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "TQDM_DISABLE": "1", "TOKENIZERS_PARALLELISM": "false"}
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    log_path = ctx.path("logs", f"{name}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with open(log_path, "a", encoding="utf-8") as f:
        try:
            rc = subprocess.run([python, "-m", *args], stdout=f, stderr=subprocess.STDOUT, env=env,
                                cwd=REPO_ROOT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = TIMEOUT_RC
    note(f"{name}: rc={rc} {(time.monotonic() - start) / 60:.1f} min" + ("" if rc == 0 else f" | {_tail(log_path)}"))
    return rc


def _tail(path: Path, lines: int = 2) -> str:
    text = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    return " / ".join(line[-160:] for line in text[-lines:])


def guarded(task: Callable[[], Any]) -> Any:
    """Run a task; on error log the traceback and return None."""
    try:
        return task()
    except Exception:
        log.error("task failed:\n%s", traceback.format_exc())
        return None


def in_parallel(*lanes: Callable[[], Any]) -> list[Any]:
    """Run lanes in threads; a lane that raises returns None."""
    with ThreadPoolExecutor(max_workers=max(1, len(lanes))) as pool:
        return list(pool.map(guarded, lanes))


def run_on_gpus(ctx: Ctx, tasks: list[Callable[[int], Any]]) -> list[Any]:
    """Task i runs on GPU i % gpus; tasks sharing a GPU run one after another."""
    results: list[Any] = [None] * len(tasks)

    def lane(gpu: int) -> None:
        for i in range(gpu, len(tasks), ctx.gpus):
            results[i] = guarded(lambda i=i: tasks[i](gpu))

    in_parallel(*[lambda g=g: lane(g) for g in range(min(ctx.gpus, len(tasks)))])
    return results


def note(message: str) -> None:
    line = f"[{datetime.now():%H:%M}] {message}"
    print(line, flush=True)
    log.info(message)


# ---------------------------------------------------------------- helpers


def python_for(spec: str) -> str:
    return str(VLLM_VENV / "bin" / "python") if spec.startswith("vllm") else sys.executable


def infer_args(ctx: Ctx, model: str, tag: str, spec: str, split: str, strategies: list[str],
               shard: tuple[int, int] = (0, 1), adapter: str | None = None) -> list[str]:
    limit = ctx.sizes.val_rows if split == "val" else ctx.sizes.test_rows
    args = ["hw4.infer", "--model", model, "--tag", tag, "--backend", spec, "--split", split,
            "--strategies", ",".join(strategies), "--k", str(ctx.sizes.sc_k), "--out-dir", str(ctx.root),
            "--shard", f"{shard[0]}/{shard[1]}"]
    if limit:
        args += ["--limit", str(limit)]
    if adapter:
        args += ["--adapter", adapter]
    return args


def run_on_test(ctx: Ctx, runtime: dict, tag: str, strategies: list[str]) -> list[str]:
    """Generate test predictions sharded over all GPUs, then merge; return finished strategies."""
    needed = expand_strategies(strategies)
    if any(not pred_path(ctx.root, tag, s, "test").exists() for s in needed):
        run_on_gpus(ctx, [
            lambda gpu, i=i: run_job(ctx, f"test_{tag}_{i}", infer_args(
                ctx, runtime["model"], tag, runtime["spec"], "test", needed, (i, ctx.gpus), runtime.get("adapter")),
                gpu=gpu, python=python_for(runtime["spec"]))
            for i in range(ctx.gpus)
        ])
    return finalize(ctx.root, tag, needed, "test", ctx.sizes.test_rows, ctx.gpus)


def expand_strategies(strategies: list[str]) -> list[str]:
    """Add the sources a derived strategy needs, keeping order and uniqueness."""
    out: list[str] = []
    for name in strategies:
        for item in (*DERIVED.get(name, ()), name):
            if item not in out:
                out.append(item)
    return out


def val_accuracies(ctx: Ctx) -> dict[str, float]:
    """Accuracy of every finished val run with the full val size, keyed ``tag__strategy``."""
    expected = ctx.sizes.val_rows or VAL_SIZE
    accs = {}
    for path in sorted(ctx.path("results").glob("*_metrics.json")):
        metrics = json.loads(path.read_text())
        if metrics["n"] == expected:
            accs[metrics["name"]] = metrics["accuracy"]
    return accs


def pick_best(accs: dict[str, float], keep: Callable[[str], bool]) -> str | None:
    """Highest accuracy among names passing ``keep``; ties go to the alphabetically first name."""
    candidates = sorted(name for name in accs if keep(name))
    return max(candidates, key=lambda n: accs[n], default=None)


def strategy_of(name: str) -> str:
    return name.split("__", 1)[1]


def tag_of(name: str) -> str:
    return name.split("__", 1)[0]


def choose_base(accs: dict[str, float], usable: list[str]) -> str | None:
    """Base model for SFT: the one with the best prompting accuracy on val."""
    best = pick_best(accs, lambda n: tag_of(n) in usable)
    return tag_of(best) if best else (usable[0] if usable else None)


def write_submission(ctx: Ctx, tag: str, strategy: str, filename: str) -> str:
    preds = pd.read_csv(pred_path(ctx.root, tag, strategy, "test"), dtype=str, keep_default_na=False)
    sample = load_sample_submission()
    if ctx.sizes.test_rows:
        sample = sample[sample["id"].isin(preds["id"])].reset_index(drop=True)
    submission = build_submission(preds, sample)
    problems = check_submission(submission, sample)
    if problems:
        raise ValueError(f"{filename}: {problems}")
    submission.to_csv(ctx.path(filename), index=False)
    return filename


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def backends(ctx: Ctx) -> dict:
    return load_json(ctx.path("s0_smoke", "backends.json"))


def runtime_for(ctx: Ctx, tag: str) -> dict | None:
    """How to run a tag: base models from S0, SFT runs from S4."""
    chosen = backends(ctx)
    if tag in MODELS:
        spec = chosen.get(tag, {}).get("spec")
        return {"model": tag, "spec": spec} if spec else None
    run = load_json(ctx.path("s4_sft", "stage_manifest.json")).get("info", {}).get("runs", {}).get(tag)
    if not run or run.get("status") not in ("completed", "time_cap"):
        return None
    return {"model": run["base"], "spec": f"hf:{run['precision']}", "adapter": run["adapter"]}


def usable_models(ctx: Ctx) -> list[str]:
    chosen = backends(ctx)
    return [m for m in MODELS if chosen.get(m, {}).get("spec")]


# ---------------------------------------------------------------- S0


def _smoke(ctx: Ctx, model: str, spec: str, gpu: int) -> bool:
    out = ctx.path("s0_smoke", f"{model.split('/')[-1]}_{spec.replace(':', '_')}.json")
    if not out.exists():
        run_job(ctx, f"smoke_{out.stem}", ["hw4.smoke", "--model", model, "--backend", spec, "--out", str(out)],
                gpu=gpu, python=python_for(spec), cap_min=SMOKE_CHECK_CAP_MIN[1 if ctx.smoke else 0])
    return bool(load_json(out).get("ok"))


def _hf_dtype(ctx: Ctx, model: str, gpu: int) -> str | None:
    for dtype in ("float16", "bfloat16"):
        if _smoke(ctx, model, f"hf:{dtype}", gpu):
            return dtype
    return None


def install_vllm(ctx: Ctx) -> bool:
    """Isolated venv with vLLM; the main environment (torch, transformers) is never touched."""
    python = VLLM_VENV / "bin" / "python"
    if os.environ.get("HW4_SKIP_VLLM") == "1":
        return False
    log_path = ctx.path("logs", "vllm_install.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timeout = max(60.0, ctx.stage_deadline - time.monotonic() - 600)
    commands = []
    uv_binary = shutil.which("uv")
    if uv_binary is None:
        commands.append([sys.executable, "-m", "pip", "install", "-q", "uv"])
    uv = [uv_binary] if uv_binary else [sys.executable, "-m", "uv"]
    if not python.exists():
        commands.append([*uv, "venv", str(VLLM_VENV)])
    commands.append([*uv, "pip", "install", "-q", "--python", str(python), "vllm", "pandas"])
    commands.append([str(python), "-c", "import vllm; print('vllm', vllm.__version__)"])
    start = time.monotonic()
    with open(log_path, "a", encoding="utf-8") as f:
        for command in commands:
            try:
                rc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = TIMEOUT_RC
            if rc != 0:
                note(f"vllm install failed (rc={rc}) | {_tail(log_path)}")
                return False
    note(f"vllm installed in {(time.monotonic() - start) / 60:.1f} min")
    return True


def s0_smoke(ctx: Ctx) -> dict:
    models = list(MODELS)
    vllm_ready, hf_dtypes = in_parallel(
        lambda: install_vllm(ctx),
        lambda: run_on_gpus(ctx, [lambda gpu, m=m: _hf_dtype(ctx, m, gpu) for m in models]),
    )
    hf = dict(zip(models, hf_dtypes or [None] * len(models)))
    vllm_ok = dict.fromkeys([*models, "teacher"], False)
    if vllm_ready:
        names = [*models, "teacher"]
        targets = [*models, TEACHER_MODEL]
        oks = run_on_gpus(ctx, [lambda gpu, t=t: _smoke(ctx, t, "vllm:float16", gpu) for t in targets])
        vllm_ok.update(zip(names, (bool(ok) for ok in oks)))
    chosen: dict[str, Any] = {}
    for model in MODELS:
        spec = "vllm:float16" if vllm_ok[model] else (f"hf:{hf[model]}" if hf[model] else None)
        chosen[model] = {"spec": spec, "hf_dtype": hf[model]}
    chosen["teacher"] = "vllm:float16" if vllm_ok["teacher"] else "hf:float16"
    chosen["vllm_installed"] = bool(vllm_ready)
    ctx.path("s0_smoke", "backends.json").write_text(json.dumps(chosen, indent=2))
    if not usable_models(ctx):
        raise RuntimeError("no model passed the smoke test")
    return chosen


# ---------------------------------------------------------------- S1, S2


def _val_lanes(ctx: Ctx, strategies: list[str], label: str) -> None:
    models = usable_models(ctx)
    specs = {m: backends(ctx)[m]["spec"] for m in models}
    run_on_gpus(ctx, [
        lambda gpu, m=m: run_job(ctx, f"{label}_{m}", infer_args(ctx, m, m, specs[m], "val", strategies),
                                 gpu=gpu, python=python_for(specs[m]))
        for m in models
    ])
    for m in models:
        finalize(ctx.root, m, strategies, "val", ctx.sizes.val_rows)


def s1_fallback(ctx: Ctx) -> dict:
    _val_lanes(ctx, ["cot"], "s1_val")
    accs = val_accuracies(ctx)
    best = pick_best(accs, lambda n: strategy_of(n) == "cot" and tag_of(n) in usable_models(ctx))
    if best is None:
        raise RuntimeError("no val CoT result")
    tag = tag_of(best)
    if "cot" not in run_on_test(ctx, runtime_for(ctx, tag), tag, ["cot"]):
        raise RuntimeError("test CoT did not finish")
    write_submission(ctx, tag, "cot", "submission_fallback.csv")
    return {"model": tag, "val_cot": accs[best], "file": "submission_fallback.csv"}


def s2_prompting(ctx: Ctx) -> dict:
    if not usable_models(ctx):
        raise RuntimeError("no usable model")
    _val_lanes(ctx, PROMPT_STRATEGIES, "s2_val")
    accs = val_accuracies(ctx)
    return {name: acc for name, acc in accs.items() if tag_of(name) in MODELS}


# ---------------------------------------------------------------- S3


def _teacher(ctx: Ctx, source: str, gpu: int, samples: int) -> bool:
    out = ctx.path("s3_teacher")
    if (out / f"teacher_{source}_passrate.csv").exists():
        return True
    specs = [backends(ctx).get("teacher", "hf:float16")]
    if specs[0] != "hf:float16":
        specs.append("hf:float16")
    for spec in specs:
        args = ["hw4.teacher", "--source", source, "--backend", spec, "--samples", str(samples),
                "--out-dir", str(out)]
        if source == "synth":
            args += ["--synth-csv", str(out / "synth.csv")]
        elif ctx.sizes.train_rows:
            args += ["--limit", str(ctx.sizes.train_rows)]
        if run_job(ctx, f"teacher_{source}_{spec.split(':')[0]}", args, gpu=gpu, python=python_for(spec)) == 0:
            return True
    return False


def s3_teacher(ctx: Ctx) -> dict:
    synth_csv = ctx.path("s3_teacher", "synth.csv")
    synth_csv.parent.mkdir(parents=True, exist_ok=True)
    if not synth_csv.exists():
        run_job(ctx, "synth", ["hw4.synth", "--out", str(synth_csv), "--per-skill", str(ctx.sizes.synth_per_skill)], gpu=None)
    samples = ctx.sizes.teacher_samples
    real_ok, synth_ok = run_on_gpus(ctx, [
        lambda gpu: _teacher(ctx, "real", gpu, samples),
        lambda gpu: _teacher(ctx, "synth", gpu, max(1, samples // 2)),
    ])
    info = {"real": bool(real_ok), "synth": bool(synth_ok)}
    for source in ("real", "synth"):
        path = ctx.path("s3_teacher", f"teacher_{source}.jsonl")
        info[f"{source}_samples"] = sum(1 for _ in open(path, encoding="utf-8")) if path.exists() else 0
    if not info["real_samples"]:
        raise RuntimeError("no real teacher data")
    return info


# ---------------------------------------------------------------- S4, S5


def _train(ctx: Ctx, run: str, base: str, data: list[str], precision: str, gpu: int) -> dict:
    out = ctx.path("adapters", run)
    meta = load_json(out / "train_meta.json")
    if meta.get("status") in ("completed", "time_cap"):
        return {**meta, "precision": meta["config"]["precision"]}
    cap = max(5.0, ctx.remaining_min(ctx.stage_deadline) - 10)
    for attempt in [precision] + (["bfloat16"] if precision == "float16" else []):
        args = ["hw4.sft", "--base", base, "--data", *data, "--out-dir", str(out), "--precision", attempt,
                "--epochs", str(ctx.sizes.sft_epochs), "--time-cap-min", f"{cap:.0f}"]
        if ctx.sizes.sft_max_steps:
            args += ["--max-steps", str(ctx.sizes.sft_max_steps)]
        rc = run_job(ctx, f"sft_{run}_{attempt}", args, gpu=gpu)
        meta = load_json(out / "train_meta.json")
        if rc != NAN_RC:
            break
        note(f"sft {run}: non-finite loss with {attempt}")
        cap = max(5.0, ctx.remaining_min(ctx.stage_deadline) - 10)
    return {**meta, "precision": meta.get("config", {}).get("precision"), "rc": rc}


def s4_sft(ctx: Ctx) -> dict:
    base = choose_base(val_accuracies(ctx), usable_models(ctx))
    if base is None:
        raise RuntimeError("no usable base model")
    precision = backends(ctx)[base].get("hf_dtype") or "float16"
    real = str(ctx.path("s3_teacher", "teacher_real.jsonl"))
    synth = ctx.path("s3_teacher", "teacher_synth.jsonl")
    plans = {"sft_A": [real]}
    if synth.exists() and synth.stat().st_size:
        plans["sft_B"] = [real, str(synth)]
    tasks = [lambda gpu, r=r, d=d: _train(ctx, r, base, d, precision, gpu) for r, d in plans.items()]
    metas = dict(zip(plans, run_on_gpus(ctx, tasks)))
    runs = {
        run: {"base": base, "status": (meta or {}).get("status"), "precision": (meta or {}).get("precision"),
              "adapter": str(ctx.path("adapters", run, "final")), "data": plans[run],
              "steps": (meta or {}).get("steps"), "final_loss": (meta or {}).get("final_loss")}
        for run, meta in metas.items()
    }
    return {"base": base, "runs": runs}


def s5_eval_sft(ctx: Ctx) -> dict:
    tags = [t for t in ("sft_A", "sft_B") if runtime_for(ctx, t)]
    if not tags:
        raise RuntimeError("no finished SFT run")
    runtimes = {t: runtime_for(ctx, t) for t in tags}
    run_on_gpus(ctx, [
        lambda gpu, t=t: run_job(ctx, f"s5_{t}", infer_args(
            ctx, runtimes[t]["model"], t, runtimes[t]["spec"], "val", SFT_STRATEGIES, adapter=runtimes[t]["adapter"]),
            gpu=gpu)
        for t in tags
    ])
    for tag in tags:
        finalize(ctx.root, tag, SFT_STRATEGIES, "val", ctx.sizes.val_rows)
    return {n: a for n, a in val_accuracies(ctx).items() if tag_of(n).startswith("sft_")}


# ---------------------------------------------------------------- S6, S7


def _runnable(ctx: Ctx, name: str) -> bool:
    return runtime_for(ctx, tag_of(name)) is not None


def s6_final(ctx: Ctx) -> dict:
    accs = val_accuracies(ctx)
    best_single = pick_best(accs, lambda n: strategy_of(n) in SINGLE_PASS and _runnable(ctx, n))
    best_sc = pick_best(accs, lambda n: strategy_of(n) not in SINGLE_PASS and _runnable(ctx, n))
    info: dict[str, Any] = {"best_single": best_single, "best_sc": best_sc}
    for key, name, filename in (("single", best_single, "submission_single.csv"), ("sc", best_sc, "submission_sc.csv")):
        if name is None:
            continue
        tag, strategy = tag_of(name), strategy_of(name)
        try:
            if strategy in run_on_test(ctx, runtime_for(ctx, tag), tag, [strategy]):
                info[key] = write_submission(ctx, tag, strategy, filename)
                info[f"{key}_val_acc"] = accs[name]
        except Exception as exc:
            info[f"{key}_error"] = f"{type(exc).__name__}: {exc}"
    # Keep both files present: single falls back to the S1 file, sc to the single file.
    for key, source, target in (("single", "submission_fallback.csv", "submission_single.csv"),
                                ("sc", "submission_single.csv", "submission_sc.csv")):
        if key not in info and ctx.path(source).exists():
            shutil.copy(ctx.path(source), ctx.path(target))
            info[key] = f"{target} (copy of {source})"
    if "single" not in info:
        raise RuntimeError("no submission produced")
    return info


def s7_upload(ctx: Ctx) -> dict:
    accs = val_accuracies(ctx)
    best = pick_best(accs, lambda n: tag_of(n).startswith("sft_") and _runnable(ctx, n))
    if best is None:
        return {"status": "skipped: no SFT run"}
    tag = tag_of(best)
    rt = runtime_for(ctx, tag)
    adapter_dir = Path(rt["adapter"]).parent
    args = ["hw4.hf_upload", "--adapter", rt["adapter"], "--meta", str(adapter_dir / "train_meta.json"),
            "--base", rt["model"], "--val-acc", str(accs[best]), "--card-out", str(ctx.path("results", "model_card.md"))]
    if tag == "sft_B":
        args.append("--synthetic")
    rc = run_job(ctx, "s7_upload", args, gpu=None)
    return {"adapter": tag, "rc": rc, "log": _tail(ctx.path("logs", "s7_upload.log"), 1)}


STAGES = [
    StageSpec("s0_smoke", s0_smoke, (20, 10), (45, 20)),
    StageSpec("s1_fallback", s1_fallback, (25, 4), (70, 10)),
    StageSpec("s2_prompting", s2_prompting, (45, 4), (120, 10)),
    StageSpec("s3_teacher", s3_teacher, (50, 5), (120, 10)),
    StageSpec("s4_sft", s4_sft, (50, 5), (150, 10)),
    StageSpec("s5_eval_sft", s5_eval_sft, (15, 3), (45, 8)),
]
S6_RESERVE_MIN = (150, 6)
S7_CAP_MIN = (15, 3)


# ---------------------------------------------------------------- driver


def run_stage(ctx: Ctx, spec: StageSpec, reserve_min: float) -> None:
    folder = ctx.path(spec.name)
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "stage_manifest.json"
    previous = load_json(manifest_path)
    if previous.get("status") == "done":
        note(f"{spec.name}: done earlier, skipped")
        ctx.summary["stages"][spec.name] = previous
        return
    idx = 1 if ctx.smoke else 0
    available = ctx.remaining_min() - reserve_min
    record: dict[str, Any] = {"stage": spec.name, "started": datetime.now().isoformat(timespec="seconds")}
    if available < spec.est_min[idx]:
        record.update(status="skipped_time", minutes=0, info={"available_min": round(available, 1)})
        note(f"{spec.name}: skipped, {available:.0f} min available")
    else:
        cap = min(spec.cap_min[idx], available)
        ctx.stage_deadline = time.monotonic() + cap * 60
        note(f"{spec.name}: start (cap {cap:.0f} min, {ctx.remaining_min():.0f} min left)")
        start = time.monotonic()
        try:
            record.update(status="done", info=spec.run(ctx))
        except Exception as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            log.error("%s failed:\n%s", spec.name, traceback.format_exc())
        record["minutes"] = round((time.monotonic() - start) / 60, 1)
        note(f"{spec.name}: {record['status']} in {record['minutes']} min")
    manifest_path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str))
    ctx.summary["stages"][spec.name] = record
    write_summary(ctx)


def write_summary(ctx: Ctx) -> None:
    stages = ctx.summary["stages"]
    ctx.summary.update(
        smoke=ctx.smoke,
        val_accuracy=val_accuracies(ctx),
        backends=backends(ctx),
        chosen=stages.get("s6_final", {}).get("info", {}),
        failures={n: s.get("error") or s["status"] for n, s in stages.items() if s.get("status") != "done"},
    )
    path = ctx.path("results", "summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ctx.summary, indent=2, ensure_ascii=False, default=str))
    write_experiment_log(ctx)


def write_experiment_log(ctx: Ctx) -> None:
    """One row per val run (raw facts for EXPERIMENTS.md)."""
    rows = []
    for name, acc in val_accuracies(ctx).items():
        tag, strategy = tag_of(name), strategy_of(name)
        runtime = runtime_for(ctx, tag) or {}
        sampled = strategy.startswith("sc_") or strategy == "cot_pot"
        rows.append({
            "run": name, "model": runtime.get("model", tag), "adapter": runtime.get("adapter", ""),
            "strategy": strategy, "backend": runtime.get("spec", ""),
            "decoding": f"k={ctx.sizes.sc_k} T={SC_TEMPERATURE}" if sampled else "greedy",
            "val_n": ctx.sizes.val_rows or VAL_SIZE, "val_acc": acc,
        })
    pd.DataFrame(rows).to_csv(ctx.path("results", "experiment_log.csv"), index=False)


def restore(resume_dir: Path | None, root: Path) -> None:
    """Copy outputs of an earlier session (attached as Kaggle input) into the working dir."""
    if resume_dir is None:
        return
    if not resume_dir.is_dir():
        note(f"resume dir {resume_dir} not found, starting fresh")
        return
    shutil.copytree(resume_dir, root, dirs_exist_ok=True)
    note(f"restored earlier outputs from {resume_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the whole GPU pipeline.")
    parser.add_argument("--budget-hours", type=float, default=float(os.environ.get("HW4_BUDGET_HOURS", 10)))
    parser.add_argument("--out-dir", type=Path, default=out_dir())
    parser.add_argument("--resume-dir", type=Path, default=os.environ.get("HW4_RESUME_DIR") or None)
    args = parser.parse_args()
    root = args.out_dir
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=root / "pipeline.log", level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    restore(args.resume_dir, root)
    ctx = Ctx(root=root, sizes=run_sizes(), smoke=is_smoke(), deadline=time.monotonic() + args.budget_hours * 3600,
              gpus=int(os.environ.get("HW4_GPUS", "2")), summary={"stages": {}})
    note(f"pipeline start: smoke={ctx.smoke} budget={args.budget_hours} h gpus={ctx.gpus} out={root}")
    idx = 1 if ctx.smoke else 0
    for spec in STAGES:
        run_stage(ctx, spec, S6_RESERVE_MIN[idx])
    run_stage(ctx, StageSpec("s6_final", s6_final, (1, 1), (24 * 60, 24 * 60)), reserve_min=S7_CAP_MIN[idx])
    run_stage(ctx, StageSpec("s7_upload", s7_upload, (1, 1), S7_CAP_MIN), reserve_min=0)
    note(f"pipeline end: {ctx.remaining_min():.0f} min of budget left")


if __name__ == "__main__":
    main()
