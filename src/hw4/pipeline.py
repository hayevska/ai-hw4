"""Overnight pipeline for one unattended Kaggle session, ordered for score first.

The orchestrator itself is CPU-only.  Every GPU step runs as a subprocess
pinned to one GPU (``CUDA_VISIBLE_DEVICES``), so memory is always released and
time caps are enforced with timeouts.  Two GPUs = two parallel lanes.

Stages, in run order (each writes ``<out>/<stage>/stage_manifest.json``; a stage
marked done is skipped on rerun unless it is selected explicitly):
  s0_smoke      precision per model (hf:float16res > hf:bfloat16); vLLM venv + check for the teacher
  s1_fallback   val cot, direct, pot for both models (course minimum), test run of the best -> submission_fallback.csv
  s3_teacher    Qwen3-4B teacher data (real + synthetic), rejection sampling
  s4_sft        LoRA runs A (real) and B (real + synthetic) on the better base model
  s5_eval_sft   A and B on val (greedy + self-consistency)
  s6_final      best single-pass config on test; self-consistency on test only if it beats greedy on val
                by more than SC_MIN_GAIN (always writes both files)
  s2_prompting  extra prompting strategies (fewshot, plan) on val; self-consistency only for the best config
  s6b_refresh   s6 again, in case s2 found a better config (reuses existing test predictions)
  s7_upload     adapter behind submission_single.csv to the HF Hub (optional)
Selection always uses val accuracy, never test.

Usage: python -m hw4.pipeline [--budget-hours 10] [--stages s4,s5]   (SMOKE=1 for the small run)
"""

from __future__ import annotations

import argparse
import importlib.metadata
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

from hw4.config import (
    DEFAULT_MODEL, HF_PRECISIONS, MODELS, SC_MIN_GAIN, SC_TEMPERATURE, TEACHER_MODEL, RunSizes, is_smoke, out_dir, run_sizes,
)
from hw4.data import REPO_ROOT, VAL_SIZE, load_sample_submission, load_test
from hw4.infer import DERIVED, SINGLE_PASS, finalize, pred_path
from hw4.make_submission import FALLBACK_ANSWER, build_submission, check_submission

log = logging.getLogger("pipeline")
TIMEOUT_RC = -999
NAN_RC = 3
S1_STRATEGIES = ["cot", "direct", "pot"]  # course minimum: 3 prompting strategies on both models
EXTRA_PROMPT_STRATEGIES = ["fewshot", "plan"]
SC_VARIANTS = {"sft": ("sc_sft",), "cot": ("sc_cot", "cot_pot"), "pot": ("sc_pot", "cot_pot")}
SFT_STRATEGIES = ["sft", "sc_sft"]
SMOKE_CHECK_CAP_MIN = (15, 8)
TORCHAO_MIN_VERSION = (0, 16)
MAX_SINGLE_ATTEMPTS = 3
VLLM_VENV = Path(os.environ.get("HW4_VLLM_VENV", "/tmp/vllm-env"))


class StageError(RuntimeError):
    """A stage failure that still carries the stage's details for its manifest."""

    def __init__(self, message: str, info: dict):
        super().__init__(message)
        self.info = info


@dataclass(frozen=True)
class StageSpec:
    name: str
    run: Callable[["Ctx"], dict]
    est_min: tuple[float, float]  # (full, smoke) expected duration
    cap_min: tuple[float, float]  # (full, smoke) hard cap
    reserve_min: tuple[float, float]  # (full, smoke) time kept free for the stages after it

    @property
    def sid(self) -> str:
        return self.name.split("_", 1)[0]


@dataclass
class Ctx:
    root: Path
    sizes: RunSizes
    smoke: bool
    deadline: float
    gpus: int
    selected: set[str] | None = None
    stage_deadline: float = 0.0
    summary: dict = field(default_factory=dict)

    def remaining_min(self, until: float | None = None) -> float:
        return ((until or self.deadline) - time.monotonic()) / 60

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def wants(self, sid: str) -> bool:
        return self.selected is None or sid in self.selected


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


# ---------------------------------------------------------------- environment


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for piece in version.split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


def remove_old_torchao() -> None:
    """peft refuses to work with an old torchao; torchao is not needed here, so remove it."""
    try:
        version = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError:
        return
    if _version_tuple(version) >= TORCHAO_MIN_VERSION:
        return
    rc = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                        capture_output=True, text=True).returncode
    note(f"torchao {version} is older than {TORCHAO_MIN_VERSION} (peft needs newer): uninstall rc={rc}")


# ---------------------------------------------------------------- helpers


def python_for(spec: str) -> str:
    return str(VLLM_VENV / "bin" / "python") if spec.startswith("vllm") else sys.executable


def sc_k_for(ctx: Ctx, tag: str) -> int:
    return ctx.sizes.sc_k if tag.startswith("sft_") else ctx.sizes.prompt_sc_k


def infer_args(ctx: Ctx, model: str, tag: str, spec: str, split: str, strategies: list[str],
               shard: tuple[int, int] = (0, 1), adapter: str | None = None) -> list[str]:
    limit = ctx.sizes.val_rows if split == "val" else ctx.sizes.test_rows
    args = ["hw4.infer", "--model", model, "--tag", tag, "--backend", spec, "--split", split,
            "--strategies", ",".join(strategies), "--k", str(sc_k_for(ctx, tag)), "--out-dir", str(ctx.root),
            "--shard", f"{shard[0]}/{shard[1]}"]
    if limit:
        args += ["--limit", str(limit)]
    if adapter:
        args += ["--adapter", adapter]
    return args


def expand_strategies(strategies: list[str]) -> list[str]:
    """Add the sources a derived strategy needs, keeping order and uniqueness."""
    out: list[str] = []
    for name in strategies:
        for item in (*DERIVED.get(name, ()), name):
            if item not in out:
                out.append(item)
    return out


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


def val_accuracies(ctx: Ctx) -> dict[str, float]:
    """Accuracy of every finished val run with the full val size, keyed ``tag__strategy``."""
    expected = ctx.sizes.val_rows or VAL_SIZE
    accs = {}
    for path in sorted(ctx.path("results").glob("*_metrics.json")):
        metrics = json.loads(path.read_text())
        if metrics["n"] == expected:
            accs[metrics["name"]] = metrics["accuracy"]
    return accs


def ranked(accs: dict[str, float], keep: Callable[[str], bool]) -> list[str]:
    """Names passing ``keep``, best val accuracy first; ties alphabetical."""
    return sorted((n for n in accs if keep(n)), key=lambda n: (-accs[n], n))


def pick_best(accs: dict[str, float], keep: Callable[[str], bool]) -> str | None:
    names = ranked(accs, keep)
    return names[0] if names else None


def strategy_of(name: str) -> str:
    return name.split("__", 1)[1]


def tag_of(name: str) -> str:
    return name.split("__", 1)[0]


def choose_base(accs: dict[str, float], usable: list[str]) -> str | None:
    """Base model for SFT: the one with the best prompting accuracy on val."""
    best = pick_best(accs, lambda n: tag_of(n) in usable)
    return tag_of(best) if best else default_model(usable)


def default_model(usable: list[str]) -> str:
    return DEFAULT_MODEL if DEFAULT_MODEL in usable or not usable else usable[0]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def backends(ctx: Ctx) -> dict:
    return load_json(ctx.path("s0_smoke", "backends.json"))


def usable_models(ctx: Ctx) -> list[str]:
    chosen = backends(ctx)
    return [m for m in MODELS if chosen.get(m, {}).get("spec")]


def runtime_for(ctx: Ctx, tag: str) -> dict | None:
    """How to run a tag: base models from S0 (bf16 if S0 has no answer), SFT runs from S4."""
    if tag in MODELS:
        spec = backends(ctx).get(tag, {}).get("spec") or f"hf:{HF_PRECISIONS[-1]}"
        return {"model": tag, "spec": spec}
    run = load_json(ctx.path("s4_sft", "stage_manifest.json")).get("info", {}).get("runs", {}).get(tag)
    if not run or run.get("status") not in ("completed", "time_cap"):
        return None
    return {"model": run["base"], "spec": f"hf:{run['precision']}", "adapter": run["adapter"]}


def write_submission(ctx: Ctx, tag: str, strategy: str, filename: str) -> str:
    preds = pd.read_csv(pred_path(ctx.root, tag, strategy, "test"), dtype=str, keep_default_na=False)
    sample = _sample(ctx)
    submission = build_submission(preds, sample)
    problems = check_submission(submission, sample)
    if problems:
        raise ValueError(f"{filename}: {problems}")
    submission.to_csv(ctx.path(filename), index=False)
    return filename


def _sample(ctx: Ctx) -> pd.DataFrame:
    """sample_submission rows (in SMOKE mode only the test rows that are processed)."""
    sample = load_sample_submission()
    if ctx.sizes.test_rows:
        ids = set(load_test().sort_values("id")["id"].head(ctx.sizes.test_rows))
        sample = sample[sample["id"].isin(ids)].reset_index(drop=True)
    return sample


def estimate_test_minutes(ctx: Ctx, tag: str, strategies: list[str]) -> float | None:
    """Test inference time from the measured val generation time of the same runs (None if unknown)."""
    path = ctx.path("results", "gen_stats.jsonl")
    if not path.exists():
        return None
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seconds, rows = {}, {}
    for r in records:
        if r["split"] == "val" and r["tag"] == tag and r["strategy"] in strategies:
            seconds[r["strategy"]] = r["seconds"]
            rows[r["strategy"]] = r["rows"]
    if set(seconds) != {s for s in strategies if s not in DERIVED}:
        return None
    test_rows = ctx.sizes.test_rows or len(load_sample_submission())
    per_gpu = sum(seconds[s] * test_rows / rows[s] for s in seconds) / ctx.gpus
    return per_gpu / 60 + 3  # + model load


# ---------------------------------------------------------------- S0


def _smoke(ctx: Ctx, model: str, spec: str, gpu: int) -> bool:
    out = ctx.path("s0_smoke", f"{model.split('/')[-1]}_{spec.replace(':', '_')}.json")
    if not out.exists():
        run_job(ctx, f"smoke_{out.stem}", ["hw4.smoke", "--model", model, "--backend", spec, "--out", str(out)],
                gpu=gpu, python=python_for(spec), cap_min=SMOKE_CHECK_CAP_MIN[1 if ctx.smoke else 0])
    return bool(load_json(out).get("ok"))


def _hf_precision(ctx: Ctx, model: str, gpu: int) -> str | None:
    for precision in HF_PRECISIONS:
        if _smoke(ctx, model, f"hf:{precision}", gpu):
            return precision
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


def _teacher_backend(ctx: Ctx) -> str:
    """vLLM (fp16 works for Qwen3) if it installs and passes the check, else HF fp16."""
    if install_vllm(ctx) and _smoke(ctx, TEACHER_MODEL, "vllm:float16", gpu=0):
        return "vllm:float16"
    return "hf:float16"


def s0_smoke(ctx: Ctx) -> dict:
    """vLLM refuses fp16 for Gemma 3, so it is only tried for the teacher (and only if S3 will run)."""
    models = list(MODELS)
    previous = backends(ctx)
    precisions = run_on_gpus(ctx, [lambda gpu, m=m: _hf_precision(ctx, m, gpu) for m in models])
    chosen: dict[str, Any] = {
        m: {"spec": f"hf:{p}" if p else None, "hf_dtype": p} for m, p in zip(models, precisions)
    }
    chosen["teacher"] = _teacher_backend(ctx) if ctx.wants("s3") else previous.get("teacher", "hf:float16")
    ctx.path("s0_smoke").mkdir(parents=True, exist_ok=True)
    ctx.path("s0_smoke", "backends.json").write_text(json.dumps(chosen, indent=2))
    if not usable_models(ctx):
        raise RuntimeError("no model passed the smoke test")
    return chosen


# ---------------------------------------------------------------- S1, S2


def _val_lanes(ctx: Ctx, models: list[str], strategies: list[str], label: str) -> dict[str, int]:
    """One val job per model (one model load for all strategies); returns return codes."""
    runtimes = {m: runtime_for(ctx, m) for m in models}
    codes = run_on_gpus(ctx, [
        lambda gpu, m=m: run_job(ctx, f"{label}_{m}", infer_args(ctx, m, m, runtimes[m]["spec"], "val", strategies),
                                 gpu=gpu, python=python_for(runtimes[m]["spec"]))
        for m in models
    ])
    for m in models:
        finalize(ctx.root, m, strategies, "val", ctx.sizes.val_rows)
    return dict(zip(models, codes))


def s1_fallback(ctx: Ctx) -> dict:
    """Three prompting strategies on val for both models; the best one on test -> fallback submission.

    If val selection fails, the default model's CoT is used without selection.
    """
    models = usable_models(ctx) or [DEFAULT_MODEL]
    codes = _val_lanes(ctx, models, S1_STRATEGIES, "s1_val")
    accs = val_accuracies(ctx)
    best = pick_best(accs, lambda n: strategy_of(n) in S1_STRATEGIES and tag_of(n) in models)
    tag, strategy = (tag_of(best), strategy_of(best)) if best else (default_model(models), "cot")
    if best is None:
        note(f"s1: no val result, using default {tag}__cot")
    if strategy not in run_on_test(ctx, runtime_for(ctx, tag), tag, [strategy]):
        raise RuntimeError(f"test {strategy} for {tag} did not finish")
    write_submission(ctx, tag, strategy, "submission_fallback.csv")
    return {"config": f"{tag}__{strategy}", "selected_by_val": best is not None, "val_acc": accs.get(best or ""),
            "rc": codes, "file": "submission_fallback.csv"}


def s2_prompting(ctx: Ctx) -> dict:
    """Extra single-pass strategies for both models, then self-consistency for the best config only."""
    models = usable_models(ctx)
    if not models:
        raise RuntimeError("no usable model")
    codes = _val_lanes(ctx, models, EXTRA_PROMPT_STRATEGIES, "s2_val")
    accs = val_accuracies(ctx)
    best = pick_best(accs, lambda n: tag_of(n) in models and strategy_of(n) in ("cot", "pot"))
    info: dict[str, Any] = {"rc": codes, "sc_for": best}
    if best:
        tag = tag_of(best)
        sc = "sc_pot" if strategy_of(best) == "pot" else "sc_cot"
        info["rc_sc"] = _val_lanes(ctx, [tag], [sc, "cot_pot"], "s2_sc")
    info["val"] = {n: a for n, a in val_accuracies(ctx).items() if tag_of(n) in MODELS}
    failed = {m: rc for m, rc in {**codes, **info.get("rc_sc", {})}.items() if rc != 0}
    if failed:
        raise StageError(f"val jobs did not finish: {failed} (finished results are kept)", info)
    return info


# ---------------------------------------------------------------- S3


def _teacher(ctx: Ctx, source: str, gpu: int, samples: int, keep: int) -> bool:
    out = ctx.path("s3_teacher")
    if (out / f"teacher_{source}_passrate.csv").exists():
        return True
    specs = [backends(ctx).get("teacher", "hf:float16")]
    if specs[0] != "hf:float16":
        specs.append("hf:float16")
    for spec in specs:
        args = ["hw4.teacher", "--source", source, "--backend", spec, "--samples", str(samples),
                "--keep", str(keep), "--out-dir", str(out)]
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
        run_job(ctx, "synth", ["hw4.synth", "--out", str(synth_csv), "--per-skill", str(ctx.sizes.synth_per_skill)],
                gpu=None)
    samples = ctx.sizes.teacher_samples
    real_ok, synth_ok = run_on_gpus(ctx, [
        lambda gpu: _teacher(ctx, "real", gpu, samples, keep=2),
        lambda gpu: _teacher(ctx, "synth", gpu, max(1, samples // 2), keep=1),
    ])
    info: dict[str, Any] = {"real": bool(real_ok), "synth": bool(synth_ok)}
    for source in ("real", "synth"):
        path = ctx.path("s3_teacher", f"teacher_{source}.jsonl")
        info[f"{source}_samples"] = sum(1 for _ in open(path, encoding="utf-8")) if path.exists() else 0
    if not info["real_samples"]:
        raise RuntimeError("no real teacher data")
    return info


# ---------------------------------------------------------------- S4, S5


def _train(ctx: Ctx, run: str, base: str, data: list[str], precision: str, gpu: int) -> dict:
    """Train one LoRA run; a non-finite loss restarts it in bf16."""
    out = ctx.path("adapters", run)
    meta = load_json(out / "train_meta.json")
    if meta.get("status") in ("completed", "time_cap"):
        return {**meta, "precision": meta["config"]["precision"], "rc": 0}
    rc = None
    for attempt in [precision] + (["bfloat16"] if precision != "bfloat16" else []):
        cap = max(3.0, ctx.remaining_min(ctx.stage_deadline) - 5)
        args = ["hw4.sft", "--base", base, "--data", *data, "--out-dir", str(out), "--precision", attempt,
                "--epochs", str(ctx.sizes.sft_epochs), "--time-cap-min", f"{cap:.0f}"]
        if ctx.sizes.sft_max_steps:
            args += ["--max-steps", str(ctx.sizes.sft_max_steps)]
        rc = run_job(ctx, f"sft_{run}_{attempt}", args, gpu=gpu)
        meta = load_json(out / "train_meta.json")
        if rc != NAN_RC:
            break
        note(f"sft {run}: non-finite loss with {attempt}")
    return {**meta, "precision": meta.get("config", {}).get("precision"), "rc": rc}


def s4_sft(ctx: Ctx) -> dict:
    base = choose_base(val_accuracies(ctx), usable_models(ctx))
    precision = backends(ctx).get(base, {}).get("hf_dtype") or HF_PRECISIONS[0]
    real = ctx.path("s3_teacher", "teacher_real.jsonl")
    synth = ctx.path("s3_teacher", "teacher_synth.jsonl")
    if not real.exists():
        raise RuntimeError("no teacher data (run s3 first)")
    plans = {"sft_A": [str(real)]}
    if synth.exists() and synth.stat().st_size:
        plans["sft_B"] = [str(real), str(synth)]
    tasks = [lambda gpu, r=r, d=d: _train(ctx, r, base, d, precision, gpu) for r, d in plans.items()]
    metas = dict(zip(plans, run_on_gpus(ctx, tasks)))
    runs = {
        run: {"base": base, "status": (meta or {}).get("status"), "precision": (meta or {}).get("precision"),
              "adapter": str(ctx.path("adapters", run, "final")), "data": plans[run], "rc": (meta or {}).get("rc"),
              "steps": (meta or {}).get("steps"), "final_loss": (meta or {}).get("final_loss"),
              "minutes": (meta or {}).get("minutes"), "train_tokens": (meta or {}).get("train_tokens")}
        for run, meta in metas.items()
    }
    info = {"base": base, "runs": runs}
    if not any(r["status"] in ("completed", "time_cap") for r in runs.values()):
        raise StageError(f"no SFT run finished: { {r: v['rc'] for r, v in runs.items()} }", info)
    return info


def s5_eval_sft(ctx: Ctx) -> dict:
    tags = [t for t in ("sft_A", "sft_B") if runtime_for(ctx, t)]
    if not tags:
        raise RuntimeError("no finished SFT run")
    runtimes = {t: runtime_for(ctx, t) for t in tags}
    codes = run_on_gpus(ctx, [
        lambda gpu, t=t: run_job(ctx, f"s5_{t}", infer_args(
            ctx, runtimes[t]["model"], t, runtimes[t]["spec"], "val", SFT_STRATEGIES, adapter=runtimes[t]["adapter"]),
            gpu=gpu)
        for t in tags
    ])
    for tag in tags:
        finalize(ctx.root, tag, SFT_STRATEGIES, "val", ctx.sizes.val_rows)
    accs = {n: a for n, a in val_accuracies(ctx).items() if tag_of(n).startswith("sft_")}
    if not accs:
        raise RuntimeError(f"no SFT val result, rc={dict(zip(tags, codes))}")
    return accs


# ---------------------------------------------------------------- S6, S7


def _produce(ctx: Ctx, name: str, filename: str, info: dict) -> bool:
    """Test predictions for ``tag__strategy`` (if they fit in the time left) and the submission file."""
    tag, strategy = tag_of(name), strategy_of(name)
    runtime = runtime_for(ctx, tag)
    if runtime is None:
        return False
    needed = expand_strategies([strategy])
    missing = [s for s in needed if not pred_path(ctx.root, tag, s, "test").exists()]
    estimate = estimate_test_minutes(ctx, tag, missing) if missing else 0.0
    left = ctx.remaining_min(ctx.stage_deadline)
    if estimate is not None and estimate > left:
        info.setdefault("skipped", []).append(f"{name}: needs ~{estimate:.0f} min, {left:.0f} left")
        return False
    try:
        if strategy not in run_on_test(ctx, runtime, tag, [strategy]):
            info.setdefault("errors", []).append(f"{name}: test predictions incomplete")
            return False
        write_submission(ctx, tag, strategy, filename)
    except Exception as exc:
        info.setdefault("errors", []).append(f"{name}: {type(exc).__name__}: {exc}")
        return False
    return True


def _write_zero_submission(ctx: Ctx, filename: str) -> None:
    sample = _sample(ctx)
    pd.DataFrame({"id": sample["id"], "answer": FALLBACK_ANSWER}).to_csv(ctx.path(filename), index=False)


def s6_final(ctx: Ctx) -> dict:
    """Always leaves a valid submission_single.csv and submission_sc.csv.

    single: best single-pass val config -> best val config of any kind -> default model CoT
            -> copy of submission_fallback.csv -> all-zero file (reported as failure)
    sc:     self-consistency variant of the single config, only if it beats it on val by more than
            SC_MIN_GAIN (saves the long test run otherwise) -> copy of submission_single.csv
    """
    accs = val_accuracies(ctx)

    def runnable(name: str) -> bool:
        return runtime_for(ctx, tag_of(name)) is not None

    single_chain = single_candidates(accs, runnable, f"{default_model(usable_models(ctx))}__cot")
    info: dict[str, Any] = {"single_chain": single_chain}
    for name in single_chain:
        if _produce(ctx, name, "submission_single.csv", info):
            info.update(single=name, single_val_acc=accs.get(name))
            break
    sc_name, gain = sc_candidate(accs, info.get("single"))
    info.update(sc_candidate=sc_name, sc_val_gain=gain)
    if sc_name is None:
        info["sc_decision"] = "skipped: no self-consistency result on val for the single config"
    elif round(gain, 6) <= SC_MIN_GAIN:
        info["sc_decision"] = f"skipped: val gain {gain:+.4f} <= {SC_MIN_GAIN}"
    elif _produce(ctx, sc_name, "submission_sc.csv", info):
        info.update(sc=sc_name, sc_val_acc=accs[sc_name], sc_decision=f"run: val gain {gain:+.4f}")
    for key, source, target in (("single", "submission_fallback.csv", "submission_single.csv"),
                                ("sc", "submission_single.csv", "submission_sc.csv")):
        if key not in info and ctx.path(source).exists():
            shutil.copy(ctx.path(source), ctx.path(target))
            info[key] = f"copy of {source}"
    if "single" not in info:
        for target in ("submission_single.csv", "submission_sc.csv"):
            _write_zero_submission(ctx, target)
        info.update(single="all-zero file", sc="all-zero file")
        raise StageError("no predictions available, all-zero files written", info)
    return info


def sc_candidate(accs: dict[str, float], single: str | None) -> tuple[str | None, float]:
    """Best self-consistency variant of the single config on val and its gain over the single config."""
    if single not in accs:
        return None, 0.0
    tag, variants = tag_of(single), SC_VARIANTS.get(strategy_of(single), ())
    best = pick_best(accs, lambda n: tag_of(n) == tag and strategy_of(n) in variants)
    return (best, accs[best] - accs[single]) if best else (None, 0.0)


def single_candidates(accs: dict[str, float], runnable: Callable[[str], bool], default: str) -> list[str]:
    """Single-pass configs by val accuracy, then any config, capped; the default config always last."""
    chain = ranked(accs, lambda n: strategy_of(n) in SINGLE_PASS and runnable(n))
    chain += [n for n in ranked(accs, runnable) if n not in chain]
    chain = [n for n in chain[:MAX_SINGLE_ATTEMPTS] if n != default]
    return [*chain, default]


def upload_tag(ctx: Ctx, accs: dict[str, float]) -> str | None:
    """The SFT run behind submission_single.csv; otherwise the SFT run with the best greedy val accuracy."""
    for stage in ("s6b_refresh", "s6_final"):
        single = load_json(ctx.path(stage, "stage_manifest.json")).get("info", {}).get("single")
        if isinstance(single, str) and tag_of(single).startswith("sft_") and runtime_for(ctx, tag_of(single)):
            return tag_of(single)
    best = pick_best(accs, lambda n: strategy_of(n) == "sft" and runtime_for(ctx, tag_of(n)) is not None)
    return tag_of(best) if best else None


def s7_upload(ctx: Ctx) -> dict:
    accs = val_accuracies(ctx)
    tag = upload_tag(ctx, accs)
    if tag is None:
        return {"status": "skipped: no SFT run"}
    rt = runtime_for(ctx, tag)
    adapter_dir = Path(rt["adapter"]).parent
    args = ["hw4.hf_upload", "--adapter", rt["adapter"], "--meta", str(adapter_dir / "train_meta.json"),
            "--base", rt["model"], "--card-out", str(ctx.path("results", "model_card.md"))]
    for flag, strategy in (("--val-acc", "sft"), ("--val-acc-sc", "sc_sft")):
        if f"{tag}__{strategy}" in accs:
            args += [flag, str(accs[f"{tag}__{strategy}"])]
    rc = run_job(ctx, "s7_upload", args, gpu=None)
    return {"adapter": tag, "rc": rc, "log": _tail(ctx.path("logs", "s7_upload.log"), 1)}


# Estimates and caps in minutes as (full, smoke); reserve = time kept for later stages.
STAGES = [
    StageSpec("s0_smoke", s0_smoke, (12, 6), (40, 15), (90, 6)),
    StageSpec("s1_fallback", s1_fallback, (30, 5), (75, 12), (90, 6)),
    StageSpec("s3_teacher", s3_teacher, (30, 4), (90, 10), (90, 6)),
    StageSpec("s4_sft", s4_sft, (30, 5), (150, 12), (90, 6)),
    StageSpec("s5_eval_sft", s5_eval_sft, (15, 4), (45, 10), (90, 6)),
    StageSpec("s6_final", s6_final, (1, 1), (24 * 60, 24 * 60), (15, 3)),
    StageSpec("s2_prompting", s2_prompting, (20, 4), (90, 10), (45, 4)),
    StageSpec("s6b_refresh", s6_final, (1, 1), (24 * 60, 24 * 60), (15, 3)),
    StageSpec("s7_upload", s7_upload, (1, 1), (15, 3), (0, 0)),
]


# ---------------------------------------------------------------- driver


def run_stage(ctx: Ctx, spec: StageSpec) -> None:
    if not ctx.wants(spec.sid):
        return
    folder = ctx.path(spec.name)
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "stage_manifest.json"
    previous = load_json(manifest_path)
    if previous.get("status") == "done" and ctx.selected is None:
        note(f"{spec.name}: done earlier, skipped")
        ctx.summary["stages"][spec.name] = previous
        return
    idx = 1 if ctx.smoke else 0
    available = ctx.remaining_min() - spec.reserve_min[idx]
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
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}", info=getattr(exc, "info", {}))
            log.error("%s failed:\n%s", spec.name, traceback.format_exc())
        record["minutes"] = round((time.monotonic() - start) / 60, 1)
        note(f"{spec.name}: {record['status']} in {record['minutes']} min")
    manifest_path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str))
    ctx.summary["stages"][spec.name] = record
    write_summary(ctx)


def write_summary(ctx: Ctx) -> None:
    stages = ctx.summary["stages"]
    final = stages.get("s6b_refresh") or stages.get("s6_final") or {}
    stats_path = ctx.path("results", "gen_stats.jsonl")
    ctx.summary.update(
        smoke=ctx.smoke,
        val_accuracy=val_accuracies(ctx),
        backends=backends(ctx),
        chosen=final.get("info", {}),
        failures={n: s.get("error") or s["status"] for n, s in stages.items() if s.get("status") != "done"},
        throughput=[json.loads(line) for line in stats_path.read_text().splitlines()] if stats_path.exists() else [],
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
            "decoding": f"k={sc_k_for(ctx, tag)} T={SC_TEMPERATURE}" if sampled else "greedy",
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


def parse_stages(text: str | None) -> set[str] | None:
    """``"s4,s5"`` -> {"s4", "s5"}; empty -> None (all stages)."""
    if not text or not text.strip():
        return None
    chosen = {s.strip().lower() for s in text.split(",") if s.strip()}
    unknown = chosen - {spec.sid for spec in STAGES}
    if unknown:
        raise ValueError(f"unknown stages {sorted(unknown)}; known: {[spec.sid for spec in STAGES]}")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the GPU pipeline.")
    parser.add_argument("--budget-hours", type=float, default=float(os.environ.get("HW4_BUDGET_HOURS", 10)))
    parser.add_argument("--out-dir", type=Path, default=out_dir())
    parser.add_argument("--resume-dir", type=Path, default=os.environ.get("HW4_RESUME_DIR") or None)
    parser.add_argument("--stages", default=os.environ.get("HW4_STAGES", ""),
                        help="comma separated stage ids (s0,s1,s3,s4,s5,s6,s2,s6b,s7); selected stages always rerun")
    args = parser.parse_args()
    root = args.out_dir
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=root / "pipeline.log", level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    restore(args.resume_dir, root)
    ctx = Ctx(root=root, sizes=run_sizes(), smoke=is_smoke(), deadline=time.monotonic() + args.budget_hours * 3600,
              gpus=int(os.environ.get("HW4_GPUS", "2")), selected=parse_stages(args.stages), summary={"stages": {}})
    note(f"pipeline start: smoke={ctx.smoke} budget={args.budget_hours} h gpus={ctx.gpus} "
         f"stages={sorted(ctx.selected) if ctx.selected else 'all'} out={root}")
    remove_old_torchao()
    for spec in STAGES:
        run_stage(ctx, spec)
    note(f"pipeline end: {ctx.remaining_min():.0f} min of budget left")


if __name__ == "__main__":
    main()
