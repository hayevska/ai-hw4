"""Shared settings: model ids, run sizes (full vs SMOKE), generation defaults, paths."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from hw4.data import REPO_ROOT

SEED = 42
MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
TEACHER_MODEL = "Qwen/Qwen3-4B"
DEFAULT_MODEL = "mamay"  # used when no val result exists to choose from
# HF precisions tried in S0, in order (plain float16 gives empty output for Gemma 3 on T4).
HF_PRECISIONS = ("float16res", "bfloat16")

MAX_MODEL_LEN = 2048
SC_TEMPERATURE = 0.7
SC_TOP_P = 1.0
SC_MIN_GAIN = 0.01  # test self-consistency only if it beats greedy on val by more than this

# Round 2: targeted data for the weakest skills of sft_A (chosen from val per-skill accuracy).
WEAK_SKILLS = ("D-MUL10", "F-MIXED", "N-ROUND")
TARGETED_SEED = 1042  # targeted synthetic training problems
HOLDOUT_SEED = 2042  # synthetic held-out eval problems (never trained on)


def setup_logging() -> None:
    """Short single-line log records on stderr (the pipeline redirects them to files)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def is_smoke() -> bool:
    return os.environ.get("SMOKE", "0") == "1"


def out_dir() -> Path:
    """Root for all run outputs (``/kaggle/working`` on Kaggle)."""
    return Path(os.environ.get("HW4_OUT_DIR", REPO_ROOT / "outputs"))


@dataclass(frozen=True)
class RunSizes:
    """Row limits and loop sizes; ``None`` means no limit."""

    val_rows: int | None
    train_rows: int | None
    test_rows: int | None
    synth_per_skill: int
    sc_k: int  # self-consistency samples for SFT models
    prompt_sc_k: int  # self-consistency samples for prompting strategies (S2, best config only)
    teacher_samples: int
    sft_epochs: int
    sft_max_steps: int | None
    smoke_prompts: int
    weak_samples: int  # round 2: teacher samples per weak-skill train problem
    weak_keep: int  # round 2: distinct correct programs kept per weak-skill problem
    targeted_per_skill: int  # round 2: targeted synthetic training problems per weak skill
    holdout_per_skill: int  # round 2: synthetic held-out eval problems per weak skill
    rationalize_samples: int  # round 2: answer-conditioned teacher samples per unsolved problem


FULL = RunSizes(
    val_rows=None, train_rows=None, test_rows=None, synth_per_skill=200, sc_k=5, prompt_sc_k=3,
    teacher_samples=4, sft_epochs=2, sft_max_steps=None, smoke_prompts=10,
    weak_samples=16, weak_keep=3, targeted_per_skill=600, holdout_per_skill=100, rationalize_samples=4,
)
SMOKE = RunSizes(
    val_rows=20, train_rows=30, test_rows=20, synth_per_skill=2, sc_k=2, prompt_sc_k=2,
    teacher_samples=2, sft_epochs=1, sft_max_steps=4, smoke_prompts=10,
    weak_samples=2, weak_keep=3, targeted_per_skill=4, holdout_per_skill=3, rationalize_samples=2,
)


def run_sizes() -> RunSizes:
    return SMOKE if is_smoke() else FULL
