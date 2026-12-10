"""Data loading and the fixed validation split.

The data directory is resolved in this order: an explicit argument, the
``HW4_DATA_DIR`` env var (an error if it is set but wrong), a folder under
``/kaggle/input`` found by a bounded search that follows symlinks (Kaggle mounts
competitions at ``/kaggle/input/<slug>`` or ``/kaggle/input/competitions/<slug>``),
then ``data/<competition>`` and ``data/`` in the repo.  A data folder must hold
train.csv, test.csv and sample_submission.csv.  The validation split is created
once (300 rows, stratified by skill, seed 42) and then only read;
``results/val_ids.txt`` is the committed copy.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

COMPETITION = "ukrainian-school-math-slm-hw4-ucu-ai-2026"
REPO_ROOT = Path(__file__).resolve().parents[2]
VAL_IDS_PATH = REPO_ROOT / "results" / "val_ids.txt"
VAL_SIZE = 300
VAL_SEED = 42

KAGGLE_INPUT = Path("/kaggle/input")
REQUIRED_FILES = ("train.csv", "test.csv", "sample_submission.csv")
SEARCH_DEPTH = 4


def has_data(folder: Path) -> bool:
    return all((folder / name).is_file() for name in REQUIRED_FILES)


def find_data_dirs(root: Path, max_depth: int = SEARCH_DEPTH) -> list[Path]:
    """Folders under ``root`` holding all competition files; the competition slug sorts first.

    Breadth-first over ``os.scandir`` so symlinked/mounted folders are followed
    (``Path.glob("**")`` does not follow them); depth is bounded to avoid loops.
    """
    found: list[Path] = []
    level = [root]
    for _ in range(max_depth + 1):
        next_level: list[Path] = []
        for folder in level:
            if has_data(folder):
                found.append(folder)
            try:
                next_level.extend(sorted(Path(e.path) for e in os.scandir(folder) if e.is_dir()))
            except OSError:
                continue
        level = next_level
    return sorted(found, key=lambda p: (p.name != COMPETITION, str(p)))


def resolve_data_dir(data_dir: str | Path | None = None, kaggle_root: Path = KAGGLE_INPUT) -> Path:
    """Return the competition data folder (see the module docstring for the order)."""
    explicit = data_dir if data_dir is not None else os.environ.get("HW4_DATA_DIR")
    if explicit:
        if not has_data(Path(explicit)):
            raise FileNotFoundError(f"{explicit} (argument or HW4_DATA_DIR) lacks one of {REQUIRED_FILES}")
        return Path(explicit)
    candidates = find_data_dirs(kaggle_root) if kaggle_root.is_dir() else []
    candidates += [d for d in (REPO_ROOT / "data" / COMPETITION, REPO_ROOT / "data") if has_data(d)]
    if candidates:
        return candidates[0]
    listing = sorted(p.name for p in kaggle_root.iterdir())[:20] if kaggle_root.is_dir() else []
    raise FileNotFoundError(
        f"no folder with {REQUIRED_FILES} under {kaggle_root} (depth {SEARCH_DEPTH}) or {REPO_ROOT / 'data'}; "
        f"{kaggle_root} contains: {listing}"
    )


def _read_csv(path: Path) -> pd.DataFrame:
    # dtype=str keeps answers such as "0.50" or "1/2" exactly as written.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_train(data_dir: str | Path | None = None) -> pd.DataFrame:
    return _read_csv(resolve_data_dir(data_dir) / "train.csv")


def load_test(data_dir: str | Path | None = None) -> pd.DataFrame:
    return _read_csv(resolve_data_dir(data_dir) / "test.csv")


def load_sample_submission(data_dir: str | Path | None = None) -> pd.DataFrame:
    return _read_csv(resolve_data_dir(data_dir) / "sample_submission.csv")


def _allocate_quotas(counts: pd.Series, total: int) -> dict[str, int]:
    """Proportional per-skill quotas that sum to ``total`` (largest remainder)."""
    exact = counts / counts.sum() * total
    quotas = np.floor(exact).astype(int)
    remainder = total - int(quotas.sum())
    order = sorted(counts.index, key=lambda s: (-(exact[s] - quotas[s]), s))
    for skill in order[:remainder]:
        quotas[skill] += 1
    return {skill: int(q) for skill, q in quotas.items()}


def make_val_split(train: pd.DataFrame, size: int = VAL_SIZE, seed: int = VAL_SEED) -> list[str]:
    """Pick ``size`` ids stratified by skill; deterministic for a given train set."""
    rng = np.random.default_rng(seed)
    quotas = _allocate_quotas(train["skill"].value_counts(), size)
    val_ids: list[str] = []
    for skill in sorted(quotas):
        ids = sorted(train.loc[train["skill"] == skill, "id"])
        val_ids.extend(rng.choice(ids, size=quotas[skill], replace=False).tolist())
    return sorted(val_ids)


def save_val_ids(val_ids: list[str], path: Path) -> None:
    """Write the ids; refuse to change an existing split."""
    text = "\n".join(val_ids) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f"{path} exists with a different split; the split must never change")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def load_val_ids(path: Path = VAL_IDS_PATH) -> set[str]:
    return set(path.read_text().split())


def split_train_val(train: pd.DataFrame, val_ids: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train minus val, val) from the fixed split."""
    ids = load_val_ids() if val_ids is None else val_ids
    is_val = train["id"].isin(ids)
    if int(is_val.sum()) != len(ids):
        raise ValueError("some validation ids are missing from train.csv")
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the fixed validation split (once).")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()
    train = load_train(args.data_dir)
    val_ids = make_val_split(train)
    save_val_ids(val_ids, REPO_ROOT / "data" / "val_ids.txt")
    save_val_ids(val_ids, VAL_IDS_PATH)
    print(f"val ids: {len(val_ids)} -> {VAL_IDS_PATH}")


if __name__ == "__main__":
    main()
