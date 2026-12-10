import pandas as pd
import pytest

from hw4 import data
from hw4.data import (
    COMPETITION,
    REQUIRED_FILES,
    VAL_IDS_PATH,
    load_train,
    load_val_ids,
    make_val_split,
    resolve_data_dir,
    split_train_val,
)


def _toy_train() -> pd.DataFrame:
    skills = ["A"] * 50 + ["B"] * 30 + ["C"] * 20
    return pd.DataFrame({"id": [f"{i:04d}" for i in range(100)], "skill": skills})


def test_split_is_deterministic_and_stratified():
    train = _toy_train()
    val = make_val_split(train, size=10, seed=42)
    assert val == make_val_split(train, size=10, seed=42)
    counts = train.set_index("id").loc[val, "skill"].value_counts().to_dict()
    assert counts == {"A": 5, "B": 3, "C": 2}


def test_committed_split_matches_train():
    try:
        resolve_data_dir()
    except FileNotFoundError:
        pytest.skip("train.csv not available")
    train = load_train()
    val_ids = load_val_ids(VAL_IDS_PATH)
    assert len(val_ids) == 300
    assert sorted(val_ids) == make_val_split(train)
    rest, val = split_train_val(train, val_ids)
    assert len(rest) + len(val) == len(train)
    assert set(val["skill"]) == set(train["skill"])


# ---- data folder discovery on Kaggle-like trees


def _make_data(folder):
    folder.mkdir(parents=True)
    for name in REQUIRED_FILES:
        (folder / name).write_text("id\n")
    return folder


@pytest.fixture
def no_env(monkeypatch, tmp_path):
    monkeypatch.delenv("HW4_DATA_DIR", raising=False)
    monkeypatch.setattr(data, "REPO_ROOT", tmp_path / "repo")


@pytest.mark.parametrize("layout", [[COMPETITION], ["competitions", COMPETITION]])
def test_finds_both_kaggle_layouts(tmp_path, no_env, layout):
    root = tmp_path / "input"
    expected = _make_data(root.joinpath(*layout))
    _make_data(root / "other-dataset")  # complete decoy: the slug folder must win
    (root / "partial").mkdir()
    (root / "partial" / "train.csv").write_text("id\n")
    assert resolve_data_dir(kaggle_root=root) == expected


def test_follows_symlinked_mounts(tmp_path, no_env):
    real = _make_data(tmp_path / "mnt" / "data")
    root = tmp_path / "input"
    (root / "competitions").mkdir(parents=True)
    (root / "competitions" / COMPETITION).symlink_to(real, target_is_directory=True)
    assert resolve_data_dir(kaggle_root=root) == root / "competitions" / COMPETITION


def test_follows_symlinked_intermediate_folder(tmp_path, no_env):
    _make_data(tmp_path / "mnt" / "comps" / COMPETITION)
    root = tmp_path / "input"
    root.mkdir()
    (root / "competitions").symlink_to(tmp_path / "mnt" / "comps", target_is_directory=True)
    assert resolve_data_dir(kaggle_root=root) == root / "competitions" / COMPETITION


def test_env_var_wins_and_is_validated(tmp_path, monkeypatch):
    chosen = _make_data(tmp_path / "chosen")
    _make_data(tmp_path / "input" / COMPETITION)
    monkeypatch.setenv("HW4_DATA_DIR", str(chosen))
    assert resolve_data_dir(kaggle_root=tmp_path / "input") == chosen
    monkeypatch.setenv("HW4_DATA_DIR", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="HW4_DATA_DIR"):
        resolve_data_dir(kaggle_root=tmp_path / "input")


def test_error_lists_input_contents(tmp_path, no_env):
    root = tmp_path / "input"
    (root / "something-else").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="something-else"):
        resolve_data_dir(kaggle_root=root)
