import pandas as pd
import pytest

from hw4.data import VAL_IDS_PATH, load_train, load_val_ids, make_val_split, resolve_data_dir, split_train_val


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
