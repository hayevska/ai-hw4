import pandas as pd

from hw4.evaluate import evaluate, score
from hw4.make_submission import build_submission, check_submission


def test_score_and_evaluate():
    gold = pd.DataFrame(
        {"id": ["a", "b", "c"], "skill": ["S1", "S1", "S2"], "statement": ["x"] * 3, "answer": ["1", "1/2", "3"]}
    )
    preds = pd.DataFrame({"id": ["a", "b"], "prediction": ["1", "0.5"]})
    result = evaluate(score(preds, gold))
    assert (result.n, result.correct) == (3, 1)
    assert result.per_skill.set_index("skill")["accuracy"].to_dict() == {"S1": 0.5, "S2": 0.0}
    assert set(result.errors["id"]) == {"b", "c"}


def test_build_submission_orders_and_fills():
    sample = pd.DataFrame({"id": ["z", "y", "x"], "answer": ["0"] * 3})
    preds = pd.DataFrame({"id": ["x", "z"], "prediction": ["Відповідь: 2,50", "7"]})
    sub = build_submission(preds, sample)
    assert sub.to_dict("list") == {"id": ["z", "y", "x"], "answer": ["7", "0", "2.5"]}
    assert check_submission(sub, sample) == []


def test_check_submission_finds_problems():
    sample = pd.DataFrame({"id": ["a", "b"], "answer": ["0", "0"]})
    bad = pd.DataFrame({"id": ["b", "a"], "answer": ["1.50", "2"]})
    problems = check_submission(bad, sample)
    assert any("order" in p for p in problems)
    assert any("non-canonical" in p for p in problems)
