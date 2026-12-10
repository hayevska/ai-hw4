from hw4.prompts import FewShotPool, sft_messages
from hw4.teacher import clean_target, select_samples

GOOD = "Ділимо 10 на 2.\n```python\nprint(10 // 2)\n```\nВідповідь: 5"
LONGER = "Ділимо 10 на 2, отримуємо частку.\n```python\nfrom fractions import Fraction\nprint(Fraction(10, 2))\n```"
WRONG = "Множимо.\n```python\nprint(10 * 2)\n```"


def test_clean_target_drops_tail_and_think():
    assert clean_target("<think>\n</think>\n" + GOOD) == "Ділимо 10 на 2.\n```python\nprint(10 // 2)\n```"
    assert clean_target("Тільки текст, без коду") is None
    assert clean_target("```python\nprint(1)\n```") is None


def test_select_samples_keeps_correct_shortest_unique():
    kept = select_samples([LONGER, WRONG, GOOD, GOOD], gold="5", keep=2)
    assert kept == [clean_target(GOOD), clean_target(LONGER)]
    assert select_samples([WRONG], gold="5", keep=2) == []


def test_fewshot_pool_is_deterministic_and_excludes_self():
    import pandas as pd

    rows = pd.DataFrame({"id": [f"x{i}" for i in range(6)], "skill": ["S"] * 6, "statement": ["s"] * 6,
                         "answer": ["1"] * 6})
    pool = FewShotPool(rows)
    row = rows.iloc[0].to_dict()
    picked = pool.pick(row)
    assert len(picked) == 3 and all(p["id"] != "x0" for p in picked)
    assert picked == pool.pick(row)


def test_sft_prompt_contains_skill_title():
    messages = sft_messages({"skill_title": "Степінь числа", "statement": "Обчисли: 2²"})
    assert "Степінь числа" in messages[-1]["content"]
