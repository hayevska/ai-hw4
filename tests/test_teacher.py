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


def test_select_samples_distinct_programs():
    same_program = "Інше пояснення, довше.\n```python\nprint(10 // 2)\n```"
    assert select_samples([GOOD, same_program], gold="5", keep=3) == [clean_target(GOOD), clean_target(same_program)]
    assert select_samples([GOOD, same_program], gold="5", keep=3, distinct=True) == [clean_target(GOOD)]


def test_rationalized_samples_reject_copied_answers_and_mentions():
    copied = "Ділимо.\n```python\nprint(5)\n```"
    mention = "Правильна відповідь 5, бо 10 : 2 = 5.\n```python\nprint(10 // 2)\n```"
    kept = select_samples([copied, mention, GOOD], gold="5", keep=3, statement="Обчисли: 10 : 2")
    assert kept == [clean_target(GOOD)]


def test_solved_ids_and_source_filters(tmp_path, data_available):
    from hw4.teacher import load_source, solved_ids

    status = tmp_path / "status.csv"
    status.write_text("id,skill,solved\na,S,True\nb,S,False\n")
    assert solved_ids([status, tmp_path / "missing.csv"]) == {"a"}
    rows = load_source("real", None, None, skills={"N-ROUND"})
    assert set(rows["skill"]) == {"N-ROUND"}
    first = rows["id"].iloc[0]
    assert first not in set(load_source("real", None, None, skills={"N-ROUND"}, exclude_ids={first})["id"])


def test_rationalize_prompt_gives_the_answer_and_format():
    from hw4.prompts import rationalize_messages

    text = rationalize_messages({"skill_title": "T", "statement": "Обчисли: 138 : 10", "answer": "69/5"})[-1]["content"]
    assert "Правильна відповідь: 69/5" in text and text.rstrip().endswith("69/5")


class _StubTeacher:
    """Returns the same candidate outputs for every prompt; records the prompts it saw."""

    def __init__(self, outputs):
        self.outputs, self.prompts = outputs, []

    def generate(self, prompts, params):
        self.prompts.extend(prompts)
        return [list(self.outputs)[: params.n] for _ in prompts]


def test_build_rationalized_job_writes_kept_samples_and_resumes(tmp_path, monkeypatch):
    import pandas as pd

    from hw4 import teacher
    from hw4.backends import BackendSpec

    stub = _StubTeacher([GOOD, "Копія.\n```python\nprint(5)\n```", GOOD.replace("10 // 2", "20 // 4")])
    monkeypatch.setattr(teacher, "load_backend", lambda *a, **k: stub)
    monkeypatch.setattr(teacher, "encode_chat", lambda backend, messages: messages[-1]["content"])
    rows = pd.DataFrame({"id": ["p1"], "skill": ["S"], "skill_title": ["T"], "statement": ["Обчисли: 10 : 2"],
                         "answer": ["5"]})
    job = teacher.TeacherJob("rational_x", samples=3, keep=3, distinct=True, rationalize=True)
    per_skill = teacher.build(rows, BackendSpec("hf", "float16"), job, tmp_path)
    kept = (tmp_path / "teacher_rational_x.jsonl").read_text().splitlines()
    assert len(kept) == 2  # two distinct computing programs; the one printing the given answer is rejected
    assert not any("print(5)" in line for line in kept)
    assert "Правильна відповідь: 5" in stub.prompts[0]
    assert per_skill.to_dict("records") == [{"skill": "S", "n": 1, "solved": 1, "pass_rate": 1.0}]
    teacher.build(rows, BackendSpec("hf", "float16"), job, tmp_path)
    assert len(stub.prompts) == 1  # resumed: nothing generated again
