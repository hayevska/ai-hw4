"""Prompt builders for every strategy (all prompts in Ukrainian).

Each builder maps a data row (``skill_title``, ``statement``) to chat messages.
The SFT prompt is shared by teacher-data building, training and inference.
"""

from __future__ import annotations

import random
import zlib
from collections.abc import Mapping

import pandas as pd

Messages = list[dict[str, str]]
Row = Mapping[str, str]

SYSTEM = "Ти — уважний учитель математики 5 класу. Розв'язуй задачі українською мовою."
ANSWER_FORMAT = (
    "Відповідь — одне число без одиниць вимірювання: ціле число, десятковий дріб з крапкою "
    "(наприклад, 2.5) або нескоротний звичайний дріб a/b."
)
FINAL_LINE = "Останнім рядком напиши: «Відповідь: <число>»."
PROGRAM_RULES = (
    "Програма мовою Python має обчислити відповідь і надрукувати її одним викликом print. "
    "Для звичайних дробів і ділення цілих чисел використовуй fractions.Fraction, для десяткових "
    "дробів — decimal.Decimal з рядковими літералами (Decimal('2.5')). Дозволені лише модулі "
    "fractions, decimal і math. Не друкуй одиниць вимірювання й пояснень. "
    "Дай код одним блоком ```python ... ```."
)
SFT_SYSTEM = (
    "Розв'яжи задачу з математики 5 класу: коротко поясни розв'язання українською (2–4 рядки), "
    "потім дай програму Python, яка друкує відповідь."
)
TEACHER_SYSTEM = (
    "Ти — учитель математики 5 класу. Для задачі спершу коротко поясни розв'язання українською "
    "мовою (2–4 рядки, без коду), потім дай програму. " + PROGRAM_RULES
)


def problem_text(row: Row) -> str:
    return f"Тема: {row['skill_title']}\nЗадача: {row['statement']}"


def _chat(user: str, system: str = SYSTEM) -> Messages:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def direct_messages(row: Row) -> Messages:
    return _chat(f"{problem_text(row)}\n\n{ANSWER_FORMAT}\nНапиши лише один рядок: «Відповідь: <число>».")


def cot_messages(row: Row) -> Messages:
    return _chat(f"{problem_text(row)}\n\nРозв'яжи задачу покроково. {ANSWER_FORMAT} {FINAL_LINE}")


def plan_messages(row: Row) -> Messages:
    return _chat(
        f"{problem_text(row)}\n\nСпершу склади короткий план розв'язання (2–3 пункти). "
        f"Потім виконай план крок за кроком і перевір обчислення. {ANSWER_FORMAT} {FINAL_LINE}"
    )


def pot_messages(row: Row) -> Messages:
    return _chat(f"{problem_text(row)}\n\n{PROGRAM_RULES}")


def fewshot_messages(row: Row, examples: list[Row]) -> Messages:
    shots = "\n\n".join(f"Задача: {e['statement']}\nВідповідь: {e['answer']}" for e in examples)
    return _chat(
        f"Приклади задач цієї теми з правильними відповідями:\n\n{shots}\n\n"
        f"Тепер розв'яжи нову задачу.\n{problem_text(row)}\n\n"
        f"Розв'яжи задачу покроково. {ANSWER_FORMAT} {FINAL_LINE}"
    )


def sft_messages(row: Row) -> Messages:
    return _chat(problem_text(row), system=SFT_SYSTEM)


def teacher_messages(row: Row) -> Messages:
    return _chat(problem_text(row), system=TEACHER_SYSTEM)


def rationalize_messages(row: Row) -> Messages:
    """Teacher prompt with the known answer (rationalization); the answer must be computed, not copied."""
    return _chat(
        f"{problem_text(row)}\n\nПравильна відповідь: {row['answer']}.\n"
        "Поясни, як отримати цю відповідь з даних задачі, і дай програму, яка її обчислює з чисел задачі. "
        "У поясненні не згадуй, що відповідь відома заздалегідь, а в програмі не записуй відповідь готовим "
        f"числом. Програма має надрукувати відповідь саме в такому вигляді: {row['answer']}",
        system=TEACHER_SYSTEM,
    )


class FewShotPool:
    """Same-skill examples from train-minus-val, chosen deterministically per row id."""

    def __init__(self, train_rows: pd.DataFrame, k: int = 3):
        self.k = k
        self.by_skill = {
            skill: group.sort_values("id").to_dict("records") for skill, group in train_rows.groupby("skill")
        }

    def pick(self, row: Row) -> list[Row]:
        candidates = [r for r in self.by_skill.get(row["skill"], []) if r["id"] != row["id"]]
        rng = random.Random(zlib.crc32(row["id"].encode()))
        return rng.sample(candidates, min(self.k, len(candidates)))
