import math
import re
from decimal import Decimal
from fractions import Fraction

import pytest

from hw4.answer import is_canonical
from hw4.synth import generate_problems
from hw4.synth.generators import GENERATORS, SKILL_TITLES

PROBLEMS = generate_problems(per_skill=200, seed=42)

# Independent unit sizes (base units) used to re-check the unit generators.
UNIT_SIZES = {
    "мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 1_000_000,
    "г": 1, "кг": 1000, "ц": 100_000, "т": 1_000_000,
    "с": 1, "хв": 60, "год": 3600,
}
TARGET_UNITS = {
    "міліметри": "мм", "сантиметри": "см", "дециметри": "дм", "метри": "м", "кілометри": "км",
    "грами": "г", "кілограми": "кг", "центнери": "ц", "тонни": "т",
    "секунди": "с", "хвилини": "хв", "години": "год",
    "міліметрах": "мм", "сантиметрах": "см", "дециметрах": "дм", "метрах": "м",
    "грамах": "г", "кілограмах": "кг", "центнерах": "ц", "тоннах": "т",
    "секундах": "с", "хвилинах": "хв", "годинах": "год",
}


def _num(text: str) -> Decimal:
    return Decimal(text.replace(",", "."))


def recompute(skill: str, statement: str) -> Fraction:
    """Answer recomputed from the statement text, independently of the generators."""
    if m := re.fullmatch(r"Обчисли: ([\d,]+) ([+\-×:]) ([\d,]+)", statement):
        a, op, b = Fraction(_num(m[1])), m[2], Fraction(_num(m[3]))
        return {"+": a + b, "-": a - b, "×": a * b, ":": a / b}[op]
    if m := re.fullmatch(r"Обчисли: (\d+)([²³⁴⁵])(?: ([+-]) (\d+))?", statement):
        value = math.prod([int(m[1])] * ("²³⁴⁵".index(m[2]) + 2))
        if m[3]:
            value += int(m[4]) if m[3] == "+" else -int(m[4])
        return Fraction(value)
    if m := re.fullmatch(r"Округли число (\d+) до (\w+)\.", statement):
        place = {"десятків": 10, "сотень": 100, "тисяч": 1000}[m[2]]
        units = (Decimal(m[1]) / place).quantize(Decimal(1), rounding="ROUND_HALF_UP")
        return Fraction(int(units) * place)
    if m := re.fullmatch(r"Скороти дріб (\d+)/(\d+) повністю\. Який (\w+) має скорочений дріб\?", statement):
        f = Fraction(int(m[1]), int(m[2]))
        return Fraction(f.numerator if m[3] == "чисельник" else f.denominator)
    if m := re.fullmatch(r"На яке найбільше число можна скоротити дріб (\d+)/(\d+)\?", statement):
        return Fraction(math.gcd(int(m[1]), int(m[2])))
    if m := re.fullmatch(r"Знайди найбільший спільний дільник чисел (\d+) і (\d+)\.", statement):
        return Fraction(math.gcd(int(m[1]), int(m[2])))
    if m := re.fullmatch(r"Знайди найменше спільне кратне чисел (\d+) і (\d+)\.", statement):
        return Fraction(math.lcm(int(m[1]), int(m[2])))
    if m := re.fullmatch(r"Переведи (\d+) (\S+) у (\S+)\.", statement):
        return Fraction(int(m[1]) * UNIT_SIZES[m[2]], UNIT_SIZES[TARGET_UNITS[m[3]]])
    if m := re.fullmatch(r"Запиши в (\S+): (\d+) (\S+) (\d+) (\S+)\.", statement):
        total = int(m[2]) * UNIT_SIZES[m[3]] + int(m[4]) * UNIT_SIZES[m[5]]
        return Fraction(total, UNIT_SIZES[TARGET_UNITS[m[1]]])
    raise AssertionError(f"unparsed statement for {skill}: {statement}")


def test_every_skill_has_unique_problems():
    assert set(PROBLEMS["skill"]) == set(GENERATORS) == set(SKILL_TITLES)
    assert (PROBLEMS.groupby("skill").size() == 200).all()
    assert PROBLEMS["statement"].is_unique and PROBLEMS["id"].is_unique


def test_answers_are_canonical():
    bad = PROBLEMS.loc[~PROBLEMS["answer"].map(is_canonical), "answer"].tolist()
    assert not bad, bad[:5]


@pytest.mark.parametrize("row", PROBLEMS.to_dict("records")[::7], ids=lambda r: r["id"])
def test_answer_matches_independent_recomputation(row):
    expected = recompute(row["skill"], row["statement"])
    answer = row["answer"]
    value = Fraction(*map(int, answer.split("/"))) if "/" in answer else Fraction(Decimal(answer))
    assert value == expected


def test_integer_division_by_power_of_ten_gives_fraction():
    rows = PROBLEMS[PROBLEMS["statement"].str.fullmatch(r"Обчисли: \d+ : 10+")]
    assert len(rows) > 0
    assert all("." not in a for a in rows["answer"])


def test_deterministic_and_excludes_given_statements():
    again = generate_problems(per_skill=5, seed=42)
    assert again.equals(generate_problems(per_skill=5, seed=42))
    excluded = set(again["statement"][:3])
    assert not excluded & set(generate_problems(per_skill=5, seed=42, exclude=excluded)["statement"])
