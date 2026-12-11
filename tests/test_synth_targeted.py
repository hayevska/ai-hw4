"""Round-2 targeted generators: answers re-checked by independent recomputation from the statement."""

import re
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

import pytest

from hw4.answer import is_canonical
from hw4.config import HOLDOUT_SEED, TARGETED_SEED, WEAK_SKILLS
from hw4.synth import generate_problems, number_key
from hw4.synth.generators import SKILL_TITLES, TARGETED_GENERATORS

PER_SKILL = 600
PROBLEMS = generate_problems(PER_SKILL, TARGETED_SEED, generators=TARGETED_GENERATORS, prefix="tgt")
PLACES = {"десятків": 10, "сотень": 100, "тисяч": 1000, "десятків тисяч": 10_000, "сотень тисяч": 100_000}


def _value(answer: str) -> Fraction:
    return Fraction(answer) if "/" in answer else Fraction(Decimal(answer))


def recompute(statement: str) -> Fraction:
    """Answer from the statement text alone (string parsing, Decimal rounding, divmod)."""
    if m := re.fullmatch(r"(?:Округли|Заокругли) число (\d+) до (?:розряду )?(.+)\.", statement):
        place = Decimal(PLACES[m[2]])
        return Fraction(int((Decimal(m[1]) / place).quantize(Decimal(1), rounding=ROUND_HALF_UP) * place))
    if m := re.fullmatch(r"(?:Обчисли|Знайди значення виразу): ([\d,]+) ([×:]) (10|100|1000)", statement):
        operand = Decimal(m[1].replace(",", "."))
        shifted = operand.scaleb(len(m[3]) - 1) if m[2] == "×" else operand.scaleb(1 - len(m[3]))
        return Fraction(shifted)
    if m := re.search(r"(?:дріб|дробу) (\d+)/(\d+)", statement):
        whole, rest = divmod(int(m[1]), int(m[2]))
        return Fraction(rest, int(m[2])) if "дробова" in statement else Fraction(whole)
    if m := re.fullmatch(r"Запиши мішане число (\d+) (\d+)/(\d+) у вигляді неправильного дробу\.", statement):
        return Fraction(int(m[1]) * int(m[3]) + int(m[2]), int(m[3]))
    raise AssertionError(f"unparsed statement: {statement}")


def test_skills_sizes_and_uniqueness():
    assert set(TARGETED_GENERATORS) == set(WEAK_SKILLS) <= set(SKILL_TITLES)
    assert (PROBLEMS.groupby("skill").size() == PER_SKILL).all()
    assert PROBLEMS["statement"].is_unique and PROBLEMS["id"].is_unique
    assert PROBLEMS["id"].str.startswith("tgt-").all()


def test_answers_are_canonical():
    assert PROBLEMS["answer"].map(is_canonical).all()


@pytest.mark.parametrize("row", PROBLEMS.to_dict("records")[::5], ids=lambda r: r["id"])
def test_answer_matches_independent_recomputation(row):
    assert _value(row["answer"]) == recompute(row["statement"])


def test_mul10_notation_follows_the_operand():
    rows = PROBLEMS[PROBLEMS["skill"] == "D-MUL10"]
    whole_div = rows[rows["statement"].str.contains(r": \d+ : ") | rows["statement"].str.fullmatch(r".*\s\d+ : 10+")]
    decimal_operand = rows[rows["statement"].str.contains(",")]
    assert len(whole_div) > 100 and not whole_div["answer"].str.contains(r"\.").any()
    assert whole_div["answer"].str.contains("/").any()
    assert not decimal_operand["answer"].str.contains("/").any()


def test_fraction_answers_stay_fractions():
    rows = PROBLEMS[PROBLEMS["statement"].str.contains("дробова") | PROBLEMS["statement"].str.contains("мішане число")]
    assert len(rows) > 100 and rows["answer"].str.contains("/").all()


def test_wordings_and_edge_cases_are_covered():
    statements = PROBLEMS["statement"]
    for pattern in ("^Заокругли", "до розряду", "до десятків тисяч", "^Знайди значення", "ціла частина\\?",
                    "залишиться\\?", "мішане число \\d+ \\d+/"):
        assert statements.str.contains(pattern).any(), pattern
    rounding = PROBLEMS[PROBLEMS["skill"] == "N-ROUND"]
    parsed = rounding["statement"].str.extract(r"число (\d+) до (?:розряду )?(.+)\.")
    numbers, places = parsed[0].astype(int), parsed[1].map(PLACES)
    assert ((numbers // (places // 10)) % 10 == 5).sum() > 100  # half-up cases
    assert (rounding["answer"].str.len() > parsed[0].str.len()).any()  # carry into a new digit


def _keys(frame):
    return {number_key(sk, st) for sk, st in zip(frame["skill"], frame["statement"])}


def test_holdout_is_disjoint_by_numbers_and_deterministic():
    def make():
        return generate_problems(50, HOLDOUT_SEED, exclude=set(PROBLEMS["statement"]),
                                 generators=TARGETED_GENERATORS, prefix="hold", exclude_keys=_keys(PROBLEMS))

    holdout = make()
    assert len(holdout) == 50 * len(WEAK_SKILLS)
    assert not _keys(holdout) & _keys(PROBLEMS)
    assert holdout.equals(make())


def test_number_key_ignores_wording():
    a = number_key("F-MIXED", "Виділи цілу частину неправильного дробу 91/10.")
    assert a == number_key("F-MIXED", "Яка ціла частина неправильного дробу 91/10?") == ("F-MIXED", ("91", "10"))
    assert number_key("D-MUL10", "Обчисли: 6,954 × 10")[1] == ("6,954", "10")
