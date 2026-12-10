from decimal import Decimal
from fractions import Fraction

import pytest

from hw4.answer import canonicalize, format_value, is_canonical
from hw4.data import load_train, resolve_data_dir


def _train_or_skip():
    try:
        resolve_data_dir()
    except FileNotFoundError:
        pytest.skip("train.csv not available")
    return load_train()


def test_all_train_answers_are_fixed_points():
    train = _train_or_skip()
    bad = [a for a in train["answer"] if canonicalize(a) != a]
    assert not bad, bad[:10]


def test_all_train_answers_are_canonical():
    train = _train_or_skip()
    assert all(is_canonical(a) for a in train["answer"])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Відповідь: 42", "42"),
        ("Отже, 3 + 4 = 7.\nВідповідь: 7 кг.", "7"),
        ("**Відповідь:** 1 250 м", "1250"),
        ("Відповідь: 1 000 000", "1000000"),
        ("Відповідь: 1 234,5", "1234.5"),
        ("Відповідь: 3,50", "3.5"),
        ("Відповідь: 12.0", "12"),
        ("Відповідь: 0,500 л", "0.5"),
        ("Відповідь: 25%", "25"),
        ("Відповідь: 2/4", "1/2"),
        ("Відповідь: 6/3", "2"),
        ("Відповідь: 0.5", "0.5"),
        ("Відповідь: \\frac{3}{4}", "3/4"),
        ("Відповідь: $\\dfrac{10}{4}$", "5/2"),
        ("Відповідь: −5", "-5"),
        ("Відповідь: −5 градусів", "-5"),
        ("Відповідь: x = 9", "9"),
        ("Відповідь: 3 · 4 = 12", "12"),
        ("Відповідь:\n\n15", "15"),
        ("Відповідь дай у км.\nРозв'язання: 2 * 27 = 54\nВідповідь: 54", "54"),
        ("Розв'язуємо: 2 + 3 = 5", "5"),
        ("Тому \\boxed{17}.", "17"),
        ("\\boxed{\\frac{1}{3}}", "1/3"),
        ("Площа 12 см2", "12"),
        ("1e-05", "0.00001"),
        ("Відповідь: 007", "7"),
        ("Немає числа", None),
        ("", None),
        ("Відповідь: 5/0, тобто 5", "5"),
    ],
)
def test_canonicalize_cases(text, expected):
    assert canonicalize(text) == expected


@pytest.mark.parametrize(
    ("value", "prefer_fraction", "expected"),
    [
        (7, False, "7"),
        (Fraction(10, 2), False, "5"),
        (Fraction(1, 2), False, "0.5"),
        (Fraction(1, 2), True, "1/2"),
        (Fraction(463, 500), False, "0.926"),
        (Fraction(1, 3), False, "1/3"),
        (Fraction(-7, 4), False, "-1.75"),
        (Decimal("2.500"), False, "2.5"),
        (Decimal("1E+3"), False, "1000"),
        (Decimal("-0.0"), False, "0"),
        (0.1 + 0.2, False, "0.30000000000000004"),
        (3.0, False, "3"),
    ],
)
def test_format_value(value, prefer_fraction, expected):
    assert format_value(value, prefer_fraction) == expected


@pytest.mark.parametrize("bad", [True, Decimal("NaN"), float("inf"), "5"])
def test_format_value_rejects(bad):
    with pytest.raises((TypeError, ValueError)):
        format_value(bad)


@pytest.mark.parametrize(
    ("answer", "ok"),
    [("0", True), ("-3", True), ("0.25", True), ("3/4", True), ("-3/4", True),
     ("-0", False), ("1.50", False), ("2/4", False), ("4/1", False), ("01", False),
     ("1,5", False), ("1 000", False), (".5", False)],
)
def test_is_canonical(answer, ok):
    assert is_canonical(answer) is ok
