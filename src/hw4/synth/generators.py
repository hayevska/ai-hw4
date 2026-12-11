"""From-scratch problem generators for the weaker skills.

Each generator takes a ``random.Random`` and returns ``(statement, answer)``.
Answers are computed with exact arithmetic (int / Fraction / Decimal) and
formatted with ``hw4.answer.format_value``.  Statement wording follows the
style of the train statements of the same skill.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction

from hw4.answer import format_value

Problem = tuple[str, str]
Generator = Callable[[random.Random], Problem]

SKILL_TITLES = {
    "N-ADD-MULTI": "Додавання багатоцифрових чисел стовпчиком",
    "N-SUB-MULTI": "Віднімання багатоцифрових чисел стовпчиком",
    "N-MUL-MULTI": "Множення багатоцифрового числа на одноцифрове й двоцифрове",
    "N-DIV-MULTI": "Ділення багатоцифрового числа на число",
    "D-ADD": "Додавання десяткових дробів",
    "D-SUB": "Віднімання десяткових дробів",
    "D-MUL10": "Множення й ділення десяткових на 10, 100, 1000",
    "N-ROUND": "Округлення натуральних чисел",
    "F-REDUCE": "Скорочення дробів",
    "N-GCD": "Найбільший спільний дільник",
    "N-LCM": "Найменше спільне кратне",
    "N-POWER": "Степінь числа",
    "U-LEN": "Одиниці довжини: від міліметра до кілометра",
    "U-MASS": "Одиниці маси: грам, кілограм, центнер, тонна",
    "U-TIME": "Одиниці часу: секунда, хвилина, година, доба",
    "F-MIXED": "Неправильний дріб і мішане число",
}


def decimal_text(value: Decimal) -> str:
    """Decimal written the Ukrainian way: comma separator, no trailing zeros."""
    return format_value(value).replace(".", ",")


def _decimal(rng: random.Random, low: int, high: int, places: int) -> Decimal:
    """Random decimal in [low, high) with exactly ``places`` digits after the comma."""
    scale = 10**places
    while True:
        units = rng.randrange(low * scale, high * scale)
        if units % 10:
            return Decimal(units).scaleb(-places)


def n_add_multi(rng: random.Random) -> Problem:
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return f"Обчисли: {a} + {b}", format_value(a + b)


def n_sub_multi(rng: random.Random) -> Problem:
    a = rng.randint(200, 999)
    b = rng.randint(100, a - 1)
    return f"Обчисли: {a} - {b}", format_value(a - b)


def n_mul_multi(rng: random.Random) -> Problem:
    a, b = rng.randint(10, 999), rng.randint(10, 99)
    return f"Обчисли: {a} × {b}", format_value(a * b)


def n_div_multi(rng: random.Random) -> Problem:
    divisor = rng.randint(2, 9)
    quotient = rng.randint(100 // divisor + 1, 99999 // divisor)
    return f"Обчисли: {quotient * divisor} : {divisor}", format_value(quotient)


def d_add(rng: random.Random) -> Problem:
    a, b = _decimal(rng, 1, 10, 1), _decimal(rng, 1, 10, 1)
    return f"Обчисли: {decimal_text(a)} + {decimal_text(b)}", format_value(a + b)


def d_sub(rng: random.Random) -> Problem:
    a = _decimal(rng, 2, 30, 2)
    b = _decimal(rng, 1, int(a), 1)
    return f"Обчисли: {decimal_text(a)} - {decimal_text(b)}", format_value(a - b)


def d_mul10(rng: random.Random) -> Problem:
    factor = rng.choice([10, 100, 1000])
    kind = rng.choice(["mul", "div", "div_int"])
    if kind == "div_int":
        number = rng.randint(11, 9999)
        return f"Обчисли: {number} : {factor}", format_value(Fraction(number, factor), prefer_fraction=True)
    value = _decimal(rng, 1, 1000, rng.randint(1, 3))
    if kind == "mul":
        return f"Обчисли: {decimal_text(value)} × {factor}", format_value(value * factor)
    return f"Обчисли: {decimal_text(value)} : {factor}", format_value(value / factor)


_ROUND_PLACES = {"десятків": 10, "сотень": 100, "тисяч": 1000}


def n_round(rng: random.Random) -> Problem:
    name, place = rng.choice(list(_ROUND_PLACES.items()))
    number = rng.randint(place + 1, 999999 if place > 10 else 99999)
    rounded = (number + place // 2) // place * place
    return f"Округли число {number} до {name}.", format_value(rounded)


def _reducible_fraction(rng: random.Random) -> tuple[int, int, int]:
    while True:
        den = rng.randint(2, 15)
        num = rng.randint(1, den - 1)
        factor = rng.randint(2, 20)
        if math.gcd(num, den) == 1 and den * factor < 1000:
            return num * factor, den * factor, factor


def f_reduce(rng: random.Random) -> Problem:
    a, b, factor = _reducible_fraction(rng)
    question = rng.choice(["num", "den", "gcd"])
    if question == "gcd":
        return f"На яке найбільше число можна скоротити дріб {a}/{b}?", format_value(factor)
    part = "чисельник" if question == "num" else "знаменник"
    value = a // factor if question == "num" else b // factor
    return f"Скороти дріб {a}/{b} повністю. Який {part} має скорочений дріб?", format_value(value)


def n_gcd(rng: random.Random) -> Problem:
    factor = rng.randint(2, 30)
    a, b = factor * rng.randint(1, 10), factor * rng.randint(1, 10)
    if a == b:
        b += factor
    return f"Знайди найбільший спільний дільник чисел {a} і {b}.", format_value(math.gcd(a, b))


def n_lcm(rng: random.Random) -> Problem:
    a, b = rng.randint(2, 70), rng.randint(2, 70)
    if a == b:
        b += 1
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", format_value(math.lcm(a, b))


_SUPERSCRIPTS = {2: "²", 3: "³", 4: "⁴", 5: "⁵"}
_MAX_BASE = {2: 20, 3: 10, 4: 6, 5: 4}


def n_power(rng: random.Random) -> Problem:
    exponent = rng.choice([2, 2, 3, 3, 4, 5])
    base = rng.randint(2, _MAX_BASE[exponent])
    power = base**exponent
    tail = rng.choice(["", "+", "-"])
    if not tail:
        return f"Обчисли: {base}{_SUPERSCRIPTS[exponent]}", format_value(power)
    extra = rng.randint(1, min(30, power - 1))
    value = power + extra if tail == "+" else power - extra
    return f"Обчисли: {base}{_SUPERSCRIPTS[exponent]} {tail} {extra}", format_value(value)


# Unit tables: abbreviation -> (size in base units, accusative plural, locative plural).
_LENGTH = {
    "мм": (1, "міліметри", "міліметрах"),
    "см": (10, "сантиметри", "сантиметрах"),
    "дм": (100, "дециметри", "дециметрах"),
    "м": (1000, "метри", "метрах"),
    "км": (1_000_000, "кілометри", "кілометрах"),
}
_MASS = {
    "г": (1, "грами", "грамах"),
    "кг": (1000, "кілограми", "кілограмах"),
    "ц": (100_000, "центнери", "центнерах"),
    "т": (1_000_000, "тонни", "тоннах"),
}
_TIME = {
    "с": (1, "секунди", "секундах"),
    "хв": (60, "хвилини", "хвилинах"),
    "год": (3600, "години", "годинах"),
}
_COMPOUNDS = {
    "length": [("м", "см"), ("км", "м"), ("дм", "см"), ("см", "мм"), ("м", "дм")],
    "mass": [("кг", "г"), ("ц", "кг"), ("т", "ц"), ("т", "кг")],
    "time": [("год", "хв"), ("хв", "с")],
}


_MAX_RATIO = 100_000


def _convert(rng: random.Random, table: dict[str, tuple[int, str, str]]) -> Problem:
    while True:
        source, target = rng.sample(list(table), 2)
        size_src, size_dst = table[source][0], table[target][0]
        if max(size_src, size_dst) // min(size_src, size_dst) <= _MAX_RATIO:
            break
    if size_src > size_dst:
        amount = rng.randint(1, 60)
    else:
        amount = size_dst // size_src * rng.randint(1, 60)
    result = Fraction(amount * size_src, size_dst)
    return f"Переведи {amount} {source} у {table[target][1]}.", format_value(result)


def _compound(rng: random.Random, table: dict[str, tuple[int, str, str]], kind: str) -> Problem:
    big, small = rng.choice(_COMPOUNDS[kind])
    ratio = table[big][0] // table[small][0]
    whole, part = rng.randint(1, 20), rng.randint(1, ratio - 1)
    result = whole * ratio + part
    return f"Запиши в {table[small][2]}: {whole} {big} {part} {small}.", format_value(result)


def _unit_generator(table: dict[str, tuple[int, str, str]], kind: str) -> Generator:
    def generate(rng: random.Random) -> Problem:
        return _convert(rng, table) if rng.random() < 0.6 else _compound(rng, table, kind)

    return generate


# ---------------------------------------------------------------- round 2: targeted generators
# More wordings and place values for the weakest skills; the first wording of each list is the
# one used in train.csv and gets the largest weight.


def _pick(rng: random.Random, weighted: list[tuple[str, int]]) -> str:
    return rng.choices([w for w, _ in weighted], weights=[n for _, n in weighted])[0]


_ROUND_PLACES_WIDE = {"десятків": 10, "сотень": 100, "тисяч": 1000, "десятків тисяч": 10_000, "сотень тисяч": 100_000}
_ROUND_PLACE_WEIGHTS = [("десятків", 3), ("сотень", 3), ("тисяч", 3), ("десятків тисяч", 1), ("сотень тисяч", 1)]
_ROUND_WORDINGS = [("Округли число {n} до {p}.", 6), ("Заокругли число {n} до {p}.", 1),
                   ("Округли число {n} до розряду {p}.", 1)]
_HALF_SHARE = 0.25  # the digit after the rounding place is exactly 5 (rounds up)
_CARRY_SHARE = 0.15  # rounding up carries into the higher places (e.g. 9 960 -> 10 000)


def _round_number(rng: random.Random, place: int) -> int:
    digits = rng.randint(max(3, len(str(place))), 6)
    number = rng.randint(10 ** (digits - 1), 10**digits - 1)
    below = place // 10
    roll = rng.random()
    if roll < _HALF_SHARE:
        number = number - number % place + 5 * below + rng.randrange(below)
    elif roll < _HALF_SHARE + _CARRY_SHARE:
        number = number - number % (place * 10) + 9 * place + rng.randint(place // 2, place - 1)
    return number


def n_round_varied(rng: random.Random) -> Problem:
    name = _pick(rng, _ROUND_PLACE_WEIGHTS)
    place = _ROUND_PLACES_WIDE[name]
    number = _round_number(rng, place)
    rounded = (number + place // 2) // place * place
    return _pick(rng, _ROUND_WORDINGS).format(n=number, p=name), format_value(rounded)


_MUL10_KINDS = [("dec_mul", 3), ("dec_div", 3), ("int_div", 3), ("int_mul", 1)]
_MUL10_WORDINGS = [("Обчисли: {a} {op} {f}", 6), ("Знайди значення виразу: {a} {op} {f}", 1)]


def d_mul10_varied(rng: random.Random) -> Problem:
    """Decimal or whole number times / divided by 10, 100, 1000.

    Convention of train.csv: a whole number divided by 10, 100 or 1000 gives a reduced
    fraction (integer if it divides); a decimal operand gives a decimal.
    """
    factor = rng.choice([10, 100, 1000])
    kind = _pick(rng, _MUL10_KINDS)
    if kind.startswith("int"):
        number = rng.randint(11, 9999)
        value = Fraction(number, factor) if kind == "int_div" else Fraction(number * factor)
        text, answer = str(number), format_value(value, prefer_fraction=True)
    else:
        decimal = _decimal(rng, 0, 1000, rng.randint(1, 3))
        value = decimal * factor if kind.endswith("mul") else decimal / factor
        text, answer = decimal_text(decimal), format_value(value)
    op = "×" if kind.endswith("mul") else ":"
    return _pick(rng, _MUL10_WORDINGS).format(a=text, op=op, f=factor), answer


_MIXED_QUESTIONS = [("whole", 4), ("fraction", 4), ("improper", 2)]
_WHOLE_WORDINGS = [("Виділи цілу частину неправильного дробу {a}/{b}.", 3),
                   ("Запиши неправильний дріб {a}/{b} мішаним числом. Яка в нього ціла частина?", 1),
                   ("Яка ціла частина неправильного дробу {a}/{b}?", 1)]
_FRACTION_WORDINGS = [("Запиши неправильний дріб {a}/{b} мішаним числом. Яка в нього дробова частина?", 3),
                      ("Виділи цілу частину неправильного дробу {a}/{b}. Яка дробова частина залишиться?", 1)]


def f_mixed(rng: random.Random) -> Problem:
    """Improper fraction a/b (in lowest terms) and the mixed number w r/b with a = w*b + r."""
    den = rng.randint(2, 12)
    rem = rng.choice([r for r in range(1, den) if math.gcd(r, den) == 1])
    whole = rng.randint(1, 12)
    num = whole * den + rem
    question = _pick(rng, _MIXED_QUESTIONS)
    if question == "whole":
        return _pick(rng, _WHOLE_WORDINGS).format(a=num, b=den), format_value(whole)
    if question == "fraction":
        statement = _pick(rng, _FRACTION_WORDINGS).format(a=num, b=den)
        return statement, format_value(Fraction(rem, den), prefer_fraction=True)
    statement = f"Запиши мішане число {whole} {rem}/{den} у вигляді неправильного дробу."
    return statement, format_value(Fraction(num, den), prefer_fraction=True)


TARGETED_GENERATORS: dict[str, Generator] = {
    "D-MUL10": d_mul10_varied,
    "F-MIXED": f_mixed,
    "N-ROUND": n_round_varied,
}

GENERATORS: dict[str, Generator] = {
    "N-ADD-MULTI": n_add_multi,
    "N-SUB-MULTI": n_sub_multi,
    "N-MUL-MULTI": n_mul_multi,
    "N-DIV-MULTI": n_div_multi,
    "D-ADD": d_add,
    "D-SUB": d_sub,
    "D-MUL10": d_mul10,
    "N-ROUND": n_round,
    "F-REDUCE": f_reduce,
    "N-GCD": n_gcd,
    "N-LCM": n_lcm,
    "N-POWER": n_power,
    "U-LEN": _unit_generator(_LENGTH, "length"),
    "U-MASS": _unit_generator(_MASS, "mass"),
    "U-TIME": _unit_generator(_TIME, "time"),
}
