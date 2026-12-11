import time

import pytest

from hw4.sandbox import check_program, extract_program, run_many, run_program


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("print(2 + 3)", "5"),
        ("from fractions import Fraction\nprint(Fraction(2, 4))", "1/2"),
        ("from decimal import Decimal\nprint(Decimal('1.20') * 2)", "2.4"),
        ("import math\nprint(math.gcd(12, 18))", "6"),
        ("print(7 / 2)", "3.5"),
        ("print(6 / 2)", "3"),
        ("print('debug')\nprint(10)", "10"),
        ("def main():\n    print(4 * 25)\n\nif __name__ == '__main__':\n    main()", "100"),
        ("import fractions as fr\nprint(fr.Fraction(9, 6))", "3/2"),
        ("from decimal import Decimal, getcontext\ngetcontext().prec = 10\nprint(Decimal(1) / 8)", "0.125"),
    ],
)
def test_runs_valid_programs(code, expected):
    assert run_program(code) == expected


@pytest.mark.parametrize(
    "code",
    [
        "import os\nprint(1)",
        "from os import system\nprint(1)",
        "import subprocess\nprint(1)",
        "import socket\nprint(1)",
        "print(().__class__.__base__.__subclasses__())",
        "print(__import__('os').getcwd())",
        "print(open('/etc/passwd').read())",
        "print(eval('1+1'))",
        "import fractions\nprint(fractions.sys)",
        "g = (x for x in [1])\nprint(g.gi_frame.f_back)",
        "print(__builtins__)",
    ],
)
def test_rejects_forbidden_programs(code):
    assert run_program(code) is None


def test_static_check_reports_reason():
    assert check_program("import os") == "import os"
    assert check_program("print(1)") is None
    assert check_program("def f(:\n") is not None


def test_infinite_loop_times_out():
    start = time.monotonic()
    assert run_program("while True:\n    pass") is None
    assert time.monotonic() - start < 4


def test_runtime_error_and_no_output():
    assert run_program("print(1 / 0)") is None
    assert run_program("x = 5") is None


def test_memory_bomb_is_stopped():
    assert run_program("x = [0] * (10**10)\nprint(1)") is None


def test_extract_program_takes_last_block():
    text = "Міркування.\n```python\nprint(1)\n```\nПеревірка:\n```python\nprint(2)\n```"
    assert extract_program(text) == "print(2)"
    assert extract_program("no code here") is None


def test_run_many_keeps_order_and_none():
    assert run_many(["print(1)", None, "print(3)"], workers=2) == ["1", None, "3"]


def test_leaks_answer():
    from hw4.sandbox import leaks_answer

    statement = "Обчисли: 138 : 10"
    assert not leaks_answer("from fractions import Fraction\nprint(Fraction(138, 10))", statement, "69/5")
    assert leaks_answer("from fractions import Fraction\nprint(Fraction(69, 5))", statement, "69/5")
    assert leaks_answer("print(120)", "Округли число 118 до десятків.", "120")
    assert not leaks_answer("n = 118\nprint((n + 5) // 10 * 10)", "Округли число 118 до десятків.", "120")
    assert not leaks_answer("x = 10\nprint(x * 1)", "Обчисли: 10 × 1", "10")  # the number is in the statement
