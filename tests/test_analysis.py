import pandas as pd
import pytest

from hw4.analysis import (
    Paired,
    answer_kind,
    error_type,
    is_truncated,
    kind_shares,
    mcnemar_exact_p,
    paired_counts,
    paired_diff_ci,
    prints_constant,
    same_value,
    wilson,
)
from hw4.sandbox import execute


@pytest.mark.parametrize("answer, kind", [("12", "int"), ("-3", "int"), ("0.25", "decimal"), ("3/4", "fraction"),
                                          ("x", "other")])
def test_answer_kind(answer, kind):
    assert answer_kind(answer) == kind


def test_kind_shares_sum_to_one():
    shares = kind_shares(pd.Series(["1", "2", "0.5", "1/2"]))
    assert shares == {"int": 0.5, "decimal": 0.25, "fraction": 0.25, "other": 0.0}


def test_same_value_across_notations():
    assert same_value("13.8", "69/5")
    assert not same_value("13.8", "13.9")
    assert not same_value("", "1")


def test_wilson_known_value():
    lo, hi = wilson(294, 300)
    assert lo == pytest.approx(0.9571, abs=1e-4)
    assert hi == pytest.approx(0.9908, abs=1e-4)


def test_paired_counts_and_diff_ci():
    a = pd.Series([True, True, False, False, True])
    b = pd.Series([True, False, True, False, True])
    counts = paired_counts(a, b)
    assert counts == Paired(both=2, only_a=1, only_b=1, neither=1)
    diff, lo, hi = paired_diff_ci(counts)
    assert diff == 0.0
    assert lo < 0 < hi


def test_paired_diff_ci_contains_diff():
    diff, lo, hi = paired_diff_ci(Paired(both=287, only_a=7, only_b=3, neither=3))
    assert lo < diff < hi
    assert diff == pytest.approx(4 / 300)


def test_mcnemar_exact_p():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(7, 3) == pytest.approx(0.34375)


def test_truncation_and_constant_print():
    assert is_truncated("text\n```python\nprint(1")
    assert not is_truncated("text\n```python\nprint(1)\n```")
    assert prints_constant("from fractions import Fraction\n\nprint(Fraction(6100))")
    assert not prints_constant("x = 3\nprint(x * 2)")


def test_execute_statuses():
    assert execute(None).status == "no_program"
    assert execute("import os\nprint(1)").status == "rejected"
    assert execute("print(1 / 0)").status == "crashed"
    assert execute("print(2)").answer == "2"


def test_error_type():
    ok = "Пояснення.\n```python\nprint(13.8)\n```"
    assert error_type("13.8", "69/5", ok) == ("format", "ok")
    assert error_type("13.8", "14", ok) == ("wrong_value", "ok")
    assert error_type("", "1", "```python\nprint(1 / 0)\n```") == ("runtime_error", "crashed")
    assert error_type("", "1", "```python\nprint(1") == ("truncation", "no_program")
