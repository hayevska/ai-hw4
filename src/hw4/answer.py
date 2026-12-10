"""Generic answer normalizer: model text -> canonical answer string.

Canonical forms: an integer (``-12``), a decimal with a dot and no trailing
zeros (``0.25``), or a fraction ``a/b`` in lowest terms (``3/4``).  The
normalizer never switches between decimal and fraction notation: if the model
wrote ``0.5`` the answer stays ``0.5``; only an integer-valued fraction such as
``4/2`` becomes ``2``.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

Number = int | Fraction | Decimal | float

_CANONICAL_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d*[1-9])?|-?[1-9]\d*/[1-9]\d*")

_MARKER_RE = re.compile(r"(?:відповідь|answer)\s*[:：\-—–]?", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
_LATEX_FRAC_RE = re.compile(r"\\d?frac\{\s*(-?[\d.,]+)\s*\}\{\s*(\d+)\s*\}")
_LATEX_TEXT_RE = re.compile(r"\\(?:text|mathrm|mbox)\{[^{}]*\}")
_SPACES_RE = re.compile(r"[\u00a0\u202f\u2009\u2007\u200a]")
_NUMBER_RE = re.compile(
    r"(?<![\w.,/])"
    r"(?P<sign>-)?"
    r"(?P<num>\d{1,3}(?: \d{3})+(?:[.,]\d+)?(?!\d)|\d+(?:[.,]\d+)?)"
    r"(?:[eE](?P<exp>[+-]?\d+))?"
    r"(?:\s*/\s*(?P<den>\d+))?"
)


def is_canonical(answer: str) -> bool:
    """True if ``answer`` is already in canonical form."""
    if answer == "-0" or not _CANONICAL_RE.fullmatch(answer):
        return False
    if "/" in answer:
        num, den = (int(part) for part in answer.split("/"))
        return den > 1 and Fraction(num, den).denominator == den
    return True


def _is_finite_decimal(value: Fraction) -> bool:
    den = value.denominator
    for prime in (2, 5):
        while den % prime == 0:
            den //= prime
    return den == 1


def _fraction_to_decimal_str(value: Fraction) -> str:
    """Exact decimal string of a fraction whose denominator is 2^a * 5^b."""
    digits = 0
    while (value * 10**digits).denominator != 1:
        digits += 1
    scaled = (value * 10**digits).numerator
    return _decimal_str(Decimal(scaled).scaleb(-digits))


def _decimal_str(value: Decimal) -> str:
    if not value.is_finite():
        raise ValueError(f"not a finite number: {value}")
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def format_value(value: Number, prefer_fraction: bool = False) -> str:
    """Canonical string for a computed value.

    Integer-valued -> integer; Decimal/float -> decimal; Fraction -> decimal if
    finite and ``prefer_fraction`` is False, otherwise reduced ``a/b``.
    """
    if isinstance(value, bool):
        raise TypeError("bool is not a number answer")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _decimal_str(Decimal(repr(value)))
    if isinstance(value, Decimal):
        return _decimal_str(value)
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        if not prefer_fraction and _is_finite_decimal(value):
            return _fraction_to_decimal_str(value)
        return f"{value.numerator}/{value.denominator}"
    raise TypeError(f"unsupported value type: {type(value).__name__}")


def _clean(text: str) -> str:
    text = _SPACES_RE.sub(" ", text).replace("\u2212", "-")
    text = _LATEX_FRAC_RE.sub(r"\1/\2", text)
    text = _LATEX_TEXT_RE.sub(" ", text)
    for token in ("**", "*", "$", "\\(", "\\)", "\\[", "\\]", "\\,", "\\;", "\\!", "`"):
        text = text.replace(token, " " if token in ("\\,", "\\;") else "")
    return text


def _parse_match(match: re.Match[str]) -> str | None:
    num_text = match.group("num").replace(" ", "").replace(",", ".")
    try:
        value = Decimal(num_text)
        if match.group("exp"):
            value = value.scaleb(int(match.group("exp")))
    except (InvalidOperation, ValueError):
        return None
    if match.group("sign"):
        value = -value
    if match.group("den") is not None:
        den = int(match.group("den"))
        if den == 0:
            return None
        return format_value(Fraction(value) / den, prefer_fraction=True)
    return _decimal_str(value)


def _first_number(segment: str) -> str | None:
    for match in _NUMBER_RE.finditer(segment):
        parsed = _parse_match(match)
        if parsed is not None:
            return parsed
    return None


def _last_number(text: str) -> str | None:
    for match in reversed(list(_NUMBER_RE.finditer(text))):
        parsed = _parse_match(match)
        if parsed is not None:
            return parsed
    return None


def _from_answer_line(line: str) -> str | None:
    """Number from the text right after an answer marker."""
    if "=" in line:
        after = _first_number(line.rsplit("=", 1)[1])
        if after is not None:
            return after
    return _first_number(line)


def canonicalize(text: str) -> str | None:
    """Extract the final answer from model output; None if no number is found.

    Priority: the last ``Відповідь:``/``Answer:`` line that holds a number,
    then the last ``\\boxed{...}``, then the last number in the text.
    """
    if not text:
        return None
    cleaned = _clean(str(text))
    for marker in reversed(list(_MARKER_RE.finditer(cleaned))):
        rest = cleaned[marker.end():].lstrip()
        found = _from_answer_line(rest.split("\n", 1)[0])
        if found is not None:
            return found
    boxed = _BOXED_RE.findall(str(text))
    if boxed:
        found = _from_answer_line(_clean(boxed[-1]))
        if found is not None:
            return found
    return _last_number(cleaned)
