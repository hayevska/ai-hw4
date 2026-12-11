"""Execute model-written Python programs in a restricted subprocess.

Layers of protection:
1. a static AST check (only ``fractions``/``decimal``/``math`` imports, no
   underscore or frame/code attribute access, no dunder names except ``__name__``);
2. a child interpreter started with ``-I -S`` in an empty temp dir and an
   empty environment, with CPU, memory and file-size limits;
3. restricted builtins (no ``open``/``eval``/``exec``/``getattr``/...) and
   modules exposed only through namespaces of their public names.
The program must print its answer; the last printed line is canonicalized.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction

from hw4.answer import canonicalize

TIMEOUT_S = 2.0
MAX_OUTPUT_CHARS = 10_000
ALLOWED_MODULES = frozenset({"fractions", "decimal", "math"})
_FORBIDDEN_ATTR_PREFIXES = ("_", "gi_", "cr_", "ag_", "f_", "tb_", "co_")
_ALLOWED_DUNDER_NAMES = frozenset({"__name__"})
_LITERAL_CALLS = frozenset({"print", "Fraction", "Decimal", "int", "float", "str"})
_LITERAL_NODES = (ast.Module, ast.Expr, ast.Call, ast.Name, ast.Constant, ast.Load, ast.Import,
                  ast.ImportFrom, ast.alias, ast.UnaryOp, ast.USub)
_NUMBER_TEXT_RE = re.compile(r"\d+(?:[.,]\d+)?")
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)

# Runs inside the child process; the user program arrives on stdin.
_RUNNER = r"""
import resource, sys, types
import decimal, fractions, math

resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))

def _public(module):
    names = getattr(module, "__all__", None) or [n for n in dir(module) if not n.startswith("_")]
    return types.SimpleNamespace(**{n: getattr(module, n) for n in names})

_MODULES = {"fractions": _public(fractions), "decimal": _public(decimal), "math": _public(math)}

def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in _MODULES:
        raise ImportError("import of " + repr(name) + " is not allowed")
    return _MODULES[name]

_SAFE = (
    "abs all any bool dict divmod enumerate filter float format frozenset int isinstance "
    "len list map max min pow print range repr reversed round set sorted str sum tuple zip "
    "True False None ArithmeticError Exception IndexError KeyError ValueError "
    "ZeroDivisionError TypeError OverflowError StopIteration"
).split()
_b = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
_builtins = {n: _b[n] for n in _SAFE}
_builtins["__import__"] = _import
code = sys.stdin.read()
exec(compile(code, "<program>", "exec"), {"__builtins__": _builtins, "__name__": "__main__"})
"""


class _Checker(ast.NodeVisitor):
    """Collect reasons why a program is rejected."""

    def __init__(self) -> None:
        self.errors: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name not in ALLOWED_MODULES:
                self.errors.append(f"import {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level or node.module not in ALLOWED_MODULES:
            self.errors.append(f"from {node.module} import")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith(_FORBIDDEN_ATTR_PREFIXES):
            self.errors.append(f"attribute {node.attr}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("__") and node.id not in _ALLOWED_DUNDER_NAMES:
            self.errors.append(f"name {node.id}")
        self.generic_visit(node)


def check_program(code: str) -> str | None:
    """Return a rejection reason, or None if the program passes the static check."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax error: {exc.msg}"
    checker = _Checker()
    checker.visit(tree)
    return "; ".join(checker.errors) or None


def extract_program(text: str) -> str | None:
    """The last fenced code block in model output, or None."""
    blocks = _CODE_BLOCK_RE.findall(text or "")
    return blocks[-1].strip() if blocks else None


@dataclass(frozen=True)
class Execution:
    """Outcome of one program run.

    status: ``ok`` (exit 0), ``no_program``, ``rejected`` (static check),
    ``timeout`` or ``crashed`` (non-zero exit, e.g. an exception or a resource limit).
    """

    status: str
    answer: str | None = None


def execute(code: str | None, timeout: float = TIMEOUT_S) -> Execution:
    """Execute ``code``; the answer is the canonical form of its last printed line."""
    if not code:
        return Execution("no_program")
    if check_program(code) is not None:
        return Execution("rejected")
    with tempfile.TemporaryDirectory() as workdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _RUNNER],
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=workdir,
                env={},
            )
        except subprocess.TimeoutExpired:
            return Execution("timeout")
    if proc.returncode != 0:
        return Execution("crashed")
    lines = [line for line in proc.stdout[:MAX_OUTPUT_CHARS].splitlines() if line.strip()]
    return Execution("ok", canonicalize(lines[-1]) if lines else None)


def prints_constant(code: str | None) -> bool:
    """True if the program only prints literals (no arithmetic, no variables)."""
    if not code:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, _LITERAL_NODES):
            return False
        if isinstance(node, ast.Name) and node.id not in _LITERAL_CALLS:
            return False
    return True


def numbers_in(text: str) -> set[Fraction]:
    """Every number written in ``text`` (comma or dot decimals), as exact values."""
    return {Fraction(m.replace(",", ".")) for m in _NUMBER_TEXT_RE.findall(text or "")}


def leaks_answer(code: str | None, statement: str, answer: str) -> bool:
    """True if the program writes a number of the answer that the statement lacks.

    Numbers of the answer: the value itself and, for ``a/b``, its numerator.  Used to reject
    answer-conditioned teacher samples that copy the given answer instead of computing it.
    """
    value = Fraction(answer)
    targets = {value, Fraction(value.numerator)} - {Fraction(0), Fraction(1)}
    literals = numbers_in(code or "") - numbers_in(statement)
    return bool(targets & literals)


def run_program(code: str, timeout: float = TIMEOUT_S) -> str | None:
    """Execute ``code`` and return the canonical form of its last printed line."""
    return execute(code, timeout).answer


def run_many(codes: list[str | None], workers: int = 4, timeout: float = TIMEOUT_S) -> list[str | None]:
    """Run programs in parallel; None entries stay None."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda c: run_program(c, timeout) if c else None, codes))
