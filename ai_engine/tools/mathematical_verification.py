"""Restricted SymPy-based mathematical verification. Never executes student code."""

from __future__ import annotations

import re
from typing import Any

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_ALLOWED_CHARS = re.compile(r"^[0-9a-zA-Z_+\-*/^().,\s=]+$")
_ALLOWED_NAMES = {
    "sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan", "sinh", "cosh", "tanh",
    "log", "ln", "exp", "sqrt", "abs", "Abs", "pi", "E", "oo", "Rational", "Integer", "Float",
    "x", "y", "z", "t", "n", "a", "b", "c", "m", "k",
}
_TRANSFORMATIONS = (*standard_transformations, implicit_multiplication_application, convert_xor)


def _extract_expression_text(text: str) -> str:
    t = (text or "").strip()
    t = t.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "^")
    # Take the RHS of the last '=' (e.g., "x = 5" -> "5", "2+3 = 5" -> "5")
    if "=" in t:
        t = t.split("=")[-1].strip()
    # Trim trailing units/words: keep the leading math-looking segment.
    m = re.match(r"^\s*([0-9a-zA-Z_+\-*/^().,\s]+)", t)
    if m:
        t = m.group(1).strip()
    return t.rstrip(" .,;")


def _parse(expr_text: str) -> sympy.Expr:
    if not expr_text or len(expr_text) > 200:
        raise ValueError("Expression empty or too long")
    if "__" in expr_text or not _ALLOWED_CHARS.match(expr_text):
        raise ValueError("Expression contains disallowed characters")
    for name in re.findall(r"[A-Za-z_]+", expr_text):
        if name not in _ALLOWED_NAMES:
            raise ValueError(f"Disallowed symbol: {name}")
    global_dict: dict[str, Any] = {"__builtins__": {}}
    for name in _ALLOWED_NAMES:
        if hasattr(sympy, name):
            global_dict[name] = getattr(sympy, name)
    if "ln" not in global_dict:
        global_dict["ln"] = sympy.log
    if "pi" not in global_dict:
        global_dict["pi"] = sympy.pi
    local_dict: dict[str, Any] = {}
    expr = parse_expr(expr_text, local_dict=local_dict, global_dict=global_dict, transformations=_TRANSFORMATIONS, evaluate=True)
    return expr


def verify_equivalence(student_answer: str, reference_answer: str) -> dict[str, Any]:
    """Check symbolic/numeric equivalence between a student answer and the official key.

    Returns {equivalent: bool|None, method: 'sympy', detail: str}. equivalent=None
    means parsing was inconclusive and the evaluator should fall back to rubric scoring.
    """
    s_text = _extract_expression_text(student_answer)
    r_text = _extract_expression_text(reference_answer)
    if not s_text or not r_text:
        return {"equivalent": None, "method": "sympy", "detail": "empty_expression"}
    try:
        s_expr = _parse(s_text)
        r_expr = _parse(r_text)
    except Exception as exc:
        return {"equivalent": None, "method": "sympy", "detail": f"parse_inconclusive: {type(exc).__name__}"}
    try:
        if s_expr.free_symbols or r_expr.free_symbols:
            diff = sympy.simplify(s_expr - r_expr)
            if diff == 0:
                return {"equivalent": True, "method": "sympy", "detail": "symbolic_equal"}
            # Try numeric sampling for symbolically-equal but unsimplified forms.
            return {"equivalent": False, "method": "sympy", "detail": "symbolic_not_equal"}
        s_val = complex(sympy.N(s_expr, 15))
        r_val = complex(sympy.N(r_expr, 15))
        if abs(s_val - r_val) <= 1e-6 * max(1.0, abs(r_val)):
            return {"equivalent": True, "method": "sympy", "detail": "numeric_equal"}
        return {"equivalent": False, "method": "sympy", "detail": "numeric_not_equal"}
    except Exception as exc:
        return {"equivalent": None, "method": "sympy", "detail": f"evaluation_inconclusive: {type(exc).__name__}"}


def extract_numeric_value(text: str) -> float | None:
    t = _extract_expression_text(text)
    if not t:
        return None
    try:
        expr = _parse(t)
        if expr.free_symbols:
            return None
        val = complex(sympy.N(expr, 15))
        if abs(val.imag) > 1e-9:
            return None
        return float(val.real)
    except Exception:
        return None
