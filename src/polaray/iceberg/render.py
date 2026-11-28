"""Compact SQL-like rendering of pyiceberg expressions (for EXPLAIN / planning reports)."""

from __future__ import annotations

from typing import Any

from pyiceberg.expressions import AlwaysFalse, AlwaysTrue, And, BooleanExpression, Not, Or

_OPS = {
    "EqualTo": "=",
    "NotEqualTo": "!=",
    "LessThan": "<",
    "LessThanOrEqual": "<=",
    "GreaterThan": ">",
    "GreaterThanOrEqual": ">=",
    "StartsWith": "STARTS WITH",
    "NotStartsWith": "NOT STARTS WITH",
    "In": "IN",
    "NotIn": "NOT IN",
    "IsNull": "IS NULL",
    "NotNull": "IS NOT NULL",
    "IsNaN": "IS NAN",
    "NotNaN": "IS NOT NAN",
}


def render_iceberg(expr: BooleanExpression) -> str:
    """``And(GreaterThan(a, 1), In(b, {2, 3}))`` → ``(a > 1 AND b IN (2, 3))``."""
    if isinstance(expr, AlwaysTrue):
        return "true"
    if isinstance(expr, AlwaysFalse):
        return "false"
    if isinstance(expr, And):
        return f"({render_iceberg(expr.left)} AND {render_iceberg(expr.right)})"
    if isinstance(expr, Or):
        return f"({render_iceberg(expr.left)} OR {render_iceberg(expr.right)})"
    if isinstance(expr, Not):
        return f"(NOT {render_iceberg(expr.child)})"
    e: Any = expr
    op = _OPS.get(type(expr).__name__)
    term = getattr(getattr(e, "term", None), "name", None)
    if op is None or term is None:
        return str(expr)
    if hasattr(e, "literals"):
        vals = ", ".join(sorted(_lit(v) for v in e.literals))
        return f"{term} {op} ({vals})"
    if hasattr(e, "literal"):
        return f"{term} {op} {_lit(e.literal)}"
    return f"{term} {op}"


def _lit(lit: Any) -> str:
    value = getattr(lit, "value", lit)
    name = type(lit).__name__
    if name.startswith("Timestamp") and isinstance(value, int):
        import datetime as dt

        ts = dt.datetime(1970, 1, 1) + dt.timedelta(microseconds=value)
        return f"TIMESTAMP '{ts.isoformat(sep=' ')}'"
    if name == "DateLiteral" and isinstance(value, int):
        import datetime as dt

        return f"DATE '{(dt.date(1970, 1, 1) + dt.timedelta(days=value)).isoformat()}'"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return str(value)
