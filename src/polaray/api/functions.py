"""Top-level expression functions (``polaray.col``, ``polaray.len()``, ``polaray.sum("x")`` …)."""

from __future__ import annotations

from typing import Any

from polaray.plan.expressions import (
    AggExpr,
    Expr,
    FunctionCall,
    Wildcard,
    _to_expr,
    col,
    lit,
    when,
)

__all__ = [
    "all",
    "coalesce",
    "col",
    "cols",
    "concat_str",
    "count",
    "exclude",
    "first",
    "last",
    "len",
    "lit",
    "max",
    "max_horizontal",
    "mean",
    "median",
    "min",
    "min_horizontal",
    "n_unique",
    "row_number",
    "std",
    "sum",
    "sum_horizontal",
    "var",
    "when",
]


def _c(name: str | Expr) -> Expr:
    return col(name) if isinstance(name, str) else name


# ------------------------------------------------------------------ selection
def all() -> Expr:
    """Every column of the input (expanded when the expression is used)."""
    return Wildcard()


def cols(*names: str) -> Expr:
    """Several columns at once: ``cols("a", "b").sum()`` → one expression per column."""
    return Wildcard(include=names)


def exclude(*names: str) -> Expr:
    """Every column except ``names``."""
    return Wildcard(exclude=names)


# ------------------------------------------------------------------ aggregations
def len() -> Expr:
    """Number of rows (``COUNT(*)``)."""
    return AggExpr("len")


def count(name: str | Expr) -> Expr:
    return _c(name).count()


def sum(name: str | Expr) -> Expr:
    return _c(name).sum()


def mean(name: str | Expr) -> Expr:
    return _c(name).mean()


def median(name: str | Expr) -> Expr:
    return _c(name).median()


def min(name: str | Expr) -> Expr:
    return _c(name).min()


def max(name: str | Expr) -> Expr:
    return _c(name).max()


def n_unique(name: str | Expr) -> Expr:
    return _c(name).n_unique()


def first(name: str | Expr) -> Expr:
    return _c(name).first()


def last(name: str | Expr) -> Expr:
    return _c(name).last()


def std(name: str | Expr, ddof: int = 1) -> Expr:
    return _c(name).std(ddof)


def var(name: str | Expr, ddof: int = 1) -> Expr:
    return _c(name).var(ddof)


# ------------------------------------------------------------------ horizontal / misc
def coalesce(*exprs: Any) -> Expr:
    return FunctionCall("coalesce", tuple(_to_expr(_maybe_col(e)) for e in exprs))


def concat_str(*exprs: Any, separator: str = "") -> Expr:
    return FunctionCall(
        "concat_str", tuple(_to_expr(_maybe_col(e)) for e in exprs), (("separator", separator),)
    )


def max_horizontal(*exprs: Any) -> Expr:
    return FunctionCall("max_horizontal", tuple(_to_expr(_maybe_col(e)) for e in exprs))


def min_horizontal(*exprs: Any) -> Expr:
    return FunctionCall("min_horizontal", tuple(_to_expr(_maybe_col(e)) for e in exprs))


def sum_horizontal(*exprs: Any) -> Expr:
    return FunctionCall("sum_horizontal", tuple(_to_expr(_maybe_col(e)) for e in exprs))


def row_number() -> Expr:
    """1-based row number; use with ``.over(..., order_by=...)``."""
    return FunctionCall("row_number", ())


def _maybe_col(v: Any) -> Any:
    """Strings name columns in horizontal functions (Polars convention); use lit() for text."""
    return col(v) if isinstance(v, str) else v
