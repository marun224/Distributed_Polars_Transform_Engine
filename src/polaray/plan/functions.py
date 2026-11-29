"""Registry of named scalar / window functions used by :class:`~polaray.plan.expressions.FunctionCall`.

Each entry knows how to build the Polars expression and whether the function is
*row-dependent* — i.e. its value for a row depends on other rows and their order (ranking,
cumulative, lag/lead, rolling). Row-dependent functions are only meaningful inside ``.over()``
(or over a whole, ordered frame); the optimizer treats them as barriers for filter/limit
pushdown, and the distributed planner (Phase 4) routes them through a window shuffle.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import polars as pl

Builder = Callable[[list[pl.Expr], dict[str, Any]], pl.Expr]


@dataclass(frozen=True, slots=True)
class FunctionSpec:
    build: Builder
    row_dependent: bool = False
    sql_name: str | None = None


def _m(method: str, *names: str) -> Builder:
    """``args[0].<method>(*params[names])`` for plain unary methods with keyword params."""

    def build(args: list[pl.Expr], p: dict[str, Any]) -> pl.Expr:
        return getattr(args[0], method)(**{k: p[k] for k in names if k in p})

    return build


def _ns(namespace: str, method: str, *names: str) -> Builder:
    def build(args: list[pl.Expr], p: dict[str, Any]) -> pl.Expr:
        ns = getattr(args[0], namespace)
        return getattr(ns, method)(**{k: p[k] for k in names if k in p})

    return build


FUNCTIONS: dict[str, FunctionSpec] = {
    # ---------------------------------------------------------------- math / general scalar
    "abs": FunctionSpec(_m("abs")),
    "round": FunctionSpec(_m("round", "decimals", "mode")),
    "floor": FunctionSpec(_m("floor")),
    "ceil": FunctionSpec(_m("ceil")),
    "sqrt": FunctionSpec(_m("sqrt")),
    "exp": FunctionSpec(_m("exp")),
    "log": FunctionSpec(_m("log", "base")),
    "log10": FunctionSpec(_m("log10")),
    "sign": FunctionSpec(_m("sign")),
    "pow": FunctionSpec(lambda a, p: a[0].pow(a[1])),
    "clip": FunctionSpec(lambda a, p: a[0].clip(p.get("lower"), p.get("upper"))),
    "fill_null": FunctionSpec(lambda a, p: a[0].fill_null(a[1])),
    "fill_nan": FunctionSpec(lambda a, p: a[0].fill_nan(a[1])),
    "coalesce": FunctionSpec(lambda a, p: pl.coalesce(a)),
    "max_horizontal": FunctionSpec(lambda a, p: pl.max_horizontal(a), sql_name="greatest"),
    "min_horizontal": FunctionSpec(lambda a, p: pl.min_horizontal(a), sql_name="least"),
    "sum_horizontal": FunctionSpec(lambda a, p: pl.sum_horizontal(a)),
    "concat_str": FunctionSpec(
        lambda a, p: pl.concat_str(a, separator=p.get("separator", ""), ignore_nulls=False),
        sql_name="concat",
    ),
    # ---------------------------------------------------------------- strings
    "str.to_lowercase": FunctionSpec(_ns("str", "to_lowercase"), sql_name="lower"),
    "str.to_uppercase": FunctionSpec(_ns("str", "to_uppercase"), sql_name="upper"),
    "str.len_chars": FunctionSpec(_ns("str", "len_chars"), sql_name="length"),
    "str.len_bytes": FunctionSpec(_ns("str", "len_bytes")),
    "str.strip_chars": FunctionSpec(_ns("str", "strip_chars", "characters"), sql_name="trim"),
    "str.strip_chars_start": FunctionSpec(
        _ns("str", "strip_chars_start", "characters"), sql_name="ltrim"
    ),
    "str.strip_chars_end": FunctionSpec(
        _ns("str", "strip_chars_end", "characters"), sql_name="rtrim"
    ),
    "str.slice": FunctionSpec(_ns("str", "slice", "offset", "length"), sql_name="substring"),
    "str.replace": FunctionSpec(_ns("str", "replace", "pattern", "value", "literal")),
    "str.replace_all": FunctionSpec(_ns("str", "replace_all", "pattern", "value", "literal")),
    "str.contains_regex": FunctionSpec(
        lambda a, p: a[0].str.contains(p["pattern"], literal=False), sql_name="rlike"
    ),
    "str.zfill": FunctionSpec(_ns("str", "zfill", "length")),
    "str.to_date": FunctionSpec(_ns("str", "to_date", "format")),
    "str.to_datetime": FunctionSpec(_ns("str", "to_datetime", "format", "time_unit")),
    # ---------------------------------------------------------------- temporal
    "dt.year": FunctionSpec(_ns("dt", "year")),
    "dt.quarter": FunctionSpec(_ns("dt", "quarter")),
    "dt.month": FunctionSpec(_ns("dt", "month")),
    "dt.week": FunctionSpec(_ns("dt", "week")),
    "dt.day": FunctionSpec(_ns("dt", "day")),
    "dt.weekday": FunctionSpec(_ns("dt", "weekday")),
    "dt.ordinal_day": FunctionSpec(_ns("dt", "ordinal_day")),
    "dt.hour": FunctionSpec(_ns("dt", "hour")),
    "dt.minute": FunctionSpec(_ns("dt", "minute")),
    "dt.second": FunctionSpec(_ns("dt", "second")),
    "dt.date": FunctionSpec(_ns("dt", "date"), sql_name="to_date"),
    "dt.truncate": FunctionSpec(_ns("dt", "truncate", "every"), sql_name="date_trunc"),
    "dt.month_start": FunctionSpec(_ns("dt", "month_start")),
    "dt.epoch": FunctionSpec(_ns("dt", "epoch", "time_unit")),
    "dt.to_string": FunctionSpec(_ns("dt", "to_string", "format"), sql_name="date_format"),
    "dt.offset_by": FunctionSpec(_ns("dt", "offset_by", "by")),
    "dt.total_days": FunctionSpec(_ns("dt", "total_days"), sql_name="datediff"),
    # ---------------------------------------------------------------- row-dependent (window)
    "rank": FunctionSpec(_m("rank", "method", "descending"), row_dependent=True),
    "row_number": FunctionSpec(lambda a, p: pl.int_range(1, pl.len() + 1), row_dependent=True),
    "shift": FunctionSpec(_m("shift", "n"), row_dependent=True, sql_name="lag"),
    "diff": FunctionSpec(_m("diff", "n"), row_dependent=True),
    "pct_change": FunctionSpec(_m("pct_change", "n"), row_dependent=True),
    "cum_sum": FunctionSpec(_m("cum_sum", "reverse"), row_dependent=True),
    "cum_count": FunctionSpec(_m("cum_count", "reverse"), row_dependent=True),
    "cum_min": FunctionSpec(_m("cum_min", "reverse"), row_dependent=True),
    "cum_max": FunctionSpec(_m("cum_max", "reverse"), row_dependent=True),
    "cum_prod": FunctionSpec(_m("cum_prod", "reverse"), row_dependent=True),
    "forward_fill": FunctionSpec(_m("forward_fill"), row_dependent=True),
    "rolling_sum": FunctionSpec(_m("rolling_sum", "window_size", "min_samples"), True),
    "rolling_mean": FunctionSpec(_m("rolling_mean", "window_size", "min_samples"), True),
    "rolling_min": FunctionSpec(_m("rolling_min", "window_size", "min_samples"), True),
    "rolling_max": FunctionSpec(_m("rolling_max", "window_size", "min_samples"), True),
    "rolling_std": FunctionSpec(_m("rolling_std", "window_size", "min_samples"), True),
}


def get_function(name: str) -> FunctionSpec:
    try:
        return FUNCTIONS[name]
    except KeyError:
        raise ValueError(f"unknown function {name!r}") from None
