"""Two-phase aggregation: split aggregations into partial (per partition) + final (after shuffle).

=========  ======================  ===========================================
aggregate  partial (per partition)  final (per key, over partials)
=========  ======================  ===========================================
sum        sum(x)                   sum(p)
count      count(x)                 sum(p)
len        len()                    sum(p)
null_count null_count(x)            sum(p)
min / max  min(x) / max(x)          min(p) / max(p)
any / all  any(x) / all(x)          any(p) / all(p)
first/last first(x) / last(x)       first(p) / last(p)   (input-order dependent)
mean       sum(x), count(x)         sum(s) / sum(c)       (null when count = 0)
var / std  count, Σx, Σx²           (Σx² - (Σx)²/n) / (n - ddof), √ for std
=========  ======================  ===========================================

``n_unique`` / ``median`` / ``quantile`` are not decomposable: the planner then shuffles raw
rows by key and aggregates once per partition (still fully distributed).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl

from polaray.plan import expressions as ir

NOT_DECOMPOSABLE = frozenset({"n_unique", "median", "quantile"})


class _NotDecomposableError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class SplitAggregate:
    partial: tuple[ir.Expr, ...]  # aggregations producing __p* columns (+ keys kept by caller)
    final: tuple[ir.Expr, ...]  # aggregations over __p* columns, aliased to the output names


def split_aggregate(aggs: tuple[ir.Expr, ...]) -> SplitAggregate | None:
    """Decompose ``aggs`` or return ``None`` when any aggregate can't be split."""
    if any(isinstance(n, ir.WindowExpr) for a in aggs for n in a.walk()):
        return None
    partial: list[ir.Expr] = []
    cache: dict[tuple[object, ...], ir.Expr] = {}
    partial_cols: dict[tuple[object, ...], ir.Expr] = {}  # dedupe identical partials

    def new(expr: ir.Expr) -> ir.Expr:
        k = expr.key()
        if k not in partial_cols:
            name = f"__p{len(partial)}"
            partial.append(expr.alias(name))
            partial_cols[k] = ir.Column(name)
        return partial_cols[k]

    def replace(node: ir.Expr) -> ir.Expr:
        if not isinstance(node, ir.AggExpr):
            return node
        k = node.key()
        if k not in cache:
            cache[k] = _final(node, new)
        return cache[k]

    try:
        final = tuple(a.transform(replace).alias(a.output_name) for a in aggs)
    except _NotDecomposableError:
        return None
    return SplitAggregate(tuple(partial), final)


def _final(agg: ir.AggExpr, mk: Callable[[ir.Expr], ir.Expr]) -> ir.Expr:
    op = agg.operand
    f = agg.func
    if f in NOT_DECOMPOSABLE:
        raise _NotDecomposableError(f)
    if f == "len":
        return mk(ir.AggExpr("len")).sum()
    assert op is not None
    if f in ("sum", "count", "null_count"):
        return mk(ir.AggExpr(f, op)).sum()
    if f in ("min", "max", "any", "all", "first", "last"):
        return ir.AggExpr(f, mk(ir.AggExpr(f, op)))
    if f == "mean":
        s = mk(op.sum())
        c = mk(op.count())
        n = c.sum()
        return ir.when(n > 0).then(s.sum() / n).otherwise(None)
    if f in ("var", "std"):
        ddof = dict(agg.params).get("ddof", 1)
        x = op.cast(pl.Float64)
        n = mk(op.count()).sum()
        sx = mk(x.sum()).sum()
        sxx = mk((x * x).sum()).sum()
        var = (sxx - sx * sx / n) / (n - ddof)
        var = var.clip(lower=0.0)
        val = var.sqrt() if f == "std" else var
        return ir.when(n > ddof).then(val).otherwise(None)
    raise _NotDecomposableError(f)  # pragma: no cover
