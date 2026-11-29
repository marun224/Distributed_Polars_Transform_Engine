"""sqlglot expression trees → polaray expression IR (Spark SQL semantics).

Aggregate functions are routed through an :class:`AggContext` while translating a grouped
``SELECT``/``HAVING``/``ORDER BY``: each distinct aggregate becomes a hidden column of the
``group_by().agg()`` step and is replaced by a column reference.
"""

from __future__ import annotations

import datetime as dt
import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import polars as pl
from sqlglot import exp

from polaray.errors import PlanningError
from polaray.plan import expressions as ir
from polaray.sql.scope import Scope


@dataclass
class AggContext:
    """Collects aggregates of a grouped query (name → IR aggregate)."""

    aggs: dict[str, ir.Expr] = field(default_factory=dict)
    _by_key: dict[tuple[Any, ...], str] = field(default_factory=dict)

    def register(self, agg: ir.Expr) -> ir.Expr:
        k = agg.key()
        if k not in self._by_key:
            name = f"__a{len(self.aggs)}"
            self.aggs[name] = agg
            self._by_key[k] = name
        return ir.col(self._by_key[k])


# ----------------------------------------------------------------------------- types
_SIMPLE_TYPES: dict[str, pl.DataType] = {
    "BOOLEAN": pl.Boolean(),
    "TINYINT": pl.Int8(),
    "SMALLINT": pl.Int16(),
    "INT": pl.Int32(),
    "INTEGER": pl.Int32(),
    "BIGINT": pl.Int64(),
    "FLOAT": pl.Float32(),
    "REAL": pl.Float32(),
    "DOUBLE": pl.Float64(),
    "TEXT": pl.String(),
    "VARCHAR": pl.String(),
    "CHAR": pl.String(),
    "NCHAR": pl.String(),
    "NVARCHAR": pl.String(),
    "STRING": pl.String(),
    "BINARY": pl.Binary(),
    "VARBINARY": pl.Binary(),
    "DATE": pl.Date(),
    "TIMESTAMP": pl.Datetime("us"),
    "TIMESTAMPNTZ": pl.Datetime("us"),
    "DATETIME": pl.Datetime("us"),
    "TIMESTAMPTZ": pl.Datetime("us", "UTC"),
    "TIMESTAMPLTZ": pl.Datetime("us", "UTC"),
}


def sql_type(dtype: exp.DataType) -> pl.DataType:
    name = dtype.this.name if hasattr(dtype.this, "name") else str(dtype.this)
    name = name.upper()
    if name == "DECIMAL":
        params = [int(p.this.this) for p in dtype.expressions] if dtype.expressions else []
        precision = params[0] if params else 38
        scale = params[1] if len(params) > 1 else 0
        return pl.Decimal(precision, scale)
    if name in _SIMPLE_TYPES:
        return _SIMPLE_TYPES[name]
    raise PlanningError(f"unsupported SQL type {dtype.sql(dialect='spark')}")


# ----------------------------------------------------------------------------- helpers
def literal_value(node: exp.Expression) -> Any:
    if isinstance(node, exp.Literal):
        if node.is_string:
            return node.this
        text = node.this
        if re.fullmatch(r"[+-]?\d+", text):
            return int(text)
        return float(text)
    if isinstance(node, exp.Boolean):
        return bool(node.this)
    if isinstance(node, exp.Null):
        return None
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal):
        return -literal_value(node.this)
    raise PlanningError(f"expected a literal, got {node.sql(dialect='spark')}")


def like_to_expr(subject: ir.Expr, pattern: str, escape: str = "\\") -> ir.Expr:
    """SQL LIKE → prefix/suffix/contains fast paths, else an anchored regex.

    ``%`` / ``_`` are wildcards unless preceded by ``escape`` (Spark's default: backslash).
    """
    tokens: list[tuple[bool, str]] = []  # (is_wildcard, char)
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == escape and i + 1 < len(pattern):
            tokens.append((False, pattern[i + 1]))
            i += 2
            continue
        tokens.append((ch in "%_", ch))
        i += 1
    lead = 0
    while lead < len(tokens) and tokens[lead] == (True, "%"):
        lead += 1
    trail = len(tokens)
    while trail > lead and tokens[trail - 1] == (True, "%"):
        trail -= 1
    core = tokens[lead:trail]
    if not any(w for w, _ in core):
        text = "".join(c for _, c in core)
        starts, ends = lead > 0, trail < len(tokens)
        if starts and ends:
            return subject.str.contains(text)
        if ends:
            return subject.str.starts_with(text)
        if starts:
            return subject.str.ends_with(text)
        return subject == text
    regex = "".join((".*" if c == "%" else ".") if w else re.escape(c) for w, c in tokens)
    return subject.str.contains(f"(?s)^{regex}$", literal=False)


_TRUNC_UNITS = {
    "YEAR": "1y",
    "QUARTER": "1q",
    "MONTH": "1mo",
    "WEEK": "1w",
    "DAY": "1d",
    "HOUR": "1h",
    "MINUTE": "1m",
    "SECOND": "1s",
}

_AGG_CLASSES = {
    "Count",
    "Sum",
    "Avg",
    "Min",
    "Max",
    "Stddev",
    "StddevSamp",
    "StddevPop",
    "Variance",
    "VarianceSamp",
    "VariancePop",
    "Median",
    "ApproxQuantile",
    "PercentileCont",
    "PercentileDisc",
    "First",
    "Last",
    "AnyValue",
    "LogicalAnd",
    "LogicalOr",
    "CountIf",
    "ApproxDistinct",
}


def is_aggregate(node: exp.Expression) -> bool:
    if isinstance(node, exp.Filter):
        return is_aggregate(node.this)
    if type(node).__name__ in _AGG_CLASSES:
        return True
    return isinstance(node, exp.Anonymous) and str(node.this).lower() in {
        "count_if",
        "bool_and",
        "bool_or",
        "every",
        "some",
        "percentile_approx",
        "approx_percentile",
        "collect_set",
    }


def contains_aggregate(node: exp.Expression) -> bool:
    """Aggregates outside windows (a window's own function is not a group aggregate)."""
    if isinstance(node, exp.Window):
        return any(contains_aggregate(a) for a in _window_inner_args(node))
    if isinstance(node, (exp.Subquery, exp.Select)):
        return False
    if is_aggregate(node):
        return True
    return any(contains_aggregate(c) for c in node.iter_expressions())


def _window_inner_args(node: exp.Window) -> list[exp.Expression]:
    fn = node.this
    args = list(fn.iter_expressions()) if isinstance(fn, exp.Expression) else []
    args += list(node.args.get("partition_by") or [])
    order = node.args.get("order")
    if order is not None:
        args += [o.this for o in order.expressions]
    return args


# ----------------------------------------------------------------------------- translator
_HELPER_IDS = itertools.count()  # unique names for hoisted window helper columns
ScalarSubquery = Callable[[exp.Expression], ir.Expr]
InSubquery = Callable[[exp.Expression], list[Any]]


class ExprTranslator:
    def __init__(
        self,
        scope: Scope,
        *,
        agg: AggContext | None = None,
        scalar_subquery: ScalarSubquery | None = None,
        aliases: dict[str, ir.Expr] | None = None,
        in_subquery: InSubquery | None = None,
    ) -> None:
        self.scope = scope
        self.agg = agg
        self.scalar_subquery = scalar_subquery
        self.in_subquery = in_subquery  # evaluates IN (subquery) to values (DML predicates)
        self.aliases = aliases or {}  # lower-cased select-list aliases (HAVING)
        #: helper columns that must be computed (stage by stage, via with_columns) before the
        #: translated expressions are evaluated — see :meth:`_range_window`
        self.prelude: list[dict[str, ir.Expr]] = []

    # ------------------------------------------------------------------ entry
    def __call__(self, node: exp.Expression) -> ir.Expr:
        return self.tr(node)

    def tr(self, node: exp.Expression) -> ir.Expr:
        out = self._tr(node)
        # sqlglot encodes NOT LIKE / NOT IN / NOT BETWEEN … as a ``negate`` flag on the node
        return ~out if node.args.get("negate") else out

    def _tr(self, node: exp.Expression) -> ir.Expr:
        name = type(node).__name__
        method = getattr(self, f"_{name}", None)
        if method is not None:
            return method(node)
        if is_aggregate(node):
            return self._aggregate(node)
        if isinstance(node, exp.Binary) and name in _BINARY:
            return _BINARY[name](self.tr(node.this), self.tr(node.expression))
        if isinstance(node, exp.Func):
            return self._function(node)
        raise PlanningError(f"unsupported SQL expression: {node.sql(dialect='spark')}")

    # ------------------------------------------------------------------ leaves
    def _Column(self, node: exp.Column) -> ir.Expr:
        if isinstance(node.this, exp.Star):
            raise PlanningError("'*' is only allowed in the select list or COUNT(*)")
        table = node.table or None
        name = node.name
        if (
            table is None
            and name.lower() in self.aliases
            and not self.scope.can_resolve(None, name)
        ):
            return self.aliases[name.lower()]
        return self.scope.resolve(table, name)

    def _Identifier(self, node: exp.Identifier) -> ir.Expr:
        return self.scope.resolve(None, node.this)

    def _Literal(self, node: exp.Literal) -> ir.Expr:
        return ir.lit(literal_value(node))

    def _Boolean(self, node: exp.Boolean) -> ir.Expr:
        return ir.lit(bool(node.this))

    def _Null(self, node: exp.Null) -> ir.Expr:
        return ir.lit(None)

    def _Paren(self, node: exp.Paren) -> ir.Expr:
        return self.tr(node.this)

    def _Alias(self, node: exp.Alias) -> ir.Expr:
        return self.tr(node.this)

    def _Subquery(self, node: exp.Subquery) -> ir.Expr:
        if self.scalar_subquery is None:
            raise PlanningError("scalar subqueries are not supported here")
        return self.scalar_subquery(node)

    # ------------------------------------------------------------------ operators
    def _Not(self, node: exp.Not) -> ir.Expr:
        return ~self.tr(node.this)

    def _Neg(self, node: exp.Neg) -> ir.Expr:
        return -self.tr(node.this)

    def _Is(self, node: exp.Is) -> ir.Expr:
        target = node.expression
        if isinstance(target, exp.Null):
            return self.tr(node.this).is_null()
        if isinstance(target, exp.Boolean):
            return self.tr(node.this).fill_null(not bool(target.this)) == bool(target.this)
        raise PlanningError(f"unsupported IS expression: {node.sql(dialect='spark')}")

    def _NullSafeEQ(self, node: exp.NullSafeEQ) -> ir.Expr:
        a, b = self.tr(node.this), self.tr(node.expression)
        return (a == b).fill_null(False) | (a.is_null() & b.is_null())

    def _NullSafeNEQ(self, node: exp.NullSafeNEQ) -> ir.Expr:
        a, b = self.tr(node.this), self.tr(node.expression)
        return ~((a == b).fill_null(False) | (a.is_null() & b.is_null()))

    def _In(self, node: exp.In) -> ir.Expr:
        subject = self.tr(node.this)
        items = node.expressions
        values: list[Any] | None
        if node.args.get("query") is not None:
            if self.in_subquery is None:
                raise PlanningError(
                    "IN (subquery) is only supported as a top-level WHERE condition"
                )
            values = self.in_subquery(node.args["query"])
            if not values:
                return ir.lit(False)
        else:
            try:
                values = [literal_value(i) for i in items]
            except PlanningError:
                values = None
        if values is not None:
            hit = subject.is_in([v for v in values if v is not None])
            if None in values:  # x IN (…, NULL) is TRUE or NULL — never FALSE
                return ir.when(hit).then(ir.lit(True)).otherwise(ir.lit(None))
            return hit
        else:
            out: ir.Expr | None = None
            for i in items:
                cond = subject == self.tr(i)
                out = cond if out is None else out | cond
            return out if out is not None else ir.lit(False)

    def _Between(self, node: exp.Between) -> ir.Expr:
        return self.tr(node.this).is_between(self.tr(node.args["low"]), self.tr(node.args["high"]))

    def _Like(self, node: exp.Like) -> ir.Expr:
        return like_to_expr(self.tr(node.this), str(literal_value(node.expression)))

    def _ILike(self, node: exp.ILike) -> ir.Expr:
        pattern = str(literal_value(node.expression)).lower()
        return like_to_expr(self.tr(node.this).str.to_lowercase(), pattern)

    def _Escape(self, node: exp.Escape) -> ir.Expr:  # x LIKE 'p' ESCAPE 'c'
        like = node.this
        if not isinstance(like, (exp.Like, exp.ILike)):
            raise PlanningError(f"unsupported ESCAPE expression: {node.sql(dialect='spark')}")
        esc = str(literal_value(node.expression))
        if len(esc) != 1:
            raise PlanningError("ESCAPE must be a single character")
        subject = self.tr(like.this)
        pattern = str(literal_value(like.expression))
        if isinstance(like, exp.ILike):
            subject, pattern = subject.str.to_lowercase(), pattern.lower()
        out = like_to_expr(subject, pattern, esc)
        return ~out if like.args.get("negate") else out

    def _DPipe(self, node: exp.DPipe) -> ir.Expr:  # a || b (NULL if either side is NULL)
        parts = (self.tr(node.this), self.tr(node.expression))
        return ir.FunctionCall("concat_str", parts, (("separator", ""),))

    def _RegexpLike(self, node: exp.RegexpLike) -> ir.Expr:
        return self.tr(node.this).str.contains(str(literal_value(node.expression)), literal=False)

    def _Case(self, node: exp.Case) -> ir.Expr:
        operand = self.tr(node.this) if node.this is not None else None
        ifs = node.args.get("ifs") or []
        if not ifs:
            raise PlanningError("CASE without WHEN")
        builder: Any = None
        for branch in ifs:
            cond = self.tr(branch.this)
            if operand is not None:
                cond = operand == cond
            value = self.tr(branch.args["true"])
            builder = (
                ir.when(cond).then(value) if builder is None else builder.when(cond).then(value)
            )
        default = node.args.get("default")
        return builder.otherwise(self.tr(default) if default is not None else ir.lit(None))

    def _If(self, node: exp.If) -> ir.Expr:
        false = node.args.get("false")
        return (
            ir.when(self.tr(node.this))
            .then(self.tr(node.args["true"]))
            .otherwise(self.tr(false) if false is not None else ir.lit(None))
        )

    def _Cast(self, node: exp.Cast) -> ir.Expr:
        target = sql_type(node.args["to"])
        inner = node.this
        if (
            isinstance(inner, exp.Literal)
            and inner.is_string
            and isinstance(target, (pl.Date, pl.Datetime))
        ):
            text = str(inner.this).strip()  # typed literal: DATE '…' / TIMESTAMP '…'
            try:
                if isinstance(target, pl.Date):
                    return ir.lit(dt.date.fromisoformat(text), pl.Date)
                value = dt.datetime.fromisoformat(text)
            except ValueError:
                raise PlanningError(f"invalid {target} literal {text!r}") from None
            if target.time_zone is not None:
                value = (
                    value.replace(tzinfo=dt.UTC)
                    if value.tzinfo is None
                    else value.astimezone(dt.UTC)
                )
            return ir.lit(value, target)
        return self.tr(inner).cast(target, strict=False)

    def _Extract(self, node: exp.Extract) -> ir.Expr:
        unit = (node.this.name if isinstance(node.this, exp.Expression) else str(node.this)).upper()
        x = self.tr(node.expression)
        parts = {
            "YEAR": x.dt.year, "QUARTER": x.dt.quarter, "MONTH": x.dt.month, "WEEK": x.dt.week,
            "DAY": x.dt.day, "DOY": x.dt.ordinal_day, "HOUR": x.dt.hour, "MINUTE": x.dt.minute,
            "SECOND": x.dt.second,
        }  # fmt: skip
        if unit in ("DOW", "DAYOFWEEK"):
            return (x.dt.weekday() % 7 + 1).cast(pl.Int32)
        if unit not in parts:
            raise PlanningError(f"unsupported EXTRACT unit {unit}")
        return parts[unit]()

    _TryCast = _Cast

    def _Coalesce(self, node: exp.Coalesce) -> ir.Expr:
        args = [self.tr(node.this), *[self.tr(e) for e in node.expressions]]
        return ir.FunctionCall("coalesce", tuple(args))

    def _Nullif(self, node: exp.Nullif) -> ir.Expr:
        a, b = self.tr(node.this), self.tr(node.expression)
        return ir.when(a == b).then(ir.lit(None)).otherwise(a)

    # ------------------------------------------------------------------ windows
    def _Window(self, node: exp.Window) -> ir.Expr:
        parts = [self.tr(p) for p in node.args.get("partition_by") or []]
        order = node.args.get("order")
        order_exprs: list[ir.Expr] = []
        desc: list[bool] = []
        nulls_last = False  # Spark: ASC → NULLS FIRST, DESC → NULLS LAST (first key decides)
        if order is not None:
            for k, o in enumerate(order.expressions):
                order_exprs.append(self.tr(o.this))
                desc.append(bool(o.args.get("desc")))
                if k == 0:
                    nf = o.args.get("nulls_first")
                    nulls_last = (not nf) if nf is not None else desc[0]
        spec = node.args.get("spec")
        fn = node.this
        fname = type(fn).__name__

        if len(set(desc)) > 1:
            # Polars windows take one direction: order DESC keys by their descending dense rank,
            # a monotone transform valid for any comparable dtype (unsigned counts, strings, …)
            order_exprs = [
                e.rank("dense", descending=True) if d else e
                for e, d in zip(order_exprs, desc, strict=True)
            ]
            desc = [False] * len(desc)

        def over(e: ir.Expr, *, ordered: bool = True) -> ir.Expr:
            if not parts and not (ordered and order_exprs):
                return e
            return e.over(
                *parts,
                order_by=order_exprs if (ordered and order_exprs) else None,
                descending=desc[0] if (ordered and desc) else False,
                nulls_last=nulls_last if (ordered and order_exprs) else False,
            )

        if fname == "RowNumber":
            return over(ir.FunctionCall("row_number", ()))
        if fname in ("Rank", "DenseRank"):
            if len(order_exprs) != 1:
                raise PlanningError(f"{fname.upper()}() needs exactly one ORDER BY key")
            method = "min" if fname == "Rank" else "dense"
            ranked = order_exprs[0].rank(method, descending=desc[0])
            return (ranked.over(*parts) if parts else ranked).cast(pl.Int64)
        if fname in ("Lag", "Lead"):
            offset = node.this.args.get("offset")
            n = int(literal_value(offset)) if offset is not None else 1
            value = self.tr(fn.this).shift(n if fname == "Lag" else -n)
            default = fn.args.get("default")
            if default is not None:
                value = value.fill_null(self.tr(default))
            return over(value)
        if fname == "FirstValue":
            return over(ir.AggExpr("first", self.tr(fn.this)))
        if fname == "LastValue":
            if order_exprs and spec is None:  # default frame ends at the current row
                return self.tr(fn.this)
            return over(ir.AggExpr("last", self.tr(fn.this)), ordered=False)
        if is_aggregate(fn):
            agg = self._aggregate(fn, register=False)
            if not order_exprs:
                return over(agg, ordered=False)
            framed = self._framed(fn, agg, spec)
            kind = str(spec.args.get("kind") or "").upper() if spec is not None else "RANGE"
            if kind == "ROWS":
                return over(framed)
            if spec is not None and str(spec.args.get("start") or "").upper() != "UNBOUNDED":
                raise PlanningError("RANGE frames with offsets are not supported; use ROWS")
            return self._range_window(agg, parts, order_exprs, desc[0], nulls_last)
        raise PlanningError(f"unsupported window function: {fn.sql(dialect='spark')}")

    def _range_window(
        self,
        agg: ir.Expr,
        parts: list[ir.Expr],
        keys: list[ir.Expr],
        descending: bool,
        nulls_last: bool,
    ) -> ir.Expr:
        """``agg OVER (… ORDER BY keys)`` with Spark's default frame ``RANGE BETWEEN UNBOUNDED
        PRECEDING AND CURRENT ROW``: peers (rows with equal keys) share one value.

        Polars evaluates nested windows per outer group, so the work is hoisted into helper
        columns computed in separate steps (:attr:`prelude`):

        1. per peer group: the aggregate ``g``, and a marker on one representative row;
        2. a running total of ``g`` over the representatives, in key order;
        3. (the returned expression) the representative's running value, for every peer.
        """
        if isinstance(agg, ir.Cast):  # COUNT → BIGINT wrapper
            inner = self._range_window(agg.operand, parts, keys, descending, nulls_last)
            return inner.cast(agg.dtype)
        if not isinstance(agg, ir.AggExpr) or agg.func not in (
            "sum", "count", "len", "min", "max", "mean"
        ):  # fmt: skip
            raise PlanningError(f"unsupported ordered window aggregate {agg!r}")
        operand = _per_row(agg.operand) if agg.operand is not None else None
        n = next(_HELPER_IDS)
        rep_col = f"__w{n}_rep"
        peers = [*parts, *keys]
        stage1: dict[str, ir.Expr] = {rep_col: ir.FunctionCall("row_number", ()).over(*peers) == 1}
        stage2: dict[str, ir.Expr] = {}
        is_rep = ir.col(rep_col)

        def running(func: str, operand: ir.Expr | None, tag: str) -> ir.Expr:
            g_col, run_col = f"__w{n}_{tag}g", f"__w{n}_{tag}run"
            stage1[g_col] = ir.AggExpr(func, operand).over(*peers)
            g = ir.col(g_col)
            if func in ("min", "max"):
                contrib = ir.when(is_rep).then(g).otherwise(ir.lit(None))
                cum = (contrib.cum_min() if func == "min" else contrib.cum_max()).forward_fill()
            else:
                cum = ir.when(is_rep).then(g).otherwise(ir.lit(0)).cum_sum()
            stage2[run_col] = cum.over(
                *parts, order_by=keys, descending=descending, nulls_last=nulls_last
            )
            return ir.AggExpr("max", ir.when(is_rep).then(ir.col(run_col))).over(*peers)

        if agg.func in ("sum", "mean"):  # NULL until the frame holds a non-NULL value
            c = running("count", operand, "c")
            total = running("sum", operand, "s")
            value = total / c if agg.func == "mean" else total
            out = ir.when(c > 0).then(value).otherwise(ir.lit(None))
        else:
            out = running(agg.func, operand, "")
        self.prelude += [stage1, stage2]
        return out

    def _framed(self, fn: exp.Expression, agg: ir.Expr, spec: exp.Expression | None) -> ir.Expr:
        """Ordered window aggregate → cumulative or rolling expression (ROWS frames)."""
        if isinstance(agg, ir.Cast):  # COUNT → BIGINT wrapper
            return self._framed(fn, agg.operand, spec).cast(agg.dtype)
        fname = type(fn).__name__
        if not isinstance(agg, ir.AggExpr) or agg.operand is None:
            if isinstance(agg, ir.AggExpr) and agg.func == "len":
                return ir.FunctionCall("row_number", ())
            raise PlanningError(f"unsupported ordered window aggregate {fname}")
        x = _per_row(agg.operand)
        start = spec.args.get("start") if spec is not None else "UNBOUNDED"
        end = spec.args.get("end") if spec is not None else "CURRENT ROW"
        start_s = (
            start if isinstance(start, str) else start.sql() if start is not None else "UNBOUNDED"
        )
        end_s = end if isinstance(end, str) else end.sql() if end is not None else "CURRENT ROW"
        if str(end_s).upper() != "CURRENT ROW":
            raise PlanningError("window frames must end at CURRENT ROW")
        if str(start_s).upper() == "UNBOUNDED":
            # Polars leaves NULL rows NULL; Spark carries the running value past them
            if agg.func == "count":
                return x.cum_count()
            cum = {"sum": x.cum_sum, "min": x.cum_min, "max": x.cum_max}
            if agg.func in cum:
                return cum[agg.func]().forward_fill()
            if agg.func == "mean":
                return x.cum_sum().forward_fill() / x.cum_count()
            raise PlanningError(f"unsupported cumulative window aggregate {agg.func}")
        assert isinstance(start, exp.Expression)
        if spec is not None and str(spec.args.get("kind") or "").upper() == "RANGE":
            raise PlanningError("RANGE frames with offsets are not supported; use ROWS")
        n = int(literal_value(start)) + 1  # n PRECEDING .. CURRENT ROW
        rolling = {
            "sum": x.rolling_sum,
            "mean": x.rolling_mean,
            "min": x.rolling_min,
            "max": x.rolling_max,
        }
        if agg.func not in rolling:
            raise PlanningError(f"unsupported rolling window aggregate {agg.func}")
        return rolling[agg.func](n, min_samples=1)

    # ------------------------------------------------------------------ aggregates
    def _Filter(self, node: exp.Filter) -> ir.Expr:
        return self._aggregate(node)

    def _aggregate(self, node: exp.Expression, *, register: bool = True) -> ir.Expr:
        cond: ir.Expr | None = None
        if isinstance(node, exp.Filter):
            cond = self.tr(node.expression.this)
            node = node.this
        agg = self._build_aggregate(node, cond)
        if not register:
            return agg
        if self.agg is None:
            raise PlanningError(
                f"aggregate {node.sql(dialect='spark')} is not allowed here "
                "(use it in a SELECT list, HAVING or ORDER BY)"
            )
        return self.agg.register(agg)

    def _build_aggregate(self, node: exp.Expression, cond: ir.Expr | None) -> ir.Expr:
        def arg(e: exp.Expression) -> ir.Expr:
            v = self.tr(e)
            return ir.when(cond).then(v).otherwise(ir.lit(None)) if cond is not None else v

        name = type(node).__name__
        if isinstance(node, exp.Anonymous):
            name = str(node.this).lower()
        this: Any = node.this if hasattr(node, "this") else None
        match name:
            case "Count":
                if this is None or isinstance(this, exp.Star):
                    return (
                        ir.AggExpr("len")
                        if cond is None
                        else ir.AggExpr("sum", cond.fill_null(False).cast(pl.Int64))
                    ).cast(pl.Int64)
                if isinstance(this, exp.Distinct):
                    if len(this.expressions) != 1:
                        raise PlanningError("COUNT(DISTINCT …) supports one expression")
                    return _count_distinct(arg(this.expressions[0]))
                return ir.AggExpr("count", arg(this)).cast(pl.Int64)
            case "Sum":
                return ir.AggExpr("sum", arg(this))
            case "Avg":
                return ir.AggExpr("mean", arg(this))
            case "Min" | "Max":
                return ir.AggExpr(name.lower(), arg(this))
            case "Stddev" | "StddevSamp":
                return arg(this).std()
            case "StddevPop":
                return arg(this).std(0)
            case "Variance" | "VarianceSamp":
                return arg(this).var()
            case "VariancePop":
                return arg(this).var(0)
            case "Median":
                return ir.AggExpr("median", arg(this))
            case (
                "ApproxQuantile"
                | "PercentileCont"
                | "PercentileDisc"
                | "percentile_approx"
                | "approx_percentile"
            ):
                q = (
                    node.args.get("quantile")
                    if not isinstance(node, exp.Anonymous)
                    else node.expressions[1]
                )
                if q is None and node.expressions:
                    q = node.expressions[0]
                if q is None:
                    raise PlanningError(f"percentile needs a fraction: {node.sql(dialect='spark')}")
                return arg(
                    this if not isinstance(node, exp.Anonymous) else node.expressions[0]
                ).quantile(float(literal_value(q)), "linear")
            case "First" | "AnyValue":
                return ir.AggExpr("first", arg(this))
            case "Last":
                return ir.AggExpr("last", arg(this))
            case "LogicalAnd" | "bool_and" | "every":
                return ir.AggExpr("all", arg(this if this is not None else node.expressions[0]))
            case "LogicalOr" | "bool_or" | "some":
                return ir.AggExpr("any", arg(this if this is not None else node.expressions[0]))
            case "CountIf" | "count_if":
                c = self.tr(this if this is not None else node.expressions[0])
                if cond is not None:
                    c = c & cond
                return ir.AggExpr("sum", c.fill_null(False).cast(pl.Int64))
            case "ApproxDistinct":
                return _count_distinct(arg(this))
        raise PlanningError(f"unsupported aggregate {node.sql(dialect='spark')}")

    # ------------------------------------------------------------------ functions
    def _function(self, node: exp.Func) -> ir.Expr:
        name = type(node).__name__
        a = self.tr

        def args() -> list[ir.Expr]:
            return [a(e) for e in [node.this, *node.expressions] if e is not None]

        match name:
            case "Lower":
                return a(node.this).str.to_lowercase()
            case "Upper":
                return a(node.this).str.to_uppercase()
            case "Length":
                return a(node.this).str.len_chars()
            case "Trim":  # TRIM([BOTH|LEADING|TRAILING] [chars FROM] s); Spark trims spaces
                chars = node.args.get("expression")
                c = str(literal_value(chars)) if chars is not None else " "
                where = str(node.args.get("position") or "BOTH").upper()
                x = a(node.this)
                if where == "LEADING":
                    return x.str.strip_chars_start(c)
                if where == "TRAILING":
                    return x.str.strip_chars_end(c)
                return x.str.strip_chars(c)
            case "Substring":  # 1-based; 0 acts as 1; negative counts from the end
                start = node.args.get("start")
                length = node.args.get("length")
                pos = int(literal_value(start)) if start is not None else 1
                ln = int(literal_value(length)) if length is not None else None
                if ln is not None and ln <= 0:
                    return ir.when(a(node.this).is_null()).then(ir.lit(None)).otherwise(ir.lit(""))
                return a(node.this).str.slice(pos - 1 if pos > 0 else pos, ln)
            case "Concat" | "SafeConcat" | "DPipe":
                parts = (
                    [a(e) for e in node.expressions]
                    if node.expressions
                    else [a(node.this), a(node.expression)]
                )
                return ir.FunctionCall("concat_str", tuple(parts), (("separator", ""),))
            case "ConcatWs":
                sep, *rest = node.expressions
                return ir.FunctionCall(
                    "concat_str",
                    tuple(a(e) for e in rest),
                    (("separator", str(literal_value(sep))),),
                )
            case "Abs":
                return a(node.this).abs()
            case "Round":
                d = node.args.get("decimals")
                digits = int(literal_value(d)) if d is not None else 0
                return a(node.this).round(digits, "half_away_from_zero")  # Spark HALF_UP
            case "Floor":
                return a(node.this).floor()
            case "Ceil":
                return a(node.this).ceil()
            case "Sqrt":
                return a(node.this).sqrt()
            case "Exp":
                return a(node.this).exp()
            case "Ln":
                return a(node.this).log()
            case "Log":
                if node.expression is not None:  # LOG(base, x)
                    return a(node.expression).log(float(literal_value(node.this)))
                return a(node.this).log()
            case "Log10":
                return a(node.this).log10()
            case "Pow":
                return a(node.this).pow(a(node.expression))
            case "Sign":
                return a(node.this).sign()
            case "Greatest":
                return ir.FunctionCall("max_horizontal", tuple(args()))
            case "Least":
                return ir.FunctionCall("min_horizontal", tuple(args()))
            case "Year":
                return a(node.this).dt.year()
            case "Quarter":
                return a(node.this).dt.quarter()
            case "Month":
                return a(node.this).dt.month()
            case "Day" | "DayOfMonth":
                return a(node.this).dt.day()
            case "Hour":
                return a(node.this).dt.hour()
            case "Minute":
                return a(node.this).dt.minute()
            case "Second":
                return a(node.this).dt.second()
            case "DayOfWeek":  # Spark: Sunday = 1 … Saturday = 7
                return (a(node.this).dt.weekday() % 7 + 1).cast(pl.Int32)
            case "DayOfYear":
                return a(node.this).dt.ordinal_day()
            case "WeekOfYear":
                return a(node.this).dt.week()
            case "TimestampTrunc" | "DateTrunc":
                unit = node.args.get("unit")
                key = (
                    (unit.name if isinstance(unit, exp.Expression) else str(unit))
                    .upper()
                    .strip("'")
                )
                if key not in _TRUNC_UNITS:
                    raise PlanningError(f"unsupported DATE_TRUNC unit {key}")
                return a(node.this).dt.truncate(_TRUNC_UNITS[key])
            case "TsOrDsToDate" | "Date" | "ToDate" | "StrToDate":
                fmt = node.args.get("format")
                if fmt is not None:
                    return a(node.this).str.to_date(_java_to_strftime(str(literal_value(fmt))))
                return a(node.this).cast(pl.Date, strict=False)
            case "DateDiff":
                end, start = a(node.this), a(node.expression)
                return ir.FunctionCall(
                    "dt.total_days", (end.cast(pl.Date) - start.cast(pl.Date),)
                ).cast(pl.Int32)
            case "DateAdd" | "TsOrDsAdd":
                n = int(literal_value(node.expression))
                return a(node.this).dt.offset_by(f"{n}d")
            case "DateSub":
                n = int(literal_value(node.expression))
                return a(node.this).dt.offset_by(f"{-n}d")
            case "CurrentDate":
                return ir.lit(dt.date.today())
            case "CurrentTimestamp":
                return ir.lit(dt.datetime.now(dt.UTC).replace(tzinfo=None))
            case "Anonymous":
                return self._anonymous(node)
        raise PlanningError(f"unsupported SQL function: {node.sql(dialect='spark')}")

    def _anonymous(self, node: exp.Func) -> ir.Expr:
        name = str(node.this).lower()
        args = [self.tr(e) for e in node.expressions]
        match name, len(args):
            case ("trim", 1):
                return args[0].str.strip_chars(" ")
            case ("ltrim", 1):
                return args[0].str.strip_chars_start(" ")
            case ("rtrim", 1):
                return args[0].str.strip_chars_end(" ")
            case ("nvl" | "ifnull", 2):
                return ir.FunctionCall("coalesce", tuple(args))
            case ("startswith", 2):
                return args[0].str.starts_with(str(literal_value(node.expressions[1])))
            case ("endswith", 2):
                return args[0].str.ends_with(str(literal_value(node.expressions[1])))
            case ("dayofweek", 1):
                return (args[0].dt.weekday() % 7 + 1).cast(pl.Int32)
        raise PlanningError(f"unsupported SQL function: {node.sql(dialect='spark')}")


def _per_row(x: ir.Expr) -> ir.Expr:
    """Broadcast a literal (``SUM(1)``) to one value per row, so window ops see every row."""
    if isinstance(x, ir.Literal):
        return ir.when(ir.FunctionCall("row_number", ()) > 0).then(x).otherwise(ir.lit(None))
    return x


def _count_distinct(x: ir.Expr) -> ir.Expr:
    """Distinct non-NULL values as BIGINT."""
    n = ir.AggExpr("n_unique", x).cast(pl.Int64)
    return n - (ir.AggExpr("null_count", x) > 0).cast(pl.Int64)


def _java_to_strftime(fmt: str) -> str:
    for java, py in (
        ("yyyy", "%Y"),
        ("MM", "%m"),
        ("dd", "%d"),
        ("HH", "%H"),
        ("mm", "%M"),
        ("ss", "%S"),
    ):
        fmt = fmt.replace(java, py)
    return fmt


def _nonzero(divisor: ir.Expr, value: ir.Expr) -> ir.Expr:
    """Spark (non-ANSI): division by zero yields NULL."""
    return ir.when(divisor != 0).then(value).otherwise(ir.lit(None))


def _remainder(a: ir.Expr, b: ir.Expr) -> ir.Expr:
    """Truncated remainder (sign of the dividend), as Spark/Java ``%``; Polars' ``%`` floors."""
    r = a % b
    return ir.when((r != 0) & ((a < 0) != (b < 0))).then(r - b).otherwise(r)


def _int_div(a: ir.Expr, b: ir.Expr) -> ir.Expr:
    """``a DIV b``: quotient truncated toward zero as BIGINT (Polars' ``//`` floors)."""
    a, b = a.cast(pl.Int64, strict=False), b.cast(pl.Int64, strict=False)
    q = a // b
    return ir.when(((a % b) != 0) & ((a < 0) != (b < 0))).then(q + 1).otherwise(q)


_BINARY: dict[str, Callable[[ir.Expr, ir.Expr], ir.Expr]] = {
    "Add": lambda a, b: a + b,
    "Sub": lambda a, b: a - b,
    "Mul": lambda a, b: a * b,
    "Div": lambda a, b: _nonzero(b, a / b),
    "IntDiv": lambda a, b: _nonzero(b, _int_div(a, b)),
    "Mod": lambda a, b: _nonzero(b, _remainder(a, b)),
    "EQ": lambda a, b: a == b,
    "NEQ": lambda a, b: a != b,
    "GT": lambda a, b: a > b,
    "GTE": lambda a, b: a >= b,
    "LT": lambda a, b: a < b,
    "LTE": lambda a, b: a <= b,
    "And": lambda a, b: a & b,
    "Or": lambda a, b: a | b,
}
