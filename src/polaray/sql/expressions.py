"""sqlglot expression trees → polaray expression IR (Spark SQL semantics).

Aggregate functions are routed through an :class:`AggContext` while translating a grouped
``SELECT``/``HAVING``/``ORDER BY``: each distinct aggregate becomes a hidden column of the
``group_by().agg()`` step and is replaced by a column reference.
"""

from __future__ import annotations

import datetime as dt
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


def like_to_expr(subject: ir.Expr, pattern: str) -> ir.Expr:
    """SQL LIKE → prefix/suffix/contains fast paths, else an anchored regex."""
    if "_" not in pattern:
        core = pattern.strip("%")
        if "%" not in core:
            starts, ends = pattern.startswith("%"), pattern.endswith("%")
            if starts and ends:
                return subject.str.contains(core)
            if ends:
                return subject.str.starts_with(core)
            if starts:
                return subject.str.ends_with(core)
            return subject == core
    regex = "".join(".*" if ch == "%" else "." if ch == "_" else re.escape(ch) for ch in pattern)
    return subject.str.contains(f"^{regex}$", literal=False)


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
ScalarSubquery = Callable[[exp.Expression], ir.Expr]


class ExprTranslator:
    def __init__(
        self,
        scope: Scope,
        *,
        agg: AggContext | None = None,
        scalar_subquery: ScalarSubquery | None = None,
        aliases: dict[str, ir.Expr] | None = None,
    ) -> None:
        self.scope = scope
        self.agg = agg
        self.scalar_subquery = scalar_subquery
        self.aliases = aliases or {}  # select-list aliases usable in ORDER BY / GROUP BY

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
        if table is None and name in self.aliases and not self.scope.can_resolve(None, name):
            return self.aliases[name]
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
        if node.args.get("query") is not None:
            raise PlanningError("IN (subquery) is only supported as a top-level WHERE condition")
        subject = self.tr(node.this)
        items = node.expressions
        try:
            return subject.is_in([literal_value(i) for i in items])
        except PlanningError:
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
        if order is not None:
            for o in order.expressions:
                order_exprs.append(self.tr(o.this))
                desc.append(bool(o.args.get("desc")))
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
            )

        if fname == "RowNumber":
            return over(ir.FunctionCall("row_number", ()))
        if fname in ("Rank", "DenseRank"):
            if len(order_exprs) != 1:
                raise PlanningError(f"{fname.upper()}() needs exactly one ORDER BY key")
            method = "min" if fname == "Rank" else "dense"
            ranked = order_exprs[0].rank(method, descending=desc[0])
            return ranked.over(*parts) if parts else ranked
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
            if order_exprs:
                return over(self._framed(fn, agg, spec))
            return over(agg, ordered=False)
        raise PlanningError(f"unsupported window function: {fn.sql(dialect='spark')}")

    def _framed(self, fn: exp.Expression, agg: ir.Expr, spec: exp.Expression | None) -> ir.Expr:
        """Ordered window aggregate → cumulative or rolling expression (ROWS frames)."""
        fname = type(fn).__name__
        if not isinstance(agg, ir.AggExpr) or agg.operand is None:
            if isinstance(agg, ir.AggExpr) and agg.func == "len":
                return ir.FunctionCall("row_number", ())
            raise PlanningError(f"unsupported ordered window aggregate {fname}")
        x = agg.operand
        start = spec.args.get("start") if spec is not None else "UNBOUNDED"
        end = spec.args.get("end") if spec is not None else "CURRENT ROW"
        start_s = (
            start if isinstance(start, str) else start.sql() if start is not None else "UNBOUNDED"
        )
        end_s = end if isinstance(end, str) else end.sql() if end is not None else "CURRENT ROW"
        if str(end_s).upper() != "CURRENT ROW":
            raise PlanningError("window frames must end at CURRENT ROW")
        if str(start_s).upper() == "UNBOUNDED":
            cum = {"sum": x.cum_sum, "count": x.cum_count, "min": x.cum_min, "max": x.cum_max}
            if agg.func in cum:
                return cum[agg.func]()
            if agg.func == "mean":
                return x.cum_sum() / x.cum_count()
            raise PlanningError(f"unsupported cumulative window aggregate {agg.func}")
        assert isinstance(start, exp.Expression)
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
                        else ir.AggExpr("sum", cond.cast(pl.UInt32))
                    )
                if isinstance(this, exp.Distinct):
                    x = arg(this.expressions[0])
                    return ir.AggExpr("n_unique", x) - (ir.AggExpr("null_count", x) > 0).cast(
                        pl.UInt32
                    )
                return ir.AggExpr("count", arg(this))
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
                return ir.AggExpr("sum", c.fill_null(False).cast(pl.UInt32))
            case "ApproxDistinct":
                x = arg(this)
                return ir.AggExpr("n_unique", x) - (ir.AggExpr("null_count", x) > 0).cast(pl.UInt32)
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
            case "Trim":
                return a(node.this).str.strip_chars()
            case "Substring":
                start = node.args.get("start")
                length = node.args.get("length")
                pos = int(literal_value(start)) if start is not None else 1
                ln = int(literal_value(length)) if length is not None else None
                return a(node.this).str.slice(max(pos - 1, 0), ln)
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
                return a(node.this).round(int(literal_value(d)) if d is not None else 0)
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
            case ("ltrim" | "rtrim" | "trim", 1):
                return args[0].str.strip_chars()
            case ("nvl" | "ifnull", 2):
                return ir.FunctionCall("coalesce", tuple(args))
            case ("startswith", 2):
                return args[0].str.starts_with(str(literal_value(node.expressions[1])))
            case ("endswith", 2):
                return args[0].str.ends_with(str(literal_value(node.expressions[1])))
            case ("dayofweek", 1):
                return (args[0].dt.weekday() % 7 + 1).cast(pl.Int32)
        raise PlanningError(f"unsupported SQL function: {node.sql(dialect='spark')}")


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


_BINARY: dict[str, Callable[[ir.Expr, ir.Expr], ir.Expr]] = {
    "Add": lambda a, b: a + b,
    "Sub": lambda a, b: a - b,
    "Mul": lambda a, b: a * b,
    "Div": lambda a, b: a / b,
    "IntDiv": lambda a, b: a // b,
    "Mod": lambda a, b: a % b,
    "EQ": lambda a, b: a == b,
    "NEQ": lambda a, b: a != b,
    "GT": lambda a, b: a > b,
    "GTE": lambda a, b: a >= b,
    "LT": lambda a, b: a < b,
    "LTE": lambda a, b: a <= b,
    "And": lambda a, b: a & b,
    "Or": lambda a, b: a | b,
}
