"""polaray expression IR.

Expressions are immutable trees built with Polars-like syntax::

    (col("fare") > 10) & col("zone").is_in(["JFK", "LGA"]) & ~col("tip").is_null()

Why an own IR instead of ``pl.Expr``: the planner must *inspect* expressions — push predicates
into Iceberg / Parquet statistics, compute referenced columns for projection pruning, and
serialize plans to Ray workers stably. Every node compiles to a ``pl.Expr`` via
:meth:`Expr.to_polars` for execution.

Notes
-----
* ``==`` / ``<`` … build expressions (like Polars), so ``Expr`` objects are unhashable and must
  not be used as dict keys or in ``if``; use :meth:`Expr.equals` / :meth:`Expr.key` instead.
* Phase 1 covers predicates (comparisons, boolean logic, null/NaN/IN/string-prefix tests),
  arithmetic, casts and aliases. Aggregations, functions and windows are added in Phase 2.
"""

from __future__ import annotations

import builtins
import datetime as dt
import difflib
import math
import operator
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import Field, dataclass, fields, replace
from decimal import Decimal
from typing import Any, cast
from typing import Literal as TypingLiteral

import polars as pl

from polaray.plan.functions import get_function

LiteralValue = None | bool | int | float | str | bytes | Decimal | dt.date | dt.datetime | dt.time

COMPARISON_OPS: frozenset[str] = frozenset({"eq", "neq", "lt", "lt_eq", "gt", "gt_eq"})
LOGICAL_OPS: frozenset[str] = frozenset({"and", "or"})
ARITHMETIC_OPS: frozenset[str] = frozenset({"add", "sub", "mul", "truediv", "floordiv", "mod"})
BINARY_OPS = COMPARISON_OPS | LOGICAL_OPS | ARITHMETIC_OPS

#: comparison with operands swapped:  ``lit op col``  ==  ``col FLIP[op] lit``
FLIP_COMPARISON: dict[str, str] = {
    "eq": "eq",
    "neq": "neq",
    "lt": "gt",
    "lt_eq": "gt_eq",
    "gt": "lt",
    "gt_eq": "lt_eq",
}

_SQL_SYMBOL = {
    "eq": "=",
    "neq": "!=",
    "lt": "<",
    "lt_eq": "<=",
    "gt": ">",
    "gt_eq": ">=",
    "and": "AND",
    "or": "OR",
    "add": "+",
    "sub": "-",
    "mul": "*",
    "truediv": "/",
    "floordiv": "//",
    "mod": "%",
}

_POLARS_BINARY: dict[str, Callable[[pl.Expr, pl.Expr], pl.Expr]] = {
    "eq": operator.eq,
    "neq": operator.ne,
    "lt": operator.lt,
    "lt_eq": operator.le,
    "gt": operator.gt,
    "gt_eq": operator.ge,
    "and": operator.and_,
    "or": operator.or_,
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "truediv": operator.truediv,
    "floordiv": operator.floordiv,
    "mod": operator.mod,
}

UnaryPredicateOp = TypingLiteral["is_null", "is_not_null", "is_nan", "is_not_nan"]
StringPredicateOp = TypingLiteral["starts_with", "ends_with", "contains"]


class ColumnNotFoundError(KeyError):
    """An expression references a column that is not in the input schema."""

    def __init__(self, name: builtins.str, available: Iterable[str]) -> None:
        avail = list(available)
        hint = difflib.get_close_matches(name, avail, n=3)
        msg = f"column {name!r} not found"
        if hint:
            msg += f"; did you mean {', '.join(map(repr, hint))}?"
        super().__init__(msg)
        self.name = name
        self.available = avail

    def __str__(self) -> builtins.str:
        return str(self.args[0])


# =========================================================================== base class
class Expr:
    """Base class of all expression nodes."""

    __slots__ = ()

    # ----------------------------------------------------------------- tree protocol
    def children(self) -> tuple[Expr, ...]:
        """Child expressions: ``Expr`` fields and tuples of ``Expr``, in field order."""
        out: list[Expr] = []
        for f in _fields(self):
            v = getattr(self, f.name)
            if isinstance(v, Expr):
                out.append(v)
            elif _is_expr_tuple(v):
                out.extend(v)
        return tuple(out)

    def with_children(self, children: Sequence[Expr]) -> Expr:
        """Rebuild this node with new child expressions (same order as :meth:`children`)."""
        it = iter(children)
        updates: dict[builtins.str, Any] = {}
        for f in _fields(self):
            v = getattr(self, f.name)
            if isinstance(v, Expr):
                updates[f.name] = next(it)
            elif _is_expr_tuple(v):
                updates[f.name] = tuple(next(it) for _ in v)
        return replace(cast(Any, self), **updates)

    def walk(self) -> Iterator[Expr]:
        """Pre-order traversal."""
        yield self
        for c in self.children():
            yield from c.walk()

    def transform(self, fn: Callable[[Expr], Expr]) -> Expr:
        """Bottom-up rewrite: ``fn`` is applied to every node after its children."""
        kids = self.children()
        node = self.with_children([k.transform(fn) for k in kids]) if kids else self
        return fn(node)

    def columns(self) -> set[builtins.str]:
        """Names of all columns referenced by this expression."""
        return {n.name for n in self.walk() if isinstance(n, Column)}

    def key(self) -> tuple[Any, ...]:
        """Structural identity (hashable)."""
        parts: list[Any] = [type(self).__name__]
        for f in _fields(self):
            v = getattr(self, f.name)
            parts.append(v.key() if isinstance(v, Expr) else _hashable(v))
        return tuple(parts)

    def equals(self, other: object) -> bool:
        return isinstance(other, Expr) and self.key() == other.key()

    @property
    def output_name(self) -> builtins.str:
        """Name of the column this expression produces (Polars' own naming rules)."""
        try:
            name = self.to_polars().meta.output_name(raise_if_undetermined=False)
        except Exception:
            name = None
        if name:
            return name
        for n in self.walk():
            if isinstance(n, (Alias, Column)):
                return n.name
        return "literal"

    # ----------------------------------------------------------------- compile
    def to_polars(self) -> pl.Expr:
        raise NotImplementedError

    def to_sql(self) -> builtins.str:
        raise NotImplementedError

    def __repr__(self) -> builtins.str:
        return self.to_sql()

    def __bool__(self) -> bool:
        raise TypeError(
            "the truth value of an Expr is ambiguous; combine predicates with & | ~ "
            "and compare structure with .equals()"
        )

    # ----------------------------------------------------------------- operators
    def __eq__(self, other: object) -> Expr:  # ty: ignore[incompatible-method-override]
        return BinaryOp("eq", self, _to_expr(other))

    def __ne__(self, other: object) -> Expr:  # ty: ignore[incompatible-method-override]
        return BinaryOp("neq", self, _to_expr(other))

    def __lt__(self, other: Any) -> Expr:
        return BinaryOp("lt", self, _to_expr(other))

    def __le__(self, other: Any) -> Expr:
        return BinaryOp("lt_eq", self, _to_expr(other))

    def __gt__(self, other: Any) -> Expr:
        return BinaryOp("gt", self, _to_expr(other))

    def __ge__(self, other: Any) -> Expr:
        return BinaryOp("gt_eq", self, _to_expr(other))

    def __and__(self, other: Any) -> Expr:
        return BinaryOp("and", self, _to_expr(other))

    def __rand__(self, other: Any) -> Expr:
        return BinaryOp("and", _to_expr(other), self)

    def __or__(self, other: Any) -> Expr:
        return BinaryOp("or", self, _to_expr(other))

    def __ror__(self, other: Any) -> Expr:
        return BinaryOp("or", _to_expr(other), self)

    def __invert__(self) -> Expr:
        return Not(self)

    def __add__(self, other: Any) -> Expr:
        return BinaryOp("add", self, _to_expr(other))

    def __radd__(self, other: Any) -> Expr:
        return BinaryOp("add", _to_expr(other), self)

    def __sub__(self, other: Any) -> Expr:
        return BinaryOp("sub", self, _to_expr(other))

    def __rsub__(self, other: Any) -> Expr:
        return BinaryOp("sub", _to_expr(other), self)

    def __mul__(self, other: Any) -> Expr:
        return BinaryOp("mul", self, _to_expr(other))

    def __rmul__(self, other: Any) -> Expr:
        return BinaryOp("mul", _to_expr(other), self)

    def __truediv__(self, other: Any) -> Expr:
        return BinaryOp("truediv", self, _to_expr(other))

    def __rtruediv__(self, other: Any) -> Expr:
        return BinaryOp("truediv", _to_expr(other), self)

    def __floordiv__(self, other: Any) -> Expr:
        return BinaryOp("floordiv", self, _to_expr(other))

    def __rfloordiv__(self, other: Any) -> Expr:
        return BinaryOp("floordiv", _to_expr(other), self)

    def __mod__(self, other: Any) -> Expr:
        return BinaryOp("mod", self, _to_expr(other))

    def __rmod__(self, other: Any) -> Expr:
        return BinaryOp("mod", _to_expr(other), self)

    def __neg__(self) -> Expr:
        return Negate(self)

    __hash__ = None  # type: ignore[assignment]

    # ----------------------------------------------------------------- methods
    def is_null(self) -> Expr:
        return UnaryPredicate("is_null", self)

    def is_not_null(self) -> Expr:
        return UnaryPredicate("is_not_null", self)

    def is_nan(self) -> Expr:
        return UnaryPredicate("is_nan", self)

    def is_not_nan(self) -> Expr:
        return UnaryPredicate("is_not_nan", self)

    def is_in(self, values: Iterable[LiteralValue]) -> Expr:
        if isinstance(values, (str, bytes)):
            raise TypeError("is_in expects a collection of values, not a single string")
        return IsIn(self, tuple(values))

    def is_between(
        self,
        lower: Any,
        upper: Any,
        closed: TypingLiteral["both", "left", "right", "none"] = "both",
    ) -> Expr:
        lo = (self >= lower) if closed in ("both", "left") else (self > lower)
        hi = (self <= upper) if closed in ("both", "right") else (self < upper)
        return lo & hi

    def alias(self, name: builtins.str) -> Expr:
        return Alias(self, name)

    def cast(self, dtype: pl.DataType | type[pl.DataType], *, strict: bool = True) -> Expr:
        return Cast(self, _dtype_instance(dtype), strict)

    # ----------------------------------------------------------------- aggregations
    def sum(self) -> Expr:
        return AggExpr("sum", self)

    def mean(self) -> Expr:
        return AggExpr("mean", self)

    def min(self) -> Expr:
        return AggExpr("min", self)

    def max(self) -> Expr:
        return AggExpr("max", self)

    def count(self) -> Expr:
        """Number of non-null values."""
        return AggExpr("count", self)

    def null_count(self) -> Expr:
        return AggExpr("null_count", self)

    def n_unique(self) -> Expr:
        return AggExpr("n_unique", self)

    def first(self) -> Expr:
        return AggExpr("first", self)

    def last(self) -> Expr:
        return AggExpr("last", self)

    def median(self) -> Expr:
        return AggExpr("median", self)

    def std(self, ddof: int = 1) -> Expr:
        return AggExpr("std", self, (("ddof", ddof),))

    def var(self, ddof: int = 1) -> Expr:
        return AggExpr("var", self, (("ddof", ddof),))

    def quantile(
        self,
        quantile: float,
        interpolation: TypingLiteral[
            "nearest", "higher", "lower", "midpoint", "linear"
        ] = "nearest",
    ) -> Expr:
        return AggExpr("quantile", self, (("quantile", quantile), ("interpolation", interpolation)))

    def any(self) -> Expr:
        return AggExpr("any", self)

    def all(self) -> Expr:
        return AggExpr("all", self)

    # ----------------------------------------------------------------- scalar functions
    def abs(self) -> Expr:
        return FunctionCall("abs", (self,))

    def round(self, decimals: int = 0, mode: builtins.str | None = None) -> Expr:
        """Round to ``decimals``; ``mode`` as in Polars (default half-to-even;
        ``"half_away_from_zero"`` is SQL/Spark ``ROUND``)."""
        params: tuple[tuple[builtins.str, Any], ...] = (("decimals", decimals),)
        if mode is not None:
            params += (("mode", mode),)
        return FunctionCall("round", (self,), params)

    def floor(self) -> Expr:
        return FunctionCall("floor", (self,))

    def ceil(self) -> Expr:
        return FunctionCall("ceil", (self,))

    def sqrt(self) -> Expr:
        return FunctionCall("sqrt", (self,))

    def exp(self) -> Expr:
        return FunctionCall("exp", (self,))

    def log(self, base: float = math.e) -> Expr:
        return FunctionCall("log", (self,), (("base", base),))

    def log10(self) -> Expr:
        return FunctionCall("log10", (self,))

    def sign(self) -> Expr:
        return FunctionCall("sign", (self,))

    def pow(self, exponent: Any) -> Expr:
        return FunctionCall("pow", (self, _to_expr(exponent)))

    def __pow__(self, exponent: Any) -> Expr:
        return self.pow(exponent)

    def clip(self, lower: LiteralValue = None, upper: LiteralValue = None) -> Expr:
        return FunctionCall("clip", (self,), (("lower", lower), ("upper", upper)))

    def fill_null(self, value: Any) -> Expr:
        return FunctionCall("fill_null", (self, _to_expr(value)))

    def fill_nan(self, value: Any) -> Expr:
        return FunctionCall("fill_nan", (self, _to_expr(value)))

    def forward_fill(self) -> Expr:
        """Replace NULLs with the last non-NULL value before them (row order)."""
        return FunctionCall("forward_fill", (self,))

    # ----------------------------------------------------------------- window / row-dependent
    def over(
        self,
        *partition_by: builtins.str | Expr,
        order_by: builtins.str | Expr | Sequence[builtins.str | Expr] | None = None,
        descending: bool | Sequence[bool] = False,
        nulls_last: bool = False,
    ) -> Expr:
        """Evaluate over windows (``PARTITION BY`` keys, optional ``ORDER BY``)."""
        parts = tuple(_col_or_expr(p) for p in _flatten(partition_by))
        if order_by is None:
            orders: tuple[Expr, ...] = ()
        elif isinstance(order_by, (builtins.str, Expr)):
            orders = (_col_or_expr(order_by),)
        else:
            orders = tuple(_col_or_expr(o) for o in order_by)
        desc = (
            tuple(descending) if isinstance(descending, Sequence) else (descending,) * len(orders)
        )
        if orders and len(desc) != len(orders):
            raise ValueError("descending must match the number of order_by keys")
        if not parts and not orders:
            raise ValueError("over() needs partition_by keys and/or order_by")
        return WindowExpr(self, parts, orders, desc if orders else (), nulls_last)

    def rank(
        self,
        method: TypingLiteral["average", "min", "max", "dense", "ordinal"] = "average",
        *,
        descending: bool = False,
    ) -> Expr:
        return FunctionCall("rank", (self,), (("method", method), ("descending", descending)))

    def shift(self, n: int = 1) -> Expr:
        return FunctionCall("shift", (self,), (("n", n),))

    def diff(self, n: int = 1) -> Expr:
        return FunctionCall("diff", (self,), (("n", n),))

    def pct_change(self, n: int = 1) -> Expr:
        return FunctionCall("pct_change", (self,), (("n", n),))

    def cum_sum(self, *, reverse: bool = False) -> Expr:
        return FunctionCall("cum_sum", (self,), (("reverse", reverse),))

    def cum_count(self, *, reverse: bool = False) -> Expr:
        return FunctionCall("cum_count", (self,), (("reverse", reverse),))

    def cum_min(self, *, reverse: bool = False) -> Expr:
        return FunctionCall("cum_min", (self,), (("reverse", reverse),))

    def cum_max(self, *, reverse: bool = False) -> Expr:
        return FunctionCall("cum_max", (self,), (("reverse", reverse),))

    def cum_prod(self, *, reverse: bool = False) -> Expr:
        return FunctionCall("cum_prod", (self,), (("reverse", reverse),))

    def _rolling(self, fn: builtins.str, window_size: int, min_samples: int | None) -> Expr:
        params: tuple[tuple[builtins.str, Any], ...] = (("window_size", window_size),)
        if min_samples is not None:
            params += (("min_samples", min_samples),)
        return FunctionCall(fn, (self,), params)

    def rolling_sum(self, window_size: int, *, min_samples: int | None = None) -> Expr:
        return self._rolling("rolling_sum", window_size, min_samples)

    def rolling_mean(self, window_size: int, *, min_samples: int | None = None) -> Expr:
        return self._rolling("rolling_mean", window_size, min_samples)

    def rolling_min(self, window_size: int, *, min_samples: int | None = None) -> Expr:
        return self._rolling("rolling_min", window_size, min_samples)

    def rolling_max(self, window_size: int, *, min_samples: int | None = None) -> Expr:
        return self._rolling("rolling_max", window_size, min_samples)

    def rolling_std(self, window_size: int, *, min_samples: int | None = None) -> Expr:
        return self._rolling("rolling_std", window_size, min_samples)

    # ----------------------------------------------------------------- namespaces
    @property
    def str(self) -> StringNamespace:
        return StringNamespace(self)

    @property
    def dt(self) -> DateTimeNamespace:
        return DateTimeNamespace(self)


class StringNamespace:
    """``expr.str.<fn>`` — string functions."""

    __slots__ = ("_expr",)

    def __init__(self, expr: Expr) -> None:
        self._expr = expr

    def _call(self, name: builtins.str, **params: Any) -> Expr:
        return FunctionCall(f"str.{name}", (self._expr,), tuple(params.items()))

    def starts_with(self, prefix: builtins.str) -> Expr:
        return StringPredicate("starts_with", self._expr, prefix)

    def ends_with(self, suffix: builtins.str) -> Expr:
        return StringPredicate("ends_with", self._expr, suffix)

    def contains(self, pattern: builtins.str, *, literal: bool = True) -> Expr:
        """Substring containment (``literal=False`` → regular expression)."""
        if literal:
            return StringPredicate("contains", self._expr, pattern)
        return self._call("contains_regex", pattern=pattern)

    def to_lowercase(self) -> Expr:
        return self._call("to_lowercase")

    def to_uppercase(self) -> Expr:
        return self._call("to_uppercase")

    def len_chars(self) -> Expr:
        return self._call("len_chars")

    def len_bytes(self) -> Expr:
        return self._call("len_bytes")

    def strip_chars(self, characters: builtins.str | None = None) -> Expr:
        return self._call("strip_chars", characters=characters)

    def strip_chars_start(self, characters: builtins.str | None = None) -> Expr:
        return self._call("strip_chars_start", characters=characters)

    def strip_chars_end(self, characters: builtins.str | None = None) -> Expr:
        return self._call("strip_chars_end", characters=characters)

    def slice(self, offset: int, length: int | None = None) -> Expr:
        return self._call("slice", offset=offset, length=length)

    def replace(self, pattern: builtins.str, value: builtins.str, *, literal: bool = False) -> Expr:
        return self._call("replace", pattern=pattern, value=value, literal=literal)

    def replace_all(
        self, pattern: builtins.str, value: builtins.str, *, literal: bool = False
    ) -> Expr:
        return self._call("replace_all", pattern=pattern, value=value, literal=literal)

    def zfill(self, length: int) -> Expr:
        return self._call("zfill", length=length)

    def to_date(self, format: builtins.str | None = None) -> Expr:
        return self._call("to_date", format=format)

    def to_datetime(
        self,
        format: builtins.str | None = None,
        *,
        time_unit: TypingLiteral["ns", "us", "ms"] | None = None,
    ) -> Expr:
        return self._call("to_datetime", format=format, time_unit=time_unit)


class DateTimeNamespace:
    """``expr.dt.<fn>`` — temporal functions."""

    __slots__ = ("_expr",)

    def __init__(self, expr: Expr) -> None:
        self._expr = expr

    def _call(self, name: builtins.str, **params: Any) -> Expr:
        return FunctionCall(f"dt.{name}", (self._expr,), tuple(params.items()))

    def year(self) -> Expr:
        return self._call("year")

    def quarter(self) -> Expr:
        return self._call("quarter")

    def month(self) -> Expr:
        return self._call("month")

    def week(self) -> Expr:
        return self._call("week")

    def day(self) -> Expr:
        return self._call("day")

    def weekday(self) -> Expr:
        """ISO weekday: Monday = 1 … Sunday = 7."""
        return self._call("weekday")

    def ordinal_day(self) -> Expr:
        return self._call("ordinal_day")

    def hour(self) -> Expr:
        return self._call("hour")

    def minute(self) -> Expr:
        return self._call("minute")

    def second(self) -> Expr:
        return self._call("second")

    def date(self) -> Expr:
        return self._call("date")

    def truncate(self, every: builtins.str) -> Expr:
        """Truncate to an interval such as ``"1d"``, ``"1h"``, ``"1mo"``."""
        return self._call("truncate", every=every)

    def month_start(self) -> Expr:
        return self._call("month_start")

    def epoch(self, time_unit: TypingLiteral["ns", "us", "ms", "s", "d"] = "us") -> Expr:
        return self._call("epoch", time_unit=time_unit)

    def to_string(self, format: builtins.str) -> Expr:
        return self._call("to_string", format=format)

    def offset_by(self, by: builtins.str) -> Expr:
        return self._call("offset_by", by=by)


# =========================================================================== nodes
@dataclass(frozen=True, eq=False, repr=False, slots=True)
class Column(Expr):
    name: builtins.str

    def to_polars(self) -> pl.Expr:
        return pl.col(self.name)

    def to_sql(self) -> builtins.str:
        return _quote_ident(self.name)


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class Literal(Expr):
    value: LiteralValue
    dtype: pl.DataType | None = None

    def to_polars(self) -> pl.Expr:
        return (
            pl.lit(self.value, dtype=self.dtype) if self.dtype is not None else pl.lit(self.value)
        )

    def to_sql(self) -> builtins.str:
        return _sql_literal(self.value)


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class BinaryOp(Expr):
    op: builtins.str
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        if self.op not in BINARY_OPS:
            raise ValueError(f"unknown binary operator {self.op!r}")

    def to_polars(self) -> pl.Expr:
        return _POLARS_BINARY[self.op](self.left.to_polars(), self.right.to_polars())

    def to_sql(self) -> builtins.str:
        return f"({self.left.to_sql()} {_SQL_SYMBOL[self.op]} {self.right.to_sql()})"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class Not(Expr):
    operand: Expr

    def to_polars(self) -> pl.Expr:
        return ~self.operand.to_polars()

    def to_sql(self) -> builtins.str:
        return f"(NOT {self.operand.to_sql()})"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class Negate(Expr):
    operand: Expr

    def to_polars(self) -> pl.Expr:
        return -self.operand.to_polars()

    def to_sql(self) -> builtins.str:
        return f"(-{self.operand.to_sql()})"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class UnaryPredicate(Expr):
    op: UnaryPredicateOp
    operand: Expr

    def to_polars(self) -> pl.Expr:
        e = self.operand.to_polars()
        match self.op:
            case "is_null":
                return e.is_null()
            case "is_not_null":
                return e.is_not_null()
            case "is_nan":
                return e.is_nan()
            case "is_not_nan":
                return e.is_not_nan()

    def to_sql(self) -> builtins.str:
        sql = {
            "is_null": "IS NULL",
            "is_not_null": "IS NOT NULL",
            "is_nan": "IS NAN",
            "is_not_nan": "IS NOT NAN",
        }[self.op]
        return f"({self.operand.to_sql()} {sql})"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class IsIn(Expr):
    operand: Expr
    values: tuple[LiteralValue, ...]
    negated: bool = False

    def to_polars(self) -> pl.Expr:
        e = self.operand.to_polars().is_in(pl.lit(pl.Series(list(self.values))).implode())
        return ~e if self.negated else e

    def to_sql(self) -> builtins.str:
        vals = ", ".join(_sql_literal(v) for v in self.values)
        return f"({self.operand.to_sql()} {'NOT IN' if self.negated else 'IN'} ({vals}))"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class StringPredicate(Expr):
    op: StringPredicateOp
    operand: Expr
    pattern: builtins.str

    def to_polars(self) -> pl.Expr:
        e = self.operand.to_polars().str
        match self.op:
            case "starts_with":
                return e.starts_with(self.pattern)
            case "ends_with":
                return e.ends_with(self.pattern)
            case "contains":
                return e.contains(self.pattern, literal=True)

    def to_sql(self) -> builtins.str:
        pat = {
            "starts_with": f"{self.pattern}%",
            "ends_with": f"%{self.pattern}",
            "contains": f"%{self.pattern}%",
        }[self.op]
        return f"({self.operand.to_sql()} LIKE {_sql_literal(pat)})"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class Alias(Expr):
    operand: Expr
    name: builtins.str

    def to_polars(self) -> pl.Expr:
        return self.operand.to_polars().alias(self.name)

    def to_sql(self) -> builtins.str:
        return f"{self.operand.to_sql()} AS {_quote_ident(self.name)}"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class Cast(Expr):
    operand: Expr
    dtype: pl.DataType
    #: strict=False → values that cannot be converted become NULL (Spark CAST semantics)
    strict: bool = True

    def to_polars(self) -> pl.Expr:
        return self.operand.to_polars().cast(self.dtype, strict=self.strict)

    def to_sql(self) -> builtins.str:
        return f"CAST({self.operand.to_sql()} AS {self.dtype})"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class FunctionCall(Expr):
    """A named scalar or window function from :data:`polaray.plan.functions.FUNCTIONS`."""

    name: builtins.str
    args: tuple[Expr, ...]
    params: tuple[tuple[builtins.str, Any], ...] = ()

    def __post_init__(self) -> None:
        get_function(self.name)  # validate early

    @property
    def row_dependent(self) -> bool:
        return get_function(self.name).row_dependent

    def to_polars(self) -> pl.Expr:
        spec = get_function(self.name)
        return spec.build([a.to_polars() for a in self.args], dict(self.params))

    def to_sql(self) -> builtins.str:
        spec = get_function(self.name)
        fname = (spec.sql_name or self.name.split(".")[-1]).upper()
        parts = [a.to_sql() for a in self.args]
        parts += [f"{k}={_sql_literal(v)}" for k, v in self.params if v is not None]
        return f"{fname}({', '.join(parts)})"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class Case(Expr):
    """``WHEN c1 THEN v1 [WHEN c2 THEN v2 …] ELSE otherwise``."""

    conditions: tuple[Expr, ...]
    values: tuple[Expr, ...]
    otherwise: Expr

    def to_polars(self) -> pl.Expr:
        chain: Any = pl
        for c, v in zip(self.conditions, self.values, strict=True):
            chain = chain.when(c.to_polars()).then(v.to_polars())
        return chain.otherwise(self.otherwise.to_polars())

    def to_sql(self) -> builtins.str:
        whens = " ".join(
            f"WHEN {c.to_sql()} THEN {v.to_sql()}"
            for c, v in zip(self.conditions, self.values, strict=True)
        )
        return f"CASE {whens} ELSE {self.otherwise.to_sql()} END"


AGG_FUNCTIONS: frozenset[str] = frozenset(
    {
        "sum", "mean", "min", "max", "count", "null_count", "n_unique", "first", "last",
        "median", "std", "var", "quantile", "any", "all", "len",
    }
)  # fmt: skip


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class AggExpr(Expr):
    """An aggregation; ``operand`` is ``None`` only for ``len`` (row count)."""

    func: builtins.str
    operand: Expr | None = None
    params: tuple[tuple[builtins.str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.func not in AGG_FUNCTIONS:
            raise ValueError(f"unknown aggregation {self.func!r}")
        if (self.operand is None) != (self.func == "len"):
            raise ValueError("only len() aggregates without an operand")

    def to_polars(self) -> pl.Expr:
        if self.operand is None:
            return pl.len()
        return getattr(self.operand.to_polars(), self.func)(**dict(self.params))

    def to_sql(self) -> builtins.str:
        if self.operand is None:
            return "COUNT(*)"
        extra = "".join(f", {_sql_literal(v)}" for _, v in self.params)
        return f"{self.func.upper()}({self.operand.to_sql()}{extra})"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class WindowExpr(Expr):
    """``function OVER (PARTITION BY … ORDER BY …)``."""

    function: Expr
    partition_by: tuple[Expr, ...] = ()
    order_by: tuple[Expr, ...] = ()
    descending: tuple[bool, ...] = ()
    nulls_last: bool = False

    def to_polars(self) -> pl.Expr:
        f = self.function.to_polars()
        parts = [p.to_polars() for p in self.partition_by] or None
        if not self.order_by:
            return f.over(parts)
        return f.over(
            parts,
            order_by=[o.to_polars() for o in self.order_by],
            descending=self.descending[0] if len(set(self.descending)) == 1 else False,
            nulls_last=self.nulls_last,
        )

    def __post_init__(self) -> None:
        if len(set(self.descending)) > 1:
            raise ValueError("mixed ascending/descending window ORDER BY is not supported yet")

    def to_sql(self) -> builtins.str:
        spec = []
        if self.partition_by:
            spec.append("PARTITION BY " + ", ".join(p.to_sql() for p in self.partition_by))
        if self.order_by:
            spec.append(
                "ORDER BY "
                + ", ".join(
                    o.to_sql() + (" DESC" if d else "")
                    for o, d in zip(self.order_by, self.descending, strict=True)
                )
            )
        return f"{self.function.to_sql()} OVER ({' '.join(spec)})"


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class Wildcard(Expr):
    """``all()`` / ``cols(...)`` / ``exclude(...)`` — expanded against the input schema."""

    include: tuple[builtins.str, ...] | None = None
    exclude: tuple[builtins.str, ...] = ()

    def names(self, schema_names: Sequence[builtins.str]) -> list[builtins.str]:
        if self.include is not None:
            missing = [n for n in self.include if n not in schema_names]
            if missing:
                raise ColumnNotFoundError(missing[0], schema_names)
            base = list(self.include)
        else:
            base = list(schema_names)
        return [n for n in base if n not in self.exclude]

    def to_polars(self) -> pl.Expr:
        e = pl.all() if self.include is None else pl.col(*self.include)
        return e.exclude(*self.exclude) if self.exclude else e

    def to_sql(self) -> builtins.str:
        inner = "*" if self.include is None else ", ".join(self.include)
        return inner + (f" EXCEPT ({', '.join(self.exclude)})" if self.exclude else "")


class When:
    """Builder: ``when(cond).then(v)[.when(c).then(v)…].otherwise(v)``."""

    __slots__ = ("_conds", "_values")

    def __init__(self, conds: tuple[Expr, ...], values: tuple[Expr, ...]) -> None:
        self._conds, self._values = conds, values

    def then(self, value: Any) -> WhenThen:
        return WhenThen(self._conds, (*self._values, _to_expr(value)))


class WhenThen(Expr):
    """A ``when…then`` chain that is already usable (``ELSE NULL``) or can be extended."""

    __slots__ = ("_conds", "_values")

    def __init__(self, conds: tuple[Expr, ...], values: tuple[Expr, ...]) -> None:
        self._conds, self._values = conds, values

    def when(self, condition: Expr) -> When:
        return When((*self._conds, condition), self._values)

    def otherwise(self, value: Any) -> Expr:
        return Case(self._conds, self._values, _to_expr(value))

    def _case(self) -> Case:
        return Case(self._conds, self._values, Literal(None))

    def to_polars(self) -> pl.Expr:
        return self._case().to_polars()

    def to_sql(self) -> builtins.str:
        return self._case().to_sql()

    def children(self) -> tuple[Expr, ...]:
        return self._case().children()

    def with_children(self, children: Sequence[Expr]) -> Expr:
        return self._case().with_children(children)

    def key(self) -> tuple[Any, ...]:
        return self._case().key()


def when(condition: Expr) -> When:
    """Start a conditional expression (SQL ``CASE WHEN``)."""
    return When((condition,), ())


# =========================================================================== builders
def col(name: builtins.str) -> Expr:
    """Reference a column by name."""
    return Column(name)


def lit(value: LiteralValue, dtype: pl.DataType | type[pl.DataType] | None = None) -> Expr:
    """A literal value, optionally with an explicit Polars dtype."""
    return Literal(value, _dtype_instance(dtype) if dtype is not None else None)


def all_of(*predicates: Expr) -> Expr | None:
    """AND together predicates (``None`` when empty)."""
    out: Expr | None = None
    for p in predicates:
        out = p if out is None else BinaryOp("and", out, p)
    return out


# =========================================================================== analysis utils
def contains_aggregation(expr: Expr) -> bool:
    """True if ``expr`` aggregates (an :class:`AggExpr` not wrapped in a window)."""
    if isinstance(expr, WindowExpr):
        return False
    if isinstance(expr, AggExpr):
        return True
    return any(contains_aggregation(c) for c in expr.children())


def is_row_dependent(expr: Expr) -> bool:
    """True if a row's value depends on other rows (windows, rank/cum/shift, bare aggregates).

    Such expressions are barriers: filtering or limiting rows before them changes results.
    """
    for n in expr.walk():
        if isinstance(n, (WindowExpr, AggExpr)):
            return True
        if isinstance(n, FunctionCall) and n.row_dependent:
            return True
    return False


def contains_wildcard(expr: Expr) -> bool:
    return any(isinstance(n, Wildcard) for n in expr.walk())


def expand_wildcards(exprs: Iterable[Expr], schema_names: Sequence[str]) -> list[Expr]:
    """Replace ``all()`` / ``cols()`` / ``exclude()`` with one expression per matching column."""
    out: list[Expr] = []
    for e in exprs:
        wildcards = [n for n in e.walk() if isinstance(n, Wildcard)]
        if not wildcards:
            out.append(e)
            continue
        if len({w.key() for w in wildcards}) > 1:
            raise ValueError(f"an expression may use only one kind of wildcard: {e!r}")
        for name in wildcards[0].names(schema_names):
            out.append(e.transform(lambda n, nm=name: Column(nm) if isinstance(n, Wildcard) else n))
    return out


def substitute(expr: Expr, mapping: dict[str, Expr]) -> Expr:
    """Replace column references by expressions (``{"x": col("a") + 1}``)."""
    if not mapping:
        return expr
    return expr.transform(lambda n: mapping.get(n.name, n) if isinstance(n, Column) else n)


def strip_alias(expr: Expr) -> Expr:
    while isinstance(expr, Alias):
        expr = expr.operand
    return expr


# =========================================================================== predicate utils
def split_conjuncts(expr: Expr | None) -> list[Expr]:
    """``a & (b & c)`` → ``[a, b, c]``."""
    if expr is None:
        return []
    if isinstance(expr, BinaryOp) and expr.op == "and":
        return split_conjuncts(expr.left) + split_conjuncts(expr.right)
    return [expr]


def as_column_literal(expr: Expr) -> tuple[str, str, LiteralValue] | None:
    """Normalize ``col op lit`` / ``lit op col`` comparisons to ``(column, op, value)``."""
    if not isinstance(expr, BinaryOp) or expr.op not in COMPARISON_OPS:
        return None
    if isinstance(expr.left, Column) and isinstance(expr.right, Literal):
        return expr.left.name, expr.op, expr.right.value
    if isinstance(expr.left, Literal) and isinstance(expr.right, Column):
        return expr.right.name, FLIP_COMPARISON[expr.op], expr.left.value
    return None


# =========================================================================== binding
def bind(expr: Expr, schema: pl.Schema | dict[str, pl.DataType]) -> Expr:
    """Validate column references against ``schema`` and coerce literals to column types.

    Coercions (only where the comparison partner is a column):
      * ISO strings → ``date`` / ``datetime`` / ``time`` for temporal columns
      * ``date`` → ``datetime`` (midnight) for datetime columns
      * naive ↔ aware datetimes aligned with the column's time zone (UTC assumed for naive)
      * ``int``/``float``/``str`` → ``Decimal`` for decimal columns
    """
    schema = pl.Schema(schema)
    for name in expr.columns():
        if name not in schema:
            raise ColumnNotFoundError(name, schema.names())

    def coerce(node: Expr) -> Expr:
        if isinstance(node, BinaryOp) and node.op in COMPARISON_OPS:
            if isinstance(node.left, Column) and isinstance(node.right, Literal):
                return replace(node, right=_coerce_literal(node.right, schema[node.left.name]))
            if isinstance(node.right, Column) and isinstance(node.left, Literal):
                return replace(node, left=_coerce_literal(node.left, schema[node.right.name]))
        if isinstance(node, IsIn) and isinstance(node.operand, Column):
            dtype = schema[node.operand.name]
            return replace(node, values=tuple(_coerce_value(v, dtype) for v in node.values))
        return node

    return expr.transform(coerce)


def _coerce_literal(lit_: Literal, dtype: pl.DataType) -> Literal:
    if lit_.dtype is not None:  # explicit dtype from the user wins
        return lit_
    value = _coerce_value(lit_.value, dtype)
    # Pin datetime literals to the column's unit/zone so Polars compares without casts.
    # (Never pin Date/Decimal: a datetime vs date column, or a finer decimal scale, would be
    # truncated by the cast and change the predicate's meaning.)
    if isinstance(dtype, pl.Datetime) and isinstance(value, dt.datetime):
        return Literal(value, dtype)
    return lit_ if value is lit_.value else Literal(value)


def _coerce_value(value: LiteralValue, dtype: pl.DataType) -> LiteralValue:
    if value is None:
        return None
    try:
        if isinstance(dtype, pl.Datetime):
            if isinstance(value, str):
                value = dt.datetime.fromisoformat(value)
            elif isinstance(value, dt.date) and not isinstance(value, dt.datetime):
                value = dt.datetime.combine(value, dt.time())
            if isinstance(value, dt.datetime):
                return _align_tz(value, dtype.time_zone)
        elif isinstance(dtype, pl.Date):
            if isinstance(value, str):
                return dt.date.fromisoformat(value)
            if isinstance(value, dt.datetime):
                return value  # compare as datetime; Polars upcasts the date column
        elif isinstance(dtype, pl.Time) and isinstance(value, str):
            return dt.time.fromisoformat(value)
        elif isinstance(dtype, pl.Decimal) and isinstance(value, (int, float, str)):
            return Decimal(str(value))
    except ValueError as e:
        raise TypeError(f"cannot interpret literal {value!r} as {dtype}: {e}") from None
    return value


def _align_tz(value: dt.datetime, time_zone: builtins.str | None) -> dt.datetime:
    if time_zone is None:
        if value.tzinfo is not None:
            return value.astimezone(dt.UTC).replace(tzinfo=None)
        return value
    if value.tzinfo is None:
        return value.replace(tzinfo=dt.UTC)
    return value.astimezone(dt.UTC)


# =========================================================================== helpers
def _fields(node: Expr) -> tuple[Field[Any], ...]:
    return fields(cast(Any, node))


def _to_expr(value: Any) -> Expr:
    if isinstance(value, Expr):
        return value
    if isinstance(value, pl.Expr):
        raise TypeError(
            "raw polars expressions cannot be mixed with polaray expressions; "
            "use polaray.col / polaray.lit"
        )
    return Literal(cast(LiteralValue, value))


def _dtype_instance(dtype: pl.DataType | type[pl.DataType]) -> pl.DataType:
    return dtype() if isinstance(dtype, type) else dtype


def _hashable(v: Any) -> Any:
    if isinstance(v, Expr):
        return v.key()
    if isinstance(v, (list, tuple)):
        return tuple(_hashable(x) for x in v)
    if isinstance(v, pl.DataType):
        return repr(v)
    return v


def _is_expr_tuple(v: Any) -> bool:
    return isinstance(v, tuple) and len(v) > 0 and all(isinstance(x, Expr) for x in v)


def _col_or_expr(v: builtins.str | Expr) -> Expr:
    return Column(v) if isinstance(v, builtins.str) else v


def _flatten(items: Iterable[Any]) -> list[Any]:
    out: list[Any] = []
    for it in items:
        if isinstance(it, (list, tuple)):
            out.extend(it)
        else:
            out.append(it)
    return out


def _quote_ident(name: builtins.str) -> builtins.str:
    return name if name.isidentifier() else '"' + name.replace('"', '""') + '"'


def _sql_literal(v: LiteralValue) -> builtins.str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    if isinstance(v, dt.datetime):
        return f"TIMESTAMP '{v.isoformat(sep=' ')}'"
    if isinstance(v, dt.date):
        return f"DATE '{v.isoformat()}'"
    if isinstance(v, dt.time):
        return f"TIME '{v.isoformat()}'"
    if isinstance(v, bytes):
        return f"X'{v.hex()}'"
    return repr(v) if not isinstance(v, Decimal) else str(v)
