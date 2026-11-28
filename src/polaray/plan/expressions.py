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
import operator
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import Field, dataclass, fields, replace
from decimal import Decimal
from typing import Any, cast
from typing import Literal as TypingLiteral

import polars as pl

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
        return tuple(
            getattr(self, f.name) for f in _fields(self) if isinstance(getattr(self, f.name), Expr)
        )  # type: ignore[arg-type]

    def with_children(self, children: Sequence[Expr]) -> Expr:
        """Rebuild this node with new child expressions (same order as :meth:`children`)."""
        it = iter(children)
        updates = {
            f.name: next(it) for f in _fields(self) if isinstance(getattr(self, f.name), Expr)
        }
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
        """Name of the column this expression produces (left-most column, like Polars)."""
        for n in self.walk():
            if isinstance(n, Alias):
                return n.name
            if isinstance(n, Column):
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

    def cast(self, dtype: pl.DataType | type[pl.DataType]) -> Expr:
        return Cast(self, _dtype_instance(dtype))

    @property
    def str(self) -> StringNamespace:
        return StringNamespace(self)


class StringNamespace:
    """``expr.str.<fn>`` — string predicates (more functions arrive in Phase 2)."""

    __slots__ = ("_expr",)

    def __init__(self, expr: Expr) -> None:
        self._expr = expr

    def starts_with(self, prefix: builtins.str) -> Expr:
        return StringPredicate("starts_with", self._expr, prefix)

    def ends_with(self, suffix: builtins.str) -> Expr:
        return StringPredicate("ends_with", self._expr, suffix)

    def contains(self, substring: builtins.str) -> Expr:
        """Literal (non-regex) substring containment."""
        return StringPredicate("contains", self._expr, substring)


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

    def to_polars(self) -> pl.Expr:
        return self.operand.to_polars().cast(self.dtype)

    def to_sql(self) -> builtins.str:
        return f"CAST({self.operand.to_sql()} AS {self.dtype})"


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
    if isinstance(v, (list, tuple)):
        return tuple(_hashable(x) for x in v)
    if isinstance(v, pl.DataType):
        return repr(v)
    return v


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
