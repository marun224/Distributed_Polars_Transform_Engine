"""Convert polaray predicates into pyiceberg ``BooleanExpression`` for scan pushdown.

Conversion is *inclusive*: any sub-expression that cannot be represented becomes
``AlwaysTrue`` inside an AND/OR (sound for pruning because the full predicate is always
re-applied by the engine unless the conversion was exact). Under ``NOT`` only exactly
convertible children are pushed.

``exact=True`` means the Iceberg expression is equivalent to the polaray predicate, which lets
the planner use Iceberg residuals to skip row filtering for files whose partition fully satisfies
the predicate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pyiceberg.expressions import (
    AlwaysFalse,
    AlwaysTrue,
    And,
    BooleanExpression,
    EqualTo,
    GreaterThan,
    GreaterThanOrEqual,
    In,
    IsNaN,
    IsNull,
    LessThan,
    LessThanOrEqual,
    Not,
    NotEqualTo,
    NotIn,
    NotNaN,
    NotNull,
    Or,
    StartsWith,
)
from pyiceberg.types import DecimalType, IcebergType, IntegerType, LongType

from polaray.plan import expressions as ir

_CMP = {
    "eq": EqualTo,
    "neq": NotEqualTo,
    "lt": LessThan,
    "lt_eq": LessThanOrEqual,
    "gt": GreaterThan,
    "gt_eq": GreaterThanOrEqual,
}


@dataclass(frozen=True, slots=True)
class IcebergFilter:
    expression: BooleanExpression
    exact: bool

    @property
    def is_trivial(self) -> bool:
        return isinstance(self.expression, AlwaysTrue)


_INEXACT_TRUE = IcebergFilter(AlwaysTrue(), exact=False)


def _make(cls: Any, *args: Any) -> BooleanExpression:
    """Construct a pyiceberg predicate (its pydantic constructors defeat static typing)."""
    expr: BooleanExpression = cls(*args)
    return expr


def to_iceberg(
    expr: ir.Expr | None, column_types: Mapping[str, IcebergType] | None = None
) -> IcebergFilter:
    """Convert a (bound) polaray predicate to an Iceberg filter.

    ``column_types`` (top-level column → Iceberg type) enables type-safety checks: literals that
    pyiceberg would coerce lossily (e.g. ``2.5`` against an integer column) are not pushed down.
    """
    if expr is None:
        return IcebergFilter(AlwaysTrue(), exact=True)
    return _convert(expr, column_types or {})


def _safe_literal(value: object, t: IcebergType | None) -> tuple[bool, object]:
    """Whether ``value`` can be pushed against a column of type ``t`` without lossy coercion."""
    if isinstance(t, (IntegerType, LongType)):
        if isinstance(value, bool):
            return False, value
        if isinstance(value, float):
            return (value.is_integer(), int(value)) if math.isfinite(value) else (False, value)
        if isinstance(value, Decimal):
            return (value == value.to_integral_value(), int(value))
        return isinstance(value, int), value
    if isinstance(t, DecimalType) and isinstance(value, float):
        return False, value  # binary float → decimal is inexact
    return True, value


def _convert(e: ir.Expr, types: Mapping[str, IcebergType]) -> IcebergFilter:
    match e:
        case ir.BinaryOp(op="and"):
            left, right = _convert(e.left, types), _convert(e.right, types)
            return IcebergFilter(And(left.expression, right.expression), left.exact and right.exact)
        case ir.BinaryOp(op="or"):
            left, right = _convert(e.left, types), _convert(e.right, types)
            return IcebergFilter(Or(left.expression, right.expression), left.exact and right.exact)
        case ir.BinaryOp() if (cl := ir.as_column_literal(e)) is not None:
            name, op, value = cl
            if value is None or (isinstance(value, float) and math.isnan(value)):
                # SQL: comparison with NULL is never true; NaN comparisons follow engine rules.
                return _INEXACT_TRUE
            ok, value = _safe_literal(value, types.get(name))
            if not ok:
                return _INEXACT_TRUE
            return IcebergFilter(_make(_CMP[op], name, value), exact=True)
        case ir.Not():
            inner = _convert(e.operand, types)
            if not inner.exact:
                return _INEXACT_TRUE
            return IcebergFilter(Not(inner.expression), exact=True)
        case ir.UnaryPredicate(operand=ir.Column(name=name)):
            node = {
                "is_null": IsNull,
                "is_not_null": NotNull,
                "is_nan": IsNaN,
                "is_not_nan": NotNaN,
            }[e.op]
            node = _make(node, name)
            return IcebergFilter(node, exact=True)
        case ir.IsIn(operand=ir.Column(name=name)):
            values = [v for v in e.values if v is not None]
            had_null = len(values) != len(e.values)
            checked = [_safe_literal(v, types.get(name)) for v in values]
            if not all(ok for ok, _ in checked):
                return _INEXACT_TRUE
            values = [v for _, v in checked]
            if not values:
                # x IN () / x IN (NULL) is never true; NOT IN with a NULL is never true either.
                if not e.negated or had_null:
                    return IcebergFilter(AlwaysFalse(), exact=True)
                return _INEXACT_TRUE  # x NOT IN (): true for every non-null x
            if e.negated:
                # NOT IN containing NULL never matches; leave semantics to the engine.
                return (
                    _INEXACT_TRUE if had_null else IcebergFilter(_make(NotIn, name, values), True)
                )
            return IcebergFilter(_make(In, name, values), exact=True)
        case ir.StringPredicate(op="starts_with", operand=ir.Column(name=name)):
            return IcebergFilter(_make(StartsWith, name, e.pattern), exact=True)
        case _:
            return _INEXACT_TRUE


__all__ = ["IcebergFilter", "to_iceberg"]
