from __future__ import annotations

import datetime as dt
from decimal import Decimal

from pyiceberg.expressions import AlwaysFalse, AlwaysTrue
from pyiceberg.types import DecimalType, DoubleType, IntegerType, LongType, StringType

from polaray.iceberg.expr_convert import to_iceberg
from polaray.iceberg.render import render_iceberg
from polaray.plan.expressions import col, lit

TYPES = {
    "i": IntegerType(),
    "l": LongType(),
    "d": DoubleType(),
    "s": StringType(),
    "dec": DecimalType(10, 2),
}


def conv(e):  # type: ignore[no-untyped-def]
    f = to_iceberg(e, TYPES)
    return render_iceberg(f.expression), f.exact


def test_none_is_exact_true() -> None:
    f = to_iceberg(None)
    assert isinstance(f.expression, AlwaysTrue) and f.exact and f.is_trivial


def test_comparisons_and_flip() -> None:
    assert conv(col("l") > 5) == ("l > 5", True)
    assert conv(lit(5) > col("l")) == ("l < 5", True)
    assert conv(col("s") == "x") == ("s = 'x'", True)
    assert conv(col("d") <= 1.5) == ("d <= 1.5", True)


def test_boolean_structure() -> None:
    assert conv((col("l") > 1) & (col("s") != "a")) == ("(l > 1 AND s != 'a')", True)
    assert conv((col("l") > 1) | col("s").is_null()) == ("(l > 1 OR s IS NULL)", True)
    assert conv(~(col("l") > 1)) == ("(NOT l > 1)", True)


def test_partial_pushdown() -> None:
    # arithmetic is not pushable: AND keeps the pushable side (inexact), OR collapses to true
    assert conv((col("l") > 1) & (col("l") * 2 > 4)) == ("l > 1", False)
    assert conv((col("l") > 1) | (col("l") * 2 > 4)) == ("true", False)
    assert conv(~(col("l") * 2 > 4)) == ("true", False)
    assert conv(col("l") > col("i")) == ("true", False)


def test_null_and_nan_literals_not_pushed() -> None:
    assert conv(col("l") == None) == ("true", False)  # noqa: E711 - building an expression
    assert conv(col("d") > float("nan")) == ("true", False)


def test_lossy_literals_not_pushed() -> None:
    assert conv(col("i") < 2.5) == ("true", False)  # would become i < 2 and drop i == 2
    assert conv(col("i") < 2.0) == ("i < 2", True)  # integral float is safe
    assert conv(col("l") == Decimal("3.00")) == ("l = 3", True)
    assert conv(col("l") == True) == ("true", False)  # noqa: E712
    assert conv(col("dec") > 1.1) == ("true", False)  # binary float → decimal
    assert conv(col("dec") > Decimal("1.1")) == ("dec > 1.1", True)


def test_in_variants() -> None:
    assert conv(col("l").is_in([3, 1])) == ("l IN (1, 3)", True)
    assert conv(col("l").is_in([1, None])) == ("l = 1", True)  # pyiceberg folds 1-value IN
    f = to_iceberg(col("l").is_in([]))
    assert isinstance(f.expression, AlwaysFalse) and f.exact
    assert conv(~col("l").is_in([1, 2])) == ("(NOT l IN (1, 2))", True)
    assert conv(col("i").is_in([1, 2.5])) == ("true", False)


def test_unary_and_string_predicates() -> None:
    assert conv(col("s").is_not_null()) == ("s IS NOT NULL", True)
    assert conv(col("d").is_nan()) == ("d IS NAN", True)
    assert conv(col("s").str.starts_with("ab")) == ("s STARTS WITH 'ab'", True)
    assert conv(col("s").str.contains("ab")) == ("true", False)


def test_temporal_literals_render() -> None:
    text, exact = conv(col("ts") >= dt.datetime(2024, 3, 1))
    assert exact and text == "ts >= TIMESTAMP '2024-03-01 00:00:00'"
    text, _ = conv(col("dt") == dt.date(2024, 3, 1))
    assert text == "dt = DATE '2024-03-01'"
