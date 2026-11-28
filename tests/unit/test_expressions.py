from __future__ import annotations

import datetime as dt
import pickle
from decimal import Decimal

import polars as pl
import pytest

from polaray.plan.expressions import (
    BinaryOp,
    Column,
    ColumnNotFoundError,
    Literal,
    all_of,
    as_column_literal,
    bind,
    col,
    lit,
    split_conjuncts,
)

DF = pl.DataFrame(
    {
        "a": [1, 2, None, 4],
        "s": ["ab", "bc", "ad", None],
        "f": [1.5, float("nan"), 3.0, None],
        "ts": [dt.datetime(2024, 1, d) for d in (1, 2, 3, 4)],
        "d": [dt.date(2024, 1, d) for d in (1, 2, 3, 4)],
        "dec": pl.Series([Decimal("1.10"), Decimal("2.20"), None, Decimal("4.40")]),
    }
).with_columns(tsu=pl.col("ts").dt.replace_time_zone("UTC"))


def run(expr):  # type: ignore[no-untyped-def]
    return DF.filter(bind(expr, DF.schema).to_polars())


def test_builders_and_sql_repr() -> None:
    e = (col("a") > 1) & col("s").str.starts_with("a") | ~col("a").is_null()
    assert repr(e) == "(((a > 1) AND (s LIKE 'a%')) OR (NOT (a IS NULL)))"
    assert repr(col("a").is_in([1, None])) == "(a IN (1, NULL))"
    assert repr(col("my col") == "x'y") == "(\"my col\" = 'x''y')"
    assert repr((col("a") + 1).alias("b")) == "(a + 1) AS b"


@pytest.mark.parametrize(
    ("expr", "expected_a"),
    [
        (col("a") > 1, [2, 4]),
        (col("a") != 2, [1, 4]),  # NULL != 2 is NULL → filtered out
        (col("a") > 1, [2, 4]),  # reflected comparison
        (col("a").is_in([1, 4]), [1, 4]),
        (~col("a").is_in([1, 4]), [2]),  # NOT IN drops NULL like SQL
        (col("a").is_in([1, None]), [1]),
        (col("a").is_null(), [None]),
        (col("a").is_between(2, 4, closed="left"), [2]),
        ((col("a") * 2 + 1) >= 5, [2, 4]),
        (col("s").str.ends_with("d"), [None]),
        (col("s").str.contains("b"), [1, 2]),
        (col("f").is_nan(), [2]),
        ((col("a") % 2 == 0) | (col("a") // 3 == 0), [1, 2, 4]),
    ],
)
def test_semantics_match_polars(expr, expected_a) -> None:  # type: ignore[no-untyped-def]
    assert run(expr)["a"].to_list() == expected_a


def test_bind_coerces_temporal_literals() -> None:
    assert run(col("ts") >= "2024-01-03")["a"].to_list() == [None, 4]
    assert run(col("tsu") < dt.datetime(2024, 1, 2))["a"].to_list() == [1]  # naive → UTC
    aware = dt.datetime(2024, 1, 2, tzinfo=dt.timezone(dt.timedelta(hours=-5)))  # 05:00 UTC
    assert run(col("ts") >= aware)["a"].to_list() == [None, 4]
    assert run(col("ts") < dt.date(2024, 1, 2))["a"].to_list() == [1]
    assert run(col("d") == "2024-01-02")["a"].to_list() == [2]
    assert run(col("dec") > 2)["a"].to_list() == [2, 4]
    assert run(col("ts").is_in(["2024-01-01", "2024-01-04"]))["a"].to_list() == [1, 4]


def test_bind_errors() -> None:
    with pytest.raises(ColumnNotFoundError, match="did you mean 'ts'"):
        bind(col("tss") > 1, DF.schema)
    with pytest.raises(TypeError, match="cannot interpret"):
        bind(col("ts") > "not-a-date", DF.schema)


def test_structural_equality_and_pickle() -> None:
    e = (col("a") > 1) & col("s").is_in(["x"])
    assert e.equals((col("a") > 1) & col("s").is_in(["x"]))
    assert not e.equals((col("a") > 2) & col("s").is_in(["x"]))
    assert pickle.loads(pickle.dumps(e)).equals(e)
    assert e.columns() == {"a", "s"}
    with pytest.raises(TypeError, match="ambiguous"):
        bool(col("a") == 1)
    with pytest.raises(TypeError):
        hash(col("a"))


def test_tree_utilities() -> None:
    e = (col("a") > 1) & ((col("b") < 2) & col("c").is_null())
    assert [repr(c) for c in split_conjuncts(e)] == ["(a > 1)", "(b < 2)", "(c IS NULL)"]
    assert split_conjuncts(None) == []
    rebuilt = all_of(*split_conjuncts(e))
    assert rebuilt is not None and rebuilt.columns() == {"a", "b", "c"}
    assert all_of() is None
    assert as_column_literal(lit(5) > col("x")) == ("x", "lt", 5)
    assert as_column_literal(col("x") > col("y")) is None
    renamed = e.transform(lambda n: Column(n.name.upper()) if isinstance(n, Column) else n)
    assert renamed.columns() == {"A", "B", "C"}
    assert col("a").output_name == "a" and (col("a") + 1).alias("z").output_name == "z"


def test_rejects_raw_polars_and_bad_input() -> None:
    with pytest.raises(TypeError, match="raw polars"):
        _ = col("a") > pl.col("b")  # type: ignore[operator]
    with pytest.raises(TypeError, match="collection"):
        _ = col("a").is_in("abc")
    with pytest.raises(ValueError, match="unknown binary operator"):
        BinaryOp("xor", Column("a"), Literal(1))


def test_explicit_literal_dtype_and_cast() -> None:
    out = DF.select((col("a").cast(pl.Float64) / lit(2, pl.Float32)).to_polars())
    assert out.to_series().dtype == pl.Float64
