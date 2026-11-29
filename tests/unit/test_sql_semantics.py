"""Spark SQL semantics where Polars' defaults differ (found in the Phase 6 review).

Expected values are what Spark 3.5 (non-ANSI) returns. Window frames are checked against a
brute-force reference over random data with ties and NULLs.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polaray as pr

T = pl.DataFrame(
    {
        "k": [1, 1, 2, 3],
        "x": [-7, 7, 5, 0],
        "s": ["a_b", "axb", "  pad  ", "a%c"],
        "f": [2.5, -2.5, 0.125, 1.0],
    }
)


@pytest.fixture(scope="module")
def s() -> pr.Session:
    session = pr.Session(configure_logs=False)
    session.register("t", T)
    session.register("nul", pl.DataFrame({"v": [1, None]}))
    session.register("empty", pl.DataFrame({"v": pl.Series([], dtype=pl.Int64)}))
    return session


def rows(s: pr.Session, sql: str) -> list[tuple[Any, ...]]:
    return s.sql(sql).collect().rows()


# ---------------------------------------------------------------- arithmetic & functions
@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        # % keeps the dividend's sign (Polars floors)
        ("SELECT x % 3, x % -3 FROM t ORDER BY k, x", [(-1, -1), (1, 1), (2, 2), (0, 0)]),
        ("SELECT -7.5 % 2", [(-1.5,)]),
        # division / remainder by zero → NULL
        ("SELECT x / 0, x % 0, x DIV 0 FROM t WHERE k = 2", [(None, None, None)]),
        # DIV truncates toward zero
        ("SELECT 7 DIV -2, -7 DIV 2, 7 DIV 2, -8 DIV 2", [(-3, -3, 3, -4)]),
        # ROUND is HALF_UP (away from zero), not half-to-even
        ("SELECT ROUND(2.5), ROUND(-2.5), ROUND(0.125, 2), ROUND(1.5)", [(3.0, -3.0, 0.13, 2.0)]),
        # counts and ranks are signed: arithmetic below zero must not wrap
        ("SELECT COUNT(*) - 10, COUNT(x) - 10, COUNT(DISTINCT k) - 10 FROM t", [(-6, -6, -7)]),
        ("SELECT RANK() OVER (ORDER BY x) - 3 AS r FROM t ORDER BY r", [(-2,), (-1,), (0,), (1,)]),
        ("SELECT COUNT_IF(x > 0) - 5 FROM t", [(-3,)]),
        # trimming
        ("SELECT LTRIM(s), RTRIM(s), TRIM(s) FROM t WHERE k = 2", [("pad  ", "  pad", "pad")]),
        (
            "SELECT TRIM(LEADING 'x' FROM 'xxaxx'), TRIM(TRAILING 'x' FROM 'xxaxx')",
            [("axx", "xxa")],
        ),
        # SUBSTRING: negative start counts from the end; 0 acts as 1; non-positive length → ''
        (
            "SELECT SUBSTRING('abcd', -2), SUBSTRING('abcd', -3, 2), SUBSTRING('abcd', 0, 2)",
            [("cd", "bc", "ab")],
        ),
        ("SELECT SUBSTRING('abcd', 2, 0)", [("",)]),
        # || is NULL-propagating concatenation
        ("SELECT 'a' || s FROM t WHERE k = 3", [("aa%c",)]),
        ("SELECT 'a' || NULL", [(None,)]),
        # CAST that cannot convert → NULL
        ("SELECT CAST('abc' AS INT), CAST('12' AS INT)", [(None, 12)]),
    ],
)
def test_scalar_semantics(s: pr.Session, sql: str, expected: list[tuple[Any, ...]]) -> None:
    assert rows(s, sql) == expected


# ---------------------------------------------------------------- LIKE escapes
@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        (r"'a\_b'", ["a_b"]),  # escaped _ is literal
        ("'a_b'", ["a_b", "axb"]),  # _ is a wildcard
        (r"'a\%c'", ["a%c"]),
        (r"'%\%%'", ["a%c"]),
        ("'a!_b' ESCAPE '!'", ["a_b"]),
    ],
)
def test_like_escapes(s: pr.Session, pattern: str, expected: list[str]) -> None:
    got = s.sql(f"SELECT s FROM t WHERE s LIKE {pattern} ORDER BY s").collect()["s"].to_list()
    assert got == expected


def test_not_like_with_escape(s: pr.Session) -> None:
    got = rows(s, "SELECT s FROM t WHERE s NOT LIKE 'a!_b' ESCAPE '!' ORDER BY s")
    assert [r[0] for r in got] == ["  pad  ", "a%c", "axb"]


# ---------------------------------------------------------------- NULLs in IN / NOT IN
@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT x FROM t WHERE x IN (5, NULL)", [(5,)]),
        ("SELECT x FROM t WHERE x NOT IN (5, NULL)", []),  # NULL, never TRUE
        ("SELECT x FROM t WHERE k NOT IN (SELECT v FROM nul)", []),  # subquery has a NULL
        (
            "SELECT x FROM t WHERE k NOT IN (SELECT v FROM nul WHERE v IS NOT NULL) ORDER BY x",
            [(0,), (5,)],
        ),
        (
            "SELECT x FROM t WHERE k NOT IN (SELECT v FROM empty) ORDER BY x",
            [(-7,), (0,), (5,), (7,)],
        ),
        ("SELECT x FROM t WHERE k IN (SELECT v FROM nul) ORDER BY x", [(-7,), (7,)]),
    ],
)
def test_in_null_semantics(s: pr.Session, sql: str, expected: list[tuple[Any, ...]]) -> None:
    assert rows(s, sql) == expected


# ---------------------------------------------------------------- scalar subqueries
def test_scalar_subquery_without_rows_is_null(s: pr.Session) -> None:
    got = rows(s, "SELECT x, (SELECT v FROM empty) AS z FROM t ORDER BY x")
    assert got == [(-7, None), (0, None), (5, None), (7, None)]


def test_scalar_subquery_with_many_rows_fails(s: pr.Session) -> None:
    with pytest.raises(Exception, match="more than one row"):
        s.sql("SELECT x, (SELECT v FROM nul) AS z FROM t").collect()


def test_scalar_subquery_one_row(s: pr.Session) -> None:
    got = rows(s, "SELECT x FROM t WHERE x > (SELECT AVG(x) FROM t) ORDER BY x")
    assert got == [(5,), (7,)]


# ---------------------------------------------------------------- HAVING / scripts
def test_having_uses_select_alias(s: pr.Session) -> None:
    assert rows(s, "SELECT k, COUNT(*) AS c FROM t GROUP BY k HAVING c > 1") == [(1, 2)]
    got = rows(s, "SELECT k, SUM(x) AS total FROM t GROUP BY k HAVING total >= 0 ORDER BY k")
    assert got == [(1, 0), (2, 5), (3, 0)]


def test_scripts_with_comments(s: pr.Session) -> None:
    script = """
        -- a comment with a quote: it's fine; really
        CREATE OR REPLACE TEMP VIEW c1 AS SELECT 1 AS a; /* block ; comment */
        -- leading comment before SHOW
        SHOW VIEWS
    """
    assert "c1" in s.sql(script).collect()["view"].to_list()
    assert rows(s, "SELECT 'x;y' AS v -- trailing ; comment") == [("x;y",)]
    s.sql("DROP VIEW c1")


# ---------------------------------------------------------------- window frames
def _brute(df: pl.DataFrame, func: str, desc: bool, frame: str) -> list[float | int | None]:
    """Spark reference: ORDER BY k [DESC] (ASC → NULLS FIRST, DESC → NULLS LAST)."""
    data = df.rows(named=True)
    order = sorted(
        range(len(data)),
        key=lambda i: (
            (data[i]["k"] is None) == desc,  # nulls first for ASC, last for DESC
            0 if data[i]["k"] is None else (-data[i]["k"] if desc else data[i]["k"]),
            data[i]["id"],
        ),
    )
    out: list[float | int | None] = [None] * len(data)
    for pos, i in enumerate(order):
        p = data[i]["p"]
        same = [j for j in order if data[j]["p"] == p]
        if frame == "rows":
            upto = [j for j in same if order.index(j) <= pos]
        else:  # range: every row ordered before, plus all peers
            ki = data[i]["k"]
            upto = [j for j in same if order.index(j) <= pos or data[j]["k"] == ki]
        out[i] = _spark_agg(func, [data[j]["x"] for j in upto if data[j]["x"] is not None])
    return out


def _spark_agg(func: str, vals: list[int]) -> float | int | None:
    if func == "COUNT":
        return len(vals)
    if not vals:
        return None  # SUM/MIN/MAX/AVG over no non-NULL values
    fns: dict[str, Callable[[list[int]], float | int]] = {
        "SUM": sum,
        "MIN": min,
        "MAX": max,
        "AVG": lambda v: sum(v) / len(v),
    }
    return fns[func](vals)


@pytest.mark.parametrize("seed", [3, 17])
@pytest.mark.parametrize("func", ["SUM", "COUNT", "MIN", "MAX", "AVG"])
@pytest.mark.parametrize("desc", [False, True], ids=["asc", "desc"])
@pytest.mark.parametrize("frame", ["range", "rows"])
def test_window_frames_vs_brute_force(seed: int, func: str, desc: bool, frame: str) -> None:
    rnd = random.Random(seed)
    n = 120
    df = pl.DataFrame(
        {
            "id": list(range(n)),
            "p": [rnd.randrange(3) for _ in range(n)],
            "k": [None if rnd.random() < 0.1 else rnd.randrange(8) for _ in range(n)],  # ties
            "x": [None if rnd.random() < 0.15 else rnd.randrange(-50, 50) for _ in range(n)],
        }
    )
    if frame == "rows":  # ROWS needs a total order to be deterministic
        df = df.with_columns(k=pl.col("id") % 41)
    s = pr.Session(configure_logs=False)
    s.register("w", df)
    direction = "DESC" if desc else "ASC"
    spec = "" if frame == "range" else " ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
    sql = f"SELECT id, {func}(x) OVER (PARTITION BY p ORDER BY k {direction}{spec}) AS v FROM w"
    got = s.sql(sql).collect().sort("id")
    expected = pl.DataFrame({"id": df["id"], "v": _brute(df, func, desc, frame)})
    assert_frame_equal(got, expected, check_dtypes=False, check_exact=False)


def test_window_count_star_and_literal_with_ties(s: pr.Session) -> None:
    got = rows(
        s,
        "SELECT k, COUNT(*) OVER (ORDER BY k) AS c, SUM(1) OVER (ORDER BY k) AS o "
        "FROM t ORDER BY k",
    )
    assert got == [(1, 2, 2), (1, 2, 2), (2, 3, 3), (3, 4, 4)]


def test_window_over_grouped_aggregate_with_running_total(s: pr.Session) -> None:
    got = rows(
        s,
        "SELECT k, SUM(x) AS sx, SUM(SUM(x)) OVER (ORDER BY k) AS run FROM t GROUP BY k ORDER BY k",
    )
    assert got == [(1, 0, 0), (2, 5, 5), (3, 0, 5)]


def test_range_frame_with_offsets_is_rejected(s: pr.Session) -> None:
    with pytest.raises(pr.PlanningError, match="RANGE"):
        s.sql("SELECT SUM(x) OVER (ORDER BY k RANGE BETWEEN 1 PRECEDING AND CURRENT ROW) FROM t")
