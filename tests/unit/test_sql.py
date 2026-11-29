"""SQL corpus: every query is compared against an independent reference.

Most references are Polars' own SQL engine (``pl.SQLContext``) over the same data; Spark-only
syntax uses hand-written Polars references. Results are compared by position (column names of
unaliased expressions differ between engines), order-insensitively unless the query ends with a
total ``ORDER BY``.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polaray as pr

from .test_frame_api import CUSTS, ORDERS

DIMS = pl.DataFrame(
    {"tier": [0, 1, 2], "label": ["bronze", "silver", "gold"], "discount": [0.0, 0.05, 0.1]}
)


@pytest.fixture(scope="module")
def s() -> pr.Session:
    session = pr.Session(configure_logs=False)
    session.register("orders", ORDERS)
    session.register("custs", CUSTS)
    session.register("dims", DIMS)
    return session


@pytest.fixture(scope="module")
def ctx() -> pl.SQLContext:
    return pl.SQLContext(orders=ORDERS, custs=CUSTS, dims=DIMS, eager=True)


# (sql, ordered) — reference: Polars SQL
POLARS_SQL: list[tuple[str, bool]] = [
    # projection & filters
    ("SELECT * FROM orders", False),
    ("SELECT id, amount FROM orders WHERE amount > 50", False),
    ("SELECT id, amount * 2 AS dbl, amount + qty AS s FROM orders", False),
    ("SELECT id FROM orders WHERE status = 'ok' AND qty >= 3", False),
    ("SELECT id FROM orders WHERE status <> 'ok' OR qty = 0", False),
    ("SELECT id FROM orders WHERE NOT (amount > 10)", False),
    ("SELECT id FROM orders WHERE cust IS NULL", False),
    ("SELECT id FROM orders WHERE cust IS NOT NULL AND note IS NULL", False),
    ("SELECT id FROM orders WHERE qty IN (1, 3, 5)", False),
    ("SELECT id FROM orders WHERE qty NOT IN (1, 3, 5)", False),
    ("SELECT id FROM orders WHERE amount BETWEEN 10 AND 20", False),
    ("SELECT id FROM orders WHERE amount NOT BETWEEN 10 AND 90", False),
    ("SELECT id FROM orders WHERE status LIKE 'o%'", False),
    ("SELECT id FROM orders WHERE status LIKE '%nd'", False),
    ("SELECT id FROM orders WHERE status LIKE '%ef%'", False),
    ("SELECT id FROM orders WHERE status LIKE 'b_d'", False),
    ("SELECT id FROM orders WHERE status NOT LIKE 'b%'", False),
    ("SELECT id FROM orders WHERE status ILIKE 'OK'", False),
    ("SELECT DISTINCT status FROM orders", False),
    ("SELECT DISTINCT status, qty FROM orders", False),
    # expressions & functions
    ("SELECT id, CASE WHEN amount > 80 THEN 'hi' WHEN amount > 30 THEN 'mid' ELSE 'lo' END AS b FROM orders", False),
    ("SELECT id, CASE status WHEN 'ok' THEN 1 WHEN 'bad' THEN 2 ELSE 3 END AS c FROM orders", False),
    ("SELECT id, COALESCE(cust, -1) AS c FROM orders", False),
    ("SELECT id, NULLIF(qty, 0) AS q FROM orders", False),
    ("SELECT id, UPPER(status) AS u, LOWER(status) AS l, LENGTH(status) AS n FROM orders", False),
    ("SELECT id, TRIM(note) AS t FROM orders WHERE note IS NOT NULL", False),
    ("SELECT id, SUBSTRING(status, 1, 2) AS sub FROM orders", False),
    ("SELECT id, ABS(amount - 50) AS a, ROUND(amount / 3, 2) AS r FROM orders", False),
    ("SELECT id, FLOOR(amount) AS f, CEIL(amount) AS c FROM orders", False),
    ("SELECT id, SQRT(amount) AS sq FROM orders WHERE amount > 0", False),
    ("SELECT id, qty % 4 AS m FROM orders", False),
    ("SELECT id, GREATEST(amount, qty) AS g, LEAST(amount, qty) AS l FROM orders", False),
    ("SELECT id, CAST(amount AS INT) AS i, CAST(qty AS DOUBLE) AS d FROM orders", False),
    ("SELECT id, CAST(id AS VARCHAR) AS s FROM orders", False),
    ("SELECT id, EXTRACT(YEAR FROM ts) AS y, EXTRACT(MONTH FROM ts) AS m, EXTRACT(DAY FROM ts) AS d FROM orders", False),
    ("SELECT id, EXTRACT(HOUR FROM ts) AS h FROM orders", False),
    ("SELECT id, CONCAT(status, '-', CAST(qty AS VARCHAR)) AS k FROM orders", False),
    # aggregation
    ("SELECT COUNT(*) FROM orders", False),
    ("SELECT COUNT(cust), COUNT(note) FROM orders", False),
    ("SELECT SUM(amount), AVG(amount), MIN(amount), MAX(amount) FROM orders", False),
    ("SELECT status, COUNT(*) AS n FROM orders GROUP BY status", False),
    ("SELECT status, qty, SUM(amount) AS t FROM orders GROUP BY status, qty", False),
    ("SELECT status, AVG(amount) AS a, MAX(qty) AS m FROM orders GROUP BY status HAVING AVG(amount) > 40", False),
    ("SELECT cust, COUNT(*) AS n FROM orders GROUP BY cust HAVING COUNT(*) >= 20", False),
    ("SELECT status, COUNT(DISTINCT qty) AS d FROM orders GROUP BY status", False),
    ("SELECT status, SUM(amount) / COUNT(*) AS avg_ticket FROM orders GROUP BY status", False),
    ("SELECT status, MEDIAN(amount) AS md FROM orders GROUP BY status", False),
    ("SELECT status, STDDEV(amount) AS sd FROM orders GROUP BY status", False),
    ("SELECT qty % 3 AS bucket, COUNT(*) AS n FROM orders GROUP BY qty % 3", False),
    ("SELECT status, SUM(CASE WHEN qty > 4 THEN 1 ELSE 0 END) AS big FROM orders GROUP BY status", False),
    # ordering & limits
    ("SELECT id, amount FROM orders ORDER BY amount DESC, id ASC LIMIT 10", True),
    ("SELECT id FROM orders ORDER BY id LIMIT 5 OFFSET 10", True),
    ("SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY n DESC, status", True),
    ("SELECT id, cust FROM orders ORDER BY cust NULLS FIRST, id LIMIT 8", True),
    ("SELECT id, cust FROM orders ORDER BY cust DESC NULLS LAST, id LIMIT 8", True),
    # joins
    ("SELECT o.id, c.name FROM orders o JOIN custs c ON o.cust = c.cust", False),
    ("SELECT o.id, c.name FROM orders o LEFT JOIN custs c ON o.cust = c.cust", False),
    ("SELECT o.id, c.name FROM orders o RIGHT JOIN custs c ON o.cust = c.cust", False),
    ("SELECT o.id, c.cust FROM orders o FULL JOIN custs c ON o.cust = c.cust", False),
    ("SELECT o.id, c.name FROM orders o INNER JOIN custs c ON o.cust = c.cust AND c.tier = 1", False),
    ("SELECT o.id, c.name, d.label FROM orders o JOIN custs c ON o.cust = c.cust JOIN dims d ON c.tier = d.tier", False),
    ("SELECT c.name, COUNT(*) AS n, SUM(o.amount) AS t FROM orders o JOIN custs c ON o.cust = c.cust GROUP BY c.name", False),
    ("SELECT o.id, c.name FROM orders o, custs c WHERE o.cust = c.cust AND o.amount > 50", False),
    ("SELECT o.id FROM orders o JOIN custs c ON o.cust = c.cust WHERE c.name = 'c4'", False),
    ("SELECT a.id, b.id AS other FROM orders a JOIN orders b ON a.id = b.id + 1 WHERE a.id < 20", False),
    # subqueries / CTEs / set ops
    ("SELECT id FROM orders WHERE cust IN (SELECT cust FROM custs WHERE tier = 2)", False),
    ("SELECT id FROM orders WHERE amount > (SELECT AVG(amount) FROM orders)", False),
    ("SELECT t.status, t.n FROM (SELECT status, COUNT(*) AS n FROM orders GROUP BY status) t WHERE t.n > 100", False),
    ("WITH big AS (SELECT * FROM orders WHERE amount > 60) SELECT status, COUNT(*) AS n FROM big GROUP BY status", False),
    ("WITH a AS (SELECT cust FROM orders), b AS (SELECT cust FROM custs) SELECT COUNT(*) FROM a JOIN b ON a.cust = b.cust", False),
    ("SELECT cust FROM orders UNION ALL SELECT cust FROM custs", False),
    ("SELECT cust FROM orders UNION SELECT cust FROM custs", False),
    ("SELECT cust FROM orders INTERSECT SELECT cust FROM custs", False),
    ("SELECT cust FROM orders EXCEPT SELECT cust FROM custs", False),
    # windows
    ("SELECT id, ROW_NUMBER() OVER (PARTITION BY status ORDER BY amount DESC, id) AS rn FROM orders", False),
    ("SELECT id, RANK() OVER (PARTITION BY status ORDER BY qty) AS r FROM orders", False),
    ("SELECT id, DENSE_RANK() OVER (PARTITION BY status ORDER BY qty DESC) AS r FROM orders", False),
    ("SELECT id, SUM(amount) OVER (PARTITION BY status) AS tot, COUNT(*) OVER (PARTITION BY qty) AS n FROM orders", False),
    ("SELECT id, LAG(amount, 1) OVER (PARTITION BY status ORDER BY id) AS prev, LEAD(amount, 2) OVER (PARTITION BY status ORDER BY id) AS nxt FROM orders", False),
    ("SELECT id, AVG(amount) OVER (PARTITION BY cust) AS a FROM orders WHERE cust IS NOT NULL", False),
    ("SELECT status, n, RANK() OVER (ORDER BY n DESC) AS r FROM (SELECT status, COUNT(*) AS n FROM orders GROUP BY status) t", False),
]  # fmt: skip


def _norm(df: pl.DataFrame) -> pl.DataFrame:
    df = df.rename({c: f"c{i}" for i, c in enumerate(df.columns)})
    return df.with_columns(
        [pl.col(c).cast(pl.Float64) for c, t in df.schema.items() if t.is_numeric()]
    )


def _check(got: pl.DataFrame, exp: pl.DataFrame, ordered: bool) -> None:
    assert got.width == exp.width, (got.columns, exp.columns)
    g, e = _norm(got), _norm(exp)
    if not ordered:
        g, e = g.sort(g.columns, nulls_last=True), e.sort(e.columns, nulls_last=True)
    assert_frame_equal(g, e, check_exact=False, check_dtypes=False)


@pytest.mark.parametrize(
    ("sql", "ordered"), POLARS_SQL, ids=[f"q{i:02d}" for i in range(len(POLARS_SQL))]
)
def test_against_polars_sql(sql: str, ordered: bool, s: pr.Session, ctx: pl.SQLContext) -> None:
    _check(s.sql(sql).collect(), ctx.execute(sql), ordered)


# Spark-specific syntax: hand-written Polars references
ORD, CST = ORDERS, CUSTS
SPARK_ONLY: list[tuple[str, Callable[[], pl.DataFrame], bool]] = [
    (
        "SELECT id, amount, SUM(amount) OVER (PARTITION BY status ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS r3 FROM orders",
        lambda: ORD.select("id", "amount", r3=pl.col("amount").rolling_sum(3, min_samples=1).over("status", order_by="id")),
        False,
    ),
    (
        "SELECT id, SUM(qty) OVER (PARTITION BY status ORDER BY id ROWS UNBOUNDED PRECEDING) AS cs FROM orders",
        lambda: ORD.select("id", cs=pl.col("qty").cum_sum().over("status", order_by="id")),
        False,
    ),
    (
        "SELECT id, FIRST_VALUE(amount) OVER (PARTITION BY status ORDER BY id) AS f FROM orders",
        lambda: ORD.select("id", f=pl.col("amount").first().over("status", order_by="id")),
        False,
    ),
    (
        "SELECT status, COUNT(*) FILTER (WHERE qty > 4) AS big, SUM(amount) FILTER (WHERE qty < 2) AS small FROM orders GROUP BY status",
        lambda: ORD.group_by("status").agg(
            big=(pl.col("qty") > 4).sum(), small=pl.col("amount").filter(pl.col("qty") < 2).sum()
        ),
        False,
    ),
    (
        "SELECT status, COUNT_IF(qty = 0) AS z FROM orders GROUP BY status",
        lambda: ORD.group_by("status").agg(z=(pl.col("qty") == 0).sum()),
        False,
    ),
    (
        "SELECT id FROM orders o WHERE EXISTS (SELECT 1 FROM custs c WHERE c.cust = o.cust AND c.tier = 0)",
        lambda: ORD.join(CST.filter(pl.col("tier") == 0), on="cust", how="semi").select("id"),
        False,
    ),
    (
        "SELECT id FROM orders o WHERE NOT EXISTS (SELECT 1 FROM custs c WHERE c.cust = o.cust)",
        lambda: ORD.join(CST, on="cust", how="anti").select("id"),
        False,
    ),
    (
        "SELECT id FROM orders WHERE cust NOT IN (SELECT cust FROM custs)",
        lambda: ORD.filter(pl.col("cust").is_not_null()).join(CST, on="cust", how="anti").select("id"),
        False,
    ),
    (  # a semi join exposes the left side's columns only
        "SELECT o.id FROM orders o LEFT SEMI JOIN custs c ON o.cust = c.cust",
        lambda: ORD.join(CST, on="cust", how="semi").select("id"),
        False,
    ),
    (
        "SELECT id, cust FROM orders o JOIN custs c USING (cust)",
        lambda: ORD.join(CST, on="cust").select("id", "cust"),
        False,
    ),
    (
        "SELECT * FROM orders FULL JOIN custs USING (cust) WHERE id < 5 OR id IS NULL",
        lambda: ORD.join(CST, on="cust", how="full", coalesce=True)
        .filter((pl.col("id") < 5) | pl.col("id").is_null())
        .select("cust", "id", "amount", "qty", "status", "ts", "note", "name", "tier", "amount_right"),
        False,
    ),
    (
        "SELECT status, qty, COUNT(*) AS n FROM orders GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2 LIMIT 5",
        lambda: ORD.group_by("status", "qty").agg(n=pl.len()).sort(["n", "status", "qty"], descending=[True, False, False]).head(5),
        True,
    ),
    (
        "SELECT qty AS q, COUNT(*) AS n FROM orders GROUP BY q ORDER BY q",
        lambda: ORD.group_by(q=pl.col("qty")).agg(n=pl.len()).sort("q"),
        True,
    ),
    (
        "SELECT id, DATE_TRUNC('DAY', ts) AS d, DAYOFWEEK(ts) AS dow FROM orders",
        lambda: ORD.select("id", d=pl.col("ts").dt.truncate("1d"), dow=(pl.col("ts").dt.weekday() % 7 + 1).cast(pl.Int32)),
        False,
    ),
    (
        "SELECT id, DATEDIFF(ts, TIMESTAMP '2024-01-01 00:00:00') AS days FROM orders",
        lambda: ORD.select("id", days=(pl.col("ts").cast(pl.Date) - pl.lit(dt.date(2024, 1, 1))).dt.total_days().cast(pl.Int32)),
        False,
    ),
    (
        "SELECT id FROM orders WHERE ts >= '2024-02-01' AND ts < '2024-02-03'",
        lambda: ORD.filter((pl.col("ts") >= dt.datetime(2024, 2, 1)) & (pl.col("ts") < dt.datetime(2024, 2, 3))).select("id"),
        False,
    ),
    (
        "SELECT id, IF(qty > 4, 'many', 'few') AS m, NVL(cust, 0) AS c FROM orders",
        lambda: ORD.select("id", m=pl.when(pl.col("qty") > 4).then(pl.lit("many")).otherwise(pl.lit("few")), c=pl.col("cust").fill_null(0)),
        False,
    ),
    (
        "SELECT id, amount DIV 10 AS tens FROM orders",
        lambda: ORD.select("id", tens=pl.col("amount") // 10),
        False,
    ),
    (
        "SELECT id, cust <=> 7 AS same FROM orders",
        lambda: ORD.select("id", same=(pl.col("cust") == 7).fill_null(False)),
        False,
    ),
    (
        "SELECT * FROM VALUES (1, 'a'), (2, 'b') AS t(k, v) ORDER BY k",
        lambda: pl.DataFrame({"k": [1, 2], "v": ["a", "b"]}),
        True,
    ),
    (
        "SELECT o.*, c.name FROM orders o JOIN custs c ON o.cust = c.cust",
        lambda: ORD.join(CST.select("cust", "name"), on="cust", coalesce=False).select(*ORD.columns, "name"),
        False,
    ),
    (  # mixed ASC/DESC window keys: an unsigned COUNT(*) key ...
        "SELECT status, qty, n, ROW_NUMBER() OVER (PARTITION BY status ORDER BY n DESC, qty) AS rn FROM (SELECT status, qty, COUNT(*) AS n FROM orders WHERE id % 5 <> 0 OR qty < 4 GROUP BY status, qty) t",
        lambda: ORD.filter((pl.col("id") % 5 != 0) | (pl.col("qty") < 4)).group_by("status", "qty").agg(n=pl.len())
        .sort(["status", "n", "qty"], descending=[False, True, False])
        .with_columns(rn=pl.int_range(1, pl.len() + 1).over("status")),
        False,
    ),
    (  # ... and a string key
        "SELECT id, ROW_NUMBER() OVER (PARTITION BY qty ORDER BY status DESC, id) AS rn FROM orders",
        lambda: ORD.sort(["qty", "status", "id"], descending=[False, True, False])
        .select("id", rn=pl.int_range(1, pl.len() + 1).over("qty")),
        False,
    ),
]  # fmt: skip


@pytest.mark.parametrize(
    ("sql", "ref", "ordered"), SPARK_ONLY, ids=[f"spark{i:02d}" for i in range(len(SPARK_ONLY))]
)
def test_spark_syntax(
    sql: str, ref: Callable[[], pl.DataFrame], ordered: bool, s: pr.Session
) -> None:
    _check(s.sql(sql).collect(), ref(), ordered)


# ----------------------------------------------------------------------------- API behaviour
def test_sql_and_dataframe_api_mix(s: pr.Session) -> None:
    big = s.sql("SELECT * FROM orders WHERE amount > 50")
    out = big.group_by("status").agg(n=pr.len()).sort("status").collect()
    s.register("big_orders", big)
    via_sql = s.sql(
        "SELECT status, COUNT(*) AS n FROM big_orders GROUP BY status ORDER BY status"
    ).collect()
    assert_frame_equal(out, via_sql, check_dtypes=False)
    s.unregister("big_orders")


def test_temp_views_explain_describe_show(s: pr.Session) -> None:
    s.sql(
        "CREATE OR REPLACE TEMP VIEW ok_orders AS SELECT id, amount FROM orders WHERE status = 'ok'"
    )
    assert (
        s.sql("SELECT COUNT(*) AS n FROM ok_orders").collect()["n"][0]
        == ORDERS.filter(pl.col("status") == "ok").height
    )
    text = s.sql("EXPLAIN SELECT id FROM ok_orders WHERE amount > 90")
    assert isinstance(text, str) and "filter=" in text
    analyzed = s.sql("EXPLAIN ANALYZE SELECT COUNT(*) FROM ok_orders")
    assert "== Execution profile ==" in analyzed and "engine=local" in analyzed
    assert "op Aggregate" in analyzed  # per-operator rows/time (profile mode)
    desc = s.sql("DESCRIBE ok_orders").collect()
    assert desc["col_name"].to_list() == ["id", "amount"]
    assert "ok_orders" in s.sql("SHOW VIEWS").collect()["view"].to_list()
    s.sql("DROP VIEW ok_orders")
    assert "ok_orders" not in s.views


def test_multiple_statements_return_last(s: pr.Session) -> None:
    out = s.sql(
        "CREATE OR REPLACE TEMP VIEW v1 AS SELECT 1 AS a; SELECT a + 1 AS b FROM v1"
    ).collect()
    assert out["b"].to_list() == [2]


@pytest.mark.parametrize(
    ("sql", "match"),
    [
        ("SELECT nope FROM orders", "nope"),
        ("SELECT id FROM orders o JOIN custs c ON o.cust = c.cust WHERE amount_x > 1", "amount_x"),
        ("SELECT cust FROM orders o JOIN custs c ON o.cust = c.cust", "ambiguous"),
        ("SELECT status, amount FROM orders GROUP BY status", "GROUP BY"),
        ("SELECT id, id FROM orders", "duplicate output"),
        ("SELECT * FROM orders o JOIN orders o ON o.id = o.id", "duplicate table alias"),
        ("SELECT id FROM orders WHERE SUM(amount) > 1", "not allowed"),
        ("SELECT FOO(id) FROM orders", "unsupported"),
        ("SELEC id FROM orders", "parse error|unsupported"),
        (
            "SELECT id FROM orders o LEFT JOIN custs c ON o.cust = c.cust AND o.qty > 1",
            "ON condition",
        ),
        ("SELECT cust FROM orders INTERSECT ALL SELECT cust FROM custs", "ALL"),
    ],
)
def test_sql_errors(s: pr.Session, sql: str, match: str) -> None:
    with pytest.raises((pr.PlanningError, pr.ColumnNotFoundError), match=match):
        s.sql(sql).collect()


def test_corpus_size() -> None:
    assert len(POLARS_SQL) + len(SPARK_ONLY) >= 80
