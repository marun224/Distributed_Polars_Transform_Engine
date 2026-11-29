"""SQL statements against a hermetic Iceberg catalog: DDL, writes, CoW DML, time travel, SHOW.

Every statement's effect is checked against the same change made with plain Polars.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from pyiceberg.catalog.sql import SqlCatalog

import polaray as pr
from polaray.config import PolarayConfig
from polaray.errors import PlanningError

BASE = pl.DataFrame(
    {
        "id": list(range(60)),
        "cat": [("a", "b", "c")[i % 3] for i in range(60)],
        "ts": [dt.datetime(2024, 1, 1) + dt.timedelta(hours=11 * i) for i in range(60)],
        "amount": [float(i) for i in range(60)],
        "note": [None if i % 4 else f"n{i}" for i in range(60)],
    }
)


@pytest.fixture
def s(tmp_path: Path) -> pr.Session:
    (tmp_path / "wh").mkdir()
    cat = SqlCatalog(
        "q",
        uri=f"sqlite:///{(tmp_path / 'c.db').as_posix()}",
        warehouse=(tmp_path / "wh").as_uri(),
        **{"py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"},
    )
    cat.create_namespace("db")
    session = pr.Session(
        PolarayConfig(write={"commit_backoff_ms": 1}), catalog=cat, configure_logs=False
    )
    session.register("base", BASE)
    return session


@pytest.fixture
def t(s: pr.Session) -> str:
    s.sql("CREATE TABLE db.t USING iceberg PARTITIONED BY (cat, months(ts)) AS SELECT * FROM base")
    return "db.t"


def rows(s: pr.Session, ident: str = "db.t") -> pl.DataFrame:
    return s.table(ident).collect().sort("id")


# ---------------------------------------------------------------- DDL
def test_create_table_with_columns_and_transforms(s: pr.Session) -> None:
    s.sql(
        """
        CREATE TABLE db.events (
            id BIGINT NOT NULL, cat STRING, ts TIMESTAMP, local_ts TIMESTAMP_NTZ,
            amount DOUBLE, flag BOOLEAN
        ) USING iceberg
        PARTITIONED BY (bucket(4, id), days(ts), truncate(2, cat))
        TBLPROPERTIES ('write.target-file-size-bytes' = '1048576')
        """
    )
    handle = s.iceberg_table("db.events")
    # Spark TIMESTAMP is zoned (Iceberg timestamptz); TIMESTAMP_NTZ is naive
    assert handle.schema == pl.Schema(
        {"id": pl.Int64, "cat": pl.String, "ts": pl.Datetime("us", "UTC"),
         "local_ts": pl.Datetime("us"), "amount": pl.Float64, "flag": pl.Boolean}
    )  # fmt: skip
    ice = s.catalog.load_table("db.events")
    assert ice.schema().find_field("id").required
    transforms = sorted(str(f.transform) for f in ice.spec().fields)
    assert transforms == ["bucket[4]", "day", "truncate[2]"]
    assert ice.properties["write.target-file-size-bytes"] == "1048576"


def test_create_if_not_exists_and_replace(s: pr.Session, t: str) -> None:
    s.sql("CREATE TABLE IF NOT EXISTS db.t (x INT)")  # no-op
    assert rows(s).height == 60
    with pytest.raises(Exception, match="exist"):
        s.sql("CREATE TABLE db.t (x INT)")
    s.sql("CREATE OR REPLACE TABLE db.t AS SELECT id, amount FROM base WHERE id < 5")
    assert rows(s).columns == ["id", "amount"]
    assert rows(s).height == 5


def test_ctas_and_describe(s: pr.Session, t: str) -> None:
    assert_frame_equal(rows(s), BASE)
    ice = s.catalog.load_table(t)
    assert sorted(str(f.transform) for f in ice.spec().fields) == ["identity", "month"]
    desc = s.sql("DESCRIBE db.t").collect()
    assert desc["col_name"].to_list() == BASE.columns
    s.sql("CREATE TABLE db.agg AS SELECT cat, SUM(amount) AS total FROM db.t GROUP BY cat")
    expected = BASE.group_by("cat").agg(pl.col("amount").sum().alias("total")).sort("cat")
    assert_frame_equal(s.table("db.agg").collect().sort("cat"), expected)


def test_use_and_unqualified_names(s: pr.Session, t: str) -> None:
    s.sql("USE db")
    assert s.current_namespace == "db"
    out = s.sql("SELECT COUNT(*) AS n FROM t").collect()
    assert out["n"].item() == 60
    s.sql("CREATE TABLE u AS SELECT 1 AS x")
    assert s.table_exists("db.u")


# ---------------------------------------------------------------- INSERT
def test_insert_select_values_and_column_list(s: pr.Session, t: str) -> None:
    s.sql("INSERT INTO db.t SELECT id + 100, cat, ts, amount, note FROM base WHERE id < 3")
    s.sql("INSERT INTO db.t VALUES (500, 'z', TIMESTAMP '2024-03-01 00:00:00', 1.5, 'v')")
    s.sql("INSERT INTO db.t (id, cat, amount) VALUES (600, 'y', 2.5)")
    out = rows(s)
    assert out.height == 65
    extra = BASE.filter(pl.col("id") < 3).with_columns(pl.col("id") + 100)
    assert_frame_equal(out.filter(pl.col("id").is_between(100, 199)), extra)
    assert out.filter(pl.col("id") == 500).row(0) == (
        500, "z", dt.datetime(2024, 3, 1), 1.5, "v"
    )  # fmt: skip
    assert out.filter(pl.col("id") == 600).row(0) == (600, "y", None, 2.5, None)


def test_insert_wrong_arity(s: pr.Session, t: str) -> None:
    with pytest.raises(PlanningError, match="column"):
        s.sql("INSERT INTO db.t SELECT id FROM base")


def test_insert_overwrite(s: pr.Session, t: str) -> None:
    s.sql("INSERT OVERWRITE db.t SELECT * FROM base WHERE cat = 'a'")
    assert_frame_equal(rows(s), BASE.filter(pl.col("cat") == "a"))


# ---------------------------------------------------------------- CoW DML
def test_delete(s: pr.Session, t: str) -> None:
    s.sql("DELETE FROM db.t WHERE amount > 40 OR note IS NOT NULL")
    expected = BASE.filter(~((pl.col("amount") > 40) | pl.col("note").is_not_null()))
    assert_frame_equal(rows(s), expected)
    s.sql("DELETE FROM db.t")
    assert rows(s).height == 0


def test_delete_with_alias(s: pr.Session, t: str) -> None:
    s.sql("DELETE FROM db.t AS x WHERE x.cat = 'b' AND x.id < 30")
    expected = BASE.filter(~((pl.col("cat") == "b") & (pl.col("id") < 30)))
    assert_frame_equal(rows(s), expected)


def test_update(s: pr.Session, t: str) -> None:
    s.sql("UPDATE db.t SET amount = amount * 2, note = 'u' WHERE cat = 'c' AND id >= 30")
    m = (pl.col("cat") == "c") & (pl.col("id") >= 30)
    expected = BASE.with_columns(
        pl.when(m).then(pl.col("amount") * 2).otherwise(pl.col("amount")).alias("amount"),
        pl.when(m).then(pl.lit("u")).otherwise(pl.col("note")).alias("note"),
    )
    assert_frame_equal(rows(s), expected)


def test_update_moves_partition(s: pr.Session, t: str) -> None:
    s.sql("UPDATE db.t SET cat = 'a' WHERE cat = 'b'")
    out = rows(s)
    assert set(out["cat"]) == {"a", "c"}
    assert out.height == 60


def test_merge(s: pr.Session, t: str) -> None:
    changes = pl.DataFrame(
        {
            "id": [1, 2, 3, 100, 101],
            "amount": [-1.0, -2.0, -3.0, 7.0, 8.0],
            "op": ["u", "d", "u", "i", "i"],
        }
    )
    s.register("changes", changes)
    s.sql(
        """
        MERGE INTO db.t AS tgt
        USING changes AS src
        ON tgt.id = src.id
        WHEN MATCHED AND src.op = 'd' THEN DELETE
        WHEN MATCHED THEN UPDATE SET amount = src.amount, note = 'merged'
        WHEN NOT MATCHED THEN INSERT (id, cat, amount) VALUES (src.id, 'new', src.amount)
        """
    )
    out = rows(s)
    assert 2 not in out["id"].to_list()
    assert out.filter(pl.col("id").is_in([1, 3]))["amount"].to_list() == [-1.0, -3.0]
    assert out.filter(pl.col("id").is_in([1, 3]))["note"].to_list() == ["merged", "merged"]
    new = out.filter(pl.col("cat") == "new")
    assert new["id"].to_list() == [100, 101] and new["amount"].to_list() == [7.0, 8.0]
    untouched = out.filter(~pl.col("id").is_in([1, 3, 100, 101]))
    assert_frame_equal(untouched, BASE.filter(~pl.col("id").is_in([1, 2, 3])))


def test_merge_update_all_insert_all_from_subquery(s: pr.Session, t: str) -> None:
    s.sql(
        """
        MERGE INTO db.t t
        USING (SELECT id + 55 AS id, cat, ts, amount + 0.5 AS amount, note FROM base
               WHERE id < 10) s
        ON t.id = s.id
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
        """
    )
    src = BASE.filter(pl.col("id") < 10).with_columns(pl.col("id") + 55, pl.col("amount") + 0.5)
    expected = pl.concat([BASE.filter(pl.col("id") < 55), src]).sort("id")
    assert_frame_equal(rows(s), expected)


def test_merge_rejects_non_equi_on(s: pr.Session, t: str) -> None:
    s.register("changes", BASE.head(2))
    with pytest.raises(PlanningError, match="MERGE ON"):
        s.sql(
            "MERGE INTO db.t t USING changes c ON t.id < c.id "
            "WHEN MATCHED THEN UPDATE SET amount = 0"
        )


# ---------------------------------------------------------------- time travel & refs
def test_time_travel(s: pr.Session, t: str) -> None:
    first = s.iceberg_table(t).current_snapshot_id
    assert first is not None
    s.sql("DELETE FROM db.t WHERE id < 50")
    assert rows(s).height == 10
    old = s.sql(f"SELECT * FROM db.t VERSION AS OF {first}").collect().sort("id")
    assert_frame_equal(old, BASE)
    s.iceberg_table(t).create_tag("v1", first)
    tagged = s.sql("SELECT COUNT(*) AS n FROM db.t VERSION AS OF 'v1'").collect()
    assert tagged["n"].item() == 60
    future = (dt.datetime.now() + dt.timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    now = s.sql(f"SELECT COUNT(*) AS n FROM db.t TIMESTAMP AS OF '{future}'").collect()
    assert now["n"].item() == 10


# ---------------------------------------------------------------- views, SHOW, DROP, scripts
def test_temp_views(s: pr.Session, t: str) -> None:
    s.sql("CREATE TEMPORARY VIEW big AS SELECT * FROM db.t WHERE amount >= 50")
    assert s.sql("SELECT COUNT(*) AS n FROM big").collect()["n"].item() == 10
    with pytest.raises(PlanningError, match="already exists"):
        s.sql("CREATE TEMP VIEW big AS SELECT 1 AS x")
    s.sql("CREATE OR REPLACE TEMP VIEW big AS SELECT 1 AS x")
    assert s.sql("SELECT * FROM big").collect()["x"].to_list() == [1]
    assert "big" in s.sql("SHOW VIEWS").collect()["view"].to_list()
    s.sql("DROP VIEW big")
    s.sql("DROP VIEW IF EXISTS big")
    with pytest.raises(PlanningError, match="does not exist"):
        s.sql("DROP VIEW big")
    with pytest.raises(PlanningError, match="TEMPORARY"):
        s.sql("CREATE VIEW v AS SELECT 1 AS x")


def test_show_and_drop(s: pr.Session, t: str) -> None:
    assert "db" in s.sql("SHOW NAMESPACES").collect()["namespace"].to_list()
    assert s.sql("SHOW TABLES IN db").collect()["table"].to_list() == ["t"]
    with pytest.raises(PlanningError, match="SHOW TABLES"):
        s.sql("SHOW TABLES")
    s.sql("DROP TABLE db.t PURGE")
    assert not s.table_exists("db.t")
    s.sql("DROP TABLE IF EXISTS db.t")
    with pytest.raises(PlanningError, match="does not exist"):
        s.sql("DROP TABLE db.t")


def test_multi_statement_script(s: pr.Session) -> None:
    out = s.sql(
        """
        CREATE TABLE db.k (id BIGINT, label STRING);
        INSERT INTO db.k VALUES (1, 'a;b'), (2, 'c');
        UPDATE db.k SET label = 'z' WHERE id = 2;
        SELECT * FROM db.k ORDER BY id
        """
    ).collect()
    assert out.rows() == [(1, "a;b"), (2, "z")]


def test_explain(s: pr.Session, t: str) -> None:
    text = s.sql("EXPLAIN SELECT cat, COUNT(*) FROM db.t WHERE cat = 'a' GROUP BY cat")
    assert isinstance(text, str) and "db.t" in text
    analyzed = s.sql("EXPLAIN ANALYZE SELECT COUNT(*) FROM db.t")
    assert "== Execution profile ==" in analyzed


def test_unsupported_statements(s: pr.Session, t: str) -> None:
    with pytest.raises(PlanningError, match="Iceberg"):
        s.sql("CREATE TABLE db.p (x INT) USING parquet")
    with pytest.raises(PlanningError, match=r"parse error|unsupported"):
        s.sql("GRANT SELECT ON db.t TO bob")


def test_merge_source_reads_target(s: pr.Session, t: str) -> None:
    s.sql(
        """
        MERGE INTO db.t t
        USING (SELECT id, 0.0 AS amount FROM db.t WHERE cat = 'a' AND id < 30
               UNION ALL SELECT * FROM VALUES (900, 1.0) AS v(id, amount)) c
        ON t.id = c.id
        WHEN MATCHED THEN UPDATE SET amount = c.amount
        WHEN NOT MATCHED THEN INSERT (id, amount) VALUES (c.id, c.amount)
        """
    )
    m = (pl.col("cat") == "a") & (pl.col("id") < 30)
    expected = BASE.with_columns(pl.when(m).then(0.0).otherwise(pl.col("amount")).alias("amount"))
    out = rows(s)
    assert_frame_equal(out.filter(pl.col("id") != 900), expected)
    assert out.filter(pl.col("id") == 900).row(0) == (900, None, None, 1.0, None)


# ---------------------------------------------------------------- review fixes
def test_insert_overwrite_static_partition_replaces_only_that_partition(
    s: pr.Session, t: str
) -> None:
    # regression: the PARTITION clause used to be ignored → the whole table was replaced
    s.sql(
        "INSERT OVERWRITE db.t PARTITION (cat = 'a') "
        "SELECT id + 1000, ts, amount, note FROM base WHERE cat = 'a' AND id < 9"
    )
    out = rows(s)
    assert_frame_equal(out.filter(pl.col("cat") != "a"), BASE.filter(pl.col("cat") != "a"))
    new_a = BASE.filter((pl.col("cat") == "a") & (pl.col("id") < 9)).with_columns(
        pl.col("id") + 1000
    )
    assert_frame_equal(out.filter(pl.col("cat") == "a"), new_a)


def test_insert_into_static_partition_and_arity(s: pr.Session, t: str) -> None:
    s.sql("INSERT INTO db.t PARTITION (cat = 'z') VALUES (700, NULL, 1.0, 'p')")
    assert rows(s).filter(pl.col("id") == 700).row(0) == (700, "z", None, 1.0, "p")
    with pytest.raises(PlanningError, match="column"):  # cat comes from the clause
        s.sql("INSERT INTO db.t PARTITION (cat = 'z') SELECT * FROM base")


def test_insert_overwrite_dynamic_partition(s: pr.Session, t: str) -> None:
    s.sql("INSERT OVERWRITE db.t PARTITION (cat) SELECT * FROM base WHERE id IN (1, 4)")
    out = rows(s)
    # only (cat='b', month) partitions present in the new rows are replaced
    replaced = BASE.filter(pl.col("id").is_in([1, 4]))
    month = pl.col("ts").dt.truncate("1mo")  # month_start() keeps the time of day
    keys = replaced.select("cat", month).unique()
    kept = BASE.join(keys, left_on=["cat", month], right_on=["cat", "ts"], how="anti")
    assert_frame_equal(out, pl.concat([kept, replaced]).sort("id"))


def test_delete_and_update_with_in_subquery(s: pr.Session, t: str) -> None:
    s.register("bad", pl.DataFrame({"id": [1, 2, 3, None]}))
    s.sql("DELETE FROM db.t WHERE id IN (SELECT id FROM bad WHERE id IS NOT NULL)")
    assert rows(s)["id"].to_list()[:3] == [0, 4, 5]
    s.sql("UPDATE db.t SET amount = 0 WHERE id IN (SELECT id + 4 FROM bad)")
    assert rows(s).filter(pl.col("id").is_in([5, 6, 7]))["amount"].to_list() == [0.0] * 3
    s.sql("DELETE FROM db.t WHERE id NOT IN (SELECT id FROM bad)")  # NULL in set → no match
    assert rows(s).height == 57


def test_create_table_options(s: pr.Session) -> None:
    s.sql("CREATE TABLE db.c (a INT) USING iceberg COMMENT 'demo table'")
    assert s.catalog.load_table("db.c").properties["comment"] == "demo table"
    with pytest.raises(PlanningError, match="LOCATION"):
        s.sql("CREATE TABLE db.l (a INT) USING iceberg LOCATION 'file:///elsewhere'")
    with pytest.raises(PlanningError, match="column list"):
        s.sql("CREATE TABLE db.x (a INT) AS SELECT 1 AS a")
    assert not s.table_exists("db.l") and not s.table_exists("db.x")
