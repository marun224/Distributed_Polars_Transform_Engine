"""Phase 6 exit criteria on the live REST catalog + MinIO.

SQL queries over ``nyc.yellow_tripdata`` (read only) must equal the same query written with the
DataFrame API and keep their pushdowns; SQL DDL/DML runs against a fresh table in
``polaray_test`` (dropped with purge at the end), locally and on Ray.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Iterator

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig

pytestmark = pytest.mark.integration

NS = "polaray_test"
TAXI = "nyc.yellow_tripdata"
LO, HI = dt.datetime(2024, 4, 1), dt.datetime(2024, 4, 8)


@pytest.fixture(scope="module")
def s(live_config: PolarayConfig) -> pr.Session:
    session = pr.Session(live_config, configure_logs=False)
    session.create_namespace(NS)
    return session


@pytest.fixture(scope="module")
def ident(s: pr.Session) -> Iterator[str]:
    name = f"{NS}.sql_{uuid.uuid4().hex[:8]}"
    yield name
    if s.table_exists(name):
        s.drop_table(name, purge=True)


def test_sql_matches_api_with_pushdowns(s: pr.Session) -> None:
    sql = f"""
        SELECT PULocationID AS zone, COUNT(*) AS trips, SUM(total_amount) AS revenue,
               AVG(tip_amount) AS avg_tip
        FROM {TAXI}
        WHERE tpep_pickup_datetime >= '2024-04-01' AND tpep_pickup_datetime < '2024-04-08'
          AND trip_distance > 0
        GROUP BY PULocationID
        ORDER BY revenue DESC
        LIMIT 10
    """
    plan = s.sql(sql).explain(iceberg=True)
    scan = plan.split("IcebergScan", 1)[1]
    assert "filter=" in scan and "TopN n=10" in plan
    got = s.sql(sql).collect()
    api = (
        s.table(TAXI)
        .filter(
            (col("tpep_pickup_datetime") >= LO)
            & (col("tpep_pickup_datetime") < HI)
            & (col("trip_distance") > 0)
        )
        .group_by("PULocationID")
        .agg(trips=pr.len(), revenue=col("total_amount").sum(), avg_tip=col("tip_amount").mean())
        .sort("revenue", descending=True)
        .head(10)
        .rename({"PULocationID": "zone"})
        .collect()
    )
    assert_frame_equal(got, api, check_dtypes=False)


def test_sql_window_and_join_on_taxi(s: pr.Session) -> None:
    sql = f"""
        WITH daily AS (
            SELECT CAST(tpep_pickup_datetime AS DATE) AS d, PULocationID AS zone,
                   COUNT(*) AS trips
            FROM {TAXI}
            WHERE tpep_pickup_datetime >= '2024-04-01' AND tpep_pickup_datetime < '2024-04-08'
            GROUP BY 1, 2
        ),
        ranked AS (
            SELECT d, zone, trips, ROW_NUMBER() OVER (PARTITION BY d ORDER BY trips DESC, zone) AS rn
            FROM daily
        )
        SELECT r.d, r.zone, r.trips, t.total
        FROM ranked r
        JOIN (SELECT d, SUM(trips) AS total FROM daily GROUP BY d) t ON r.d = t.d
        WHERE r.rn <= 3
        ORDER BY r.d, r.rn
    """
    got = s.sql(sql).collect()
    week = (
        s.table(TAXI)
        .filter((col("tpep_pickup_datetime") >= LO) & (col("tpep_pickup_datetime") < HI))
        .select("tpep_pickup_datetime", "PULocationID")
        .collect()
    )
    daily = week.group_by(
        d=pl.col("tpep_pickup_datetime").dt.date(), zone=pl.col("PULocationID")
    ).agg(trips=pl.len())
    totals = daily.group_by("d").agg(total=pl.col("trips").sum())
    expected = (
        daily.sort(["d", "trips", "zone"], descending=[False, True, False])
        .group_by("d", maintain_order=True)
        .head(3)
        .join(totals, on="d")
        .select("d", "zone", "trips", "total")
    )
    assert got.height == 21
    assert_frame_equal(got, expected, check_dtypes=False)


def test_sql_write_lifecycle(s: pr.Session, ident: str) -> None:
    s.sql(
        f"""
        CREATE TABLE {ident}
        USING iceberg
        PARTITIONED BY (hours(pickup), bucket(4, zone))
        AS SELECT VendorID * 10000000 + ROW_NUMBER() OVER (
                      PARTITION BY VendorID ORDER BY tpep_pickup_datetime) AS trip_id,
                  tpep_pickup_datetime AS pickup, PULocationID AS zone,
                  fare_amount, total_amount
           FROM {TAXI}
           WHERE tpep_pickup_datetime BETWEEN '2024-03-05' AND '2024-03-05 23:59:59'
        """
    )
    base = s.table(ident).collect().sort("trip_id")
    assert base.height > 1000 and base["trip_id"].n_unique() == base.height
    first = s.iceberg_table(ident).current_snapshot_id

    s.sql(f"DELETE FROM {ident} WHERE pickup < '2024-03-05 06:00:00' OR fare_amount <= 0")
    s.sql(f"UPDATE {ident} SET total_amount = total_amount * 1.1 WHERE zone = 132")
    picked = base.filter(pl.col("pickup") >= dt.datetime(2024, 3, 5, 6)).head(2)
    s.register(
        "chg",
        pl.concat(
            [
                picked.select("trip_id", total_amount=pl.lit(0.0)),
                pl.DataFrame({"trip_id": [999_999_999], "total_amount": [1.0]}),
            ],
            how="vertical_relaxed",
        ),
    )
    s.sql(
        f"""
        MERGE INTO {ident} t USING chg c ON t.trip_id = c.trip_id
        WHEN MATCHED THEN UPDATE SET total_amount = c.total_amount
        WHEN NOT MATCHED THEN INSERT (trip_id, zone, total_amount) VALUES (c.trip_id, 0, 1.0)
        """
    )
    s.unregister("chg")

    kept = base.filter(
        (pl.col("pickup") >= dt.datetime(2024, 3, 5, 6)) & (pl.col("fare_amount") > 0)
    ).with_columns(
        pl.when(pl.col("zone") == 132)
        .then(pl.col("total_amount") * 1.1)
        .otherwise(pl.col("total_amount"))
        .alias("total_amount")
    )
    kept = kept.with_columns(
        pl.when(pl.col("trip_id").is_in(picked["trip_id"].to_list()))
        .then(0.0)
        .otherwise(pl.col("total_amount"))
        .alias("total_amount")
    )
    got = s.table(ident).collect().sort("trip_id")
    assert got.filter(pl.col("trip_id") == 999_999_999).height == 1
    assert_frame_equal(
        got.filter(pl.col("trip_id") != 999_999_999), kept.sort("trip_id"), check_exact=False
    )

    old = s.sql(f"SELECT COUNT(*) AS n FROM {ident} VERSION AS OF {first}").collect()
    assert old["n"].item() == base.height
    assert ident.split(".")[1] in s.sql(f"SHOW TABLES IN {NS}").collect()["table"].to_list()


def test_sql_on_ray(live_config: PolarayConfig, ident: str) -> None:
    cfg = live_config.model_copy(
        update={
            "ray": live_config.ray.model_copy(
                update={"num_cpus": 4, "object_store_memory_bytes": 400 * 1024 * 1024}
            ),
            "execution": live_config.execution.model_copy(update={"engine": "ray"}),
        }
    )
    with pr.Session(cfg, configure_logs=False) as rs:
        sql = f"""
            SELECT zone, COUNT(*) AS trips, ROUND(SUM(total_amount), 2) AS revenue
            FROM {ident} GROUP BY zone ORDER BY trips DESC, zone LIMIT 20
        """
        res = rs.sql(sql).execute()
        assert res.engine == "ray"
        local = rs.sql(sql).collect(engine="local")
        assert_frame_equal(res.frame, local)
        rs.sql(f"DELETE FROM {ident} WHERE zone = 0")
        assert (
            rs.sql(f"SELECT COUNT(*) AS n FROM {ident} WHERE zone = 0").collect()["n"].item() == 0
        )
        rs.sql(f"DROP TABLE {ident} PURGE")
        assert not rs.table_exists(ident)
