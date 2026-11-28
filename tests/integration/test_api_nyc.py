"""Phase 2 exit criteria on the live taxi table: API queries run locally, explain shows pushdowns,
results equal pyiceberg + plain Polars."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig
from polaray.plan import logical as lp

pytestmark = pytest.mark.integration

LO, HI = dt.datetime(2024, 4, 1), dt.datetime(2024, 4, 8)


@pytest.fixture(scope="module")
def s(live_config: PolarayConfig) -> pr.Session:
    return pr.Session(live_config, configure_logs=False)


@pytest.fixture(scope="module")
def week(s: pr.Session) -> pl.DataFrame:
    """Reference rows for the test week, read by pyiceberg itself."""
    plan = s.table("nyc.yellow_tripdata").plan
    assert isinstance(plan, lp.IcebergScan)
    tbl = plan.source.table
    arrow = tbl.scan(
        row_filter=f"tpep_pickup_datetime >= '{LO.isoformat()}' AND "
        f"tpep_pickup_datetime < '{HI.isoformat()}'",
        selected_fields=("tpep_pickup_datetime", "PULocationID", "total_amount", "tip_amount"),
    ).to_arrow()
    df = pl.from_arrow(arrow)
    assert isinstance(df, pl.DataFrame)
    return df


def _week(trips: pr.DistFrame) -> pr.DistFrame:
    return trips.filter((col("tpep_pickup_datetime") >= LO) & (col("tpep_pickup_datetime") < HI))


def test_top_zones_by_revenue(s: pr.Session, week: pl.DataFrame) -> None:
    q = (
        _week(s.table("nyc.yellow_tripdata"))
        .group_by("PULocationID")
        .agg(trips=pr.len(), revenue=col("total_amount").sum())
        .sort("revenue", descending=True)
        .head(10)
    )
    plan_text = q.explain()
    assert "TopN n=10" in plan_text
    # the filter lives inside the scan; the reader fetches its column itself
    assert "columns=[PULocationID, total_amount]" in plan_text
    assert "filter=" in plan_text.split("IcebergScan", 1)[1]
    expected = (
        week.group_by("PULocationID")
        .agg(trips=pl.len(), revenue=pl.col("total_amount").sum())
        .sort("revenue", descending=True)
        .head(10)
    )
    assert_frame_equal(q.collect(), expected, check_exact=False)


def test_daily_top3_zones_window(s: pr.Session, week: pl.DataFrame) -> None:
    q = (
        _week(s.table("nyc.yellow_tripdata"))
        .group_by(day=col("tpep_pickup_datetime").dt.date(), zone=col("PULocationID"))
        .agg(trips=pr.len())
        .with_columns(rk=col("trips").rank("ordinal", descending=True).over("day"))
        .filter(col("rk") <= 3)
        .sort("day", "rk")
    )
    expected = (
        week.group_by(day=pl.col("tpep_pickup_datetime").dt.date(), zone=pl.col("PULocationID"))
        .agg(trips=pl.len())
        .with_columns(rk=pl.col("trips").rank("ordinal", descending=True).over("day"))
        .filter(pl.col("rk") <= 3)
        .sort("day", "rk")
    )
    got = q.collect()
    assert got.height == 21  # 7 days x 3
    assert_frame_equal(got.select("day", "rk", "trips"), expected.select("day", "rk", "trips"))


def test_count_and_tip_ratio(s: pr.Session, week: pl.DataFrame) -> None:
    trips = _week(s.table("nyc.yellow_tripdata"))
    assert trips.count() == week.height
    ratio = trips.filter(col("total_amount") > 0).select(
        (col("tip_amount").sum() / col("total_amount").sum()).alias("r")
    )
    exp = week.filter(pl.col("total_amount") > 0).select(
        (pl.col("tip_amount").sum() / pl.col("total_amount").sum()).alias("r")
    )
    assert ratio.collect()["r"][0] == pytest.approx(exp["r"][0])


def test_scan_report_shows_pruning(s: pr.Session) -> None:
    res = _week(s.table("nyc.yellow_tripdata")).select("PULocationID").execute()
    (scan,) = res.scans
    assert scan.plan.report.files_pruned_by_partition >= scan.plan.report.data_files_total - 3
    assert scan.metrics.row_groups_pruned > 0
