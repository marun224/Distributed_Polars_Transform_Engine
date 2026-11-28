"""Phase 1 exit criteria on the live table (run with the REST catalog + MinIO available).

* filtered/projected reads equal pyiceberg's own reader for the same filter;
* partition, metrics and row-group pruning are visible in the planning report / read metrics;
* row-group splitting returns identical results.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest
from pyiceberg.table import Table

from polaray.config import PolarayConfig
from polaray.iceberg.catalog import connect_catalog, load_table
from polaray.iceberg.scan import read_table
from polaray.iceberg.scan_planner import plan_scan
from polaray.plan.expressions import col

pytestmark = pytest.mark.integration

COLS = ["tpep_pickup_datetime", "PULocationID", "total_amount"]
LO, HI = dt.datetime(2024, 3, 4), dt.datetime(2024, 3, 6)


@pytest.fixture(scope="module")
def nyc(live_config: PolarayConfig) -> Table:
    return load_table(connect_catalog(live_config), "nyc.yellow_tripdata", live_config)


def test_matches_pyiceberg_reader(nyc: Table, live_config: PolarayConfig) -> None:
    pred = (
        (col("tpep_pickup_datetime") >= LO)
        & (col("tpep_pickup_datetime") < HI)
        & col("PULocationID").is_in([132, 138, 161])
    )
    ours = read_table(nyc, live_config, columns=COLS, filter=pred).frame
    ref = nyc.scan(
        row_filter=(
            f"tpep_pickup_datetime >= '{LO.isoformat()}' AND "
            f"tpep_pickup_datetime < '{HI.isoformat()}' AND PULocationID IN (132, 138, 161)"
        ),
        selected_fields=tuple(COLS),
    ).to_arrow()
    theirs = pl.from_arrow(ref)
    assert isinstance(theirs, pl.DataFrame)
    assert ours.height > 0
    assert ours.sort(COLS).equals(theirs.select(COLS).sort(COLS))


def test_partition_and_row_group_pruning_reported(nyc: Table, live_config: PolarayConfig) -> None:
    pred = (col("tpep_pickup_datetime") >= LO) & (col("tpep_pickup_datetime") < HI)
    res = read_table(nyc, live_config, columns=["PULocationID"], filter=pred)
    r = res.plan.report
    assert r.filter_fully_pushed
    assert r.files_pruned_by_partition >= r.data_files_total - 3
    assert r.bytes_selected < r.bytes_total
    assert res.metrics.row_groups_pruned > 0  # two days out of a month


def test_whole_month_is_residual_free(nyc: Table, live_config: PolarayConfig) -> None:
    pred = (col("tpep_pickup_datetime") >= "2024-02-01") & (
        col("tpep_pickup_datetime") < "2024-03-01"
    )
    plan = plan_scan(nyc, columns=["VendorID"], predicate=pred, settings=live_config.execution)
    assert plan.report.files_selected >= 1
    assert plan.report.files_residual_free == plan.report.files_selected


def test_row_group_splits_equal_counts(nyc: Table, live_config: PolarayConfig) -> None:
    pred = col("tpep_pickup_datetime").is_between("2024-05-01", "2024-05-31")
    base = read_table(nyc, live_config, columns=["VendorID"], filter=pred)
    small = live_config.model_copy(
        update={
            "execution": live_config.execution.model_copy(update={"target_split_bytes": 8 << 20})
        }
    )
    split = read_table(nyc, small, columns=["VendorID"], filter=pred)
    assert split.plan.report.slices > base.plan.report.slices
    assert split.frame.height == base.frame.height
    assert split.frame["VendorID"].sum() == base.frame["VendorID"].sum()


def test_time_travel_to_first_snapshot(nyc: Table, live_config: PolarayConfig) -> None:
    first = min(nyc.metadata.snapshots, key=lambda s: s.timestamp_ms)
    plan = plan_scan(nyc, snapshot_id=first.snapshot_id, settings=live_config.execution)
    current = plan_scan(nyc, settings=live_config.execution)
    assert plan.report.snapshot_id == first.snapshot_id
    assert plan.report.records_total <= current.report.records_total
