"""Session + DistFrame over a hermetic local Iceberg catalog: pushdowns reach the scan planner."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from pyiceberg.table import Table

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig

from .conftest import BASE_TS, make_rows, to_polars

MakeTable = Callable[..., Table]


@pytest.fixture
def session(local_catalog, make_table: MakeTable) -> pr.Session:  # type: ignore[no-untyped-def]
    make_table("events", row_group_limit=50)
    return pr.Session(PolarayConfig(), catalog=local_catalog, configure_logs=False)


SOURCE = to_polars(make_rows(0, 1000))


def test_filter_aggregate_with_partition_pruning(session: pr.Session) -> None:
    day = BASE_TS + dt.timedelta(days=1)
    q = (
        session.table("t.events")
        .filter((col("ts") >= day) & (col("ts") < day + dt.timedelta(days=1)))
        .filter(col("cat").is_in(["A", "B"]))
        .group_by("cat")
        .agg(n=pr.len(), total=col("amount").sum())
    )
    res = q.execute()
    expected = (
        SOURCE.filter(
            (pl.col("ts") >= day)
            & (pl.col("ts") < day + dt.timedelta(days=1))
            & pl.col("cat").is_in(["A", "B"])
        )
        .group_by("cat")
        .agg(n=pl.len(), total=pl.col("amount").sum())
    )
    assert_frame_equal(res.frame.sort("cat"), expected.sort("cat"), check_exact=False)
    (scan,) = res.scans
    report = scan.plan.report
    assert report.files_selected == 2  # one day x two categories
    assert report.files_pruned_by_partition == report.data_files_total - 2
    assert report.files_residual_free == 2  # whole day + identity partition → no row filter
    assert scan.plan.output_columns == ("cat", "amount")  # projection pushed down


def test_limit_stops_reading_early(session: pr.Session) -> None:
    res = session.table("t.events").select("id").head(5).execute()
    assert res.frame.height == 5
    (scan,) = res.scans
    assert scan.metrics.slices < scan.plan.report.slices or scan.plan.report.splits == 1


def test_count_reads_single_column(session: pr.Session) -> None:
    t = session.table("t.events")
    assert t.count() == 1000
    res = t.select(pr.len()).execute()
    assert len(res.scans[0].plan.read_columns) == 1


def test_join_iceberg_with_in_memory(session: pr.Session) -> None:
    dims = session.from_polars({"cat": ["A", "B", "C", "D"], "label": ["a", "b", "c", "d"]})
    q = (
        session.table("t.events")
        .filter(col("qty") == 3)
        .join(dims, on="cat")
        .group_by("label")
        .agg(pr.len())
        .sort("label")
    )
    exp = (
        SOURCE.filter(pl.col("qty") == 3)
        .join(pl.DataFrame({"cat": ["A", "B", "C", "D"], "label": ["a", "b", "c", "d"]}), on="cat")
        .group_by("label")
        .agg(pl.len())
        .sort("label")
    )
    assert q.collect().equals(exp)


def test_window_over_iceberg(session: pr.Session) -> None:
    q = (
        session.table("t.events")
        .with_columns(rk=col("amount").rank("ordinal", descending=True).over("cat"))
        .filter(col("rk") == 1)
        .select("cat", "amount")
        .sort("cat")
    )
    exp = (
        SOURCE.with_columns(rk=pl.col("amount").rank("ordinal", descending=True).over("cat"))
        .filter(pl.col("rk") == 1)
        .select("cat", "amount")
        .sort("cat")
    )
    assert q.collect().equals(exp)


def test_time_travel_and_bad_ref(session: pr.Session, local_catalog) -> None:  # type: ignore[no-untyped-def]
    table = local_catalog.load_table("t.events")
    first = table.current_snapshot()
    table.append(make_rows(1000, 200))
    assert session.table("t.events").count() == 1200
    assert session.table("t.events", snapshot_id=first.snapshot_id).count() == 1000
    with pytest.raises(pr.SnapshotNotFoundError):
        session.table("t.events", ref="missing")


def test_explain_with_iceberg_report(session: pr.Session) -> None:
    text = session.table("t.events").filter(col("cat") == "C").select("id").explain(iceberg=True)
    assert "IcebergScan t.events columns=[id] filter=(cat = 'C')" in text
    assert "Iceberg Scan Planning" in text and "data files" in text


def test_catalog_helpers(session: pr.Session) -> None:
    assert "t" in session.list_namespaces()
    assert "t.events" in session.list_tables("t")
