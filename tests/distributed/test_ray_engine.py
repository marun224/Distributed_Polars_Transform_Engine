"""Ray engine: identical results to the local engine, fault tolerance, limits, guards."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from pyiceberg.catalog.sql import SqlCatalog

import polaray as pr
from polaray import col
from polaray.errors import ExecutionError

from ..unit.conftest import BASE_TS, make_rows, to_polars
from ..unit.test_frame_api import CASES, CUSTS, ORDERS
from .conftest import ray_config

pytestmark = pytest.mark.distributed


def _canon(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort(df.columns, nulls_last=True)


# --------------------------------------------------------------------------- differential
@pytest.mark.parametrize(("name", "query", "reference"), CASES, ids=[c[0] for c in CASES])
def test_ray_matches_local(name, query, reference, ray_session: pr.Session) -> None:  # type: ignore[no-untyped-def]
    o, c = ray_session.from_polars(ORDERS), ray_session.from_polars(CUSTS)
    frame = query(o, c)
    got = frame.collect(engine="ray")
    expected = frame.collect(engine="local")
    assert got.schema == expected.schema
    if name in ("sort_head_topn", "sort_nulls_last", "nested_pipeline"):
        assert_frame_equal(got, expected, check_exact=False)
    else:
        assert_frame_equal(_canon(got), _canon(expected), check_exact=False)


def test_narrow_pipeline_runs_on_several_workers(ray_session: pr.Session) -> None:
    o = ray_session.from_polars(ORDERS)
    res = o.filter(col("amount") > 10).with_columns(x=col("qty") * 2).execute(engine="ray")
    (stage,) = res.stages
    assert stage.tasks == 4 and stage.workers >= 2
    assert res.frame.height == ORDERS.filter(pl.col("amount") > 10).height
    assert "MemoryScanStage" in res.profile()


def test_iter_batches_streams_partitions(ray_session: pr.Session) -> None:
    batches = list(ray_session.from_polars(ORDERS).select("id").iter_batches(engine="ray"))
    assert len(batches) == 4
    assert sorted(pl.concat(batches)["id"].to_list()) == list(range(ORDERS.height))


# --------------------------------------------------------------------------- iceberg on ray
def test_iceberg_scan_fused_and_equal(ray_session: pr.Session, ice_catalog: SqlCatalog) -> None:
    s = pr.Session(ray_config(), catalog=ice_catalog, configure_logs=False)
    day = BASE_TS + dt.timedelta(days=2)
    q = (
        s.table("t.events")
        .filter((col("ts") >= day) & (col("ts") < day + dt.timedelta(days=3)))
        .with_columns(v=col("amount") * 2)
        .filter(col("qty") > 1)
        .group_by("cat")
        .agg(n=pr.len(), v=col("v").sum())
    )
    plan_text = q.explain(physical=True)
    # both filters live inside the scan (applied by the reader); the computed column is fused
    assert "IcebergScanStage t.events" in plan_text and "· WithColumns" in plan_text
    assert "filter=" in plan_text.split("IcebergScan ", 1)[1]
    res = q.execute(engine="ray")
    assert_frame_equal(
        res.frame.sort("cat"), q.collect(engine="local").sort("cat"), check_exact=False
    )
    (scan,) = res.scans
    assert scan.plan.report.files_pruned_by_partition > 0
    scan_stage = res.stages[0]
    assert scan_stage.tasks == len(scan.plan.splits) >= 2


def test_iceberg_limit_stops_early(ray_session: pr.Session, ice_catalog: SqlCatalog) -> None:
    cfg = ray_config(target_split_bytes=1024, open_file_cost_bytes=512)  # many small splits
    s = pr.Session(cfg, catalog=ice_catalog, configure_logs=False)
    res = s.table("t.events").select("id", "cat").head(5).execute(engine="ray")
    assert res.frame.height == 5
    splits = len(res.scans[0].plan.splits)
    assert splits > 8
    assert res.stages[0].tasks < splits  # waves stopped once 5 rows existed


def test_iceberg_count_and_window(ray_session: pr.Session, ice_catalog: SqlCatalog) -> None:
    s = pr.Session(ray_config(), catalog=ice_catalog, configure_logs=False)
    t = s.table("t.events")
    assert t.count(engine="ray") == 2000
    src = to_polars(make_rows(0, 2000))
    q = t.with_columns(rk=col("amount").rank("ordinal", descending=True).over("cat")).filter(
        col("rk") == 1
    )
    exp = src.with_columns(rk=pl.col("amount").rank("ordinal", descending=True).over("cat")).filter(
        pl.col("rk") == 1
    )
    assert q.collect(engine="ray").sort("cat").equals(exp.select(q.columns).sort("cat"))


# --------------------------------------------------------------------------- fault tolerance
@pytest.mark.parametrize("mode", ["crash", "oserror"])
def test_task_failure_is_retried(mode: str, ray_session: pr.Session, tmp_path: Path) -> None:
    s = pr.Session(ray_config(fault_injection=f"{mode}:{tmp_path}"), configure_logs=False)
    q = s.from_polars(ORDERS).filter(col("qty") > 2).select("id", "qty")
    got = q.collect(engine="ray")
    assert list(tmp_path.glob("*.fault")), "fault was injected"
    assert_frame_equal(_canon(got), _canon(q.collect(engine="local")))


def test_user_error_fails_fast_with_context(ray_session: pr.Session) -> None:
    q = ray_session.from_polars(ORDERS).with_columns(bad=col("status").cast(pl.Int64))
    with pytest.raises(ExecutionError, match=r"stage 0 task \d"):
        q.collect(engine="ray")


def test_collect_size_guard(ray_session: pr.Session) -> None:
    s = pr.Session(ray_config(max_collect_bytes=1000), configure_logs=False)
    with pytest.raises(ExecutionError, match="max_collect_bytes"):
        s.from_polars(ORDERS).collect(engine="ray")
    # iter_batches is the escape hatch
    assert sum(b.height for b in s.from_polars(ORDERS).iter_batches(engine="ray")) == ORDERS.height
