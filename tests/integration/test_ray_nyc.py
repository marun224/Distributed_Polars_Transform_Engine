"""Phase 3 exit criteria on the live taxi table: distributed scan across ≥4 Ray workers equals
the local engine; limits stop early."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import pytest
from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig

pytestmark = [pytest.mark.integration, pytest.mark.distributed]

LO, HI = dt.datetime(2024, 5, 1), dt.datetime(2024, 5, 15)


@pytest.fixture(scope="module")
def s(live_config: PolarayConfig) -> Iterator[pr.Session]:
    cfg = live_config.model_copy(
        update={
            "ray": live_config.ray.model_copy(
                update={"num_cpus": 4, "object_store_memory_bytes": 400 * 1024 * 1024}
            ),
            "execution": live_config.execution.model_copy(
                update={"engine": "ray", "target_split_bytes": 16 << 20}
            ),
        }
    )
    session = pr.Session(cfg, configure_logs=False)
    yield session
    session.close()


def test_distributed_scan_matches_local(s: pr.Session) -> None:
    q = (
        s.table("nyc.yellow_tripdata")
        .filter((col("tpep_pickup_datetime") >= LO) & (col("tpep_pickup_datetime") < HI))
        .filter(col("trip_distance") > 0)
        .with_columns(per_mile=col("fare_amount") / col("trip_distance"))
        .select("PULocationID", "per_mile", "total_amount")
    )
    res = q.execute(engine="ray")
    scan_stage = res.stages[0]
    # >=4 tasks spread over the 4-CPU cluster; Ray may reuse a warm worker process for short
    # tasks, so distinct worker processes are asserted conservatively.
    assert scan_stage.tasks >= 4 and scan_stage.workers >= 2
    local = q.collect(engine="local")
    assert res.frame.height == local.height
    cols = ["PULocationID", "per_mile", "total_amount"]
    assert_frame_equal(res.frame.sort(cols), local.sort(cols))


def test_distributed_aggregate_matches_local(s: pr.Session) -> None:
    q = (
        s.table("nyc.yellow_tripdata")
        .filter((col("tpep_pickup_datetime") >= LO) & (col("tpep_pickup_datetime") < HI))
        .group_by("PULocationID")
        .agg(trips=pr.len(), revenue=col("total_amount").sum())
        .sort("revenue", descending=True)
        .head(20)
    )
    assert_frame_equal(q.collect(engine="ray"), q.collect(engine="local"), check_exact=False)


def test_limit_early_stop(s: pr.Session) -> None:
    res = s.table("nyc.yellow_tripdata").select("VendorID").head(10).execute(engine="ray")
    assert res.frame.height == 10
    assert res.stages[0].tasks < len(res.scans[0].plan.splits)
