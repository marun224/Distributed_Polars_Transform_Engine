"""Phase 7 exit criteria on the live taxi table (read only): a join + aggregation profile shows
per-operator stats and Iceberg pruning; metrics are recorded; Prometheus text renders."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import pytest
from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig
from polaray.observability import metrics

pytestmark = pytest.mark.integration

TAXI = "nyc.yellow_tripdata"
LO, HI = dt.datetime(2024, 4, 1), dt.datetime(2024, 4, 3)


def query(s: pr.Session) -> pr.DistFrame:
    trips = s.table(TAXI).filter(
        (col("tpep_pickup_datetime") >= LO) & (col("tpep_pickup_datetime") < HI)
    )
    zones = (
        trips.group_by("PULocationID")
        .agg(zone_trips=pr.len())
        .filter(col("zone_trips") > 1000)
        .rename({"PULocationID": "zone"})
    )
    return (
        trips.join(zones, left_on="PULocationID", right_on="zone")
        .group_by("PULocationID")
        .agg(trips=pr.len(), revenue=col("total_amount").sum())
        .sort("revenue", descending=True)
    )


@pytest.fixture(scope="module")
def s(live_config: PolarayConfig) -> pr.Session:
    return pr.Session(live_config, configure_logs=False)


def test_local_profile_on_taxi(s: pr.Session) -> None:
    before = metrics.registry.value("polaray_queries_total", engine="local", status="ok")
    df, prof = query(s).profile()
    assert df.height > 10 and prof.status == "ok"
    ops = [op.operator.split()[0] for op in prof.operators]
    assert ops.count("IcebergScan") == 2 and "Join" in ops and "Aggregate" in ops
    for scan in prof.scans:
        assert scan.files_selected < scan.files_total  # partition pruning on pickup time
        assert scan.bytes_read > 0 and scan.rows_output > 0
    join = next(op for op in prof.operators if op.operator.startswith("Join"))
    assert join.rows_out <= join.rows_in
    assert (
        metrics.registry.value("polaray_queries_total", engine="local", status="ok") == before + 1
    )
    assert metrics.registry.value("polaray_files_pruned_total", reason="partition") > 0
    text = metrics.registry.to_prometheus()
    assert "polaray_bytes_read_total" in text and "polaray_query_duration_seconds_bucket" in text


@pytest.fixture(scope="module")
def rs(live_config: PolarayConfig) -> Iterator[pr.Session]:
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


@pytest.mark.distributed
def test_ray_profile_on_taxi(rs: pr.Session, s: pr.Session) -> None:
    df, prof = query(rs).profile()
    assert_frame_equal(df, query(s).collect(engine="local"), check_exact=False)
    assert prof.engine == "ray" and prof.tasks >= 4
    stage_ops = [op.operator.split()[0] for st in prof.stages for op in st.operators]
    assert "Join" in stage_ops and "Aggregate" in stage_ops
    assert all(st.wall_seconds >= 0 for st in prof.stages)
    assert len(prof.scans) == 2 and all(sc.rows_output > 0 for sc in prof.scans)
