"""Phase 7 on Ray: profiles, OOM split-and-retry, backpressure, memory requests, streaming,
metrics (in-process registry and Ray's Prometheus endpoint)."""

from __future__ import annotations

import time
import urllib.request

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from pyiceberg.catalog.sql import SqlCatalog

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig
from polaray.errors import ExecutionError
from polaray.observability import metrics

from ..unit.test_frame_api import CUSTS, ORDERS
from .conftest import ray_config

pytestmark = pytest.mark.distributed

N = 4000
FACTS = pl.DataFrame(
    {
        "id": list(range(N)),
        "k": [i % 37 for i in range(N)],
        "v": [float(i % 101) for i in range(N)],
    }
)


def join_agg(s: pr.Session) -> pr.DistFrame:
    return (
        s.from_polars(ORDERS)
        .join(s.from_polars(CUSTS), on="cust", suffix="_c")
        .group_by("tier")
        .agg(n=pr.len(), total=col("amount").sum())
        .sort("tier")
    )


def test_profile_of_join_agg_has_per_operator_stats(ray_session: pr.Session) -> None:
    # Phase 7 exit criterion: per-operator stats for a join + aggregation on Ray
    s = pr.Session(
        ray_config(broadcast_threshold_bytes=0, shuffle_partitions=3), configure_logs=False
    )
    q = join_agg(s)
    df, prof = q.profile()
    assert_frame_equal(df, q.collect(engine="local"))
    assert prof.engine == "ray" and prof.profile_mode and prof.tasks > 0
    assert any(st.shuffled for st in prof.stages) and prof.shuffle_bytes > 0
    ops = [op.operator.split()[0] for st in prof.stages for op in st.operators]
    assert "Join" in ops and "Aggregate" in ops
    for st in prof.stages:
        assert st.wall_seconds >= 0 and st.seconds_max >= st.seconds_median >= 0
        assert st.ended >= st.started > 0
        assert sum(st.engines.values()) == st.tasks
    text = prof.render()
    assert "skew=" in text and "└─ Join" in text
    assert prof.to_dict()["stages"][0]["tasks"] == prof.stages[0].tasks


def test_default_run_has_stage_profile_without_operators(ray_session: pr.Session) -> None:
    res = join_agg(ray_session).execute(engine="ray")
    prof = res.query_profile
    assert prof is not None and prof.stages and not prof.profile_mode
    assert all(st.operators == [] for st in prof.stages)
    assert ray_session.last_profile is prof


def test_oom_split_and_retry(ray_session: pr.Session, tmp_path: object) -> None:
    # 4000 rows in 4 partitions = 1000 rows per task; tasks above 600 input rows "run out of
    # memory" → the query is re-planned with 8 partitions (500 rows each) and succeeds.
    cfg = ray_config(fault_injection="oom_rows:600", task_memory="off")
    s = pr.Session(cfg, configure_logs=False)
    q = s.from_polars(FACTS).filter(col("v") >= 0).with_columns(w=col("v") * 2)
    res = q.execute(engine="ray")
    assert res.query_profile is not None and res.query_profile.oom_retries == 1
    assert_frame_equal(
        res.frame.sort("id"), FACTS.with_columns(w=pl.col("v") * 2), check_dtypes=False
    )
    assert metrics.registry.value("polaray_oom_retries_total") >= 1


def test_oom_without_retries_fails_with_flag(ray_session: pr.Session) -> None:
    cfg = ray_config(fault_injection="oom_rows:600", oom_retries=0)
    s = pr.Session(cfg, configure_logs=False)
    with pytest.raises(ExecutionError) as info:
        s.from_polars(FACTS).filter(col("v") >= 0).collect(engine="ray")
    assert info.value.oom and "MemoryError" in str(info.value)
    assert s.last_profile is not None and s.last_profile.status == "failed"


def test_oom_retry_gives_up_after_limit(ray_session: pr.Session) -> None:
    cfg = ray_config(fault_injection="oom_rows:10", oom_retries=2)  # never small enough
    s = pr.Session(cfg, configure_logs=False)
    with pytest.raises(ExecutionError) as info:
        s.from_polars(FACTS).filter(col("v") >= 0).collect(engine="ray")
    assert info.value.oom


def test_oom_retry_stops_when_partitions_cannot_shrink(
    ray_session: pr.Session, ice_catalog: SqlCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    # every task fails; once each scan split is a single file, re-planning gives the same
    # tasks → give up early with an explanation instead of burning all 50 retries
    from polaray.execution import ray_executor

    calls: list[int] = []
    original = ray_executor.smaller_partitions

    def counting(config: PolarayConfig, parallelism: int) -> PolarayConfig:
        calls.append(1)
        return original(config, parallelism)

    monkeypatch.setattr(ray_executor, "smaller_partitions", counting)
    cfg = ray_config(fault_injection="oom_rows:1", oom_retries=50)
    s = pr.Session(cfg, catalog=ice_catalog, configure_logs=False)
    with pytest.raises(ExecutionError, match="same tasks") as info:
        s.table("t.events").collect(engine="ray")
    assert info.value.oom
    assert 1 <= len(calls) < 50


def test_backpressure_and_memory_requests_keep_results(ray_session: pr.Session) -> None:
    cfg = ray_config(
        default_partitions=12, max_inflight_tasks=1, task_memory="auto",
        task_memory_min_bytes=16 * 1024 * 1024, shuffle_partitions=5,
        broadcast_threshold_bytes=0,
    )  # fmt: skip
    s = pr.Session(cfg, configure_logs=False)
    q = s.from_polars(FACTS).group_by("k").agg(n=pr.len(), t=col("v").sum()).sort("k")
    res = q.execute(engine="ray")
    ref = FACTS.group_by("k").agg(n=pl.len(), t=pl.col("v").sum()).sort("k")
    assert_frame_equal(res.frame, ref, check_dtypes=False)
    assert res.query_profile is not None
    producer = res.query_profile.stages[0]
    assert producer.tasks == 12
    # with one task in flight per stage, the producer's tasks ran one after another
    assert producer.wall_seconds >= 0.9 * producer.seconds_total


def test_streaming_engine_on_ray(ray_session: pr.Session) -> None:
    s = pr.Session(ray_config(polars_engine="streaming"), configure_logs=False)
    q = join_agg(s)
    res = q.execute(engine="ray")
    assert_frame_equal(res.frame, q.collect(engine="local"))
    assert res.query_profile is not None
    assert all(set(st.engines) == {"streaming"} for st in res.query_profile.stages)


def test_metrics_mirrored_to_ray(ray_session: pr.Session) -> None:
    before = metrics.registry.value("polaray_queries_total", engine="ray", status="ok")
    join_agg(ray_session).collect(engine="ray")
    assert metrics.registry.value("polaray_queries_total", engine="ray", status="ok") == before + 1
    assert metrics.registry.value("polaray_tasks_total", engine="ray") > 0
    assert not metrics.registry._ray_failed  # ray.util.metrics accepted every series


@pytest.mark.slow
def test_metrics_reach_ray_prometheus_endpoint(ray_session: pr.Session) -> None:
    """Exit criterion: polaray metrics visible through Ray's Prometheus endpoint."""
    from ray._private import worker as ray_worker

    node = ray_worker.global_worker.node
    port = getattr(node, "metrics_export_port", None)
    if not port:
        pytest.skip("Ray metrics export port unavailable")
    join_agg(ray_session).collect(engine="ray")
    deadline = time.time() + 60  # Ray reports metrics periodically
    body = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
                body = r.read().decode()
        except OSError:
            body = ""
        if "polaray_queries_total" in body:
            break
        time.sleep(2)
    assert "polaray_queries_total" in body
