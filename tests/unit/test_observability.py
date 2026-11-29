"""Query profiles, session history, metrics registry / Prometheus export and tracing."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from pyiceberg.catalog.sql import SqlCatalog

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig
from polaray.observability import metrics, tracing
from polaray.observability.metrics import MetricsRegistry
from polaray.observability.profiler import QueryProfile

from .test_frame_api import CUSTS, ORDERS


@pytest.fixture
def s() -> pr.Session:
    return pr.Session(configure_logs=False)


@pytest.fixture(autouse=True)
def fresh_metrics() -> Iterator[None]:
    metrics.registry.reset()
    metrics.registry.enabled = True
    yield
    metrics.registry.reset()
    metrics.registry.enabled = True


def join_agg(s: pr.Session) -> pr.DistFrame:
    return (
        s.from_polars(ORDERS)
        .filter(col("amount") > 10)
        .join(s.from_polars(CUSTS), on="cust", suffix="_c")
        .group_by("tier")
        .agg(n=pr.len(), total=col("amount").sum())
        .sort("tier")
    )


# ---------------------------------------------------------------- profiles (local engine)
def test_profile_mode_reports_every_operator(s: pr.Session) -> None:
    q = join_agg(s)
    df, prof = q.collect(profile=True)
    assert_frame_equal(df, q.collect())  # profile mode gives the same answer
    assert prof.profile_mode and prof.engine == "local" and prof.status == "ok"
    names = [op.operator.split()[0] for op in prof.operators]
    assert names == ["InMemoryScan", "InMemoryScan", "Join", "Aggregate", "Sort"]
    orders_scan = prof.operators[0]  # the filter was pushed into the scan
    assert "filter=" in orders_scan.operator and orders_scan.rows_in == ORDERS.height
    assert orders_scan.rows_out == ORDERS.filter(pl.col("amount") > 10).height
    join = prof.operators[2]
    assert join.rows_in == orders_scan.rows_out + CUSTS.height
    assert prof.operators[3].rows_out == df.height
    assert all(op.seconds >= 0 and op.tasks == 1 for op in prof.operators)
    assert prof.rows_out == df.height and prof.polars_engine == "in-memory"


def test_default_run_has_profile_without_operators(s: pr.Session) -> None:
    res = join_agg(s).execute()
    prof = res.query_profile
    assert prof is not None and not prof.profile_mode and prof.operators == []
    assert "collect(profile=True)" in prof.render()
    assert res.profile() == prof.render()


def test_profile_exports(s: pr.Session) -> None:
    _, prof = join_agg(s).profile()
    data = json.loads(prof.to_json())
    assert data["query_id"] == prof.query_id and data["operators"]
    assert set(data) >= {"wall_seconds", "rows_out", "tasks", "shuffle_bytes", "scans", "stages"}
    text = prof.render()
    assert text.startswith(f"query {prof.query_id} engine=local") and "op Join" in text
    page = prof._repr_html_()
    assert page.count("<table>") >= 2 and "Aggregate" in page and "<script" not in page


def test_html_escapes_operator_text(s: pr.Session) -> None:
    _, prof = s.from_polars(ORDERS).filter(col("status") == "<b>").profile()
    assert "&lt;b&gt;" in prof._repr_html_()


def test_history_and_failed_queries() -> None:
    s = pr.Session(PolarayConfig(observability={"history_size": 2}), configure_logs=False)
    o = s.from_polars(ORDERS)
    o.head(1).collect()
    o.head(2).collect()
    o.head(3).collect()
    assert len(s.history) == 2 and s.last_profile is s.history[-1]
    assert s.last_profile is not None and s.last_profile.rows_out == 3
    with pytest.raises(Exception):  # noqa: B017 - any execution failure
        o.select(col("status").cast(pl.Int64)).collect()  # strict cast of words fails
    failed = s.last_profile
    assert failed is not None and failed.status == "failed" and failed.error
    assert metrics.registry.value("polaray_queries_total", status="failed") == 1


# ---------------------------------------------------------------- metrics
def test_queries_are_counted(s: pr.Session) -> None:
    join_agg(s).collect()
    s.from_polars(ORDERS).head(5).collect()
    reg = s.metrics
    assert reg.value("polaray_queries_total", engine="local", status="ok") == 2
    assert reg.value("polaray_query_duration_seconds", engine="local") == 2  # histogram count


def test_metrics_can_be_disabled() -> None:
    s = pr.Session(PolarayConfig(observability={"metrics": False}), configure_logs=False)
    s.from_polars(ORDERS).head(1).collect()
    assert metrics.registry.value("polaray_queries_total") == 0
    assert s.last_profile is not None  # history still kept


def test_registry_validates_names_and_labels() -> None:
    reg = MetricsRegistry()
    with pytest.raises(KeyError):
        reg.inc("polaray_nope_total")
    with pytest.raises(KeyError):
        reg.inc("polaray_query_duration_seconds", engine="x")  # histogram, not counter
    with pytest.raises(ValueError, match="labels"):
        reg.inc("polaray_queries_total", engine="local")  # missing status


def test_prometheus_exposition() -> None:
    reg = MetricsRegistry()
    reg.inc("polaray_queries_total", engine="ray", status="ok")
    reg.inc("polaray_queries_total", 2, engine="ray", status="ok")
    reg.inc("polaray_commits_total", operation='we"ird\nop', status="ok")
    for v in (0.02, 0.3, 7.0, 1e6):
        reg.observe("polaray_query_duration_seconds", v, engine="ray")
    text = reg.to_prometheus()
    assert "# TYPE polaray_queries_total counter" in text
    assert 'polaray_queries_total{engine="ray",status="ok"} 3' in text
    assert r'operation="we\"ird\nop"' in text  # escaped label value
    assert "# TYPE polaray_query_duration_seconds histogram" in text
    buckets = re.findall(
        r'polaray_query_duration_seconds_bucket\{engine="ray",le="([^"]+)"\} (\d+)', text
    )
    counts = [int(c) for _, c in buckets]
    assert counts == sorted(counts) and buckets[-1] == ("+Inf", "4")  # cumulative
    assert dict(buckets)["0.05"] == "1" and dict(buckets)["0.5"] == "2"
    assert 'polaray_query_duration_seconds_count{engine="ray"} 4' in text
    assert text.endswith("\n")


def test_commit_and_scan_metrics(tmp_path: Path) -> None:
    (tmp_path / "wh").mkdir()
    cat = SqlCatalog(
        "m",
        uri=f"sqlite:///{(tmp_path / 'c.db').as_posix()}",
        warehouse=(tmp_path / "wh").as_uri(),
        **{"py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"},
    )
    cat.create_namespace("n")
    s = pr.Session(catalog=cat, configure_logs=False)
    r = s.from_polars(ORDERS).write_iceberg("n.o")  # unpartitioned
    reg = metrics.registry
    assert reg.value("polaray_commits_total", operation=r.operation, status="ok") == 1
    assert reg.value("polaray_records_written_total") == ORDERS.height
    assert reg.value("polaray_files_written_total") == r.files_added
    assert reg.value("polaray_bytes_written_total") > 0
    df, prof = s.table("n.o").filter(col("id") < 100).profile()
    (scan,) = prof.scans
    assert scan.table.endswith("n.o") and scan.rows_output == df.height == 100
    assert prof.operators[0].operator.startswith("IcebergScan")
    assert reg.value("polaray_rows_read_total", engine="local") >= 100
    assert reg.value("polaray_bytes_read_total", engine="local") > 0


def test_record_query_sums_profile() -> None:
    from polaray.observability.profiler import StageProfile

    prof = QueryProfile(
        "q1", "ray", wall_seconds=1.5, oom_retries=1,
        stages=[
            StageProfile(0, "scan", tasks=3, bytes_out=100, shuffled=True, started=1.0, ended=2.0),
            StageProfile(1, "agg", tasks=2, bytes_out=50),
        ],
    )  # fmt: skip
    metrics.record_query(prof)
    reg = metrics.registry
    assert reg.value("polaray_tasks_total", engine="ray") == 5
    assert reg.value("polaray_shuffle_bytes_total") == 100
    assert reg.value("polaray_oom_retries_total") == 1
    assert reg.value("polaray_stage_duration_seconds", engine="ray") == 1  # stage 1 has no wall


# ---------------------------------------------------------------- tracing
def test_tracing_off_is_a_noop() -> None:
    tracing.configure(False)
    with tracing.span("polaray.query", x=1) as sp:
        assert sp is None


def test_tracing_spans(s: pr.Session, monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("polaray")
    monkeypatch.setattr(tracing, "_tracer", lambda: tracer)  # avoid the global provider
    join_agg(s).collect()
    (query_span,) = [sp for sp in exporter.get_finished_spans() if sp.name == "polaray.query"]
    attrs = dict(query_span.attributes or {})
    assert attrs["polaray.engine"] == "local" and attrs["polaray.status"] == "ok"
    assert attrs["polaray.rows_out"] == 3
    assert trace.get_tracer_provider() is not provider
