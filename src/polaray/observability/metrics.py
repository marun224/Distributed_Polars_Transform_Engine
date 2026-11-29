"""Engine metrics: an in-process registry, mirrored to Ray's metrics system.

Every metric is recorded in :data:`registry` (inspect with :meth:`MetricsRegistry.snapshot`,
export with :meth:`MetricsRegistry.to_prometheus`). When Ray is initialized in this process the
same values are also sent through ``ray.util.metrics``, which the Ray metrics agent exposes to
Prometheus and the Ray dashboard (``ray_polaray_*`` series).

Recording is cheap and happens on the driver (per query / stage / commit), never per row.
Disable with ``observability.metrics = false``.
"""

from __future__ import annotations

import threading
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any, Literal

from polaray.observability.logging import get_logger

log = get_logger(__name__)

Kind = Literal["counter", "histogram"]

DURATION_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 300.0, 900.0)


@dataclass(frozen=True, slots=True)
class MetricSpec:
    name: str
    kind: Kind
    description: str
    labels: tuple[str, ...] = ()
    buckets: tuple[float, ...] = DURATION_BUCKETS


SPECS: dict[str, MetricSpec] = {
    s.name: s
    for s in (
        MetricSpec("polaray_queries_total", "counter", "Queries executed", ("engine", "status")),
        MetricSpec("polaray_query_duration_seconds", "histogram", "Query wall time", ("engine",)),
        MetricSpec(
            "polaray_stage_duration_seconds",
            "histogram",
            "Stage latency (first task start to last task end)",
            ("engine",),
        ),
        MetricSpec("polaray_tasks_total", "counter", "Tasks run", ("engine",)),
        MetricSpec(
            "polaray_oom_retries_total", "counter", "Queries re-run with smaller partitions"
        ),
        MetricSpec(
            "polaray_bytes_read_total", "counter", "Bytes read from data files", ("engine",)
        ),
        MetricSpec("polaray_rows_read_total", "counter", "Rows read from data files", ("engine",)),
        MetricSpec(
            "polaray_files_pruned_total", "counter", "Data files skipped by planning", ("reason",)
        ),
        MetricSpec("polaray_shuffle_bytes_total", "counter", "Bytes shuffled between stages"),
        MetricSpec("polaray_commits_total", "counter", "Iceberg commits", ("operation", "status")),
        MetricSpec(
            "polaray_commit_retries_total", "counter", "Commit conflict retries", ("operation",)
        ),
        MetricSpec("polaray_files_written_total", "counter", "Data files added", ("operation",)),
        MetricSpec("polaray_bytes_written_total", "counter", "Data bytes added", ("operation",)),
        MetricSpec("polaray_records_written_total", "counter", "Records added", ("operation",)),
    )
}

LabelKey = tuple[tuple[str, str], ...]


@dataclass(slots=True)
class _Histogram:
    buckets: tuple[float, ...]
    counts: list[int] = field(default_factory=list)  # per bucket (+Inf last), not cumulative
    total: float = 0.0
    count: int = 0

    def observe(self, value: float) -> None:
        if not self.counts:
            self.counts = [0] * (len(self.buckets) + 1)
        self.counts[bisect_left(self.buckets, value)] += 1
        self.total += value
        self.count += 1


class MetricsRegistry:
    """Thread-safe counters and histograms keyed by metric name + label values."""

    def __init__(self) -> None:
        self.enabled = True
        self._lock = threading.Lock()
        self._counters: dict[str, dict[LabelKey, float]] = {}
        self._hists: dict[str, dict[LabelKey, _Histogram]] = {}
        self._ray: dict[str, Any] = {}
        self._ray_failed = False

    # ------------------------------------------------------------------ recording
    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        if not self.enabled or value == 0:
            return
        spec, key = self._key(name, labels, "counter")
        with self._lock:
            series = self._counters.setdefault(name, {})
            series[key] = series.get(key, 0.0) + value
        self._mirror(spec, "inc", value, labels)

    def observe(self, name: str, value: float, **labels: str) -> None:
        if not self.enabled:
            return
        spec, key = self._key(name, labels, "histogram")
        with self._lock:
            series = self._hists.setdefault(name, {})
            series.setdefault(key, _Histogram(spec.buckets)).observe(value)
        self._mirror(spec, "observe", value, labels)

    def _key(self, name: str, labels: dict[str, str], kind: Kind) -> tuple[MetricSpec, LabelKey]:
        spec = SPECS.get(name)
        if spec is None or spec.kind != kind:
            raise KeyError(f"unknown {kind} metric {name!r}")
        if set(labels) != set(spec.labels):
            raise ValueError(f"{name} needs labels {spec.labels}, got {tuple(labels)}")
        return spec, tuple((k, str(labels[k])) for k in spec.labels)

    # ------------------------------------------------------------------ Ray mirror
    def _mirror(self, spec: MetricSpec, method: str, value: float, labels: dict[str, str]) -> None:
        if self._ray_failed:
            return
        try:
            import ray

            if not ray.is_initialized():
                return
            metric: Any = self._ray.get(spec.name)
            if metric is None:
                from ray.util import metrics as rm

                if spec.kind == "counter":
                    metric = rm.Counter(spec.name, spec.description, tag_keys=spec.labels)
                else:
                    metric = rm.Histogram(
                        spec.name, spec.description, boundaries=list(spec.buckets),
                        tag_keys=spec.labels,
                    )  # fmt: skip
                self._ray[spec.name] = metric
            tags = {k: str(v) for k, v in labels.items()}
            getattr(metric, method)(value, tags=tags)
        except Exception as e:  # metrics must never break a query
            self._ray_failed = True
            log.warning("ray_metrics_unavailable", error=str(e))

    # ------------------------------------------------------------------ inspection
    def value(self, name: str, **labels: str) -> float:
        """Current counter value (0 if never incremented); histograms return their count."""
        spec = SPECS[name]
        key = tuple((k, str(labels[k])) for k in spec.labels if k in labels)
        with self._lock:
            if spec.kind == "counter":
                series = self._counters.get(name, {})
                return sum(v for k, v in series.items() if set(key) <= set(k))
            hseries = self._hists.get(name, {})
            return float(sum(h.count for k, h in hseries.items() if set(key) <= set(k)))

    def snapshot(self) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        with self._lock:
            for name, series in self._counters.items():
                out[name] = [{"labels": dict(k), "value": v} for k, v in series.items()]
            for name, hseries in self._hists.items():
                out[name] = [
                    {"labels": dict(k), "count": h.count, "sum": h.total}
                    for k, h in hseries.items()
                ]
        return out

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._hists.clear()

    def to_prometheus(self) -> str:
        """Prometheus text exposition format (0.0.4)."""

        def fmt(labels: LabelKey, extra: tuple[tuple[str, str], ...] = ()) -> str:
            items = (*labels, *extra)
            if not items:
                return ""

            def esc(v: str) -> str:
                return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

            return "{" + ",".join(f'{k}="{esc(v)}"' for k, v in items) + "}"

        lines: list[str] = []
        with self._lock:
            for name in sorted(self._counters):
                spec = SPECS[name]
                lines += [f"# HELP {name} {spec.description}", f"# TYPE {name} counter"]
                lines += [
                    f"{name}{fmt(k)} {_num(v)}" for k, v in sorted(self._counters[name].items())
                ]
            for name in sorted(self._hists):
                spec = SPECS[name]
                lines += [f"# HELP {name} {spec.description}", f"# TYPE {name} histogram"]
                for k, h in sorted(self._hists[name].items()):
                    cum = 0
                    for bound, c in zip((*h.buckets, float("inf")), h.counts, strict=True):
                        cum += c
                        le = "+Inf" if bound == float("inf") else f"{bound:g}"
                        lines.append(f"{name}_bucket{fmt(k, (('le', le),))} {cum}")
                    lines.append(f"{name}_sum{fmt(k)} {_num(h.total)}")
                    lines.append(f"{name}_count{fmt(k)} {h.count}")
        return "\n".join(lines) + ("\n" if lines else "")


def _num(v: float) -> str:
    """Exact sample value: integers without exponent, other floats via repr."""
    return str(int(v)) if float(v).is_integer() else repr(float(v))


#: process-wide registry (one per driver / worker process)
registry = MetricsRegistry()


def record_query(profile: Any) -> None:
    """Record a finished (or failed) query from its :class:`QueryProfile`."""
    engine = profile.engine
    registry.inc("polaray_queries_total", engine=engine, status=profile.status)
    registry.observe("polaray_query_duration_seconds", profile.wall_seconds, engine=engine)
    if profile.oom_retries:
        registry.inc("polaray_oom_retries_total", profile.oom_retries)
    registry.inc("polaray_tasks_total", profile.tasks, engine=engine)
    for st in profile.stages:
        if st.wall_seconds:
            registry.observe("polaray_stage_duration_seconds", st.wall_seconds, engine=engine)
    registry.inc("polaray_shuffle_bytes_total", profile.shuffle_bytes)
    for sc in profile.scans:
        registry.inc("polaray_bytes_read_total", sc.bytes_read, engine=engine)
        registry.inc("polaray_rows_read_total", sc.rows_read, engine=engine)
        registry.inc("polaray_files_pruned_total", sc.files_pruned_by_partition, reason="partition")
        registry.inc("polaray_files_pruned_total", sc.files_pruned_by_metrics, reason="metrics")


def record_commit(
    operation: str, status: str, *, retries: int = 0, files: int = 0, records: int = 0,
    bytes_: int = 0,
) -> None:  # fmt: skip
    registry.inc("polaray_commits_total", operation=operation, status=status)
    registry.inc("polaray_commit_retries_total", retries, operation=operation)
    if status == "ok":
        registry.inc("polaray_files_written_total", files, operation=operation)
        registry.inc("polaray_records_written_total", records, operation=operation)
        registry.inc("polaray_bytes_written_total", bytes_, operation=operation)
