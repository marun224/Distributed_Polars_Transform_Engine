"""Query profiles: what ran, where the time went, how much data moved.

A :class:`QueryProfile` is produced for every execution (``ExecutionResult.query_profile``).
Stage and scan sections are always filled; per-operator sections need *profile mode*
(``collect(profile=True)`` / ``DistFrame.profile()`` / ``EXPLAIN ANALYZE``), where each operator
is materialized on its own so its exclusive time and row counts can be measured — slower than
the normal fused pipeline, so it is opt-in.

Exports: :meth:`QueryProfile.render` (text tree), :meth:`~QueryProfile.to_dict` /
:meth:`~QueryProfile.to_json`, and ``_repr_html_`` for notebooks.
"""

from __future__ import annotations

import html
import json
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any

MiB = 1024 * 1024


@dataclass(slots=True)
class OperatorStat:
    """One operator inside one task (profile mode)."""

    operator: str
    rows_in: int
    rows_out: int
    seconds: float
    bytes_out: int


@dataclass(slots=True)
class OperatorProfile:
    """An operator aggregated over the tasks that ran it."""

    operator: str
    tasks: int = 0
    rows_in: int = 0
    rows_out: int = 0
    seconds: float = 0.0
    seconds_max: float = 0.0
    bytes_out: int = 0

    def add(self, s: OperatorStat) -> None:
        self.tasks += 1
        self.rows_in += s.rows_in
        self.rows_out += s.rows_out
        self.seconds += s.seconds
        self.seconds_max = max(self.seconds_max, s.seconds)
        self.bytes_out += s.bytes_out

    def render(self) -> str:
        return (
            f"{self.operator} | rows {self.rows_in:,}→{self.rows_out:,} "
            f"time sum={self.seconds:.3f}s max={self.seconds_max:.3f}s "
            f"out={self.bytes_out / MiB:,.2f} MiB"
        )


def aggregate_operators(per_task: list[list[OperatorStat]]) -> list[OperatorProfile]:
    """Merge per-task operator lists position by position (tasks of a stage run the same
    chain)."""
    out: list[OperatorProfile] = []
    for stats in per_task:
        for i, s in enumerate(stats):
            if i == len(out):
                out.append(OperatorProfile(s.operator))
            out[i].add(s)
    return out


@dataclass(slots=True)
class StageProfile:
    stage_id: int
    description: str
    tasks: int = 0
    workers: int = 0
    rows_in: int = 0
    rows_out: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    shuffled: bool = False
    task_seconds: list[float] = field(default_factory=list)
    peak_task_bytes: int = 0
    engines: dict[str, int] = field(default_factory=dict)
    operators: list[OperatorProfile] = field(default_factory=list)
    #: epoch seconds: first task start / last task end
    started: float = 0.0
    ended: float = 0.0

    @property
    def wall_seconds(self) -> float:
        return max(0.0, self.ended - self.started)

    @property
    def seconds_total(self) -> float:
        return sum(self.task_seconds)

    @property
    def seconds_max(self) -> float:
        return max(self.task_seconds, default=0.0)

    @property
    def seconds_median(self) -> float:
        return statistics.median(self.task_seconds) if self.task_seconds else 0.0

    @property
    def skew(self) -> float:
        """Slowest task / median task (1.0 = perfectly balanced)."""
        med = self.seconds_median
        return self.seconds_max / med if med > 0 else 0.0

    @property
    def shuffle_bytes(self) -> int:
        return self.bytes_out if self.shuffled else 0

    def render(self) -> str:
        engines = ",".join(f"{k}:{v}" for k, v in sorted(self.engines.items()))
        return (
            f"stage {self.stage_id}: {self.description} | wall={self.wall_seconds:.2f}s "
            f"tasks={self.tasks} workers={self.workers} rows {self.rows_in:,}→{self.rows_out:,} "
            f"in={self.bytes_in / MiB:,.1f} MiB out={self.bytes_out / MiB:,.1f} MiB"
            f"{' (shuffle)' if self.shuffled else ''} "
            f"task-time sum={self.seconds_total:.2f}s max={self.seconds_max:.2f}s "
            f"median={self.seconds_median:.2f}s skew={self.skew:.1f}x "
            f"peak-task={self.peak_task_bytes / MiB:,.1f} MiB"
            + (f" polars={engines}" if engines else "")
        )


@dataclass(slots=True)
class ScanProfile:
    table: str
    snapshot_id: int | None
    manifests_scanned: int
    manifests_total: int
    files_selected: int
    files_total: int
    files_pruned_by_partition: int
    files_pruned_by_metrics: int
    row_groups_read: int
    row_groups_pruned: int
    rows_read: int
    rows_output: int
    bytes_read: int
    planning_ms: float

    def render(self) -> str:
        return (
            f"scan {self.table} @ {self.snapshot_id} | files {self.files_selected}/"
            f"{self.files_total} (-{self.files_pruned_by_partition} partition, "
            f"-{self.files_pruned_by_metrics} metrics) manifests {self.manifests_scanned}/"
            f"{self.manifests_total} row-groups {self.row_groups_read} read "
            f"(-{self.row_groups_pruned} stats) rows {self.rows_read:,}→{self.rows_output:,} "
            f"read={self.bytes_read / MiB:,.1f} MiB planning={self.planning_ms:.0f} ms"
        )


@dataclass(slots=True)
class QueryProfile:
    query_id: str
    engine: str
    status: str = "ok"
    error: str | None = None
    started_at: str = ""
    wall_seconds: float = 0.0
    planning_seconds: float = 0.0
    rows_out: int = 0
    bytes_out: int = 0
    oom_retries: int = 0
    profile_mode: bool = False
    #: local engine: Polars engine used ("in-memory" / "streaming"); Ray: see each stage
    polars_engine: str = ""
    scans: list[ScanProfile] = field(default_factory=list)
    stages: list[StageProfile] = field(default_factory=list)
    #: local engine (profile mode): every logical operator, bottom-up
    operators: list[OperatorProfile] = field(default_factory=list)
    plan: str = ""

    # ------------------------------------------------------------------ derived
    @property
    def tasks(self) -> int:
        return sum(s.tasks for s in self.stages)

    @property
    def shuffle_bytes(self) -> int:
        return sum(s.shuffle_bytes for s in self.stages)

    @property
    def bytes_read(self) -> int:
        return sum(s.bytes_read for s in self.scans)

    # ------------------------------------------------------------------ exports
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tasks"] = self.tasks
        d["shuffle_bytes"] = self.shuffle_bytes
        d["bytes_read"] = self.bytes_read
        for s, sd in zip(self.stages, d["stages"], strict=True):
            sd.update(
                wall_seconds=s.wall_seconds,
                seconds_total=s.seconds_total,
                seconds_max=s.seconds_max,
                seconds_median=s.seconds_median,
                skew=s.skew,
                shuffle_bytes=s.shuffle_bytes,
            )
        return d

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def render(self) -> str:
        head = (
            f"query {self.query_id} engine={self.engine} status={self.status} "
            f"wall={self.wall_seconds:.2f}s planning={self.planning_seconds:.2f}s "
            f"rows={self.rows_out:,} out={self.bytes_out / MiB:,.1f} MiB tasks={self.tasks} "
            f"shuffle={self.shuffle_bytes / MiB:,.1f} MiB"
            + (f" oom-retries={self.oom_retries}" if self.oom_retries else "")
            + (f" polars={self.polars_engine}" if self.polars_engine else "")
        )
        lines = [head]
        if self.error:
            lines.append(f"  error: {self.error}")
        lines += [f"  {s.render()}" for s in self.scans]
        for st in self.stages:
            lines.append(f"  {st.render()}")
            lines += [f"    └─ {op.render()}" for op in st.operators]
        lines += [f"  op {op.render()}" for op in self.operators]
        if not self.profile_mode and (self.stages or self.engine == "local"):
            lines.append("  (per-operator stats: collect(profile=True) / EXPLAIN ANALYZE)")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.render()

    def _repr_html_(self) -> str:
        def table(rows: list[list[str]], header: list[str]) -> str:
            th = "".join(f"<th>{html.escape(h)}</th>" for h in header)
            body = "".join(
                "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows
            )
            return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"

        parts = [f"<h4>polaray query {html.escape(self.query_id)}</h4>"]
        parts.append(
            table(
                [[self.engine, self.status, f"{self.wall_seconds:.2f}s", f"{self.rows_out:,}",
                  str(self.tasks), f"{self.shuffle_bytes / MiB:,.1f}"]],
                ["engine", "status", "wall", "rows", "tasks", "shuffle MiB"],
            )
        )  # fmt: skip
        if self.scans:
            parts.append(
                table(
                    [[s.table, f"{s.files_selected}/{s.files_total}", f"{s.rows_output:,}",
                      f"{s.bytes_read / MiB:,.1f}"] for s in self.scans],
                    ["scan", "files", "rows", "read MiB"],
                )
            )  # fmt: skip
        stage_rows: list[list[str]] = []
        for st in self.stages:
            stage_rows.append(
                [str(st.stage_id), st.description, str(st.tasks), f"{st.rows_out:,}",
                 f"{st.seconds_total:.2f}", f"{st.skew:.1f}x", f"{st.bytes_out / MiB:,.1f}"]
            )  # fmt: skip
            stage_rows += [
                ["", f"└ {op.operator}", str(op.tasks), f"{op.rows_out:,}", f"{op.seconds:.3f}",
                 "", f"{op.bytes_out / MiB:,.2f}"]
                for op in st.operators
            ]  # fmt: skip
        stage_rows += [
            ["", op.operator, "1", f"{op.rows_out:,}", f"{op.seconds:.3f}", "",
             f"{op.bytes_out / MiB:,.2f}"]
            for op in self.operators
        ]  # fmt: skip
        if stage_rows:
            parts.append(
                table(stage_rows, ["stage", "operator", "tasks", "rows", "time s", "skew", "MiB"])
            )
        return "\n".join(parts)


def scan_profile(scan: Any) -> ScanProfile:
    """Build from a :class:`~polaray.iceberg.scan.ScanResult`."""
    r, m = scan.plan.report, scan.metrics
    return ScanProfile(
        table=r.table,
        snapshot_id=r.snapshot_id,
        manifests_scanned=r.manifests_scanned,
        manifests_total=r.manifests_total,
        files_selected=r.files_selected,
        files_total=r.data_files_total,
        files_pruned_by_partition=r.files_pruned_by_partition,
        files_pruned_by_metrics=r.files_pruned_by_metrics,
        row_groups_read=m.row_groups_read,
        row_groups_pruned=m.row_groups_pruned,
        rows_read=m.rows_read,
        rows_output=m.rows_output,
        bytes_read=m.bytes_read,
        planning_ms=r.planning_ms,
    )


def operator_label(op: Any) -> str:
    """Short one-line label of a logical operator."""
    text = op.describe().splitlines()[0]
    return text if len(text) <= 160 else text[:157] + "…"
