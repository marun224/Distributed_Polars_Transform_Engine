"""Local (in-process) executor — the reference engine.

Compiles an optimized logical plan into a single Polars ``LazyFrame``: Iceberg scans are read
eagerly through the Phase 1 scan planner/reader (with pushed-down columns, predicate and limit),
every other node contributes its :meth:`~polaray.plan.logical.LogicalPlan.apply` step. Polars
then runs the whole pipeline with its own optimizer and multi-threaded engine.

The distributed Ray executor (Phase 3+) must produce identical results; the test suite compares
both against this engine.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import polars as pl

from polaray.config import PolarayConfig
from polaray.iceberg.scan import ScanResult, read_plan
from polaray.iceberg.scan_planner import plan_scan
from polaray.iceberg.writer import WriteSpec, write_frame
from polaray.observability.logging import get_logger
from polaray.plan import expressions as ir
from polaray.plan import logical as lp

if TYPE_CHECKING:
    from pyiceberg.manifest import DataFile

    from polaray.physical.plan import PhysicalNode

log = get_logger(__name__)


@dataclass(slots=True)
class StageMetrics:
    """Per-stage summary of a distributed run."""

    stage_id: int
    description: str
    tasks: int = 0
    rows_in: int = 0
    rows_out: int = 0
    bytes_out: int = 0
    task_seconds_total: float = 0.0
    task_seconds_max: float = 0.0
    workers: int = 0

    def render(self) -> str:
        skew = (
            self.task_seconds_max / (self.task_seconds_total / self.tasks)
            if self.tasks and self.task_seconds_total
            else 0.0
        )
        return (
            f"stage {self.stage_id}: {self.description} | tasks={self.tasks} "
            f"workers={self.workers} rows {self.rows_in:,}→{self.rows_out:,} "
            f"out={self.bytes_out / 1024 / 1024:,.1f} MiB "
            f"task-time sum={self.task_seconds_total:.2f}s max={self.task_seconds_max:.2f}s "
            f"skew={skew:.1f}x"
        )


@dataclass(slots=True)
class ExecutionResult:
    frame: pl.DataFrame
    plan: lp.LogicalPlan
    scans: list[ScanResult] = field(default_factory=list)
    seconds: float = 0.0
    engine: str = "local"
    stages: list[StageMetrics] = field(default_factory=list)
    physical: PhysicalNode | None = None  # distributed runs only

    def profile(self) -> str:
        lines = [f"engine={self.engine} wall={self.seconds:.2f}s rows={self.frame.height:,}"]
        lines += [s.render() for s in self.stages]
        return "\n".join(lines)


class LocalExecutor:
    """Runs logical plans in this process with Polars."""

    name = "local"

    def __init__(self, config: PolarayConfig, *, max_workers: int | None = None) -> None:
        self.config = config
        self.max_workers = max_workers

    def execute(self, plan: lp.LogicalPlan) -> ExecutionResult:
        t0 = time.perf_counter()
        scans: list[ScanResult] = []
        lazy = self._compile(plan, scans)
        frame = lazy.collect()
        result = ExecutionResult(frame, plan, scans, time.perf_counter() - t0)
        log.debug("plan_executed", rows=frame.height, seconds=round(result.seconds, 3))
        return result

    # ------------------------------------------------------------------ compile
    def _compile(self, node: lp.LogicalPlan, scans: list[ScanResult]) -> pl.LazyFrame:
        if isinstance(node, lp.IcebergScan):
            return self._scan_iceberg(node, scans).lazy()
        if isinstance(node, lp.InMemoryScan):
            return node.apply([])
        return node.apply([self._compile(c, scans) for c in node.children()])

    def _scan_iceberg(self, node: lp.IcebergScan, scans: list[ScanResult]) -> pl.DataFrame:
        t0 = time.perf_counter()
        src = node.source
        plan = plan_scan(
            src.table,
            columns=node.columns,
            predicate=node.predicate,
            snapshot_id=src.snapshot_id,
            as_of=src.as_of,
            ref=src.ref,
            settings=self.config.execution,
            identifier=src.identifier,
        )
        frame, metrics = read_plan(
            plan, self.config.s3, max_workers=self.max_workers, limit=node.limit
        )
        scans.append(ScanResult(frame, plan, metrics, time.perf_counter() - t0))
        return frame

    # ------------------------------------------------------------------ writes / jobs
    def write(
        self,
        plan: lp.LogicalPlan,
        spec: WriteSpec,
        distribution: tuple[ir.Expr, ...] | None = None,
    ) -> list[DataFile]:
        """Execute ``plan`` and write the result as Iceberg data files (single task)."""
        return write_frame(self.execute(plan).frame, spec, 0)

    def run_jobs(self, fn: Callable[[Any], Any], jobs: Sequence[Any]) -> list[Any]:
        if not jobs:
            return []
        workers = max(1, min(len(jobs), self.max_workers or os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, jobs))
