"""Local (in-process) executor — the reference engine.

Compiles an optimized logical plan into a single Polars ``LazyFrame``: Iceberg scans are read
eagerly through the Phase 1 scan planner/reader (with pushed-down columns, predicate and limit),
every other node contributes its :meth:`~polaray.plan.logical.LogicalPlan.apply` step. Polars
then runs the whole pipeline with its own optimizer and multi-threaded engine.

The distributed Ray executor (Phase 3+) must produce identical results; the test suite compares
both against this engine.

Inputs of at least ``streaming_threshold_bytes`` run on Polars' streaming engine. In profile mode
every logical operator is materialized on its own (exclusive time, rows in/out per operator).
"""

from __future__ import annotations

import datetime as dt
import os
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import polars as pl

from polaray.config import PolarayConfig
from polaray.iceberg.scan import ScanResult, read_plan
from polaray.iceberg.scan_planner import plan_scan
from polaray.iceberg.writer import WriteSpec, write_frame
from polaray.memory.budget import DECOMPRESSION_FACTOR, choose_engine
from polaray.observability.logging import get_logger
from polaray.observability.profiler import (
    OperatorProfile,
    QueryProfile,
    StageProfile,
    operator_label,
    scan_profile,
)
from polaray.plan import expressions as ir
from polaray.plan import logical as lp

if TYPE_CHECKING:
    from pyiceberg.manifest import DataFile

    from polaray.physical.plan import PhysicalNode

log = get_logger(__name__)


#: kept for compatibility: stage summaries are :class:`StageProfile` objects
StageMetrics = StageProfile


def now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")


def new_query_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass(slots=True)
class ExecutionResult:
    frame: pl.DataFrame
    plan: lp.LogicalPlan
    scans: list[ScanResult] = field(default_factory=list)
    seconds: float = 0.0
    engine: str = "local"
    stages: list[StageProfile] = field(default_factory=list)
    physical: PhysicalNode | None = None  # distributed runs only
    query_profile: QueryProfile | None = None

    def profile(self) -> str:
        """Text rendering of the query profile."""
        if self.query_profile is not None:
            return self.query_profile.render()
        lines = [f"engine={self.engine} wall={self.seconds:.2f}s rows={self.frame.height:,}"]
        lines += [s.render() for s in self.stages]
        return "\n".join(lines)


class LocalExecutor:
    """Runs logical plans in this process with Polars."""

    name = "local"

    def __init__(self, config: PolarayConfig, *, max_workers: int | None = None) -> None:
        self.config = config
        self.max_workers = max_workers

    def execute(self, plan: lp.LogicalPlan, *, profile: bool = False) -> ExecutionResult:
        t0 = time.perf_counter()
        started = now_iso()
        scans: list[ScanResult] = []
        operators: list[OperatorProfile] = []
        planned: dict[int, Any] = {}  # id(scan node) → ScanPlan, planned once per execution
        settings = self.config.execution
        engine = (
            choose_engine(self.estimate_input_bytes(plan, planned), settings)
            if settings.polars_engine == "auto"
            else settings.polars_engine
        )
        if profile:
            frame = self._run_profiled(plan, scans, operators, engine, planned)
        else:
            frame = _collect(self._compile(plan, scans, planned), engine)
        seconds = time.perf_counter() - t0
        qp = QueryProfile(
            query_id=new_query_id(),
            engine=self.name,
            started_at=started,
            wall_seconds=seconds,
            rows_out=frame.height,
            bytes_out=int(frame.estimated_size()),
            profile_mode=profile,
            polars_engine=engine,
            scans=[scan_profile(sc) for sc in scans],
            operators=operators,
            plan=plan.explain(),
        )
        result = ExecutionResult(frame, plan, scans, seconds, query_profile=qp)
        log.debug("plan_executed", rows=frame.height, seconds=round(seconds, 3), engine=engine)
        return result

    def estimate_input_bytes(
        self, plan: lp.LogicalPlan, planned: dict[int, Any] | None = None
    ) -> int:
        """In-memory size of the plan's inputs (Iceberg scans: planned bytes, decompressed)."""
        planned = {} if planned is None else planned
        total = 0
        for node in lp.scans(plan):
            if isinstance(node, lp.InMemoryScan):
                total += int(node.frame.estimated_size())
            elif isinstance(node, lp.IcebergScan):
                if id(node) not in planned:
                    planned[id(node)] = self._plan_scan(node)
                total += DECOMPRESSION_FACTOR * planned[id(node)].report.estimated_read_bytes
        return total

    # ------------------------------------------------------------------ compile
    def _compile(
        self, node: lp.LogicalPlan, scans: list[ScanResult], planned: dict[int, Any]
    ) -> pl.LazyFrame:
        if isinstance(node, lp.IcebergScan):
            return self._scan_iceberg(node, scans, planned).lazy()
        if isinstance(node, lp.InMemoryScan):
            return node.apply([])
        return node.apply([self._compile(c, scans, planned) for c in node.children()])

    def _run_profiled(
        self,
        node: lp.LogicalPlan,
        scans: list[ScanResult],
        operators: list[OperatorProfile],
        engine: str,
        planned: dict[int, Any],
    ) -> pl.DataFrame:
        """Materialize operator by operator (children first), timing each one."""
        inputs = [self._run_profiled(c, scans, operators, engine, planned) for c in node.children()]
        t0 = time.perf_counter()
        if isinstance(node, lp.IcebergScan):
            out = self._scan_iceberg(node, scans, planned)
        else:
            out = _collect(node.apply([f.lazy() for f in inputs]), engine)
        seconds = time.perf_counter() - t0
        if isinstance(node, lp.IcebergScan):
            rows_in = scans[-1].metrics.rows_read  # rows decoded before filtering
        elif isinstance(node, lp.InMemoryScan):
            rows_in = node.frame.height
        else:
            rows_in = sum(f.height for f in inputs)
        op = OperatorProfile(
            operator_label(node),
            tasks=1,
            rows_in=rows_in,
            rows_out=out.height,
            seconds=seconds,
            seconds_max=seconds,
            bytes_out=int(out.estimated_size()),
        )
        operators.append(op)
        return out

    def _plan_scan(self, node: lp.IcebergScan) -> Any:
        src = node.source
        return plan_scan(
            src.table,
            columns=node.columns,
            predicate=node.predicate,
            snapshot_id=src.snapshot_id,
            as_of=src.as_of,
            ref=src.ref,
            settings=self.config.execution,
            identifier=src.identifier,
        )

    def _scan_iceberg(
        self, node: lp.IcebergScan, scans: list[ScanResult], planned: dict[int, Any] | None = None
    ) -> pl.DataFrame:
        t0 = time.perf_counter()
        plan = (planned or {}).get(id(node)) or self._plan_scan(node)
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


def _collect(lf: pl.LazyFrame, engine: str) -> pl.DataFrame:
    out = lf.collect(engine="streaming" if engine == "streaming" else "in-memory")
    assert isinstance(out, pl.DataFrame)
    return out
