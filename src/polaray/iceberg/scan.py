"""In-process Iceberg scan driver (Phase 1).

Plans a scan and reads its splits on a local thread pool. Phase 3 replaces the thread pool with
Ray tasks that call the very same :func:`~polaray.iceberg.reader.read_split`.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from polaray.config import PolarayConfig, S3Settings
from polaray.iceberg.reader import ReadMetrics, empty_frame, read_slice, read_split
from polaray.iceberg.scan_planner import ScanPlan, plan_scan
from polaray.iceberg.snapshots import AsOf
from polaray.plan import expressions as ir

if TYPE_CHECKING:
    from pyiceberg.table import Table


@dataclass(slots=True)
class ScanResult:
    frame: pl.DataFrame
    plan: ScanPlan
    metrics: ReadMetrics
    wall_seconds: float

    def summary(self) -> str:
        m = self.metrics
        lines = [
            self.plan.report.render(),
            "-" * 60,
            f"row groups : {m.row_groups_read} read / {m.row_groups_in_range} in range "
            f"(-{m.row_groups_pruned} by stats)",
            f"rows       : {m.rows_output:,} output / {m.rows_read:,} read",
            f"bytes read : {m.bytes_read / 1024 / 1024:,.1f} MiB (compressed)",
            f"wall time  : {self.wall_seconds:,.2f} s",
        ]
        return "\n".join(lines)


def read_plan(
    plan: ScanPlan,
    s3: S3Settings,
    *,
    max_workers: int | None = None,
    limit: int | None = None,
) -> tuple[pl.DataFrame, ReadMetrics]:
    """Execute a scan plan locally; splits are read concurrently and concatenated in order.

    With ``limit``, splits are read one at a time and reading stops once enough rows were
    produced (rows already pass the scan predicate, so the first ``limit`` rows are final).
    """
    ctx = plan.read_context()
    if not plan.splits:
        return empty_frame(ctx), ReadMetrics()
    if limit is not None:
        return _read_with_limit(plan, s3, limit)
    workers = max(1, min(len(plan.splits), max_workers or os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda sp: read_split(ctx, sp, s3), plan.splits))
    metrics = ReadMetrics()
    frames = []
    for df, m in results:
        frames.append(df)
        metrics.merge(m)
    return pl.concat(frames, how="vertical", rechunk=False), metrics


def _read_with_limit(
    plan: ScanPlan, s3: S3Settings, limit: int
) -> tuple[pl.DataFrame, ReadMetrics]:
    ctx = plan.read_context()
    metrics = ReadMetrics()
    frames: list[pl.DataFrame] = []
    rows = 0
    for sl in (sl for split in plan.splits for sl in split.slices):  # stop per slice, not split
        if rows >= limit:
            break
        df, m = read_slice(ctx, sl, s3)
        frames.append(df)
        metrics.merge(m)
        rows += df.height
    if not frames:
        return empty_frame(ctx), metrics
    return pl.concat(frames, how="vertical", rechunk=False).head(limit), metrics


def read_table(
    table: Table,
    config: PolarayConfig,
    *,
    columns: Sequence[str] | None = None,
    filter: ir.Expr | None = None,
    snapshot_id: int | None = None,
    as_of: AsOf | None = None,
    ref: str | None = None,
    min_splits: int | None = None,
    max_workers: int | None = None,
) -> ScanResult:
    """Plan and read an Iceberg table in-process."""
    t0 = time.perf_counter()
    plan = plan_scan(
        table,
        columns=columns,
        predicate=filter,
        snapshot_id=snapshot_id,
        as_of=as_of,
        ref=ref,
        settings=config.execution,
        min_splits=min_splits,
    )
    frame, metrics = read_plan(plan, config.s3, max_workers=max_workers)
    return ScanResult(frame, plan, metrics, time.perf_counter() - t0)
