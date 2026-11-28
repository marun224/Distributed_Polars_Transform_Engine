"""Task bodies executed on Ray workers.

Plain functions (wrapped with ``ray.remote`` by the executor) so they stay importable and
unit-testable without Ray. Partitions travel as Arrow tables (zero-copy through the object
store); Polars converts them zero-copy on both ends.

Each task returns ``(table, TaskMetrics)``; the executor submits them with ``num_returns=2`` so
the small metrics object can be fetched without pulling the data.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
import pyarrow as pa

from polaray.config import S3Settings
from polaray.iceberg.reader import ReadContext, ReadMetrics, read_split
from polaray.iceberg.splits import ScanSplit
from polaray.observability.logging import get_logger, log_context
from polaray.plan import logical as lp

log = get_logger(__name__)

Ops = tuple[lp.LogicalPlan, ...]


@dataclass(frozen=True, slots=True)
class TaskContext:
    query_id: str
    stage_id: int
    task_index: int
    input_schemas: tuple[pl.Schema, ...] = ()
    fault_injection: str | None = None


@dataclass(slots=True)
class TaskMetrics:
    stage_id: int
    task_index: int
    rows_in: int = 0
    rows_out: int = 0
    bytes_out: int = 0
    seconds: float = 0.0
    pid: int = 0
    node_id: str = ""
    read: ReadMetrics | None = None
    extra: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers
def apply_ops(df: pl.DataFrame, ops: Ops) -> pl.DataFrame:
    """Run a fused operator chain over one partition as a single Polars lazy pipeline."""
    if not ops:
        return df
    lf = df.lazy()
    for op in ops:
        lf = op.apply([lf])
    return lf.collect()


def to_arrow(df: pl.DataFrame) -> pa.Table:
    return df.to_arrow(compat_level=pl.CompatLevel.newest())


def from_arrow(tables: tuple[pa.Table, ...], schema: pl.Schema) -> pl.DataFrame:
    frames = []
    for t in tables:
        f = pl.from_arrow(t, rechunk=False)
        assert isinstance(f, pl.DataFrame)
        frames.append(f)
    if not frames:
        return pl.DataFrame(schema=schema)
    return frames[0] if len(frames) == 1 else pl.concat(frames, how="vertical", rechunk=False)


def _node_id() -> str:
    try:
        import ray

        return ray.get_runtime_context().get_node_id()
    except Exception:  # pragma: no cover - outside Ray
        return ""


def _maybe_inject_fault(ctx: TaskContext) -> None:
    """Testing hook: fail the first task of the first stage exactly once per query."""
    if not ctx.fault_injection or ctx.stage_id != 0 or ctx.task_index != 0:
        return
    mode, _, directory = ctx.fault_injection.partition(":")
    marker = Path(directory) / f"{ctx.query_id}.fault"
    if marker.exists():
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    if mode == "crash":
        os._exit(1)  # simulate a worker process dying mid-task
    raise OSError("injected transient failure (testing)")


def _finish(
    ctx: TaskContext, df: pl.DataFrame, rows_in: int, t0: float, read: ReadMetrics | None = None
) -> tuple[pa.Table, TaskMetrics]:
    table = to_arrow(df)
    m = TaskMetrics(
        stage_id=ctx.stage_id,
        task_index=ctx.task_index,
        rows_in=rows_in,
        rows_out=table.num_rows,
        bytes_out=table.nbytes,
        seconds=time.perf_counter() - t0,
        pid=os.getpid(),
        node_id=_node_id(),
        read=read,
    )
    return table, m


def _annotate(e: BaseException, ctx: TaskContext) -> None:
    e.add_note(f"[polaray query {ctx.query_id} stage {ctx.stage_id} task {ctx.task_index}]")


# --------------------------------------------------------------------------- task bodies
def run_scan(
    ctx: TaskContext, read_ctx: ReadContext, split: ScanSplit, s3: S3Settings, ops: Ops
) -> tuple[pa.Table, TaskMetrics]:
    """Read one Iceberg split and apply the fused operator chain."""
    t0 = time.perf_counter()
    with log_context(query_id=ctx.query_id, stage_id=ctx.stage_id, task_id=ctx.task_index):
        try:
            _maybe_inject_fault(ctx)
            df, read = read_split(read_ctx, split, s3)
            rows_in = df.height
            return _finish(ctx, apply_ops(df, ops), rows_in, t0, read)
        except Exception as e:
            _annotate(e, ctx)
            raise


def run_map(ctx: TaskContext, ops: Ops, *tables: pa.Table) -> tuple[pa.Table, TaskMetrics]:
    """Concatenate the given input partitions and apply the fused operator chain."""
    t0 = time.perf_counter()
    with log_context(query_id=ctx.query_id, stage_id=ctx.stage_id, task_id=ctx.task_index):
        try:
            _maybe_inject_fault(ctx)
            df = from_arrow(tables, ctx.input_schemas[0])
            return _finish(ctx, apply_ops(df, ops), df.height, t0)
        except Exception as e:
            _annotate(e, ctx)
            raise


def run_multi(
    ctx: TaskContext,
    template: lp.LogicalPlan,
    ops: Ops,
    counts: tuple[int, ...],
    *tables: pa.Table,
) -> tuple[pa.Table, TaskMetrics]:
    """Multi-input operator (join / union) over gathered inputs, then the operator chain."""
    t0 = time.perf_counter()
    with log_context(query_id=ctx.query_id, stage_id=ctx.stage_id, task_id=ctx.task_index):
        try:
            _maybe_inject_fault(ctx)
            inputs: list[pl.LazyFrame] = []
            pos, rows_in = 0, 0
            for schema, n in zip(ctx.input_schemas, counts, strict=True):
                df = from_arrow(tables[pos : pos + n], schema)
                rows_in += df.height
                inputs.append(df.lazy())
                pos += n
            df_out = apply_ops(template.apply(inputs).collect(), ops)
            return _finish(ctx, df_out, rows_in, t0)
        except Exception as e:
            _annotate(e, ctx)
            raise
