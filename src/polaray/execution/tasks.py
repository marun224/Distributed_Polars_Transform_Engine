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
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import pyarrow as pa

from polaray.config import S3Settings
from polaray.execution.partitioning import OutputSpec, sample_keys, split
from polaray.iceberg.reader import ReadContext, ReadMetrics, read_split
from polaray.iceberg.splits import ScanSplit
from polaray.iceberg.writer import WriteSpec, write_frame
from polaray.observability.logging import get_logger, log_context
from polaray.observability.profiler import OperatorStat, operator_label
from polaray.plan import expressions as ir
from polaray.plan import logical as lp

if TYPE_CHECKING:
    from pyiceberg.manifest import DataFile

log = get_logger(__name__)

Ops = tuple[lp.LogicalPlan, ...]


@dataclass(frozen=True, slots=True)
class TaskContext:
    query_id: str
    stage_id: int
    task_index: int
    input_schemas: tuple[pl.Schema, ...] = ()
    fault_injection: str | None = None
    #: profile mode: materialize each operator and record its rows / time
    profile: bool = False
    #: "auto" | "in-memory" | "streaming" (see polaray.memory.budget.choose_engine)
    polars_engine: str = "auto"
    streaming_threshold_bytes: int = 512 * 1024 * 1024

    def engine_for(self, input_bytes: int) -> str:
        if self.polars_engine != "auto":
            return self.polars_engine
        return "streaming" if input_bytes >= self.streaming_threshold_bytes else "in-memory"


@dataclass(slots=True)
class TaskMetrics:
    stage_id: int
    task_index: int
    rows_in: int = 0
    rows_out: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    seconds: float = 0.0
    #: epoch seconds (stage wall time / tracing)
    started: float = 0.0
    ended: float = 0.0
    pid: int = 0
    node_id: str = ""
    engine: str = "in-memory"
    read: ReadMetrics | None = None
    operators: list[OperatorStat] = field(default_factory=list)
    extra: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers
def apply_ops(
    df: pl.DataFrame,
    ops: Ops,
    *,
    engine: str = "in-memory",
    profile: list[OperatorStat] | None = None,
) -> pl.DataFrame:
    """Run a fused operator chain over one partition as a single Polars lazy pipeline.

    With ``profile`` (a list to fill), every operator is materialized on its own and its rows,
    time and output size are appended — slower, used only in profile mode.
    """
    if not ops:
        return df
    if profile is not None:
        for op in ops:
            t0 = time.perf_counter()
            rows_in = df.height
            df = collect(op.apply([df.lazy()]), engine)
            profile.append(
                OperatorStat(
                    operator_label(op), rows_in, df.height, time.perf_counter() - t0,
                    int(df.estimated_size()),
                )
            )  # fmt: skip
        return df
    lf = df.lazy()
    for op in ops:
        lf = op.apply([lf])
    return collect(lf, engine)


def collect(lf: pl.LazyFrame, engine: str) -> pl.DataFrame:
    """Collect on Polars' in-memory or streaming engine."""
    out = lf.collect(engine="streaming" if engine == "streaming" else "in-memory")
    assert isinstance(out, pl.DataFrame)
    return out


def to_arrow(df: pl.DataFrame) -> pa.Table:
    """Arrow block for Ray's object store.

    Uses the oldest compat level (``large_string`` / ``large_binary`` instead of view types):
    a view-typed slice still references its parent's whole string buffers, so a 1k-row slice of
    a 1M-row frame would ship every string; and Ray's Arrow serializer (Linux) rejects view
    types. The conversion copies only the slice's strings.
    """
    return df.to_arrow(compat_level=pl.CompatLevel.oldest())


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

        if not ray.is_initialized():  # in-process call: don't start Ray just to ask
            return ""
        return ray.get_runtime_context().get_node_id()
    except Exception:  # pragma: no cover - outside Ray
        return ""


def _maybe_inject_oom(ctx: TaskContext, rows: int) -> None:
    """Testing hook: emulate a memory limit — tasks with more than n input rows fail."""
    if not ctx.fault_injection or not ctx.fault_injection.startswith("oom_rows:"):
        return
    limit = int(ctx.fault_injection.partition(":")[2])
    if rows > limit:
        raise MemoryError(f"injected: {rows} input rows exceed the emulated limit of {limit}")


def _maybe_inject_fault(ctx: TaskContext) -> None:
    """Testing hook: fail the first task of the first stage exactly once per query."""
    if not ctx.fault_injection or ctx.stage_id != 0 or ctx.task_index != 0:
        return
    mode, _, directory = ctx.fault_injection.partition(":")
    if mode == "oom_rows":
        return
    marker = Path(directory) / f"{ctx.query_id}.fault"
    if marker.exists():
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    if mode == "crash":
        os._exit(1)  # simulate a worker process dying mid-task
    raise OSError("injected transient failure (testing)")


@dataclass(slots=True)
class _Started:
    """Per-task bookkeeping shared by the task bodies."""

    t0: float = field(default_factory=time.perf_counter)
    wall: float = field(default_factory=time.time)
    operators: list[OperatorStat] | None = None
    engine: str = "in-memory"
    bytes_in: int = 0

    def run(self, ctx: TaskContext, df: pl.DataFrame, ops: Ops) -> pl.DataFrame:
        """Pick the Polars engine from the input size, then apply ``ops`` (profiled if asked)."""
        self.bytes_in = int(df.estimated_size())
        self.engine = ctx.engine_for(self.bytes_in)
        _maybe_inject_oom(ctx, df.height)
        if ctx.profile and self.operators is None:
            self.operators = []
        return apply_ops(df, ops, engine=self.engine, profile=self.operators)


def _finish(
    ctx: TaskContext,
    df: pl.DataFrame,
    rows_in: int,
    st: _Started,
    out: OutputSpec | None,
    read: ReadMetrics | None = None,
) -> tuple[Any, ...]:
    """Emit one block, or ``out.n`` blocks when the stage's output is shuffled."""
    blocks = split(df, out) if out is not None else [df]
    tables = [to_arrow(b) for b in blocks]
    m = TaskMetrics(
        stage_id=ctx.stage_id,
        task_index=ctx.task_index,
        rows_in=rows_in,
        rows_out=df.height,
        bytes_in=st.bytes_in,
        bytes_out=sum(t.nbytes for t in tables),
        seconds=time.perf_counter() - st.t0,
        started=st.wall,
        ended=time.time(),
        pid=os.getpid(),
        node_id=_node_id(),
        engine=st.engine,
        read=read,
        operators=st.operators or [],
        extra={"blocks": float(len(tables))},
    )
    return (*tables, m)


def _annotate(e: BaseException, ctx: TaskContext) -> None:
    e.add_note(f"[polaray query {ctx.query_id} stage {ctx.stage_id} task {ctx.task_index}]")


# --------------------------------------------------------------------------- task bodies
def run_scan(
    ctx: TaskContext,
    read_ctx: ReadContext,
    scan_split: ScanSplit,
    s3: S3Settings,
    ops: Ops,
    out: OutputSpec | None = None,
) -> tuple[Any, ...]:
    """Read one Iceberg split and apply the fused operator chain."""
    st = _Started()
    with log_context(query_id=ctx.query_id, stage_id=ctx.stage_id, task_id=ctx.task_index):
        try:
            _maybe_inject_fault(ctx)
            df, read = read_split(read_ctx, scan_split, s3)
            return _finish(ctx, st.run(ctx, df, ops), df.height, st, out, read)
        except Exception as e:
            _annotate(e, ctx)
            raise


def run_map(
    ctx: TaskContext, ops: Ops, out: OutputSpec | None, *tables: pa.Table
) -> tuple[Any, ...]:
    """Concatenate the given input partitions and apply the fused operator chain."""
    st = _Started()
    with log_context(query_id=ctx.query_id, stage_id=ctx.stage_id, task_id=ctx.task_index):
        try:
            _maybe_inject_fault(ctx)
            df = from_arrow(tables, ctx.input_schemas[0])
            return _finish(ctx, st.run(ctx, df, ops), df.height, st, out)
        except Exception as e:
            _annotate(e, ctx)
            raise


def run_multi(
    ctx: TaskContext,
    template: lp.LogicalPlan,
    ops: Ops,
    counts: tuple[int, ...],
    out: OutputSpec | None,
    *tables: pa.Table,
) -> tuple[Any, ...]:
    """Multi-input operator (join / union) over gathered inputs, then the operator chain."""
    st = _Started()
    with log_context(query_id=ctx.query_id, stage_id=ctx.stage_id, task_id=ctx.task_index):
        try:
            _maybe_inject_fault(ctx)
            frames: list[pl.DataFrame] = []
            pos = 0
            for schema, n in zip(ctx.input_schemas, counts, strict=True):
                frames.append(from_arrow(tables[pos : pos + n], schema))
                pos += n
            rows_in = sum(f.height for f in frames)
            bytes_in = sum(int(f.estimated_size()) for f in frames)
            engine = ctx.engine_for(bytes_in)
            _maybe_inject_oom(ctx, rows_in)
            t1 = time.perf_counter()
            joined = collect(template.apply([f.lazy() for f in frames]), engine)
            if ctx.profile:
                st.operators = [
                    OperatorStat(
                        operator_label(template), rows_in, joined.height,
                        time.perf_counter() - t1, int(joined.estimated_size()),
                    )
                ]  # fmt: skip
            df_out = st.run(ctx, joined, ops)
            st.bytes_in, st.engine = bytes_in, engine
            return _finish(ctx, df_out, rows_in, st, out)
        except Exception as e:
            _annotate(e, ctx)
            raise


def run_sample(ctx: TaskContext, keys: tuple[ir.Expr, ...], k: int, *tables: pa.Table) -> pa.Table:
    """Up to ``k`` sampled sort-key rows of one partition (for range boundaries)."""
    df = from_arrow(tables, ctx.input_schemas[0])
    return to_arrow(sample_keys(df, keys, k, seed=ctx.task_index))


def run_write(ctx: TaskContext, spec: WriteSpec, *tables: pa.Table) -> list[DataFile]:
    """Write one partition's rows as Iceberg data files (task id = partition index)."""
    with log_context(query_id=ctx.query_id, stage_id=ctx.stage_id, task_id=ctx.task_index):
        try:
            _maybe_inject_fault(ctx)
            df = from_arrow(tables, ctx.input_schemas[0])
            return write_frame(df, spec, ctx.task_index)
        except Exception as e:
            _annotate(e, ctx)
            raise


def run_job(fn: Callable[[Any], Any], job: Any) -> Any:
    """Generic task body for self-contained jobs (e.g. copy-on-write file rewrites)."""
    return fn(job)
