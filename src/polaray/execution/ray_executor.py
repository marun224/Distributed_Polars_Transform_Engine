"""Distributed executor on Ray.

Turns the optimized logical plan into a physical stage tree and submits one Ray task per
partition. Partitions stay in the object store between stages; only the final partitions are
fetched to the driver.

Fault tolerance
---------------
* worker crashes / lost objects → Ray re-executes the task (``max_retries``; lineage rebuilds
  lost partitions);
* transient I/O errors (``OSError`` family incl. S3/network, timeouts) → retried the same way;
* everything else (bad expression, type error, …) fails fast as :class:`ExecutionError` with
  the stage/task annotated, and all outstanding tasks of the query are cancelled.
"""

from __future__ import annotations

import contextlib
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

import polars as pl

from polaray.config import PolarayConfig
from polaray.errors import ExecutionError
from polaray.execution import tasks
from polaray.execution.local import ExecutionResult, StageMetrics
from polaray.execution.ray_runtime import cluster_cpus, ensure_ray
from polaray.iceberg.reader import ReadMetrics
from polaray.iceberg.scan import ScanResult
from polaray.observability.logging import get_logger, log_context
from polaray.physical import plan as pp
from polaray.physical.planner import plan_physical
from polaray.plan import logical as lp

log = get_logger(__name__)

RETRYABLE: list[type[BaseException]] = [OSError, ConnectionError, TimeoutError]


class RayExecutor:
    name = "ray"

    def __init__(self, config: PolarayConfig) -> None:
        self.config = config
        self._owns_ray = False
        self._remote: dict[str, Any] = {}

    # ------------------------------------------------------------------ lifecycle
    def _ensure(self) -> None:
        if ensure_ray(self.config.ray, self.config.execution):
            self._owns_ray = True
        if not self._remote:
            import ray

            opts = {
                "num_cpus": self.config.execution.task_cpus,
                "max_retries": self.config.execution.max_task_retries,
                "retry_exceptions": RETRYABLE,
                "num_returns": 2,
            }
            self._remote = {
                "scan": ray.remote(tasks.run_scan).options(**opts),
                "map": ray.remote(tasks.run_map).options(**opts),
                "multi": ray.remote(tasks.run_multi).options(**opts),
            }

    def shutdown(self) -> None:
        if self._owns_ray:
            import ray

            ray.shutdown()
            self._owns_ray = False
            self._remote = {}

    @property
    def parallelism(self) -> int:
        self._ensure()
        return max(1, cluster_cpus() // self.config.execution.task_cpus)

    def plan(self, plan: lp.LogicalPlan) -> pp.PhysicalNode:
        return plan_physical(plan, self.config, self.parallelism)

    # ------------------------------------------------------------------ execution
    def execute(self, plan: lp.LogicalPlan) -> ExecutionResult:
        t0 = time.perf_counter()
        physical = self.plan(plan)
        run = _Run(self, physical)
        with log_context(query_id=run.query_id):
            log.info("query_started", stages=_count_stages(physical))
            refs = run.submit(physical)
            run.guard_collect_size(refs)
            frame = tasks.from_arrow(tuple(run.get(refs)), physical.schema)
            result = ExecutionResult(
                frame=frame,
                plan=plan,
                scans=run.scan_results(),
                seconds=time.perf_counter() - t0,
                engine=self.name,
                stages=run.stage_metrics(),
                physical=physical,
            )
            log.info("query_finished", rows=frame.height, seconds=round(result.seconds, 3))
        return result

    def iter_batches(self, plan: lp.LogicalPlan) -> Iterator[pl.DataFrame]:
        """Yield result partitions one at a time (driver holds one partition at a time)."""
        physical = self.plan(plan)
        run = _Run(self, physical)
        refs = run.submit(physical)
        for ref in refs:
            (table,) = run.get([ref])
            yield tasks.from_arrow((table,), physical.schema)


def _count_stages(node: pp.PhysicalNode) -> int:
    own = 0 if isinstance(node, pp.UnionStage) else 1
    return own + sum(_count_stages(c) for c in node.children())


class _Run:
    """State of one query execution: stage ids, submitted refs, metrics."""

    def __init__(self, executor: RayExecutor, physical: pp.PhysicalNode) -> None:
        self.ex = executor
        self.cfg = executor.config
        self.physical = physical
        self.query_id = uuid.uuid4().hex[:12]
        self._next_stage = 0
        self.stage_desc: dict[int, str] = {}
        self.metric_refs: dict[int, list[Any]] = defaultdict(list)
        self.data_refs: list[Any] = []
        self.metric_of: dict[int, Any] = {}  # id(data ref) → its metrics ref
        self.scan_stages: list[tuple[int, pp.IcebergScanStage]] = []

    # ------------------------------------------------------------------ helpers
    def _stage(self, node: pp.PhysicalNode) -> int:
        sid = self._next_stage
        self._next_stage += 1
        self.stage_desc[sid] = node.describe()
        return sid

    def _ctx(self, sid: int, idx: int, schemas: tuple[pl.Schema, ...]) -> tasks.TaskContext:
        return tasks.TaskContext(
            query_id=self.query_id,
            stage_id=sid,
            task_index=idx,
            input_schemas=schemas,
            fault_injection=self.cfg.execution.fault_injection,
        )

    def _track(self, sid: int, pair: Any) -> Any:
        data, metrics = pair
        self.metric_refs[sid].append(metrics)
        self.data_refs.append(data)
        self.metric_of[id(data)] = metrics
        return data

    # ------------------------------------------------------------------ submission
    def submit(self, node: pp.PhysicalNode) -> list[Any]:
        import ray

        match node:
            case pp.IcebergScanStage():
                return self._submit_scan(node)
            case pp.MemoryScanStage():
                sid = self._stage(node)
                chunks = _chunks(node.frame, node.partitions)
                fn = self.ex._remote["map"]
                return [
                    self._track(
                        sid,
                        fn.remote(
                            self._ctx(sid, i, (node.frame.schema,)),
                            node.ops,
                            ray.put(tasks.to_arrow(chunk)),
                        ),
                    )
                    for i, chunk in enumerate(chunks)
                ]
            case pp.MapStage():
                inputs = self.submit(node.input)
                sid = self._stage(node)
                fn = self.ex._remote["map"]
                schema = (node.input.schema,)
                if node.gather:
                    return [
                        self._track(sid, fn.remote(self._ctx(sid, 0, schema), node.ops, *inputs))
                    ]
                return [
                    self._track(sid, fn.remote(self._ctx(sid, i, schema), node.ops, ref))
                    for i, ref in enumerate(inputs)
                ]
            case pp.MultiInputStage():
                lists = [self.submit(i) for i in node.inputs]
                sid = self._stage(node)
                flat = [r for refs in lists for r in refs]
                ctx = self._ctx(sid, 0, tuple(i.schema for i in node.inputs))
                counts = tuple(len(r) for r in lists)
                fn = self.ex._remote["multi"]
                return [self._track(sid, fn.remote(ctx, node.template, node.ops, counts, *flat))]
            case pp.UnionStage():
                return [r for i in node.inputs for r in self.submit(i)]
        raise TypeError(f"unknown physical node {type(node).__name__}")  # pragma: no cover

    def _submit_scan(self, node: pp.IcebergScanStage) -> list[Any]:
        import ray

        sid = self._stage(node)
        self.scan_stages.append((sid, node))
        splits = node.scan.splits
        if not splits:  # empty table / everything pruned: one empty partition
            empty = tasks.apply_ops(pl.DataFrame(schema=node.scan.output_schema), node.ops)
            return [ray.put(tasks.to_arrow(empty))]
        read_ctx = node.scan.read_context()
        fn = self.ex._remote["scan"]
        s3 = self.cfg.s3
        schema = (node.scan.output_schema,)

        def launch(i: int) -> Any:
            return self._track(
                sid, fn.remote(self._ctx(sid, i, schema), read_ctx, splits[i], s3, node.ops)
            )

        if node.limit is None:
            return [launch(i) for i in range(len(splits))]
        # Limit-aware waves: stop launching once enough rows were produced.
        refs: list[Any] = []
        rows, wave = 0, self.ex.parallelism
        i = 0
        while i < len(splits) and rows < node.limit:
            batch = [launch(j) for j in range(i, min(i + wave, len(splits)))]
            metrics = self.get(self.metric_refs[sid][-len(batch) :])
            rows += sum(m.rows_out for m in metrics)
            refs.extend(batch)
            i += len(batch)
        return refs

    # ------------------------------------------------------------------ retrieval
    def get(self, refs: list[Any]) -> list[Any]:
        import ray
        from ray.exceptions import RayError, RayTaskError

        try:
            return ray.get(refs)
        except RayTaskError as e:
            self.cancel()
            cause = getattr(e, "cause", None) or e
            notes = " ".join(getattr(cause, "__notes__", []))
            raise ExecutionError(f"{type(cause).__name__}: {cause} {notes}".strip()) from cause
        except RayError as e:  # worker died after retries, object lost, …
            self.cancel()
            raise ExecutionError(f"{type(e).__name__}: {e}") from e
        except KeyboardInterrupt:
            self.cancel()
            raise

    def cancel(self) -> None:
        import ray

        for ref in self.data_refs:
            with contextlib.suppress(Exception):  # already finished / not cancellable
                ray.cancel(ref, force=False)

    def guard_collect_size(self, final_refs: list[Any]) -> None:
        """Refuse to pull more than ``max_collect_bytes`` onto the driver."""
        limit = self.cfg.execution.max_collect_bytes
        metric_refs = [self.metric_of[id(r)] for r in final_refs if id(r) in self.metric_of]
        total = sum(m.bytes_out for m in self.get(metric_refs))
        if total > limit:
            raise ExecutionError(
                f"result is {total / 1024**2:,.0f} MiB, above max_collect_bytes "
                f"({limit / 1024**2:,.0f} MiB): write it to Iceberg or use iter_batches()"
            )

    # ------------------------------------------------------------------ metrics
    def stage_metrics(self) -> list[StageMetrics]:
        out = []
        for sid in sorted(self.metric_refs):
            ms: list[tasks.TaskMetrics] = self.get(self.metric_refs[sid])
            out.append(
                StageMetrics(
                    stage_id=sid,
                    description=self.stage_desc[sid],
                    tasks=len(ms),
                    rows_in=sum(m.rows_in for m in ms),
                    rows_out=sum(m.rows_out for m in ms),
                    bytes_out=sum(m.bytes_out for m in ms),
                    task_seconds_total=sum(m.seconds for m in ms),
                    task_seconds_max=max((m.seconds for m in ms), default=0.0),
                    workers=len({(m.node_id, m.pid) for m in ms}),
                )
            )
        return out

    def scan_results(self) -> list[ScanResult]:
        results = []
        for sid, node in self.scan_stages:
            merged = ReadMetrics()
            for m in self.get(self.metric_refs[sid]):
                if m.read is not None:
                    merged.merge(m.read)
            results.append(ScanResult(pl.DataFrame(), node.scan, merged, 0.0))
        return results


def _chunks(frame: pl.DataFrame, n: int) -> list[pl.DataFrame]:
    if frame.height == 0:
        return [frame]
    size = -(-frame.height // n)
    return [frame.slice(i, size) for i in range(0, frame.height, size)]
