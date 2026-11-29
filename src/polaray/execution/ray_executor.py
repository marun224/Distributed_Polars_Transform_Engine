"""Distributed executor on Ray.

Turns the optimized logical plan into a physical stage tree and submits one Ray task per
partition. A *partition* is a list of Arrow blocks in the object store: one block for narrow
stages, one block per producer task after a shuffle (producers emit ``n`` blocks each via
``num_returns``). Only the final partitions are fetched to the driver.

Fault tolerance
---------------
* worker crashes / lost objects → Ray re-executes the task (``max_retries``; lineage rebuilds
  lost blocks, including shuffle blocks);
* transient I/O errors (``OSError`` family incl. S3/network, timeouts) → retried the same way;
* everything else (bad expression, type error, …) fails fast as :class:`ExecutionError` with
  the stage/task annotated, and all outstanding tasks of the query are cancelled.

Memory (Phase 7)
----------------
* each task requests Ray ``memory`` = estimated input x operator multiplier (clamped), so the
  scheduler limits how much work runs concurrently on a node;
* at most ``max_inflight_tasks`` unfinished tasks per stage (backpressure on the object store);
* a query whose task ran out of memory is re-planned with half-size partitions and re-run
  (``oom_retries``); the profile records how many times.
"""

from __future__ import annotations

import contextlib
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import polars as pl

from polaray.config import PolarayConfig
from polaray.errors import ExecutionError
from polaray.execution import tasks
from polaray.execution.local import ExecutionResult, new_query_id, now_iso
from polaray.execution.partitioning import HashSpec, OutputSpec, RangeSpec, boundaries_from_samples
from polaray.execution.ray_runtime import cluster_cpus, ensure_ray, min_node_memory
from polaray.iceberg.reader import ReadMetrics
from polaray.iceberg.scan import ScanResult
from polaray.iceberg.writer import WriteSpec
from polaray.memory.budget import DECOMPRESSION_FACTOR, is_oom, smaller_partitions
from polaray.memory.budget import task_memory_request as memory_request
from polaray.observability.logging import get_logger, log_context
from polaray.observability.profiler import (
    QueryProfile,
    StageProfile,
    aggregate_operators,
    scan_profile,
)
from polaray.physical import plan as pp
from polaray.physical.planner import plan_physical
from polaray.plan import expressions as ir
from polaray.plan import logical as lp

if TYPE_CHECKING:
    from pyiceberg.manifest import DataFile

log = get_logger(__name__)

RETRYABLE: list[type[BaseException]] = [OSError, ConnectionError, TimeoutError]
SAMPLES_PER_PARTITION = 256

Ref = Any
Partition = list[Ref]


class RayExecutor:
    name = "ray"

    def __init__(self, config: PolarayConfig) -> None:
        self.config = config
        self._owns_ray = False
        self._remote: dict[str, Any] = {}
        self._opts: dict[str, Any] = {}
        self._node_memory: float | None = None

    # ------------------------------------------------------------------ lifecycle
    def _ensure(self) -> None:
        if ensure_ray(self.config.ray, self.config.execution):
            self._owns_ray = True
        if not self._remote:
            import ray

            self._opts = {
                "num_cpus": self.config.execution.task_cpus,
                "max_retries": self.config.execution.max_task_retries,
                "retry_exceptions": RETRYABLE,
            }
            self._node_memory = min_node_memory()
            self._remote = {
                "scan": ray.remote(tasks.run_scan),
                "map": ray.remote(tasks.run_map),
                "multi": ray.remote(tasks.run_multi),
                "sample": ray.remote(tasks.run_sample),
                "write": ray.remote(tasks.run_write),
                "job": ray.remote(tasks.run_job),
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

    def plan(self, plan: lp.LogicalPlan, config: PolarayConfig | None = None) -> pp.PhysicalNode:
        return plan_physical(plan, config or self.config, self.parallelism)

    # ------------------------------------------------------------------ execution
    def execute(self, plan: lp.LogicalPlan, *, profile: bool = False) -> ExecutionResult:
        """Run ``plan``; on an out-of-memory task, re-plan with half-size partitions and retry."""
        t0 = time.perf_counter()
        started = now_iso()
        query_id = new_query_id()
        config = self.config
        attempt = 0
        with log_context(query_id=query_id):
            _ = self.parallelism  # start/connect Ray first: not part of planning time
            t_plan = time.perf_counter()
            physical = self.plan(plan, config)
            planning = time.perf_counter() - t_plan
            while True:
                run = _Run(self, physical, config=config, query_id=query_id, profile=profile)
                try:
                    log.info("query_started", stages=_count_stages(physical), attempt=attempt)
                    parts = run.partitions(physical)
                    blocks = [b for p in parts for b in p]
                    run.guard_collect_size(blocks)
                    frame = tasks.from_arrow(tuple(run.get(blocks)), physical.schema)
                    break
                except ExecutionError as e:
                    if not e.oom or attempt >= config.execution.oom_retries:
                        raise
                    smaller = smaller_partitions(config, self.parallelism)
                    t_plan = time.perf_counter()
                    replanned = self.plan(plan, smaller)
                    planning = time.perf_counter() - t_plan
                    if replanned.explain() == physical.explain():
                        # e.g. every scan split is already a single Parquet row group
                        raise ExecutionError(
                            f"{e} (not retried: smaller partitions give the same tasks; "
                            "scan splits cannot go below one Parquet row group)",
                            stage=e.stage, task=e.task, oom=True,
                        ) from e  # fmt: skip
                    attempt += 1
                    config, physical = smaller, replanned
                    log.warning(
                        "query_oom_retry", attempt=attempt, error=str(e)[:200],
                        default_partitions=config.execution.default_partitions,
                        target_split_bytes=config.execution.target_split_bytes,
                    )  # fmt: skip
            stages = run.stage_metrics()
            scans = run.scan_results()
            seconds = time.perf_counter() - t0
            qp = QueryProfile(
                query_id=query_id,
                engine=self.name,
                started_at=started,
                wall_seconds=seconds,
                planning_seconds=planning,
                rows_out=frame.height,
                bytes_out=int(frame.estimated_size()),
                oom_retries=attempt,
                profile_mode=profile,
                scans=[scan_profile(sc) for sc in scans],
                stages=stages,
                plan=physical.explain(),
            )
            result = ExecutionResult(
                frame=frame,
                plan=plan,
                scans=scans,
                seconds=seconds,
                engine=self.name,
                stages=stages,
                physical=physical,
                query_profile=qp,
            )
            log.info("query_finished", rows=frame.height, seconds=round(seconds, 3))
        return result

    def write(
        self,
        plan: lp.LogicalPlan,
        spec: WriteSpec,
        distribution: tuple[ir.Expr, ...] | None = None,
    ) -> list[DataFile]:
        """Execute ``plan`` and write each result partition as Iceberg data files.

        With ``distribution`` keys (partition transforms), rows are hash-distributed first so each
        partition value is written by one task — few, large files instead of many small ones.
        """
        physical = self.plan(plan)
        if distribution and physical.num_partitions > 1:
            physical = pp.ShuffleStage(physical, HashSpec(distribution, physical.num_partitions))
        run = _Run(self, physical)
        with log_context(query_id=run.query_id):
            parts = run.partitions(physical)
            sid = run._stage(physical, None)
            run.stage_desc[sid] = f"IcebergWrite partitions={len(parts)}"
            fn = self._remote["write"].options(**self._opts, num_returns=1)
            refs = [
                fn.remote(run._ctx(sid, i, (physical.schema,)), spec, *p)
                for i, p in enumerate(parts)
            ]
            run.data_refs.extend(refs)
            return [f for files in run.get(refs) for f in files]

    def run_jobs(self, fn: Callable[[Any], Any], jobs: Sequence[Any]) -> list[Any]:
        """Run self-contained jobs as Ray tasks (same retry policy as query tasks)."""
        if not jobs:
            return []
        self._ensure()
        remote = self._remote["job"].options(**self._opts, num_returns=1)
        run = _Run(self, pp.UnionStage(()))
        refs = [remote.remote(fn, job) for job in jobs]
        run.data_refs.extend(refs)
        return run.get(refs)

    def iter_batches(self, plan: lp.LogicalPlan) -> Iterator[pl.DataFrame]:
        """Yield result partitions one at a time (driver holds one partition at a time)."""
        physical = self.plan(plan)
        run = _Run(self, physical)
        for part in run.partitions(physical):
            yield tasks.from_arrow(tuple(run.get(part)), physical.schema)


def _count_stages(node: pp.PhysicalNode) -> int:
    own = 0 if isinstance(node, (pp.UnionStage, pp.ShuffleStage)) else 1
    return own + sum(_count_stages(c) for c in node.children())


class _Run:
    """State of one query execution: stage ids, submitted refs, metrics."""

    def __init__(
        self,
        executor: RayExecutor,
        physical: pp.PhysicalNode,
        *,
        config: PolarayConfig | None = None,
        query_id: str | None = None,
        profile: bool = False,
    ) -> None:
        self.ex = executor
        self.cfg = config or executor.config
        self.physical = physical
        self.query_id = query_id or new_query_id()
        self.profile = profile
        self._next_stage = 0
        self.stage_desc: dict[int, str] = {}
        self.stage_shuffled: dict[int, bool] = {}
        self.metric_refs: dict[int, list[Ref]] = defaultdict(list)
        self.pending: dict[int, list[Ref]] = defaultdict(list)  # unfinished tasks per stage
        self.data_refs: list[Ref] = []
        self.metric_of: dict[int, Ref] = {}  # id(data block) → producer's metrics ref
        self.scan_stages: list[tuple[int, pp.IcebergScanStage]] = []
        self._estimates: dict[int, int] = {}
        limit = self.cfg.execution.max_inflight_tasks
        self.max_inflight = limit or 2 * executor.parallelism

    # ------------------------------------------------------------------ helpers
    def _stage(self, node: pp.PhysicalNode, out: OutputSpec | None) -> int:
        sid = self._next_stage
        self._next_stage += 1
        suffix = f" ⇒ {out.describe()}" if out is not None else ""
        self.stage_desc[sid] = node.describe() + suffix
        self.stage_shuffled[sid] = out is not None
        return sid

    def _ctx(self, sid: int, idx: int, schemas: tuple[pl.Schema, ...]) -> tasks.TaskContext:
        ex = self.cfg.execution
        return tasks.TaskContext(
            query_id=self.query_id,
            stage_id=sid,
            task_index=idx,
            input_schemas=schemas,
            fault_injection=ex.fault_injection,
            profile=self.profile,
            polars_engine=ex.polars_engine,
            streaming_threshold_bytes=ex.streaming_threshold_bytes,
        )

    def _call(
        self, kind: str, sid: int, out: OutputSpec | None, *args: Any, est: int = 0
    ) -> list[Ref]:
        """Submit one task; returns its data block refs (1, or ``out.n`` when shuffling).

        ``est`` is the task's estimated input size, used for its Ray memory request. Waits
        while the stage already has ``max_inflight`` unfinished tasks (backpressure).
        """
        self._throttle(sid)
        n = out.n if out is not None else 1
        opts = dict(self.ex._opts, num_returns=n + 1)
        mem = memory_request(est, kind, self.cfg.execution, self.ex._node_memory)
        if mem is not None:
            opts["memory"] = mem
        refs = self.ex._remote[kind].options(**opts).remote(*args)
        data, metrics = list(refs[:-1]), refs[-1]
        self.metric_refs[sid].append(metrics)
        self.pending[sid].append(metrics)
        self.data_refs.extend(data)
        for d in data:
            self.metric_of[id(d)] = metrics
        return data

    def _throttle(self, sid: int) -> None:
        pending = self.pending[sid]
        if len(pending) < self.max_inflight:
            return
        import ray

        while len(pending) >= self.max_inflight:
            _, still = ray.wait(pending, num_returns=1, fetch_local=False)
            pending[:] = still

    # ------------------------------------------------------------------ size estimates
    def estimate(self, node: pp.PhysicalNode) -> int:
        """Estimated in-memory bytes of ``node``'s whole output (heuristic, upper bound)."""
        key = id(node)
        if key not in self._estimates:
            self._estimates[key] = self._estimate(node)
        return self._estimates[key]

    def _estimate(self, node: pp.PhysicalNode) -> int:
        match node:
            case pp.IcebergScanStage():
                return DECOMPRESSION_FACTOR * sum(
                    sp.estimated_read_bytes for sp in node.scan.splits
                )
            case pp.MemoryScanStage():
                return int(node.frame.estimated_size())
            case pp.MapStage() | pp.ShuffleStage() | pp.RangeShuffleStage():
                return self.estimate(node.input)
            case pp.UnionStage() | pp.MultiInputStage():
                return sum(self.estimate(i) for i in node.inputs)
            case pp.BroadcastJoinStage():
                return self.estimate(node.probe) + self.estimate(node.build)
            case pp.PartitionedJoinStage():
                return self.estimate(node.left) + self.estimate(node.right)
        return 0  # pragma: no cover

    def per_partition(self, node: pp.PhysicalNode) -> int:
        return self.estimate(node) // max(1, node.num_partitions)

    @staticmethod
    def _regroup(outputs: list[list[Ref]], out: OutputSpec | None) -> list[Partition]:
        if out is None:
            return [list(o) for o in outputs]
        return [[o[j] for o in outputs] for j in range(out.n)]

    # ------------------------------------------------------------------ partitions
    def partitions(self, node: pp.PhysicalNode) -> list[Partition]:
        match node:
            case pp.UnionStage():
                return [p for c in node.inputs for p in self.partitions(c)]
            case pp.ShuffleStage():
                return self._regroup(self._outputs(node.input, node.spec), node.spec)
            case pp.RangeShuffleStage():
                return self._range_shuffle(node)
        return self._regroup(self._outputs(node, None), None)

    def _outputs(self, node: pp.PhysicalNode, out: OutputSpec | None) -> list[list[Ref]]:
        """Run ``node``'s tasks; each task's blocks (split by ``out`` when given)."""
        import ray

        match node:
            case pp.UnionStage():
                return [o for c in node.inputs for o in self._outputs(c, out)]
            case pp.ShuffleStage() | pp.RangeShuffleStage():  # re-split: extra hop (rare)
                parts = self.partitions(node)
                sid = self._stage(node, out)
                schema = (node.schema,)
                est = self.per_partition(node)
                return [
                    self._call("map", sid, out, self._ctx(sid, i, schema), (), out, *p, est=est)
                    for i, p in enumerate(parts)
                ]
            case pp.IcebergScanStage():
                return self._scan(node, out)
            case pp.MemoryScanStage():
                sid = self._stage(node, out)
                schema = (node.frame.schema,)
                return [
                    self._call(
                        "map", sid, out, self._ctx(sid, i, schema), node.ops, out,
                        ray.put(tasks.to_arrow(chunk)), est=int(chunk.estimated_size()),
                    )
                    for i, chunk in enumerate(_chunks(node.frame, node.partitions))
                ]  # fmt: skip
            case pp.MapStage():
                parts = self.partitions(node.input)
                sid = self._stage(node, out)
                schema = (node.input.schema,)
                if node.gather:
                    flat = [b for p in parts for b in p]
                    ctx = self._ctx(sid, 0, schema)
                    est = self.estimate(node.input)
                    return [self._call("map", sid, out, ctx, node.ops, out, *flat, est=est)]
                est = self.per_partition(node.input)
                return [
                    self._call(
                        "map", sid, out, self._ctx(sid, i, schema), node.ops, out, *p, est=est
                    )
                    for i, p in enumerate(parts)
                ]
            case pp.MultiInputStage():
                lists = [[b for p in self.partitions(i) for b in p] for i in node.inputs]
                sid = self._stage(node, out)
                ctx = self._ctx(sid, 0, tuple(i.schema for i in node.inputs))
                counts = tuple(len(x) for x in lists)
                flat = [b for x in lists for b in x]
                est = self.estimate(node)
                return [
                    self._call(
                        "multi", sid, out, ctx, node.template, node.ops, counts, out, *flat,
                        est=est,
                    )
                ]  # fmt: skip
            case pp.BroadcastJoinStage():
                probe = self.partitions(node.probe)
                build = [b for p in self.partitions(node.build) for b in p]
                sid = self._stage(node, out)
                schemas = (
                    (node.build.schema, node.probe.schema)
                    if node.build_is_left
                    else (node.probe.schema, node.build.schema)
                )
                outputs = []
                est = self.estimate(node.build) + self.per_partition(node.probe)
                for i, p in enumerate(probe):
                    if node.build_is_left:
                        counts, blocks = (len(build), len(p)), [*build, *p]
                    else:
                        counts, blocks = (len(p), len(build)), [*p, *build]
                    outputs.append(
                        self._call(
                            "multi", sid, out, self._ctx(sid, i, schemas), node.template,
                            node.ops, counts, out, *blocks, est=est,
                        )
                    )  # fmt: skip
                return outputs
            case pp.PartitionedJoinStage():
                left, right = self.partitions(node.left), self.partitions(node.right)
                if len(left) != len(right):  # pragma: no cover - planner invariant
                    raise ExecutionError("co-partitioned join inputs differ in partition count")
                sid = self._stage(node, out)
                schemas = (node.left.schema, node.right.schema)
                est = self.per_partition(node.left) + self.per_partition(node.right)
                return [
                    self._call(
                        "multi", sid, out, self._ctx(sid, j, schemas), node.template, node.ops,
                        (len(lp_), len(rp)), out, *lp_, *rp, est=est,
                    )
                    for j, (lp_, rp) in enumerate(zip(left, right, strict=True))
                ]  # fmt: skip
        raise TypeError(f"unknown physical node {type(node).__name__}")  # pragma: no cover

    def _scan(self, node: pp.IcebergScanStage, out: OutputSpec | None) -> list[list[Ref]]:
        import ray

        sid = self._stage(node, out)
        self.scan_stages.append((sid, node))
        splits = node.scan.splits
        if not splits:  # empty table / everything pruned: one empty partition
            empty = tasks.apply_ops(pl.DataFrame(schema=node.scan.output_schema), node.ops)
            n = out.n if out is not None else 1
            return [[ray.put(tasks.to_arrow(empty)) for _ in range(n)]]
        read_ctx = node.scan.read_context()
        s3 = self.cfg.s3
        schema = (node.scan.output_schema,)

        def launch(i: int) -> list[Ref]:
            est = DECOMPRESSION_FACTOR * splits[i].estimated_read_bytes
            return self._call(
                "scan", sid, out, self._ctx(sid, i, schema), read_ctx, splits[i], s3, node.ops,
                out, est=est,
            )  # fmt: skip

        if node.limit is None or out is not None:
            return [launch(i) for i in range(len(splits))]
        # Limit-aware waves: stop launching once enough rows were produced.
        outputs: list[list[Ref]] = []
        rows, wave, i = 0, self.ex.parallelism, 0
        while i < len(splits) and rows < node.limit:
            batch = [launch(j) for j in range(i, min(i + wave, len(splits)))]
            metrics = self.get(self.metric_refs[sid][-len(batch) :])
            rows += sum(m.rows_out for m in metrics)
            outputs.extend(batch)
            i += len(batch)
        return outputs

    def _range_shuffle(self, node: pp.RangeShuffleStage) -> list[Partition]:
        parts = self.partitions(node.input)
        schema = (node.input.schema,)
        sample_fn = self.ex._remote["sample"].options(**self.ex._opts, num_returns=1)
        sample_refs = [
            sample_fn.remote(self._ctx(-1, i, schema), node.spec.keys, SAMPLES_PER_PARTITION, *p)
            for i, p in enumerate(parts)
        ]
        samples = tasks.from_arrow(tuple(self.get(sample_refs)), pl.Schema())
        spec: RangeSpec = replace(node.spec, boundaries=boundaries_from_samples(samples, node.spec))
        sid = self._stage(node, spec)
        est = self.per_partition(node.input)
        outputs = [
            self._call("map", sid, spec, self._ctx(sid, i, schema), (), spec, *p, est=est)
            for i, p in enumerate(parts)
        ]
        return self._regroup(outputs, spec)

    # ------------------------------------------------------------------ retrieval
    def get(self, refs: list[Ref]) -> list[Any]:
        import ray
        from ray.exceptions import RayError, RayTaskError

        try:
            return ray.get(refs)
        except RayTaskError as e:
            self.cancel()
            cause = getattr(e, "cause", None) or e
            notes = " ".join(getattr(cause, "__notes__", []))
            raise ExecutionError(
                f"{type(cause).__name__}: {cause} {notes}".strip(), oom=is_oom(e)
            ) from cause
        except RayError as e:  # worker died after retries (incl. OOM-killed), object lost, …
            self.cancel()
            raise ExecutionError(f"{type(e).__name__}: {e}", oom=is_oom(e)) from e
        except KeyboardInterrupt:
            self.cancel()
            raise

    def cancel(self) -> None:
        import ray

        for ref in self.data_refs:
            with contextlib.suppress(Exception):  # already finished / not cancellable
                ray.cancel(ref, force=False)

    def guard_collect_size(self, final_blocks: list[Ref]) -> None:
        """Refuse to pull more than ``max_collect_bytes`` onto the driver."""
        limit = self.cfg.execution.max_collect_bytes
        producers = {id(m): m for b in final_blocks if (m := self.metric_of.get(id(b))) is not None}
        total = sum(m.bytes_out for m in self.get(list(producers.values())))
        if total > limit:
            raise ExecutionError(
                f"result is {total / 1024**2:,.0f} MiB, above max_collect_bytes "
                f"({limit / 1024**2:,.0f} MiB): write it to Iceberg or use iter_batches()"
            )

    # ------------------------------------------------------------------ metrics
    def stage_metrics(self) -> list[StageProfile]:
        out = []
        for sid in sorted(self.metric_refs):
            ms: list[tasks.TaskMetrics] = self.get(self.metric_refs[sid])
            engines: dict[str, int] = defaultdict(int)
            for m in ms:
                engines[m.engine] += 1
            out.append(
                StageProfile(
                    stage_id=sid,
                    description=self.stage_desc[sid],
                    tasks=len(ms),
                    workers=len({(m.node_id, m.pid) for m in ms}),
                    rows_in=sum(m.rows_in for m in ms),
                    rows_out=sum(m.rows_out for m in ms),
                    bytes_in=sum(m.bytes_in for m in ms),
                    bytes_out=sum(m.bytes_out for m in ms),
                    shuffled=self.stage_shuffled.get(sid, False),
                    task_seconds=[m.seconds for m in ms],
                    peak_task_bytes=max((m.bytes_in + m.bytes_out for m in ms), default=0),
                    engines=dict(engines),
                    operators=aggregate_operators([m.operators for m in ms]),
                    started=min((m.started for m in ms), default=0.0),
                    ended=max((m.ended for m in ms), default=0.0),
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
