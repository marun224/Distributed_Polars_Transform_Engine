"""Logical → physical planning (Phase 3).

* Narrow operators (row-wise ``Filter`` / ``Project`` / ``WithColumns``) are fused into the stage
  that produces their input, so e.g. *scan → filter → project* is one task per split.
* ``Limit`` / ``TopN`` run locally per partition first (``head`` / top-n), then once more on the
  gathered survivors — only ``n`` rows per partition ever move.
* Vertical ``Union`` just concatenates partition lists.
* Everything else (aggregations, joins, sorts, distinct, windows, row-dependent filters) gathers
  its input into one partition and runs there. Phase 4 replaces this with hash/range shuffles.
"""

from __future__ import annotations

from dataclasses import replace

from polaray.config import PolarayConfig
from polaray.iceberg.scan_planner import plan_scan
from polaray.physical import plan as pp
from polaray.plan import expressions as ir
from polaray.plan import logical as lp


def is_narrow(node: lp.LogicalPlan) -> bool:
    """Row-wise operators that can run independently on each partition."""
    match node:
        case lp.Filter():
            return not ir.is_row_dependent(node.predicate)
        case lp.Project() | lp.WithColumns():
            return not any(ir.is_row_dependent(e) for e in node.exprs)
    return False


def plan_physical(plan: lp.LogicalPlan, config: PolarayConfig, parallelism: int) -> pp.PhysicalNode:
    return _Planner(config, max(1, parallelism)).plan(plan)


class _Planner:
    def __init__(self, config: PolarayConfig, parallelism: int) -> None:
        self.config = config
        self.parallelism = parallelism

    def plan(self, node: lp.LogicalPlan) -> pp.PhysicalNode:
        match node:
            case lp.IcebergScan():
                return self._iceberg(node)
            case lp.InMemoryScan():
                return self._memory(node)
            case _ if is_narrow(node):
                return _attach(self.plan(node.children()[0]), lp.as_template(node))
            case lp.Limit():
                child = self.plan(node.input)
                if child.num_partitions > 1:
                    local = lp.Limit(lp.Placeholder(child.schema), node.n + node.offset)
                    child = _attach(child, local)
                    if isinstance(child, pp.IcebergScanStage):
                        child.limit = node.n + node.offset  # early stop
                return _gather_then(child, lp.as_template(node))
            case lp.TopN():
                child = self.plan(node.input)
                if child.num_partitions > 1:
                    child = _attach(child, lp.as_template(node))  # local top-n per partition
                return _gather_then(child, lp.as_template(node))
            case lp.Union() if node.how == "vertical":
                return pp.UnionStage(tuple(self.plan(c) for c in node.inputs), node.schema)
            case _ if len(node.children()) == 1:
                return _gather_then(self.plan(node.children()[0]), lp.as_template(node))
            case _:
                inputs = tuple(self.plan(c) for c in node.children())
                return pp.MultiInputStage(lp.as_template(node), inputs)

    def _iceberg(self, node: lp.IcebergScan) -> pp.PhysicalNode:
        src = node.source
        scan = plan_scan(
            src.table,
            columns=node.columns,
            predicate=node.predicate,
            snapshot_id=src.snapshot_id,
            as_of=src.as_of,
            ref=src.ref,
            settings=self.config.execution,
            min_splits=self.parallelism,
            identifier=src.identifier,
        )
        stage = pp.IcebergScanStage(scan)
        if node.limit is not None:
            stage.ops = (lp.Limit(lp.Placeholder(scan.output_schema), node.limit),)
            stage.limit = node.limit
        return stage

    def _memory(self, node: lp.InMemoryScan) -> pp.PhysicalNode:
        frame = node.frame
        ex = self.config.execution
        if ex.default_partitions is not None:
            wanted = ex.default_partitions
        else:  # size-based: tiny frames stay in one partition
            wanted = min(
                self.parallelism, -(-int(frame.estimated_size()) // ex.target_partition_bytes)
            )
        parts = max(1, min(wanted, frame.height))
        ops: list[lp.LogicalPlan] = []
        schema = frame.schema
        if node.predicate is not None:
            ops.append(lp.Filter(lp.Placeholder(schema), node.predicate))
        if node.columns is not None:
            ops.append(lp.Project(lp.Placeholder(schema), tuple(ir.col(c) for c in node.columns)))
            schema = node.schema
        if node.limit is not None:
            ops.append(lp.Limit(lp.Placeholder(schema), node.limit))
        stage: pp.PhysicalNode = pp.MemoryScanStage(frame, parts, tuple(ops))
        if node.limit is not None and parts > 1:
            stage = _gather_then(stage, lp.Limit(lp.Placeholder(schema), node.limit))
        return stage


def _attach(stage: pp.PhysicalNode, op: lp.LogicalPlan) -> pp.PhysicalNode:
    """Fuse ``op`` into ``stage`` (applied per output partition of the stage)."""
    if isinstance(
        stage, (pp.IcebergScanStage, pp.MemoryScanStage, pp.MapStage, pp.MultiInputStage)
    ):
        return replace(stage, ops=(*stage.ops, op))
    return pp.MapStage(stage, (op,))


def _gather_then(stage: pp.PhysicalNode, op: lp.LogicalPlan) -> pp.PhysicalNode:
    """Run ``op`` on all of ``stage``'s rows in one partition."""
    if stage.num_partitions == 1:
        return _attach(stage, op)
    return pp.MapStage(stage, (op,), gather=True)
