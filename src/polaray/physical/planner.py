"""Logical → physical planning.

* Narrow operators (row-wise filter / project / with_columns) are fused into the producing stage.
* ``Limit`` / ``TopN`` run per partition first, then once more on the gathered survivors.
* ``Aggregate`` → partial aggregate (fused) → hash shuffle on keys → final aggregate; aggregates
  that can't be split shuffle raw rows instead. Global aggregates gather only the partials.
* ``Join`` → broadcast the small side when the join type allows, else hash-shuffle both sides
  (keys cast to a common type) and join partition by partition; co-partitioned inputs skip the
  shuffle.
* ``Sort`` → sample + range shuffle + local sort (partitions come out in global order).
* ``Distinct`` → hash shuffle on the subset; windows → hash shuffle on their ``PARTITION BY``.
* Anything else (global windows, ordered distinct, ordered group_by, …) gathers.
"""

from __future__ import annotations

import math
from dataclasses import replace

import polars as pl

from polaray.config import PolarayConfig
from polaray.execution.partitioning import HashSpec, RangeSpec
from polaray.iceberg.scan_planner import plan_scan
from polaray.physical import plan as pp
from polaray.physical.aggregation import split_aggregate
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


def window_keys(node: lp.LogicalPlan) -> tuple[ir.Expr, ...] | None:
    """Common ``PARTITION BY`` of every row-dependent part of ``node`` (``None`` if mixed/global)."""
    exprs: tuple[ir.Expr, ...]
    match node:
        case lp.Filter():
            exprs = (node.predicate,)
        case lp.Project() | lp.WithColumns():
            exprs = node.exprs
        case _:
            return None
    found: tuple[ir.Expr, ...] | None = None

    def visit(e: ir.Expr) -> bool:
        nonlocal found
        if isinstance(e, ir.WindowExpr):
            if not e.partition_by:
                return False
            if found is None:
                found = e.partition_by
            elif [k.key() for k in found] != [k.key() for k in e.partition_by]:
                return False
            return True  # contents of a window are evaluated per window: fine
        if isinstance(e, ir.AggExpr):
            return False  # bare aggregate = whole-frame window
        if isinstance(e, ir.FunctionCall) and e.row_dependent:
            return False
        return all(visit(c) for c in e.children())

    if not all(visit(e) for e in exprs):
        return None
    return found


def plan_physical(plan: lp.LogicalPlan, config: PolarayConfig, parallelism: int) -> pp.PhysicalNode:
    return _Planner(config, max(1, parallelism)).plan(plan)


class _Planner:
    def __init__(self, config: PolarayConfig, parallelism: int) -> None:
        self.config = config
        self.parallelism = parallelism

    # ------------------------------------------------------------------ dispatch
    def plan(self, node: lp.LogicalPlan) -> pp.PhysicalNode:
        match node:
            case lp.IcebergScan():
                return self._iceberg(node)
            case lp.InMemoryScan():
                return self._memory(node)
            case _ if is_narrow(node):
                return _attach(self.plan(node.children()[0]), lp.as_template(node))
            case lp.Limit():
                return self._limit(node)
            case lp.TopN():
                child = self.plan(node.input)
                if child.num_partitions > 1:
                    child = _attach(child, lp.as_template(node))  # local top-n
                return _gather_then(child, lp.as_template(node))
            case lp.Union() if node.how == "vertical":
                return pp.UnionStage(tuple(self.plan(c) for c in node.inputs), node.schema)
            case lp.Aggregate():
                return self._aggregate(node)
            case lp.Distinct():
                return self._distinct(node)
            case lp.Join():
                return self._join(node)
            case lp.Sort():
                return self._sort(node)
            case lp.Filter() | lp.Project() | lp.WithColumns():
                return self._windowed(node)
            case _ if len(node.children()) == 1:
                return _gather_then(self.plan(node.children()[0]), lp.as_template(node))
            case _:
                inputs = tuple(self.plan(c) for c in node.children())
                return pp.MultiInputStage(lp.as_template(node), inputs)

    def shuffle_partitions(self, estimated_bytes: int) -> int:
        cfg = self.config.execution
        if isinstance(cfg.shuffle_partitions, int):
            return cfg.shuffle_partitions
        want = math.ceil(max(estimated_bytes, 1) / cfg.target_partition_bytes)
        return max(self.parallelism, min(want, cfg.max_shuffle_partitions))

    # ------------------------------------------------------------------ sources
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

    # ------------------------------------------------------------------ limit
    def _limit(self, node: lp.Limit) -> pp.PhysicalNode:
        child = self.plan(node.input)
        if child.num_partitions > 1:
            local = lp.Limit(lp.Placeholder(child.schema), node.n + node.offset)
            child = _attach(child, local)
            if isinstance(child, pp.IcebergScanStage):
                child.limit = node.n + node.offset  # early stop
        return _gather_then(child, lp.as_template(node))

    # ------------------------------------------------------------------ aggregate
    def _aggregate(self, node: lp.Aggregate) -> pp.PhysicalNode:
        child = self.plan(node.input)
        tmpl = lp.as_template(node)
        if child.num_partitions == 1 or node.maintain_order:
            return _gather_then(child, tmpl)
        key_names = tuple(k.output_name for k in node.keys)
        split = split_aggregate(node.aggs)

        if not node.keys:  # global aggregate: only the partials travel
            if split is None:
                return _gather_then(child, tmpl)
            partial = lp.Aggregate(lp.Placeholder(child.schema), (), split.partial)
            final = lp.Aggregate(lp.Placeholder(partial.schema), (), split.final)
            return _cast(_gather_then(_attach(child, partial), final), node.schema)

        plain = [ir.strip_alias(k) for k in node.keys]
        if (
            child.partitioning
            and all(isinstance(p, ir.Column) for p in plain)
            and set(child.partitioning) <= {p.name for p in plain if isinstance(p, ir.Column)}
        ):  # groups already co-located: aggregate in place
            return _with_keys(_attach(child, tmpl), key_names)

        n = self.shuffle_partitions(child.estimated_bytes)
        if split is not None:
            partial = lp.Aggregate(lp.Placeholder(child.schema), node.keys, split.partial)
            shuffled = pp.ShuffleStage(
                _attach(child, partial), HashSpec(tuple(ir.col(k) for k in key_names), n)
            )
            final = lp.Aggregate(
                lp.Placeholder(partial.schema), tuple(ir.col(k) for k in key_names), split.final
            )
            return _cast(pp.MapStage(shuffled, (final,), keys=key_names), node.schema)

        # not decomposable: shuffle raw rows by (computed) keys, aggregate once per partition
        tmp = tuple(f"__g{i}" for i in range(len(node.keys)))
        pre = _attach(
            child,
            lp.WithColumns(
                lp.Placeholder(child.schema),
                tuple(ir.strip_alias(k).alias(t) for k, t in zip(node.keys, tmp, strict=True)),
            ),
        )
        shuffled = pp.ShuffleStage(pre, HashSpec(tuple(ir.col(t) for t in tmp), n))
        agg = lp.Aggregate(
            lp.Placeholder(pre.schema),
            tuple(ir.col(t).alias(k) for t, k in zip(tmp, key_names, strict=True)),
            node.aggs,
        )
        return _cast(pp.MapStage(shuffled, (agg,), keys=key_names), node.schema)

    # ------------------------------------------------------------------ distinct
    def _distinct(self, node: lp.Distinct) -> pp.PhysicalNode:
        child = self.plan(node.input)
        tmpl = lp.as_template(node)
        if child.num_partitions == 1 or node.maintain_order:
            return _gather_then(child, tmpl)
        subset = tuple(node.subset) if node.subset else tuple(child.schema.names())
        if child.partitioning and set(child.partitioning) <= set(subset):
            return _attach(child, tmpl)
        spec = HashSpec(
            tuple(ir.col(c) for c in subset), self.shuffle_partitions(child.estimated_bytes)
        )
        return pp.MapStage(pp.ShuffleStage(child, spec), (tmpl,), keys=subset)

    # ------------------------------------------------------------------ join
    def _join(self, node: lp.Join) -> pp.PhysicalNode:
        left, right = self.plan(node.left), self.plan(node.right)
        tmpl = lp.as_template(node)
        if left.num_partitions == 1 and right.num_partitions == 1:
            return pp.MultiInputStage(tmpl, (left, right))
        threshold = self.config.execution.broadcast_threshold_bytes
        if node.how == "cross":
            build_left = left.estimated_bytes < right.estimated_bytes
            probe, build = (right, left) if build_left else (left, right)
            return pp.BroadcastJoinStage(tmpl, probe, build, build_is_left=build_left)
        right_ok = node.how in ("inner", "left", "semi", "anti")
        left_ok = node.how in ("inner", "right")
        if (
            right_ok
            and right.estimated_bytes <= threshold
            and (not left_ok or right.estimated_bytes <= left.estimated_bytes)
        ):
            return pp.BroadcastJoinStage(tmpl, left, right, build_is_left=False)
        if left_ok and left.estimated_bytes <= threshold:
            return pp.BroadcastJoinStage(tmpl, right, left, build_is_left=True)

        casts = _key_casts(node, left.schema, right.schema)
        lkeys = tuple(k.output_name for k in node.left_on)
        rkeys = tuple(k.output_name for k in node.right_on)
        plain = all(isinstance(k, ir.Column) for k in (*node.left_on, *node.right_on))
        left_ready = plain and not any(casts) and left.partitioning == lkeys
        right_ready = plain and not any(casts) and right.partitioning == rkeys
        if left_ready and right_ready and left.num_partitions == right.num_partitions:
            return pp.PartitionedJoinStage(tmpl, left, right)  # co-partitioned: no shuffle
        if left_ready:  # one-sided: shuffle only the right side to match the left's layout
            rs = pp.ShuffleStage(right, HashSpec(node.right_on, left.num_partitions))
            return pp.PartitionedJoinStage(tmpl, left, rs)
        if right_ready:
            ls = pp.ShuffleStage(left, HashSpec(node.left_on, right.num_partitions))
            return pp.PartitionedJoinStage(tmpl, ls, right)
        n = self.shuffle_partitions(left.estimated_bytes + right.estimated_bytes)
        ls = pp.ShuffleStage(left, HashSpec(node.left_on, n, casts))
        rs = pp.ShuffleStage(right, HashSpec(node.right_on, n, casts))
        return pp.PartitionedJoinStage(tmpl, ls, rs)

    # ------------------------------------------------------------------ sort
    def _sort(self, node: lp.Sort) -> pp.PhysicalNode:
        child = self.plan(node.input)
        tmpl = lp.as_template(node)
        if child.num_partitions == 1:
            return _attach(child, tmpl)
        # Range-partition on the FIRST sort key only: equal first-key values always land in the
        # same bucket, and the local sort orders them by the remaining keys, so concatenated
        # partitions are globally sorted — while bucketing stays a cheap binary search.
        spec = RangeSpec(
            node.by[:1],
            node.descending[:1],
            node.nulls_last[:1],
            self.shuffle_partitions(child.estimated_bytes),
        )
        return pp.MapStage(pp.RangeShuffleStage(child, spec), (tmpl,))

    # ------------------------------------------------------------------ windows
    def _windowed(self, node: lp.Filter | lp.Project | lp.WithColumns) -> pp.PhysicalNode:
        child = self.plan(node.children()[0])
        tmpl = lp.as_template(node)
        keys = window_keys(node)
        if keys is None or child.num_partitions == 1:
            return _gather_then(child, tmpl)
        names = tuple(k.name for k in keys if isinstance(k, ir.Column))
        if len(names) == len(keys) and child.partitioning and set(child.partitioning) <= set(names):
            return _attach(child, tmpl)
        spec = HashSpec(keys, self.shuffle_partitions(child.estimated_bytes))
        out_keys = names if len(names) == len(keys) else None
        return _attach(pp.ShuffleStage(child, spec), tmpl, keys=out_keys)


# =========================================================================== helpers
def _map_keys(op: lp.LogicalPlan, keys: tuple[str, ...]) -> tuple[str, ...] | None:
    """Hash-partitioning keys after a narrow op (renames tracked), or ``None`` if lost.

    Casts drop the partitioning: a different dtype hashes differently.
    """
    match op:
        case lp.Filter() | lp.Limit() | lp.TopN() | lp.Sort():
            return keys
        case lp.Project():
            renamed: dict[str, str] = {}
            for e in op.exprs:
                base = ir.strip_alias(e)
                if isinstance(base, ir.Column):
                    renamed.setdefault(base.name, e.output_name)
            if all(k in renamed for k in keys):
                return tuple(renamed[k] for k in keys)
            return None
        case lp.WithColumns():
            return None if {e.output_name for e in op.exprs} & set(keys) else keys
    return None


def _attach(
    stage: pp.PhysicalNode, op: lp.LogicalPlan, keys: tuple[str, ...] | None = None
) -> pp.PhysicalNode:
    """Fuse ``op`` into ``stage`` (applied per output partition), tracking partitioning."""
    current = keys if keys is not None else stage.partitioning
    new_keys = _map_keys(op, current) if current else None
    if isinstance(stage, pp.MapStage):
        return replace(stage, ops=(*stage.ops, op), keys=new_keys)
    if isinstance(stage, (pp.IcebergScanStage, pp.MemoryScanStage)):
        return replace(stage, ops=(*stage.ops, op), keys=new_keys)
    if isinstance(stage, (pp.MultiInputStage, pp.BroadcastJoinStage, pp.PartitionedJoinStage)):
        return replace(stage, ops=(*stage.ops, op))
    return pp.MapStage(stage, (op,), keys=new_keys)


def _gather_then(stage: pp.PhysicalNode, op: lp.LogicalPlan) -> pp.PhysicalNode:
    """Run ``op`` on all of ``stage``'s rows in one partition."""
    if stage.num_partitions == 1:
        return _attach(stage, op)
    return pp.MapStage(stage, (op,), gather=True)


def _with_keys(stage: pp.PhysicalNode, keys: tuple[str, ...]) -> pp.PhysicalNode:
    if isinstance(stage, pp.MapStage) and not stage.gather:
        return replace(stage, keys=keys)
    return stage


def _cast(stage: pp.PhysicalNode, schema: pl.Schema) -> pp.PhysicalNode:
    """Make a multi-phase result match the logical schema exactly (names, order, dtypes)."""
    if stage.schema == schema:
        return stage
    proj = lp.Project(
        lp.Placeholder(stage.schema), tuple(ir.col(n).cast(t) for n, t in schema.items())
    )
    return _attach(stage, proj)


_INTS = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32)


def _key_casts(node: lp.Join, left: pl.Schema, right: pl.Schema) -> tuple[pl.DataType | None, ...]:
    """Per key pair: a common dtype to hash with when the two sides' dtypes differ."""

    def dtype(expr: ir.Expr, schema: pl.Schema) -> pl.DataType:
        return next(
            iter(pl.LazyFrame(schema=schema).select(expr.to_polars()).collect_schema().values())
        )

    casts: list[pl.DataType | None] = []
    for lk, rk in zip(node.left_on, node.right_on, strict=True):
        a, b = dtype(lk, left), dtype(rk, right)
        if a == b:
            casts.append(None)
        elif isinstance(a, _INTS) and isinstance(b, _INTS):
            casts.append(pl.Int64())
        elif a.is_numeric() and b.is_numeric():
            casts.append(pl.Float64())
        elif isinstance(a, (pl.String, pl.Categorical)) and isinstance(
            b, (pl.String, pl.Categorical)
        ):
            casts.append(pl.String())
        else:
            casts.append(None)
    return tuple(casts)
