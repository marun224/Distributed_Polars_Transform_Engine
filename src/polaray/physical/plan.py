"""Physical plan: partitioned stages of fused per-partition operators, joined by exchanges.

A node produces partitions; each partition is a list of Arrow blocks in the Ray object store
(one block for narrow stages, one block *per producer* after a shuffle). Narrow logical
operators are fused into the producing stage as ``ops`` — one task applies them to one
partition as a single Polars lazy pipeline.

Stages
------
* :class:`IcebergScanStage` — one task per scan split.
* :class:`MemoryScanStage` — an in-memory frame cut into chunks.
* :class:`MapStage` — ``ops`` per input partition (``gather=True``: everything into one task).
* :class:`MultiInputStage` — multi-input operator on gathered inputs (small/fallback).
* :class:`UnionStage` — concatenates partition lists.

Exchanges (Phase 4)
-------------------
* :class:`ShuffleStage` — hash repartitioning; *fused into the producer's tasks* (each producer
  task emits ``n`` blocks), so it costs no extra task hop.
* :class:`RangeShuffleStage` — sample → boundaries → range repartitioning (global sort).
* :class:`BroadcastJoinStage` — small side replicated to every partition of the large side.
* :class:`PartitionedJoinStage` — co-partitioned inputs joined partition by partition.

``partitioning`` records hash-partitioning key columns of a stage's output, enabling exchange
elimination (e.g. a join or window on the keys an aggregation already shuffled by).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import polars as pl

from polaray.execution.partitioning import HashSpec, RangeSpec
from polaray.plan import logical as lp

if TYPE_CHECKING:
    from polaray.iceberg.scan_planner import ScanPlan

Ops = tuple[lp.LogicalPlan, ...]


@dataclass(eq=False)
class PhysicalNode:
    def children(self) -> tuple[PhysicalNode, ...]:
        return ()

    @property
    def num_partitions(self) -> int:
        raise NotImplementedError

    @property
    def schema(self) -> pl.Schema:
        raise NotImplementedError

    @property
    def estimated_bytes(self) -> int:
        return sum(c.estimated_bytes for c in self.children())

    @property
    def partitioning(self) -> tuple[str, ...] | None:
        return None

    def describe(self) -> str:
        raise NotImplementedError

    def explain(self) -> str:
        lines: list[str] = []

        def rec(node: PhysicalNode, prefix: str, child_prefix: str) -> None:
            part = (
                f" hash-partitioned by [{', '.join(node.partitioning)}]"
                if node.partitioning
                else ""
            )
            lines.append(prefix + node.describe() + part)
            for op in getattr(node, "ops", ()):
                lines.append(child_prefix + "   · " + op.describe())
            kids = node.children()
            for i, k in enumerate(kids):
                last = i == len(kids) - 1
                rec(
                    k,
                    child_prefix + ("└─ " if last else "├─ "),
                    child_prefix + ("   " if last else "│  "),
                )

        rec(self, "", "")
        return "\n".join(lines)


def _ops_schema(input_schema: pl.Schema, ops: Ops) -> pl.Schema:
    return ops[-1].schema if ops else input_schema


# =========================================================================== sources
@dataclass(eq=False)
class IcebergScanStage(PhysicalNode):
    scan: ScanPlan
    ops: Ops = ()
    limit: int | None = None
    keys: tuple[str, ...] | None = None

    @property
    def num_partitions(self) -> int:
        return max(1, len(self.scan.splits))

    @property
    def schema(self) -> pl.Schema:
        return _ops_schema(self.scan.output_schema, self.ops)

    @property
    def estimated_bytes(self) -> int:
        return self.scan.report.estimated_read_bytes

    def describe(self) -> str:
        r = self.scan.report
        lim = f" limit={self.limit}" if self.limit is not None else ""
        return (
            f"IcebergScanStage {self.scan.table} partitions={self.num_partitions} "
            f"files={r.files_selected}/{r.data_files_total} "
            f"columns=[{', '.join(self.scan.output_columns)}]{lim}"
        )


@dataclass(eq=False)
class MemoryScanStage(PhysicalNode):
    frame: pl.DataFrame
    partitions: int
    ops: Ops = ()
    keys: tuple[str, ...] | None = None

    @property
    def num_partitions(self) -> int:
        return self.partitions

    @property
    def schema(self) -> pl.Schema:
        return _ops_schema(self.frame.schema, self.ops)

    @property
    def estimated_bytes(self) -> int:
        return int(self.frame.estimated_size())

    def describe(self) -> str:
        return f"MemoryScanStage rows={self.frame.height} partitions={self.partitions}"


# =========================================================================== per-partition
@dataclass(eq=False)
class MapStage(PhysicalNode):
    input: PhysicalNode
    ops: Ops
    gather: bool = False
    keys: tuple[str, ...] | None = None

    def children(self) -> tuple[PhysicalNode, ...]:
        return (self.input,)

    @property
    def num_partitions(self) -> int:
        return 1 if self.gather else self.input.num_partitions

    @property
    def schema(self) -> pl.Schema:
        return _ops_schema(self.input.schema, self.ops)

    @property
    def partitioning(self) -> tuple[str, ...] | None:
        return None if self.gather else self.keys

    def describe(self) -> str:
        mode = "gather → 1 partition" if self.gather else f"partitions={self.num_partitions}"
        return f"MapStage {mode}"


@dataclass(eq=False)
class MultiInputStage(PhysicalNode):
    template: lp.LogicalPlan
    inputs: tuple[PhysicalNode, ...]
    ops: Ops = ()

    def children(self) -> tuple[PhysicalNode, ...]:
        return self.inputs

    @property
    def num_partitions(self) -> int:
        return 1

    @property
    def schema(self) -> pl.Schema:
        return _ops_schema(self.template.schema, self.ops)

    def describe(self) -> str:
        return f"MultiInputStage gather → 1 partition: {self.template.describe()}"


@dataclass(eq=False)
class UnionStage(PhysicalNode):
    inputs: tuple[PhysicalNode, ...]
    _schema: pl.Schema = field(default_factory=pl.Schema)

    def children(self) -> tuple[PhysicalNode, ...]:
        return self.inputs

    @property
    def num_partitions(self) -> int:
        return sum(i.num_partitions for i in self.inputs)

    @property
    def schema(self) -> pl.Schema:
        return self._schema

    def describe(self) -> str:
        return f"UnionStage partitions={self.num_partitions}"


# =========================================================================== exchanges
@dataclass(eq=False)
class ShuffleStage(PhysicalNode):
    input: PhysicalNode
    spec: HashSpec

    def children(self) -> tuple[PhysicalNode, ...]:
        return (self.input,)

    @property
    def num_partitions(self) -> int:
        return self.spec.n

    @property
    def schema(self) -> pl.Schema:
        return self.input.schema

    @property
    def partitioning(self) -> tuple[str, ...] | None:
        names = [getattr(k, "name", None) for k in self.spec.keys]
        if all(isinstance(n, str) for n in names) and not any(self.spec.casts):
            return tuple(n for n in names if isinstance(n, str))
        return None

    def describe(self) -> str:
        return f"ShuffleStage {self.spec.describe()}"


@dataclass(eq=False)
class RangeShuffleStage(PhysicalNode):
    input: PhysicalNode
    spec: RangeSpec

    def children(self) -> tuple[PhysicalNode, ...]:
        return (self.input,)

    @property
    def num_partitions(self) -> int:
        return self.spec.n

    @property
    def schema(self) -> pl.Schema:
        return self.input.schema

    def describe(self) -> str:
        return f"RangeShuffleStage {self.spec.describe()} (sampled boundaries)"


@dataclass(eq=False)
class BroadcastJoinStage(PhysicalNode):
    template: lp.LogicalPlan
    probe: PhysicalNode
    build: PhysicalNode
    build_is_left: bool
    ops: Ops = ()

    def children(self) -> tuple[PhysicalNode, ...]:
        return (self.probe, self.build)

    @property
    def num_partitions(self) -> int:
        return self.probe.num_partitions

    @property
    def schema(self) -> pl.Schema:
        return _ops_schema(self.template.schema, self.ops)

    @property
    def estimated_bytes(self) -> int:
        return self.probe.estimated_bytes + self.build.estimated_bytes

    def describe(self) -> str:
        side = "left" if self.build_is_left else "right"
        return f"BroadcastJoinStage (broadcast {side}) partitions={self.num_partitions}: {self.template.describe()}"


@dataclass(eq=False)
class PartitionedJoinStage(PhysicalNode):
    template: lp.LogicalPlan
    left: PhysicalNode
    right: PhysicalNode
    ops: Ops = ()

    def children(self) -> tuple[PhysicalNode, ...]:
        return (self.left, self.right)

    @property
    def num_partitions(self) -> int:
        return self.left.num_partitions

    @property
    def schema(self) -> pl.Schema:
        return _ops_schema(self.template.schema, self.ops)

    def describe(self) -> str:
        return f"PartitionedJoinStage partitions={self.num_partitions}: {self.template.describe()}"


#: stages that run tasks and can therefore take fused ops and fused shuffle output
TaskStage = (
    IcebergScanStage
    | MemoryScanStage
    | MapStage
    | MultiInputStage
    | BroadcastJoinStage
    | PartitionedJoinStage
)
