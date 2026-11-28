"""Physical plan: partitioned stages of fused per-partition operators.

A physical node produces a list of partitions (Arrow tables in the Ray object store). Narrow
logical operators are *fused* into the producing stage as an operator chain (``ops``) that one
task applies to one partition with a single Polars lazy pipeline.

Node kinds (Phase 3):

* :class:`IcebergScanStage` — one task per scan split; reads and then applies ``ops``.
* :class:`MemoryScanStage` — an in-memory frame cut into ``num_partitions`` chunks.
* :class:`MapStage` — ``ops`` applied per input partition (gather=True: all input partitions
  are concatenated into one task first — the Phase 3 stand-in for shuffles).
* :class:`MultiInputStage` — a multi-input operator (join, non-vertical union) on gathered
  inputs, followed by ``ops``.
* :class:`UnionStage` — concatenates partition lists (no data movement).

Phase 4 adds hash/range/broadcast exchanges so aggregations, joins, sorts and windows run
partitioned instead of gathered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import polars as pl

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

    def describe(self) -> str:
        raise NotImplementedError

    def explain(self) -> str:
        lines: list[str] = []

        def rec(node: PhysicalNode, prefix: str, child_prefix: str) -> None:
            lines.append(prefix + node.describe())
            ops = getattr(node, "ops", ())
            for op in ops:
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


@dataclass(eq=False)
class IcebergScanStage(PhysicalNode):
    scan: ScanPlan
    ops: Ops = ()
    limit: int | None = None  # rows the consumer needs; enables early stop

    @property
    def num_partitions(self) -> int:
        return max(1, len(self.scan.splits))

    @property
    def schema(self) -> pl.Schema:
        return _ops_schema(self.scan.output_schema, self.ops)

    def describe(self) -> str:
        r = self.scan.report
        lim = f" limit={self.limit}" if self.limit is not None else ""
        return (
            f"IcebergScanStage {self.scan.table} partitions={self.num_partitions} "
            f"files={r.files_selected}/{r.data_files_total} columns=[{', '.join(self.scan.output_columns)}]{lim}"
        )


@dataclass(eq=False)
class MemoryScanStage(PhysicalNode):
    frame: pl.DataFrame
    partitions: int
    ops: Ops = ()

    @property
    def num_partitions(self) -> int:
        return self.partitions

    @property
    def schema(self) -> pl.Schema:
        return _ops_schema(self.frame.schema, self.ops)

    def describe(self) -> str:
        return f"MemoryScanStage rows={self.frame.height} partitions={self.partitions}"


@dataclass(eq=False)
class MapStage(PhysicalNode):
    input: PhysicalNode
    ops: Ops
    gather: bool = False

    def children(self) -> tuple[PhysicalNode, ...]:
        return (self.input,)

    @property
    def num_partitions(self) -> int:
        return 1 if self.gather else self.input.num_partitions

    @property
    def schema(self) -> pl.Schema:
        return _ops_schema(self.input.schema, self.ops)

    def describe(self) -> str:
        mode = "gather → 1 partition" if self.gather else f"partitions={self.num_partitions}"
        return f"MapStage {mode}"


@dataclass(eq=False)
class MultiInputStage(PhysicalNode):
    template: lp.LogicalPlan  # e.g. Join with Placeholder children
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
