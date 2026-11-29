"""Logical query plan.

Nodes are immutable trees. Each non-scan node defines its semantics once, in
:meth:`LogicalPlan.apply` (a transformation of Polars ``LazyFrame`` inputs). That single
definition serves two purposes:

* **schema inference** — ``apply`` on *empty* frames + ``collect_schema()`` (no data touched);
* **execution** — the local executor calls the same ``apply`` on real inputs, and the
  distributed executor (Phase 3/4) calls it per partition.

So the schema the planner reasons about can never drift from what execution produces.
"""

from __future__ import annotations

import builtins
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

import polars as pl

from polaray.plan import expressions as ir

if TYPE_CHECKING:
    from pyiceberg.table import Table

    from polaray.iceberg.snapshots import AsOf

JoinHow = Literal["inner", "left", "right", "full", "semi", "anti", "cross"]
UniqueKeep = Literal["any", "first", "last", "none"]
UnionHow = Literal["vertical", "vertical_relaxed", "diagonal", "diagonal_relaxed"]


# =========================================================================== base
@dataclass(frozen=True, eq=False)
class LogicalPlan:
    """Base class of logical plan nodes."""

    # ------------------------------------------------------------------ tree protocol
    def children(self) -> tuple[LogicalPlan, ...]:
        out: list[LogicalPlan] = []
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, LogicalPlan):
                out.append(v)
            elif isinstance(v, tuple) and v and all(isinstance(x, LogicalPlan) for x in v):
                out.extend(v)
        return tuple(out)

    def with_children(self, children: Sequence[LogicalPlan]) -> LogicalPlan:
        it = iter(children)
        updates: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, LogicalPlan):
                updates[f.name] = next(it)
            elif isinstance(v, tuple) and v and all(isinstance(x, LogicalPlan) for x in v):
                updates[f.name] = tuple(next(it) for _ in v)
        return replace(self, **updates)

    def walk(self) -> Iterator[LogicalPlan]:
        yield self
        for c in self.children():
            yield from c.walk()

    def transform_up(self, fn: Any) -> LogicalPlan:
        """Bottom-up rewrite with ``fn(node) -> node``."""
        kids = self.children()
        node = self.with_children([k.transform_up(fn) for k in kids]) if kids else self
        return fn(node)

    def key(self) -> tuple[Any, ...]:
        """Structural identity of the whole subtree (used for fixed-point detection)."""
        parts: list[Any] = [type(self).__name__]
        for f in fields(self):
            v = getattr(self, f.name)
            parts.append(_key(v))
        return tuple(parts)

    # ------------------------------------------------------------------ semantics
    @cached_property
    def schema(self) -> pl.Schema:
        empties = [pl.LazyFrame(schema=c.schema) for c in self.children()]
        return self.apply(empties).collect_schema()

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        raise NotImplementedError

    # ------------------------------------------------------------------ display
    def describe(self) -> str:
        raise NotImplementedError

    def explain(self) -> str:
        lines: list[str] = []

        def rec(node: LogicalPlan, prefix: str, child_prefix: str) -> None:
            lines.append(prefix + node.describe())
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

    def __repr__(self) -> str:
        return self.explain()


def _key(v: Any) -> Any:
    if isinstance(v, (ir.Expr, LogicalPlan)):
        return v.key()
    if isinstance(v, tuple):
        return tuple(_key(x) for x in v)
    if isinstance(v, (pl.DataFrame, IcebergSource)):
        return ("obj", id(v))
    if isinstance(v, pl.Schema):
        return tuple((n, repr(t)) for n, t in v.items())
    return v


def _exprs(es: Sequence[ir.Expr]) -> str:
    return ", ".join(repr(e) for e in es)


# =========================================================================== scans
@dataclass(eq=False)
class IcebergSource:
    """A resolved Iceberg table reference (catalog lookup done; metadata pinned)."""

    identifier: str
    table: Table
    snapshot_id: int | None = None
    as_of: AsOf | None = None
    ref: str | None = None

    @cached_property
    def schema(self) -> pl.Schema:
        from polaray.iceberg.snapshots import (
            is_time_travel,
            read_schema,
            resolve_snapshot,
        )
        from polaray.plan.types import iceberg_schema_to_polars

        md = self.table.metadata
        snap = resolve_snapshot(md, snapshot_id=self.snapshot_id, as_of=self.as_of, ref=self.ref)
        travel = is_time_travel(md, snapshot_id=self.snapshot_id, as_of=self.as_of, ref=self.ref)
        return iceberg_schema_to_polars(read_schema(md, snap, time_travel=travel))

    def describe(self) -> str:
        pin = ""
        if self.snapshot_id is not None:
            pin = f" @snapshot={self.snapshot_id}"
        elif self.as_of is not None:
            pin = f" @as_of={self.as_of}"
        elif self.ref is not None:
            pin = f" @ref={self.ref}"
        return self.identifier + pin


@dataclass(frozen=True, eq=False)
class IcebergScan(LogicalPlan):
    source: IcebergSource
    columns: tuple[str, ...] | None = None
    predicate: ir.Expr | None = None
    limit: int | None = None

    @cached_property
    def schema(self) -> pl.Schema:
        full = self.source.schema
        if self.columns is None:
            return full
        return pl.Schema({c: full[c] for c in self.columns})

    def describe(self) -> str:
        parts = [f"IcebergScan {self.source.describe()}"]
        if self.columns is not None:
            parts.append(f"columns=[{', '.join(self.columns)}]")
        if self.predicate is not None:
            parts.append(f"filter={self.predicate!r}")
        if self.limit is not None:
            parts.append(f"limit={self.limit}")
        return " ".join(parts)


@dataclass(frozen=True, eq=False)
class InMemoryScan(LogicalPlan):
    frame: pl.DataFrame
    columns: tuple[str, ...] | None = None
    predicate: ir.Expr | None = None
    limit: int | None = None

    @cached_property
    def schema(self) -> pl.Schema:
        if self.columns is None:
            return self.frame.schema
        return pl.Schema({c: self.frame.schema[c] for c in self.columns})

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        lf = self.frame.lazy()
        if self.predicate is not None:
            lf = lf.filter(self.predicate.to_polars())
        if self.columns is not None:
            lf = lf.select(self.columns)
        if self.limit is not None:
            lf = lf.head(self.limit)
        return lf

    def describe(self) -> str:
        parts = [f"InMemoryScan rows={self.frame.height}"]
        if self.columns is not None:
            parts.append(f"columns=[{', '.join(self.columns)}]")
        if self.predicate is not None:
            parts.append(f"filter={self.predicate!r}")
        if self.limit is not None:
            parts.append(f"limit={self.limit}")
        return " ".join(parts)


# =========================================================================== relational ops
@dataclass(frozen=True, eq=False)
class Filter(LogicalPlan):
    input: LogicalPlan
    predicate: ir.Expr

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        return inputs[0].filter(self.predicate.to_polars())

    def describe(self) -> str:
        return f"Filter {self.predicate!r}"


@dataclass(frozen=True, eq=False)
class Project(LogicalPlan):
    input: LogicalPlan
    exprs: tuple[ir.Expr, ...]

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        return inputs[0].select([e.to_polars() for e in self.exprs])

    def describe(self) -> str:
        return f"Project [{_exprs(self.exprs)}]"


@dataclass(frozen=True, eq=False)
class WithColumns(LogicalPlan):
    input: LogicalPlan
    exprs: tuple[ir.Expr, ...]

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        return inputs[0].with_columns([e.to_polars() for e in self.exprs])

    def describe(self) -> str:
        return f"WithColumns [{_exprs(self.exprs)}]"


@dataclass(frozen=True, eq=False)
class Aggregate(LogicalPlan):
    input: LogicalPlan
    keys: tuple[ir.Expr, ...]
    aggs: tuple[ir.Expr, ...]
    maintain_order: bool = False

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        aggs = [a.to_polars() for a in self.aggs]
        if not self.keys:
            return inputs[0].select(aggs)
        return (
            inputs[0]
            .group_by([k.to_polars() for k in self.keys], maintain_order=self.maintain_order)
            .agg(aggs)
        )

    def describe(self) -> str:
        return f"Aggregate keys=[{_exprs(self.keys)}] aggs=[{_exprs(self.aggs)}]"


@dataclass(frozen=True, eq=False)
class Join(LogicalPlan):
    left: LogicalPlan
    right: LogicalPlan
    left_on: tuple[ir.Expr, ...]
    right_on: tuple[ir.Expr, ...]
    how: JoinHow = "inner"
    suffix: str = "_right"
    coalesce: bool | None = None
    #: planner hint set by the optimizer/physical planner (Phase 4)
    strategy: str | None = field(default=None)
    #: NULL keys match each other (SQL set operations INTERSECT / EXCEPT)
    nulls_equal: bool = False

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        left, right = inputs
        if self.how == "cross":
            return left.join(right, how="cross", suffix=self.suffix)
        return left.join(
            right,
            left_on=[e.to_polars() for e in self.left_on],
            right_on=[e.to_polars() for e in self.right_on],
            how=self.how,
            suffix=self.suffix,
            coalesce=self.coalesce,
            nulls_equal=self.nulls_equal,
        )

    def describe(self) -> str:
        if self.how == "cross":
            return "Join how=cross"
        on = ", ".join(f"{a!r} = {b!r}" for a, b in zip(self.left_on, self.right_on, strict=True))
        extra = f" strategy={self.strategy}" if self.strategy else ""
        return f"Join how={self.how} on=[{on}]{extra}"


@dataclass(frozen=True, eq=False)
class Sort(LogicalPlan):
    input: LogicalPlan
    by: tuple[ir.Expr, ...]
    descending: tuple[bool, ...]
    nulls_last: tuple[bool, ...]
    maintain_order: bool = False

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        return inputs[0].sort(
            [b.to_polars() for b in self.by],
            descending=list(self.descending),
            nulls_last=list(self.nulls_last),
            maintain_order=self.maintain_order,
        )

    def describe(self) -> str:
        return f"Sort [{_sort_keys(self.by, self.descending)}]"


@dataclass(frozen=True, eq=False)
class TopN(LogicalPlan):
    """``Sort`` + ``Limit`` fused: the first ``n`` rows in sort order."""

    input: LogicalPlan
    by: tuple[ir.Expr, ...]
    descending: tuple[bool, ...]
    nulls_last: tuple[bool, ...]
    n: int

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        return (
            inputs[0]
            .sort(
                [b.to_polars() for b in self.by],
                descending=list(self.descending),
                nulls_last=list(self.nulls_last),
            )
            .head(self.n)
        )

    def describe(self) -> str:
        return f"TopN n={self.n} [{_sort_keys(self.by, self.descending)}]"


@dataclass(frozen=True, eq=False)
class Limit(LogicalPlan):
    input: LogicalPlan
    n: int
    offset: int = 0

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        return inputs[0].slice(self.offset, self.n)

    def describe(self) -> str:
        return f"Limit n={self.n}" + (f" offset={self.offset}" if self.offset else "")


@dataclass(frozen=True, eq=False)
class Distinct(LogicalPlan):
    input: LogicalPlan
    subset: tuple[str, ...] | None = None
    keep: UniqueKeep = "any"
    maintain_order: bool = False

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        return inputs[0].unique(
            subset=list(self.subset) if self.subset else None,
            keep=self.keep,
            maintain_order=self.maintain_order,
        )

    def describe(self) -> str:
        sub = f" subset=[{', '.join(self.subset)}]" if self.subset else ""
        return f"Distinct keep={self.keep}{sub}"


@dataclass(frozen=True, eq=False)
class Union(LogicalPlan):
    inputs: tuple[LogicalPlan, ...]
    how: UnionHow = "vertical"

    def apply(self, inputs: list[pl.LazyFrame]) -> pl.LazyFrame:
        return pl.concat(inputs, how=self.how)

    def describe(self) -> str:
        return f"Union how={self.how} inputs={len(self.inputs)}"


@dataclass(frozen=True, eq=False)
class Placeholder(LogicalPlan):
    """Stand-in leaf for "the partition(s) this operator receives" inside shipped operators.

    Physical planning replaces an operator's input subtree with a ``Placeholder`` carrying only
    the input schema, so tasks receive small, picklable operator templates — never the whole
    plan or the pyiceberg ``Table``.
    """

    input_schema: pl.Schema

    @cached_property
    def schema(self) -> pl.Schema:
        return self.input_schema

    def describe(self) -> str:
        return f"<input {len(self.input_schema)} cols>"


def as_template(node: LogicalPlan) -> LogicalPlan:
    """``node`` with each child replaced by a :class:`Placeholder` of the child's schema."""
    kids = node.children()
    if not kids:
        return node
    return node.with_children([Placeholder(k.schema) for k in kids])


def _sort_keys(by: Sequence[ir.Expr], descending: Sequence[bool]) -> builtins.str:
    return ", ".join(f"{b!r}{' DESC' if d else ''}" for b, d in zip(by, descending, strict=True))


def scans(plan: LogicalPlan) -> list[LogicalPlan]:
    return [n for n in plan.walk() if isinstance(n, (IcebergScan, InMemoryScan))]
