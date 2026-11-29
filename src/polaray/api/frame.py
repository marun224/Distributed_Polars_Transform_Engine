"""``DistFrame`` — the lazy, Polars-inspired DataFrame API.

Every method returns a new ``DistFrame`` wrapping a bigger logical plan; nothing executes until
``collect()`` / ``to_polars()`` / ``to_arrow()`` / ``count()``. Expressions are validated
against the current schema as they are added, so mistakes surface where they are written.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import polars as pl
import pyarrow as pa

from polaray.errors import PlanningError
from polaray.plan import expressions as ir
from polaray.plan import logical as lp

if TYPE_CHECKING:
    from polaray.api.table import WriteResult
    from polaray.execution.local import ExecutionResult
    from polaray.iceberg.ddl import PartitionArg, SortArg
    from polaray.observability.profiler import QueryProfile
    from polaray.session import Session

IntoExpr = str | ir.Expr
Engine = Literal["local", "ray"]


class DistFrame:
    """A lazy, distributed-ready DataFrame."""

    __slots__ = ("_plan", "_session")

    def __init__(self, plan: lp.LogicalPlan, session: Session) -> None:
        self._plan = plan
        self._session = session

    # ------------------------------------------------------------------ introspection
    @property
    def plan(self) -> lp.LogicalPlan:
        return self._plan

    @property
    def session(self) -> Session:
        return self._session

    @property
    def schema(self) -> pl.Schema:
        return self._plan.schema

    def collect_schema(self) -> pl.Schema:
        return self._plan.schema

    @property
    def columns(self) -> list[str]:
        return self._plan.schema.names()

    @property
    def width(self) -> int:
        return len(self._plan.schema)

    def __repr__(self) -> str:
        cols = ", ".join(f"{n}: {t}" for n, t in self.schema.items())
        return f"DistFrame[{cols}]\n{self._plan.explain()}"

    # ------------------------------------------------------------------ helpers
    def _derive(self, plan: lp.LogicalPlan) -> DistFrame:
        _ = plan.schema  # validate eagerly (raises on bad expressions)
        return DistFrame(plan, self._session)

    def _to_exprs(
        self, items: Iterable[Any], named: Mapping[str, Any] | None = None
    ) -> list[ir.Expr]:
        exprs: list[ir.Expr] = []
        for item in _flatten(items):
            exprs.append(_into_expr(item))
        for name, item in (named or {}).items():
            exprs.append(_into_expr(item).alias(name))  # strings name columns, as in Polars
        exprs = ir.expand_wildcards(exprs, self.columns)
        return [ir.bind(e, self.schema) for e in exprs]

    # ------------------------------------------------------------------ projection
    def select(self, *exprs: Any, **named: Any) -> DistFrame:
        """Choose / compute columns. Pure aggregations produce a single-row global aggregate."""
        es = self._to_exprs(exprs, named)
        if not es:
            raise PlanningError("select() needs at least one expression")
        aggregating = [ir.contains_aggregation(e) for e in es]
        if any(aggregating):
            if not all(aggregating):
                bad = [repr(e) for e, a in zip(es, aggregating, strict=True) if not a]
                raise PlanningError(
                    "cannot mix aggregations with non-aggregated columns in select(): "
                    f"{', '.join(bad)} — use group_by().agg() or a window (.over())"
                )
            return self._derive(lp.Aggregate(self._plan, (), tuple(es)))
        return self._derive(lp.Project(self._plan, tuple(es)))

    def with_columns(self, *exprs: Any, **named: Any) -> DistFrame:
        """Add or replace columns (evaluated against the input, like Polars)."""
        es = self._to_exprs(exprs, named)
        if not es:
            return self
        return self._derive(lp.WithColumns(self._plan, tuple(es)))

    def drop(self, *columns: str | Sequence[str]) -> DistFrame:
        names = set(_flatten(columns))
        missing = names - set(self.columns)
        if missing:
            raise ir.ColumnNotFoundError(sorted(missing)[0], self.columns)
        return self.select(*[c for c in self.columns if c not in names])

    def rename(self, mapping: Mapping[str, str]) -> DistFrame:
        missing = set(mapping) - set(self.columns)
        if missing:
            raise ir.ColumnNotFoundError(sorted(missing)[0], self.columns)
        return self.select(
            *[ir.col(c).alias(mapping[c]) if c in mapping else ir.col(c) for c in self.columns]
        )

    # ------------------------------------------------------------------ rows
    def filter(self, *predicates: Any, **constraints: Any) -> DistFrame:
        """Keep rows matching all predicates (``filter(a=1)`` means ``col("a") == 1``)."""
        preds = self._to_exprs(predicates)
        preds += [ir.bind(ir.col(k) == v, self.schema) for k, v in constraints.items()]
        if not preds:
            return self
        combined = ir.all_of(*preds)
        assert combined is not None
        if self.schema.names() and not _is_boolean(self._plan, combined):
            raise PlanningError(f"filter predicate is not boolean: {combined!r}")
        return self._derive(lp.Filter(self._plan, combined))

    where = filter

    def sort(
        self,
        by: IntoExpr | Sequence[IntoExpr],
        *more_by: IntoExpr,
        descending: bool | Sequence[bool] = False,
        nulls_last: bool | Sequence[bool] = False,
        maintain_order: bool = False,
    ) -> DistFrame:
        keys = self._to_exprs([by, *more_by])
        desc = _per_key(descending, len(keys), "descending")
        nl = _per_key(nulls_last, len(keys), "nulls_last")
        return self._derive(lp.Sort(self._plan, tuple(keys), desc, nl, maintain_order))

    def head(self, n: int = 5) -> DistFrame:
        return self.slice(0, n)

    limit = head

    def slice(self, offset: int, length: int) -> DistFrame:
        if offset < 0 or length < 0:
            raise PlanningError("negative slice offset/length is not supported (distributed)")
        return self._derive(lp.Limit(self._plan, length, offset))

    def unique(
        self,
        subset: str | Sequence[str] | None = None,
        *,
        keep: Literal["any", "first", "last", "none"] = "any",
        maintain_order: bool = False,
    ) -> DistFrame:
        sub = tuple(_flatten([subset])) if subset is not None else None
        if sub:
            missing = set(sub) - set(self.columns)
            if missing:
                raise ir.ColumnNotFoundError(sorted(missing)[0], self.columns)
        return self._derive(lp.Distinct(self._plan, sub, keep, maintain_order))

    distinct = unique

    # ------------------------------------------------------------------ grouping / joins
    def group_by(self, *keys: Any, maintain_order: bool = False, **named_keys: Any) -> GroupBy:
        """Group rows; ``group_by("a", day=col("ts").dt.date())`` names computed keys."""
        ks = self._to_exprs(keys, named_keys)
        if not ks:
            raise PlanningError("group_by() needs at least one key")
        if any(ir.contains_aggregation(k) or ir.is_row_dependent(k) for k in ks):
            raise PlanningError("group_by keys must be row-wise expressions")
        return GroupBy(self, tuple(ks), maintain_order)

    def join(
        self,
        other: DistFrame,
        on: IntoExpr | Sequence[IntoExpr] | None = None,
        how: lp.JoinHow = "inner",
        *,
        left_on: IntoExpr | Sequence[IntoExpr] | None = None,
        right_on: IntoExpr | Sequence[IntoExpr] | None = None,
        suffix: str = "_right",
        coalesce: bool | None = None,
        nulls_equal: bool = False,
    ) -> DistFrame:
        if other._session is not self._session:
            raise PlanningError("cannot join frames from different sessions")
        if how == "cross":
            if on is not None or left_on is not None or right_on is not None:
                raise PlanningError("cross join takes no keys")
            return self._derive(lp.Join(self._plan, other._plan, (), (), "cross", suffix))
        if on is not None:
            if left_on is not None or right_on is not None:
                raise PlanningError("use either on= or left_on=/right_on=")
            left_on = right_on = on
        if left_on is None or right_on is None:
            raise PlanningError("join needs on= or both left_on= and right_on=")
        lk = self._to_exprs([left_on])
        rk = other._to_exprs([right_on])
        if len(lk) != len(rk) or not lk:
            raise PlanningError("left_on and right_on must have the same, non-zero length")
        return self._derive(
            lp.Join(
                self._plan,
                other._plan,
                tuple(lk),
                tuple(rk),
                how,
                suffix,
                coalesce,
                nulls_equal=nulls_equal,
            )
        )

    def union(self, *others: DistFrame, how: lp.UnionHow = "vertical") -> DistFrame:
        return concat([self, *others], how=how)

    # ------------------------------------------------------------------ execution
    def explain(
        self, *, optimized: bool = True, iceberg: bool = False, physical: bool = False
    ) -> str:
        """Logical plan (optimized by default); ``iceberg=True`` adds scan planning reports,
        ``physical=True`` the distributed stage plan (starts Ray if needed)."""
        return self._session.explain(
            self._plan, optimized=optimized, iceberg=iceberg, physical=physical
        )

    def execute(
        self, *, optimize: bool = True, engine: Engine | None = None, profile: bool = False
    ) -> ExecutionResult:
        """Run the plan; returns the frame plus details (scan reports, stage metrics, timing,
        ``query_profile``). ``profile=True`` adds per-operator statistics (slower)."""
        return self._session.execute(self._plan, optimize=optimize, engine=engine, profile=profile)

    @overload
    def collect(
        self,
        *,
        optimize: bool = True,
        engine: Engine | None = None,
        profile: Literal[False] = False,
    ) -> pl.DataFrame: ...

    @overload
    def collect(
        self, *, optimize: bool = True, engine: Engine | None = None, profile: Literal[True]
    ) -> tuple[pl.DataFrame, QueryProfile]: ...

    def collect(
        self, *, optimize: bool = True, engine: Engine | None = None, profile: bool = False
    ) -> pl.DataFrame | tuple[pl.DataFrame, QueryProfile]:
        """Run and return the result; with ``profile=True`` also its :class:`QueryProfile`."""
        res = self.execute(optimize=optimize, engine=engine, profile=profile)
        if profile:
            assert res.query_profile is not None
            return res.frame, res.query_profile
        return res.frame

    def profile(self, *, engine: Engine | None = None) -> tuple[pl.DataFrame, QueryProfile]:
        """Run in profile mode: the result plus per-stage and per-operator statistics."""
        return self.collect(engine=engine, profile=True)

    def to_polars(self, *, engine: Engine | None = None) -> pl.DataFrame:
        return self.collect(engine=engine)

    def to_arrow(self, *, engine: Engine | None = None) -> pa.Table:
        return self.collect(engine=engine).to_arrow()

    def iter_batches(self, *, engine: Engine | None = None) -> Iterator[pl.DataFrame]:
        """Stream result partitions without materializing the whole result on the driver."""
        return self._session.iter_batches(self._plan, engine=engine)

    def write_iceberg(
        self,
        identifier: str,
        *,
        mode: Literal["append", "overwrite", "overwrite_partitions", "error_if_exists"] = "append",
        where: ir.Expr | None = None,
        partition_by: Sequence[PartitionArg] | None = None,
        sort_by: Sequence[SortArg] | None = None,
        properties: dict[str, str] | None = None,
        create: bool = True,
        branch: str | None = None,
    ) -> WriteResult:
        """Write this frame to an Iceberg table (created from the frame's schema if missing).

        ``mode``: ``append`` · ``overwrite`` (all rows, or rows matching ``where``) ·
        ``overwrite_partitions`` (dynamic) · ``error_if_exists`` (CTAS that refuses to replace).
        """
        s = self._session
        exists = s.table_exists(identifier)
        if exists and mode == "error_if_exists":
            raise PlanningError(f"table {identifier} already exists")
        if not exists:
            if not create:
                raise PlanningError(f"table {identifier} does not exist (create=False)")
            s.create_table(
                identifier, self.schema, partition_by=partition_by, sort_by=sort_by,
                properties=properties,
            )  # fmt: skip
            return s.iceberg_table(identifier).append(self, branch=branch)
        handle = s.iceberg_table(identifier)
        if mode == "overwrite":
            return handle.overwrite(self, where=where)
        if mode == "overwrite_partitions":
            return handle.overwrite_partitions(self)
        return handle.append(self, branch=branch)

    def count(self, *, engine: Engine | None = None) -> int:
        """Number of rows (runs a ``COUNT(*)`` query)."""
        from polaray.api.functions import len as count_rows

        return int(self.select(count_rows()).collect(engine=engine).item())


class GroupBy:
    """Result of :meth:`DistFrame.group_by`; finish with :meth:`agg`."""

    __slots__ = ("_frame", "_keys", "_maintain_order")

    def __init__(self, frame: DistFrame, keys: tuple[ir.Expr, ...], maintain_order: bool) -> None:
        self._frame, self._keys, self._maintain_order = frame, keys, maintain_order

    def agg(self, *aggs: Any, **named: Any) -> DistFrame:
        es = self._frame._to_exprs(aggs, named)
        if not es:
            raise PlanningError("agg() needs at least one aggregation")
        for e in es:
            if not ir.contains_aggregation(e):
                raise PlanningError(
                    f"{e!r} is not an aggregation; wrap it, e.g. .first(), .sum(), .n_unique()"
                )
        plan = lp.Aggregate(self._frame.plan, self._keys, tuple(es), self._maintain_order)
        return self._frame._derive(plan)

    def len(self, name: str = "len") -> DistFrame:
        from polaray.api.functions import len as count_rows

        return self.agg(count_rows().alias(name))


def concat(frames: Sequence[DistFrame], *, how: lp.UnionHow = "vertical") -> DistFrame:
    """Stack frames vertically (``UNION ALL``)."""
    if not frames:
        raise PlanningError("concat() needs at least one frame")
    if len(frames) == 1:
        return frames[0]
    session = frames[0].session
    if any(f.session is not session for f in frames):
        raise PlanningError("cannot concat frames from different sessions")
    inputs: list[lp.LogicalPlan] = []
    for f in frames:  # flatten nested unions of the same kind
        if isinstance(f.plan, lp.Union) and f.plan.how == how:
            inputs.extend(f.plan.inputs)
        else:
            inputs.append(f.plan)
    return frames[0]._derive(lp.Union(tuple(inputs), how))


# ------------------------------------------------------------------ module helpers
def _flatten(items: Iterable[Any]) -> list[Any]:
    out: list[Any] = []
    for it in items:
        if isinstance(it, (list, tuple)):
            out.extend(it)
        else:
            out.append(it)
    return out


def _into_expr(v: Any) -> ir.Expr:
    if isinstance(v, ir.Expr):
        return v
    if isinstance(v, str):
        return ir.col(v)
    if isinstance(v, pl.Expr):
        raise TypeError("pass polaray expressions (polaray.col/lit), not polars expressions")
    return ir.lit(v)


def _per_key(v: bool | Sequence[bool], n: int, name: str) -> tuple[bool, ...]:
    if isinstance(v, bool):
        return (v,) * n
    vs = tuple(v)
    if len(vs) != n:
        raise PlanningError(f"{name} must have one value per sort key")
    return vs


def _is_boolean(plan: lp.LogicalPlan, predicate: ir.Expr) -> bool:
    dtype = pl.LazyFrame(schema=plan.schema).select(predicate.to_polars()).collect_schema()
    return next(iter(dtype.values())) in (pl.Boolean, pl.Null)
