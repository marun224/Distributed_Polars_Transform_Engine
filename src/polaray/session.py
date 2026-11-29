"""``Session`` — entry point: configuration, catalog, table access and query execution."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal

import polars as pl
import pyarrow as pa

from polaray.api.frame import DistFrame
from polaray.config import PolarayConfig, load_config
from polaray.errors import PlanningError
from polaray.execution.local import ExecutionResult, LocalExecutor
from polaray.iceberg.snapshots import AsOf
from polaray.observability.logging import configure_logging, get_logger
from polaray.optimizer.optimizer import optimize
from polaray.plan import logical as lp

if TYPE_CHECKING:
    from pyiceberg.catalog import Catalog

    from polaray.api.table import IcebergTable
    from polaray.execution.ray_executor import RayExecutor
    from polaray.iceberg.ddl import PartitionArg, SortArg

Engine = Literal["local", "ray"]

log = get_logger(__name__)


class Session:
    """Holds configuration, the Iceberg catalog connection and the executor.

    >>> s = Session.from_config()
    >>> trips = s.table("nyc.yellow_tripdata")
    >>> trips.filter(col("trip_distance") > 10).group_by("PULocationID").len().collect()
    """

    def __init__(
        self,
        config: PolarayConfig | None = None,
        *,
        catalog: Catalog | None = None,
        configure_logs: bool = True,
    ) -> None:
        self.config = config or PolarayConfig()
        self._catalog = catalog
        self._local = LocalExecutor(self.config)
        self._ray: RayExecutor | None = None
        self.views: dict[str, DistFrame] = {}
        self.current_namespace: str | None = None
        if configure_logs:
            obs = self.config.observability
            configure_logging(obs.log_level, obs.log_format)

    @classmethod
    def from_config(
        cls, config_file: str | os.PathLike[str] | None = None, **overrides: Any
    ) -> Session:
        """Build a session from ``polaray.toml`` / ``.env`` / environment (+ overrides)."""
        return cls(load_config(config_file, **overrides))

    # ------------------------------------------------------------------ catalog
    @property
    def catalog(self) -> Catalog:
        if self._catalog is None:
            from polaray.iceberg.catalog import connect_catalog

            self._catalog = connect_catalog(self.config)
        return self._catalog

    def list_namespaces(self) -> list[str]:
        return [".".join(ns) for ns in self.catalog.list_namespaces()]

    def list_tables(self, namespace: str) -> list[str]:
        return [".".join(t) for t in self.catalog.list_tables(namespace)]

    def table_exists(self, identifier: str) -> bool:
        return bool(self.catalog.table_exists(identifier))

    def create_namespace(self, namespace: str, *, exists_ok: bool = True) -> None:
        from pyiceberg.exceptions import NamespaceAlreadyExistsError

        try:
            self.catalog.create_namespace(namespace)
        except NamespaceAlreadyExistsError:
            if not exists_ok:
                raise

    def create_table(
        self,
        identifier: str,
        schema: pl.Schema | pl.DataFrame | DistFrame,
        *,
        partition_by: Sequence[PartitionArg] | None = None,
        sort_by: Sequence[SortArg] | None = None,
        properties: dict[str, str] | None = None,
        required: set[str] | None = None,
        exists_ok: bool = False,
    ) -> IcebergTable:
        """Create an Iceberg v2 table from a Polars schema (or a frame's schema)."""
        from polaray.iceberg.ddl import create_table

        if exists_ok and self.table_exists(identifier):
            return self.iceberg_table(identifier)
        pl_schema = schema if isinstance(schema, pl.Schema) else schema.schema
        create_table(
            self.catalog,
            identifier,
            pl_schema,
            partition_by=partition_by,
            sort_by=sort_by,
            properties=properties,
            required=required,
        )
        return self.iceberg_table(identifier)

    def drop_table(self, identifier: str, *, purge: bool = False) -> None:
        """Drop a table (``purge=True`` also asks the catalog to delete its files)."""
        if purge:
            self.catalog.purge_table(identifier)
        else:
            self.catalog.drop_table(identifier)

    def iceberg_table(self, identifier: str, *, engine: Engine | None = None) -> IcebergTable:
        """Handle for writes, copy-on-write DML, snapshots and maintenance."""
        from polaray.api.table import IcebergTable

        return IcebergTable(self, identifier, engine=engine)

    # ------------------------------------------------------------------ SQL
    def sql(self, query: str) -> Any:
        """Run Spark SQL. Queries return a lazy :class:`DistFrame`; DDL/DML execute immediately
        (DML returns a ``WriteResult``, ``EXPLAIN`` a string). Several ``;``-separated statements
        run in order; the last result is returned."""
        from polaray.sql.translator import SqlTranslator

        return SqlTranslator(self).execute(query)

    def register(self, name: str, frame: DistFrame | pl.DataFrame) -> None:
        """Expose a frame to SQL as a temporary view."""
        if isinstance(frame, pl.DataFrame):
            frame = self.from_polars(frame)
        if frame.session is not self:
            raise PlanningError("view frame belongs to a different session")
        self.views[name.lower()] = frame

    def unregister(self, name: str) -> None:
        self.views.pop(name.lower(), None)

    def use(self, namespace: str) -> None:
        """Default namespace for unqualified table names in SQL."""
        self.current_namespace = namespace

    # ------------------------------------------------------------------ sources
    def table(
        self,
        identifier: str,
        *,
        snapshot_id: int | None = None,
        as_of: AsOf | None = None,
        ref: str | None = None,
    ) -> DistFrame:
        """A lazy frame over an Iceberg table (current snapshot, or time travel).

        Table metadata is loaded now and pinned for this frame; call ``table()`` again to see
        newer snapshots.
        """
        from polaray.iceberg.catalog import load_table

        tbl = load_table(self.catalog, identifier, self.config)
        source = lp.IcebergSource(identifier, tbl, snapshot_id=snapshot_id, as_of=as_of, ref=ref)
        _ = source.schema  # resolve snapshot now: bad ids / refs fail here, not at collect()
        return DistFrame(lp.IcebergScan(source), self)

    read_iceberg = table

    def from_polars(self, data: pl.DataFrame | dict[str, Any]) -> DistFrame:
        frame = data if isinstance(data, pl.DataFrame) else pl.DataFrame(data)
        return DistFrame(lp.InMemoryScan(frame), self)

    def from_arrow(self, table: pa.Table) -> DistFrame:
        frame = pl.from_arrow(table)
        if not isinstance(frame, pl.DataFrame):
            raise PlanningError("from_arrow expects a pyarrow Table")
        return DistFrame(lp.InMemoryScan(frame), self)

    # ------------------------------------------------------------------ execution
    def optimize(self, plan: lp.LogicalPlan) -> lp.LogicalPlan:
        return optimize(plan).plan

    @property
    def engine(self) -> Engine:
        return self.config.execution.engine

    def _executor(self, engine: Engine | None) -> LocalExecutor | RayExecutor:
        chosen = engine or self.engine
        if chosen == "local":
            return self._local
        if chosen == "ray":
            if self._ray is None:
                from polaray.execution.ray_executor import RayExecutor

                self._ray = RayExecutor(self.config)
            return self._ray
        raise PlanningError(f"unknown engine {chosen!r} (expected 'local' or 'ray')")

    def execute(
        self, plan: lp.LogicalPlan, *, optimize: bool = True, engine: Engine | None = None
    ) -> ExecutionResult:
        logical = self.optimize(plan) if optimize else plan
        return self._executor(engine).execute(logical)

    def iter_batches(
        self, plan: lp.LogicalPlan, *, engine: Engine | None = None
    ) -> Iterator[pl.DataFrame]:
        """Stream the result partition by partition (bounded driver memory on Ray)."""
        logical = self.optimize(plan)
        executor = self._executor(engine)
        if isinstance(executor, LocalExecutor):
            yield executor.execute(logical).frame
            return
        yield from executor.iter_batches(logical)

    def close(self) -> None:
        """Shut down Ray if this session started it."""
        if self._ray is not None:
            self._ray.shutdown()
            self._ray = None

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def explain(
        self,
        plan: lp.LogicalPlan,
        *,
        optimized: bool = True,
        iceberg: bool = False,
        physical: bool = False,
    ) -> str:
        sections: list[str] = []
        if optimized:
            res = optimize(plan)
            sections.append("== Optimized Logical Plan ==\n" + res.plan.explain())
            applied = ", ".join(dict.fromkeys(res.applied)) or "none"
            sections.append(f"== Rules applied ({res.iterations} iterations) ==\n{applied}")
            target = res.plan
        else:
            sections.append("== Logical Plan ==\n" + plan.explain())
            target = plan
        if iceberg:
            sections.append(self._iceberg_reports(target))
        if physical:
            ray_ex = self._executor("ray")
            assert not isinstance(ray_ex, LocalExecutor)
            phys = ray_ex.plan(target)
            sections.append(
                f"== Physical Plan (Ray, parallelism {ray_ex.parallelism}) ==\n" + phys.explain()
            )
        return "\n\n".join(sections)

    def _iceberg_reports(self, plan: lp.LogicalPlan) -> str:
        from polaray.iceberg.scan_planner import plan_scan

        reports = []
        for node in lp.scans(plan):
            if not isinstance(node, lp.IcebergScan):
                continue
            src = node.source
            scan = plan_scan(
                src.table,
                columns=node.columns,
                predicate=node.predicate,
                snapshot_id=src.snapshot_id,
                as_of=src.as_of,
                ref=src.ref,
                settings=self.config.execution,
                identifier=src.identifier,
            )
            reports.append(scan.report.render())
        body = "\n\n".join(reports) if reports else "(no Iceberg scans)"
        return "== Iceberg Scan Planning ==\n" + body
