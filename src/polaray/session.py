"""``Session`` — entry point: configuration, catalog, table access and query execution."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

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
        self._executor = LocalExecutor(self.config)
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

    def execute(self, plan: lp.LogicalPlan, *, optimize: bool = True) -> ExecutionResult:
        physical = self.optimize(plan) if optimize else plan
        return self._executor.execute(physical)

    def explain(
        self, plan: lp.LogicalPlan, *, optimized: bool = True, iceberg: bool = False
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
