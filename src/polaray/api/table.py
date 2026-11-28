"""``IcebergTable`` — writes, copy-on-write DML, snapshot management and maintenance.

>>> t = session.iceberg_table("polaray_test.trips")
>>> t.append(frame)                                   # one snapshot per operation
>>> t.delete(col("fare") < 0)                         # copy-on-write
>>> t.update({"fare": col("fare") * 1.1}, where=col("zone") == 132)
>>> (t.merge(changes, on="trip_id")
...   .when_matched_update_all()
...   .when_not_matched_insert_all()
...   .execute())
>>> t.create_tag("before-fix"); t.rollback_to(snapshot_id)
>>> t.expire_snapshots(retain_last=5); t.remove_orphan_files(); t.compact()
"""

from __future__ import annotations

import datetime as dt
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import polars as pl
import pyarrow as pa
from pyiceberg.manifest import DataFile

from polaray.errors import PlanningError
from polaray.iceberg import dml, maintenance
from polaray.iceberg.commit import CommitResult, commit_files, live_data_files
from polaray.iceberg.ddl import distribution_keys
from polaray.iceberg.writer import WriteSpec, align_frame
from polaray.plan import expressions as ir
from polaray.plan.types import iceberg_schema_to_polars

if TYPE_CHECKING:
    from pyiceberg.table import Table

    from polaray.api.frame import DistFrame
    from polaray.session import Session

Engine = Literal["local", "ray"]


@dataclass(slots=True)
class WriteResult:
    operation: str
    snapshot_id: int | None
    files_added: int = 0
    files_removed: int = 0
    records_added: int = 0
    records_removed: int = 0
    rows_changed: int = 0
    rows_inserted: int = 0
    files_rewritten: int = 0
    retries: int = 0
    seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def committed(self) -> bool:
        return self.snapshot_id is not None

    def __str__(self) -> str:
        if not self.committed:
            return f"{self.operation}: nothing to commit ({self.seconds:.2f}s)"
        return (
            f"{self.operation}: snapshot {self.snapshot_id} | files +{self.files_added} "
            f"-{self.files_removed} (rewritten {self.files_rewritten}) | records "
            f"+{self.records_added:,} -{self.records_removed:,} | rows changed "
            f"{self.rows_changed:,} inserted {self.rows_inserted:,} | {self.seconds:.2f}s"
        )


def _result(c: CommitResult, t0: float, **extra: Any) -> WriteResult:
    return WriteResult(
        operation=c.operation,
        snapshot_id=c.snapshot_id,
        files_added=c.added_files,
        files_removed=c.deleted_files,
        records_added=c.added_records,
        records_removed=c.deleted_records,
        retries=c.retries,
        seconds=time.perf_counter() - t0,
        **extra,
    )


class IcebergTable:
    """Handle on one Iceberg table for writes and maintenance (metadata reloaded per call)."""

    def __init__(self, session: Session, identifier: str, *, engine: Engine | None = None) -> None:
        self._session = session
        self.identifier = identifier
        self._engine = engine

    def __repr__(self) -> str:
        return f"IcebergTable({self.identifier!r})"

    # ------------------------------------------------------------------ metadata
    @property
    def table(self) -> Table:
        from polaray.iceberg.catalog import load_table

        return load_table(self._session.catalog, self.identifier, self._session.config)

    @property
    def schema(self) -> pl.Schema:
        return iceberg_schema_to_polars(self.table.metadata.schema())

    @property
    def current_snapshot_id(self) -> int | None:
        snap = self.table.current_snapshot()
        return snap.snapshot_id if snap is not None else None

    def to_frame(self, **time_travel: Any) -> DistFrame:
        return self._session.table(self.identifier, **time_travel)

    scan = to_frame

    # ------------------------------------------------------------------ helpers
    def _executor(self) -> Any:
        return self._session._executor(self._engine)

    def _frame(self, data: Any) -> DistFrame:
        from polaray.api.frame import DistFrame

        if isinstance(data, DistFrame):
            if data.session is not self._session:
                raise PlanningError("frame belongs to a different session")
            return data
        if isinstance(data, pl.DataFrame):
            return self._session.from_polars(data)
        if isinstance(data, pa.Table):
            return self._session.from_arrow(data)
        raise TypeError(f"cannot write {type(data).__name__}; pass a DistFrame / polars / arrow")

    def _spec(self, table: Table, suffix: str) -> WriteSpec:
        return WriteSpec.for_table(table, write_uuid=f"{uuid.uuid4().hex[:12]}-{suffix}")

    def _write(self, table: Table, frame: DistFrame, suffix: str = "w") -> list[DataFile]:
        schema = table.metadata.schema()
        align_frame(pl.DataFrame(schema=frame.schema), schema)  # fail fast on schema mismatch
        spec = self._spec(table, suffix)
        dist = None
        if table.spec().fields:
            keys = distribution_keys(schema, table.spec())
            if all(k.columns() <= set(frame.columns) for k in keys):
                dist = keys
        plan = self._session.optimize(frame.plan)
        return self._executor().write(plan, spec, dist)

    def _commit(
        self,
        operation: str,
        added: Sequence[DataFile],
        deleted: Sequence[DataFile] = (),
        *,
        branch: str | None = None,
        properties: dict[str, str] | None = None,
    ) -> CommitResult:
        return commit_files(
            lambda: self.table,
            added=added,
            deleted=deleted,
            operation=operation,
            settings=self._session.config.write,
            query_id=uuid.uuid4().hex[:12],
            branch=branch,
            properties=properties,
        )

    def _rewrite(
        self, table: Table, targets: Sequence[Any], action: dml.Action
    ) -> list[dml.RewriteResult]:
        if not targets:
            return []
        jobs = dml.rewrite_jobs(
            table, targets, action, self._session.config.s3, self._spec(table, "r")
        )
        return self._executor().run_jobs(dml.run_rewrite, jobs)

    def _bind(self, expr: Any, table: Table) -> ir.Expr:
        e = expr if isinstance(expr, ir.Expr) else ir.lit(expr)
        return ir.bind(
            dml._resolve_target_refs(e), iceberg_schema_to_polars(table.metadata.schema())
        )

    # ------------------------------------------------------------------ inserts / overwrites
    def append(self, data: Any, *, branch: str | None = None) -> WriteResult:
        """Append rows (fast-append snapshot)."""
        t0 = time.perf_counter()
        table = self.table
        files = self._write(table, self._frame(data))
        return _result(self._commit("append", files, branch=branch), t0)

    def overwrite(self, data: Any, *, where: Any | None = None) -> WriteResult:
        """Replace all rows — or, with ``where``, only rows matching it — by ``data``."""
        t0 = time.perf_counter()
        table = self.table
        frame = self._frame(data)
        if where is None:
            deleted = live_data_files(table)
            files = self._write(table, frame)
            return _result(self._commit("overwrite", files, deleted), t0)
        pred = self._bind(where, table)
        targets = dml.plan_affected_files(table, pred)
        full = [t.data_file for t in targets if t.full_match]
        results = self._rewrite(
            table, [t for t in targets if not t.full_match], dml.DeleteRows(pred)
        )
        changed = [r for r in results if r.changed]
        deleted = full + [f for r in changed for f in r.originals]
        rewritten = [f for r in changed for f in r.new_files]
        files = self._write(table, frame)
        c = self._commit("overwrite", files + rewritten, deleted)
        return _result(
            c,
            t0,
            rows_changed=sum(r.changed_rows for r in changed) + sum(f.record_count for f in full),
            files_rewritten=len(changed),
        )

    def overwrite_partitions(self, data: Any) -> WriteResult:
        """Dynamic partition overwrite: replace exactly the partitions present in ``data``."""
        t0 = time.perf_counter()
        table = self.table
        files = self._write(table, self._frame(data))
        if not table.spec().fields:
            return _result(self._commit("overwrite_partitions", files, live_data_files(table)), t0)
        keys = {dml.partition_key(f) for f in files}
        deleted = [f for f in live_data_files(table) if dml.partition_key(f) in keys]
        return _result(self._commit("overwrite_partitions", files, deleted), t0)

    # ------------------------------------------------------------------ copy-on-write DML
    def delete(self, where: Any) -> WriteResult:
        """Delete rows matching ``where`` (copy-on-write)."""
        t0 = time.perf_counter()
        table = self.table
        pred = self._bind(where, table)
        targets = dml.plan_affected_files(table, pred)
        full = [t.data_file for t in targets if t.full_match]
        results = self._rewrite(
            table, [t for t in targets if not t.full_match], dml.DeleteRows(pred)
        )
        changed = [r for r in results if r.changed]
        deleted = full + [f for r in changed for f in r.originals]
        added = [f for r in changed for f in r.new_files]
        c = self._commit("delete", added, deleted)
        return _result(
            c,
            t0,
            rows_changed=sum(r.changed_rows for r in changed) + sum(f.record_count for f in full),
            files_rewritten=len(changed),
            details={"files_dropped_without_reading": len(full), "candidates": len(targets)},
        )

    def update(self, set: Mapping[str, Any], where: Any | None = None) -> WriteResult:
        """``UPDATE t SET col = expr, … WHERE …`` (copy-on-write; expressions see old values)."""
        t0 = time.perf_counter()
        table = self.table
        schema = self.schema
        unknown = [c for c in set if c not in schema]
        if unknown:
            raise ir.ColumnNotFoundError(unknown[0], schema.names())
        assignments = tuple((c, self._bind(e, table)) for c, e in set.items())
        pred = self._bind(where, table) if where is not None else None
        targets = dml.plan_affected_files(table, pred)
        results = self._rewrite(table, targets, dml.UpdateRows(pred, assignments))
        changed = [r for r in results if r.changed]
        c = self._commit(
            "update",
            [f for r in changed for f in r.new_files],
            [f for r in changed for f in r.originals],
        )
        return _result(
            c,
            t0,
            rows_changed=sum(r.changed_rows for r in changed),
            files_rewritten=len(changed),
        )

    def merge(
        self, source: Any, on: str | Sequence[str], *, source_on: str | Sequence[str] | None = None
    ) -> MergeBuilder:
        """Start a ``MERGE INTO`` against ``source`` matching ``on`` keys."""
        keys = (on,) if isinstance(on, str) else tuple(on)
        skeys = (
            keys
            if source_on is None
            else ((source_on,) if isinstance(source_on, str) else tuple(source_on))
        )
        if len(skeys) != len(keys) or not keys:
            raise PlanningError("merge keys: on and source_on must have the same, non-zero length")
        return MergeBuilder(self, self._frame(source), keys, skeys)

    # ------------------------------------------------------------------ maintenance
    def compact(
        self, *, target_file_size: int | None = None, min_input_files: int = 2
    ) -> WriteResult:
        """Merge small files per partition (data unchanged; one ``overwrite`` snapshot)."""
        t0 = time.perf_counter()
        table = self.table
        target = target_file_size or int(
            table.metadata.properties.get("write.target-file-size-bytes", 512 * 1024 * 1024)
        )
        groups = maintenance.plan_compaction(
            table, target_file_size=target, min_input_files=min_input_files
        )
        results = self._rewrite(table, groups, dml.Compact())
        c = self._commit(
            "compact",
            [f for r in results for f in r.new_files],
            [f for r in results for f in r.originals],
            properties={"polaray.compaction-groups": str(len(groups))},
        )
        return _result(c, t0, files_rewritten=sum(len(g) for g in groups))

    def snapshots(self) -> pl.DataFrame:
        return maintenance.snapshots_frame(self.table)

    def history(self) -> pl.DataFrame:
        return maintenance.history_frame(self.table)

    def refs(self) -> pl.DataFrame:
        return maintenance.refs_frame(self.table)

    def create_tag(self, name: str, snapshot_id: int | None = None) -> None:
        maintenance.create_tag(self.table, name, snapshot_id)

    def create_branch(self, name: str, snapshot_id: int | None = None) -> None:
        maintenance.create_branch(self.table, name, snapshot_id)

    def remove_tag(self, name: str) -> None:
        maintenance.remove_tag(self.table, name)

    def remove_branch(self, name: str) -> None:
        maintenance.remove_branch(self.table, name)

    def rollback_to(self, snapshot_id: int) -> None:
        maintenance.rollback_to(self.table, snapshot_id)

    def rollback_to_timestamp(self, when: dt.datetime) -> None:
        maintenance.rollback_to_timestamp(self.table, when)

    def set_current_snapshot(self, snapshot_id: int) -> None:
        maintenance.set_current_snapshot(self.table, snapshot_id)

    def expire_snapshots(
        self, *, older_than: dt.datetime | None = None, retain_last: int = 1
    ) -> list[int]:
        return maintenance.expire_snapshots(
            self.table, older_than=older_than, retain_last=retain_last
        )

    def remove_orphan_files(
        self, *, older_than: dt.timedelta = dt.timedelta(days=3), dry_run: bool = False
    ) -> maintenance.OrphanReport:
        return maintenance.remove_orphan_files(
            self.table, self._session.config.s3, older_than=older_than, dry_run=dry_run
        )


class MergeBuilder:
    """Fluent ``MERGE INTO``; reference source columns as ``col("source.<name>")``."""

    def __init__(
        self,
        target: IcebergTable,
        source: DistFrame,
        keys: tuple[str, ...],
        source_keys: tuple[str, ...],
    ) -> None:
        self._t, self._source, self._keys, self._skeys = target, source, keys, source_keys
        self._update: dict[str, Any] | None = None
        self._update_all = False
        self._update_cond: Any | None = None
        self._delete = False
        self._delete_cond: Any | None = None
        self._insert: dict[str, Any] | None = None
        self._insert_all = False
        self._insert_cond: Any | None = None

    def when_matched_update(
        self, set: Mapping[str, Any], condition: Any | None = None
    ) -> MergeBuilder:
        self._update, self._update_cond = dict(set), condition
        return self

    def when_matched_update_all(self, condition: Any | None = None) -> MergeBuilder:
        self._update_all, self._update_cond = True, condition
        return self

    def when_matched_delete(self, condition: Any | None = None) -> MergeBuilder:
        self._delete, self._delete_cond = True, condition
        return self

    def when_not_matched_insert(
        self, values: Mapping[str, Any], condition: Any | None = None
    ) -> MergeBuilder:
        self._insert, self._insert_cond = dict(values), condition
        return self

    def when_not_matched_insert_all(self, condition: Any | None = None) -> MergeBuilder:
        self._insert_all, self._insert_cond = True, condition
        return self

    def execute(self) -> WriteResult:
        t0 = time.perf_counter()
        tgt = self._t
        table = tgt.table
        tschema = iceberg_schema_to_polars(table.metadata.schema())
        src = self._source.collect()
        for k in self._keys:
            if k not in tschema:
                raise ir.ColumnNotFoundError(k, tschema.names())
        for k in self._skeys:
            if k not in src.columns:
                raise ir.ColumnNotFoundError(k, src.columns)
        dupes = (
            src.drop_nulls(list(self._skeys))
            .group_by(list(self._skeys))
            .len()
            .filter(pl.col("len") > 1)
        )
        if dupes.height:
            raise PlanningError(
                f"MERGE source has {dupes.height} duplicate key(s); each target row may match "
                "at most one source row"
            )
        prefixed = src.rename({c: f"source.{c}" for c in src.columns})
        pschema = pl.Schema({**tschema, **prefixed.schema})

        def bind(e: Any) -> ir.Expr:
            expr = e if isinstance(e, ir.Expr) else ir.lit(e)
            return ir.bind(dml._resolve_target_refs(expr), pschema)

        def bind_insert(e: Any) -> ir.Expr:
            """INSERT clauses have no target row: bare names mean source columns."""
            expr = e if isinstance(e, ir.Expr) else ir.lit(e)
            return ir.bind(_source_side(expr), pschema)

        update: tuple[tuple[str, ir.Expr], ...] | None = None
        if self._update_all:
            update = tuple(
                (c, ir.col(f"source.{c}"))
                for c in tschema
                if c in src.columns and c not in self._keys
            )
        elif self._update is not None:
            update = tuple((c, bind(e)) for c, e in self._update.items())

        # matched work: rewrite target files that may contain source keys
        results: list[dml.RewriteResult] = []
        if (update or self._delete) and src.height:
            pred = _key_predicate(src, self._keys, self._skeys)
            targets = dml.plan_affected_files(table, pred) if pred is not None else []
            action = dml.MergeRows(
                keys=self._keys,
                source_keys=self._skeys,
                source=prefixed.to_arrow(),
                update=update,
                update_condition=bind(self._update_cond) if self._update_cond is not None else None,
                delete=self._delete,
                delete_condition=bind(self._delete_cond) if self._delete_cond is not None else None,
            )
            results = tgt._rewrite(table, targets, action)
        elif (self._insert is not None or self._insert_all) and src.height:
            # inserts only: still need to know which keys exist in the target
            pred = _key_predicate(src, self._keys, self._skeys)
            targets = dml.plan_affected_files(table, pred) if pred is not None else []
            action = dml.MergeRows(self._keys, self._skeys, prefixed.to_arrow())
            results = tgt._rewrite(table, targets, action)

        changed = [r for r in results if r.changed]
        deleted = [f for r in changed for f in r.originals]
        added = [f for r in changed for f in r.new_files]

        inserted_rows = 0
        if self._insert is not None or self._insert_all:
            matched_tables = [r.matched_keys for r in results if r.matched_keys is not None]
            unmatched = prefixed
            if matched_tables:
                matched = pl.concat([_df(t) for t in matched_tables]).unique()
                matched = matched.rename(
                    {k: f"source.{s}" for k, s in zip(self._keys, self._skeys, strict=True)}
                )
                unmatched = prefixed.join(
                    matched, on=[f"source.{s}" for s in self._skeys], how="anti"
                )
            if self._insert_cond is not None:
                unmatched = unmatched.filter(
                    bind_insert(self._insert_cond).to_polars().fill_null(False)
                )
            if self._insert_all:
                rows = unmatched.select(
                    [pl.col(f"source.{c}").alias(c) for c in tschema if c in src.columns]
                )
            else:
                assert self._insert is not None
                rows = unmatched.select(
                    [bind_insert(e).to_polars().alias(c) for c, e in self._insert.items()]
                )
            inserted_rows = rows.height
            if rows.height:
                frame = tgt._session.from_polars(rows)
                added += tgt._write(table, frame, suffix="i")

        c = tgt._commit("merge", added, deleted)
        return _result(
            c,
            t0,
            rows_changed=sum(r.changed_rows for r in changed),
            rows_inserted=inserted_rows,
            files_rewritten=len(changed),
        )


def _df(t: pa.Table) -> pl.DataFrame:
    df = pl.from_arrow(t)
    assert isinstance(df, pl.DataFrame)
    return df


def _source_side(e: ir.Expr) -> ir.Expr:
    """In INSERT clauses there is no target row: bare names mean source columns."""
    return e.transform(
        lambda n: (
            ir.Column(f"source.{n.name}")
            if isinstance(n, ir.Column) and not n.name.startswith("source.")
            else n
        )
    )


def _key_predicate(
    src: pl.DataFrame, keys: tuple[str, ...], skeys: tuple[str, ...]
) -> ir.Expr | None:
    """Prune target files to those that may contain source keys (IN-list or range per key)."""
    parts: list[ir.Expr] = []
    for k, s in zip(keys, skeys, strict=True):
        vals = src.get_column(s).drop_nulls()
        if vals.len() == 0:
            return None  # only null keys: nothing can match
        uniq = vals.unique()
        if uniq.len() <= 1000:
            parts.append(ir.col(k).is_in(uniq.to_list()))
        else:
            parts.append(ir.col(k).is_between(vals.min(), vals.max()))
    return ir.all_of(*parts)


__all__ = ["IcebergTable", "MergeBuilder", "WriteResult"]
