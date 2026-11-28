"""Iceberg-aware scan planning.

Pipeline (driver side, metadata only — no data files are opened):

  snapshot selection ─► manifest-list pruning (partition summaries)
                     ─► partition pruning per spec (hidden partitioning, spec evolution)
                     ─► file metrics pruning (column lower/upper bounds, null counts)
                     ─► delete-file guard (copy-on-write only)
                     ─► split planning (row-group splits + bin packing)

Built on pyiceberg's evaluators, but with our own loop so every stage is measured and reported
in :class:`PlanningReport`. Row-group statistics pruning happens later, on the workers.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any

import polars as pl
from pyiceberg.expressions import AlwaysTrue, BooleanExpression
from pyiceberg.expressions.visitors import (
    _InclusiveMetricsEvaluator,
    expression_evaluator,
    inclusive_projection,
    manifest_evaluator,
    residual_evaluator_of,
)
from pyiceberg.expressions.visitors import bind as iceberg_bind
from pyiceberg.manifest import DataFile, DataFileContent, ManifestContent, ManifestFile
from pyiceberg.schema import Schema

from polaray.config import ExecutionSettings
from polaray.errors import PlanningError, UnsupportedMergeOnReadError
from polaray.iceberg.expr_convert import to_iceberg
from polaray.iceberg.reader import ReadContext
from polaray.iceberg.render import render_iceberg
from polaray.iceberg.snapshots import AsOf, is_time_travel, read_schema, resolve_snapshot
from polaray.iceberg.splits import (
    FileSlice,
    ScanSplit,
    effective_split_target,
    pack_slices,
    slice_ranges,
)
from polaray.observability.logging import get_logger
from polaray.plan import expressions as ir
from polaray.plan.types import iceberg_schema_to_polars

if TYPE_CHECKING:
    from pyiceberg.table import Table

log = get_logger(__name__)

NAME_MAPPING_PROPERTY = "schema.name-mapping.default"


# =========================================================================== results
@dataclass(slots=True)
class PlanningReport:
    table: str
    snapshot_id: int | None = None
    schema_id: int | None = None
    predicate: str | None = None
    pushed_filter: str = "true"
    filter_fully_pushed: bool = True
    manifests_total: int = 0
    manifests_scanned: int = 0
    delete_manifests: int = 0
    data_files_total: int = 0
    files_after_partition_pruning: int = 0
    files_selected: int = 0
    bytes_total: int = 0
    bytes_selected: int = 0
    records_total: int = 0
    records_selected: int = 0
    estimated_read_bytes: int = 0
    files_residual_free: int = 0
    slices: int = 0
    splits: int = 0
    split_target_bytes: int = 0
    planning_ms: float = 0.0

    @property
    def files_pruned_by_partition(self) -> int:
        return self.data_files_total - self.files_after_partition_pruning

    @property
    def files_pruned_by_metrics(self) -> int:
        return self.files_after_partition_pruning - self.files_selected

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["files_pruned_by_partition"] = self.files_pruned_by_partition
        d["files_pruned_by_metrics"] = self.files_pruned_by_metrics
        return d

    def render(self) -> str:
        def mib(n: int) -> str:
            return f"{n / 1024 / 1024:,.1f} MiB"

        rows = [
            ("table", self.table),
            ("snapshot", f"{self.snapshot_id} (schema {self.schema_id})"),
            ("predicate", self.predicate or "-"),
            (
                "pushed to iceberg",
                f"{self.pushed_filter}  [{'exact' if self.filter_fully_pushed else 'partial'}]",
            ),
            (
                "manifests",
                f"{self.manifests_scanned}/{self.manifests_total} scanned"
                + (f", {self.delete_manifests} delete" if self.delete_manifests else ""),
            ),
            (
                "data files",
                f"{self.files_selected}/{self.data_files_total} selected "
                f"(-{self.files_pruned_by_partition} partition, "
                f"-{self.files_pruned_by_metrics} metrics)",
            ),
            ("bytes", f"{mib(self.bytes_selected)} / {mib(self.bytes_total)}"),
            ("est. projected bytes", mib(self.estimated_read_bytes)),
            ("records (upper bound)", f"{self.records_selected:,} / {self.records_total:,}"),
            ("files w/o row filter", str(self.files_residual_free)),
            (
                "splits",
                f"{self.splits} ({self.slices} slices, target {mib(self.split_target_bytes)})",
            ),
            ("planning time", f"{self.planning_ms:,.0f} ms"),
        ]
        width = max(len(k) for k, _ in rows)
        return "\n".join(f"{k.ljust(width)} : {v}" for k, v in rows)

    def __str__(self) -> str:
        return self.render()


@dataclass(frozen=True, slots=True)
class ScanPlan:
    table: str
    location: str
    snapshot_id: int | None
    schema_json: str
    output_columns: tuple[str, ...]
    read_columns: tuple[str, ...]
    output_schema: pl.Schema
    predicate: ir.Expr | None = field(compare=False)
    name_mapping_json: str | None
    splits: tuple[ScanSplit, ...]
    report: PlanningReport = field(compare=False)

    def read_context(self) -> ReadContext:
        return ReadContext(
            schema_json=self.schema_json,
            read_columns=self.read_columns,
            output_columns=self.output_columns,
            predicate=self.predicate,
            name_mapping_json=self.name_mapping_json,
        )


# =========================================================================== planning
def plan_scan(
    table: Table,
    *,
    columns: Sequence[str] | None = None,
    predicate: ir.Expr | None = None,
    snapshot_id: int | None = None,
    as_of: AsOf | None = None,
    ref: str | None = None,
    settings: ExecutionSettings | None = None,
    min_splits: int | None = None,
    identifier: str | None = None,
    planning_threads: int = 8,
) -> ScanPlan:
    """Plan a scan of ``table`` (projection + predicate + snapshot selection)."""
    t0 = time.perf_counter()
    settings = settings or ExecutionSettings()
    md = table.metadata
    name = identifier or ".".join(table.name())
    snapshot = resolve_snapshot(md, snapshot_id=snapshot_id, as_of=as_of, ref=ref)
    time_travel = is_time_travel(md, snapshot_id=snapshot_id, as_of=as_of, ref=ref)
    schema = read_schema(md, snapshot, time_travel=time_travel)
    full_pl_schema = iceberg_schema_to_polars(schema)

    # ---- projection & predicate binding
    output_columns = tuple(columns) if columns is not None else tuple(full_pl_schema.names())
    for c in output_columns:
        if c not in full_pl_schema:
            raise ir.ColumnNotFoundError(c, full_pl_schema.names())
    if len(set(output_columns)) != len(output_columns):
        raise PlanningError(f"duplicate columns in projection: {output_columns}")
    bound = ir.bind(predicate, full_pl_schema) if predicate is not None else None
    extra = sorted(bound.columns() - set(output_columns)) if bound is not None else []
    read_columns = output_columns + tuple(extra)

    column_types = {f.name: f.field_type for f in schema.fields}
    ice = to_iceberg(bound, column_types)
    pushed: BooleanExpression = ice.expression
    exact = ice.exact
    try:
        iceberg_bind(schema, pushed, case_sensitive=True)
    except Exception as e:  # incompatible literal types etc. → keep engine-side only
        log.warning("predicate_pushdown_skipped", reason=str(e), predicate=repr(bound))
        pushed, exact = AlwaysTrue(), False

    report = PlanningReport(
        table=name,
        snapshot_id=snapshot.snapshot_id if snapshot else None,
        schema_id=schema.schema_id,
        predicate=repr(bound) if bound is not None else None,
        pushed_filter=render_iceberg(pushed),
        filter_fully_pushed=exact,
    )

    slices: list[FileSlice] = []
    if snapshot is not None:
        slices = _plan_files(
            table,
            schema,
            snapshot.manifests(table.io),
            pushed,
            exact,
            read_columns,
            output_columns,
            settings,
            report,
            planning_threads,
        )

    target = effective_split_target(
        sum(s.length for s in slices),
        settings.target_split_bytes,
        settings.open_file_cost_bytes,
        min_splits,
    )
    final_slices = [
        _with_range(s, start, length)
        for s in slices
        for start, length in slice_ranges(s.file_size, s.split_offsets, target)
    ]
    splits = pack_slices(final_slices, target, settings.open_file_cost_bytes)

    report.slices = len(final_slices)
    report.splits = len(splits)
    report.split_target_bytes = target
    report.planning_ms = (time.perf_counter() - t0) * 1e3

    out_schema = pl.Schema({c: full_pl_schema[c] for c in output_columns})
    plan = ScanPlan(
        table=name,
        location=md.location,
        snapshot_id=report.snapshot_id,
        schema_json=schema.model_dump_json(),
        output_columns=output_columns,
        read_columns=read_columns,
        output_schema=out_schema,
        predicate=bound,
        name_mapping_json=md.properties.get(NAME_MAPPING_PROPERTY),
        splits=tuple(splits),
        report=report,
    )
    log.debug("scan_planned", **report.to_dict())
    return plan


def _plan_files(
    table: Table,
    schema: Schema,
    manifests: list[ManifestFile],
    pushed: BooleanExpression,
    exact: bool,
    read_columns: tuple[str, ...],
    output_columns: tuple[str, ...],
    settings: ExecutionSettings,
    report: PlanningReport,
    threads: int,
) -> list[FileSlice]:
    md = table.metadata
    specs = md.specs()

    data_manifests = [m for m in manifests if m.content == ManifestContent.DATA]
    delete_manifests = [m for m in manifests if m.content == ManifestContent.DELETES]
    report.manifests_total = len(data_manifests)
    report.delete_manifests = len(delete_manifests)
    for m in data_manifests:
        report.data_files_total += (m.added_files_count or 0) + (m.existing_files_count or 0)
        report.records_total += (m.added_rows_count or 0) + (m.existing_rows_count or 0)

    # Per-spec evaluators (partition spec evolution: each manifest uses its own spec).
    partition_filters: dict[int, BooleanExpression] = {}
    manifest_evals: dict[int, Callable[[ManifestFile], bool]] = {}
    partition_evals: dict[int, Callable[[DataFile], bool]] = {}

    def spec_filter(spec_id: int) -> BooleanExpression:
        if spec_id not in partition_filters:
            partition_filters[spec_id] = inclusive_projection(schema, specs[spec_id], True)(pushed)
        return partition_filters[spec_id]

    def manifest_eval(spec_id: int) -> Callable[[ManifestFile], bool]:
        if spec_id not in manifest_evals:
            manifest_evals[spec_id] = manifest_evaluator(
                specs[spec_id], schema, spec_filter(spec_id), True
            )
        return manifest_evals[spec_id]

    def partition_eval(spec_id: int) -> Callable[[DataFile], bool]:
        if spec_id not in partition_evals:
            spec = specs[spec_id]
            ptype = spec.partition_type(schema)
            evaluator = expression_evaluator(Schema(*ptype.fields), spec_filter(spec_id), True)
            partition_evals[spec_id] = lambda df: evaluator(df.partition)
        return partition_evals[spec_id]

    # ---- 1. manifest-list pruning (partition summaries)
    scanned = [m for m in data_manifests if manifest_eval(m.partition_spec_id)(m)]
    deletes_scanned = [m for m in delete_manifests if manifest_eval(m.partition_spec_id)(m)]
    report.manifests_scanned = len(scanned)
    metrics_eval = _InclusiveMetricsEvaluator(schema, pushed, True, False).eval

    # ---- 2+3. partition + metrics pruning per manifest entry (parallel manifest reads)
    def open_manifest(m: ManifestFile) -> tuple[int, list[DataFile]]:
        p_eval = partition_eval(m.partition_spec_id)
        after_partition = 0
        kept: list[DataFile] = []
        for entry in m.fetch_manifest_entry(table.io, discard_deleted=True):
            df = entry.data_file
            if not p_eval(df):
                continue
            after_partition += 1
            if df.content == DataFileContent.DATA and metrics_eval(df):
                kept.append(df)
        return after_partition, kept

    def open_delete_manifest(m: ManifestFile) -> list[str]:
        p_eval = partition_eval(m.partition_spec_id)
        return [
            e.data_file.file_path
            for e in m.fetch_manifest_entry(table.io, discard_deleted=True)
            if p_eval(e.data_file)
        ]

    with ThreadPoolExecutor(
        max_workers=max(1, min(threads, len(scanned) + len(deletes_scanned)))
    ) as pool:
        results = list(pool.map(open_manifest, scanned))
        delete_paths = [
            p for paths in pool.map(open_delete_manifest, deletes_scanned) for p in paths
        ]

    # ---- 4. delete-file guard
    if delete_paths:
        sample = ", ".join(delete_paths[:3])
        raise UnsupportedMergeOnReadError(
            f"table {report.table} has {len(delete_paths)} delete file(s) relevant to this scan "
            f"(e.g. {sample}). polaray is copy-on-write only: rewrite/compact the table first."
        )

    data_files = [df for _, kept in results for df in kept]
    report.files_after_partition_pruning = sum(n for n, _ in results)
    report.files_selected = len(data_files)

    residual_free = _residual_checker(specs, schema, pushed, exact)
    # Residual-free files skip predicate-only columns, so estimate them with output ids only.
    projections = (
        (_field_ids(schema, read_columns), len(read_columns)),
        (_field_ids(schema, output_columns), len(output_columns)),
    )
    all_cols = len(schema.fields) or 1
    slices = []
    for df in data_files:
        free = residual_free(df)
        ids, ncols = projections[1] if free else projections[0]
        slices.append(_make_slice(df, specs, schema, free, ids, ncols, all_cols))
    report.bytes_selected = sum(df.file_size_in_bytes for df in data_files)
    report.records_selected = sum(df.record_count for df in data_files)
    report.estimated_read_bytes = sum(s.estimated_read_bytes for s in slices)
    report.files_residual_free = sum(1 for s in slices if s.residual_true)
    snap = table.metadata.snapshot_by_id(report.snapshot_id) if report.snapshot_id else None
    summary = snap.summary if snap is not None else None
    total_size = summary.get("total-files-size") if summary is not None else None
    report.bytes_total = int(total_size) if total_size is not None else report.bytes_selected
    return slices


def _residual_checker(
    specs: dict[int, Any], schema: Schema, pushed: BooleanExpression, exact: bool
) -> Callable[[DataFile], bool]:
    """``f(data_file)`` → True when the file's partition alone proves the predicate.

    Only valid when the whole predicate was pushed exactly; then the engine may skip the row
    filter for such files (e.g. ``pickup >= '2024-03-01'`` on a file in partition month=2024-04).
    """
    if not exact or isinstance(pushed, AlwaysTrue):
        return lambda _df: False
    evaluators: dict[int, Any] = {}

    def check(df: DataFile) -> bool:
        if df.spec_id not in evaluators:
            evaluators[df.spec_id] = residual_evaluator_of(
                spec=specs[df.spec_id], expr=pushed, case_sensitive=True, schema=schema
            )
        return isinstance(evaluators[df.spec_id].residual_for(df.partition), AlwaysTrue)

    return check


def _field_ids(schema: Schema, columns: Sequence[str]) -> set[int]:
    ids: set[int] = set()
    for c in columns:
        ids |= Schema(schema.find_field(c)).field_ids
    return ids


def _make_slice(
    df: DataFile,
    specs: dict[int, Any],
    schema: Schema,
    residual_true: bool,
    read_ids: set[int],
    n_read_columns: int,
    all_cols: int,
) -> FileSlice:
    spec = specs.get(df.spec_id)
    partition: dict[str, Any] = {}
    if spec is not None and spec.fields:
        try:
            names = [f.name for f in spec.partition_type(schema).fields]
            partition = {n: df.partition[i] for i, n in enumerate(names)}
        except Exception:  # spec references a dropped column; partition values are informational
            partition = {}
    sizes = df.column_sizes or {}
    if sizes:
        est = sum(v for k, v in sizes.items() if k in read_ids)
    else:
        est = int(df.file_size_in_bytes * n_read_columns / all_cols)
    return FileSlice(
        path=df.file_path,
        file_size=df.file_size_in_bytes,
        record_count=df.record_count,
        start=0,
        length=df.file_size_in_bytes,
        spec_id=df.spec_id,
        partition=partition,
        residual_true=residual_true,
        estimated_read_bytes=est,
        split_offsets=tuple(df.split_offsets) if df.split_offsets else None,
    )


def _with_range(s: FileSlice, start: int, length: int) -> FileSlice:
    if start == 0 and length == s.file_size:
        return s
    frac = length / s.file_size if s.file_size else 1.0
    return replace(
        s, start=start, length=length, estimated_read_bytes=int(s.estimated_read_bytes * frac)
    )
