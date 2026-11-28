"""Copy-on-write DML: affected-file planning and file rewrite jobs.

``DELETE`` / ``UPDATE`` / ``MERGE`` / overwrite-by-filter never write delete files. Instead:

1. :func:`plan_affected_files` finds data files that *may* contain matching rows (partition +
   column-metrics pruning) and flags files whose rows *all* match (the partition proves the
   predicate, or strict metrics do) — those can be dropped without reading;
2. each remaining candidate becomes a :class:`RewriteJob`: a task reads the file, applies the
   action and writes replacement file(s) (partition values recomputed, so updates may move rows);
3. files where nothing actually changed are left alone (no needless rewrites);
4. the driver commits one ``overwrite`` snapshot: removed files out, replacement files in.

SQL semantics: rows where the predicate is NULL are not matched (neither deleted nor updated).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import polars as pl
import pyarrow as pa
from pyiceberg.expressions import AlwaysTrue, BooleanExpression
from pyiceberg.expressions.visitors import _StrictMetricsEvaluator, residual_evaluator_of
from pyiceberg.expressions.visitors import bind as iceberg_bind
from pyiceberg.manifest import DataFile

from polaray.config import S3Settings
from polaray.errors import UnsupportedMergeOnReadError
from polaray.iceberg.expr_convert import to_iceberg
from polaray.iceberg.reader import ReadContext, read_slice
from polaray.iceberg.splits import FileSlice
from polaray.iceberg.writer import WriteSpec, write_frame
from polaray.plan import expressions as ir
from polaray.plan.types import iceberg_schema_to_polars

if TYPE_CHECKING:
    from pyiceberg.table import FileScanTask, Table


# =========================================================================== planning
@dataclass(frozen=True, slots=True)
class FileTarget:
    data_file: DataFile
    full_match: bool  # every row satisfies the predicate → drop without reading


def plan_affected_files(table: Table, predicate: ir.Expr | None) -> list[FileTarget]:
    """Live data files that may contain rows matching ``predicate`` (all files when ``None``)."""
    if table.current_snapshot() is None:
        return []
    if predicate is None:
        return [FileTarget(t.file, True) for t in _plan(table, AlwaysTrue())]
    md = table.metadata
    schema = md.schema()
    bound = ir.bind(predicate, iceberg_schema_to_polars(schema))
    ice = to_iceberg(bound, {f.name: f.field_type for f in schema.fields})
    expr, exact = ice.expression, ice.exact
    try:
        iceberg_bind(schema, expr, case_sensitive=True)
    except Exception:
        expr, exact = AlwaysTrue(), False
    tasks = _plan(table, expr)
    if not exact or isinstance(expr, AlwaysTrue):
        return [FileTarget(t.file, False) for t in tasks]
    strict = _StrictMetricsEvaluator(schema, expr).eval
    specs = md.specs()
    residuals: dict[int, Any] = {}

    def full(df: DataFile) -> bool:
        if df.spec_id not in residuals:
            residuals[df.spec_id] = residual_evaluator_of(
                spec=specs[df.spec_id], expr=expr, case_sensitive=True, schema=schema
            )
        res = residuals[df.spec_id].residual_for(df.partition)
        return isinstance(res, AlwaysTrue) or bool(strict(df))

    return [FileTarget(t.file, full(t.file)) for t in tasks]


def _plan(table: Table, expr: BooleanExpression) -> list[FileScanTask]:
    tasks = list(table.scan(row_filter=expr).plan_files())
    with_deletes = [t.file.file_path for t in tasks if t.delete_files]
    if with_deletes:
        raise UnsupportedMergeOnReadError(
            f"table has delete files (e.g. {with_deletes[0]}); polaray is copy-on-write only"
        )
    return tasks


def partition_key(df: DataFile) -> tuple[int, tuple[object, ...]]:
    rec = df.partition
    return df.spec_id, tuple(rec[i] for i in range(len(rec)))


# =========================================================================== actions
def _resolve_target_refs(expr: ir.Expr) -> ir.Expr:
    """``col("target.x")`` → ``col("x")`` (target columns may be referenced either way)."""
    return expr.transform(
        lambda n: (
            ir.Column(n.name[7:])
            if isinstance(n, ir.Column) and n.name.startswith("target.")
            else n
        )
    )


def _mask(pred: ir.Expr | None) -> pl.Expr:
    return pl.lit(True) if pred is None else pred.to_polars().fill_null(False)


@dataclass(frozen=True, slots=True)
class DeleteRows:
    predicate: ir.Expr

    def apply(self, df: pl.DataFrame) -> tuple[pl.DataFrame, int, pl.DataFrame | None]:
        hit = df.select(_mask(self.predicate).alias("__hit")).to_series()
        return df.filter(~hit), int(hit.sum()), None


@dataclass(frozen=True, slots=True)
class UpdateRows:
    predicate: ir.Expr | None
    assignments: tuple[tuple[str, ir.Expr], ...]

    def apply(self, df: pl.DataFrame) -> tuple[pl.DataFrame, int, pl.DataFrame | None]:
        tagged = df.with_columns(_mask(self.predicate).alias("__hit"))
        changed = int(tagged.get_column("__hit").sum())
        if not changed:
            return df, 0, None
        updated = tagged.with_columns(
            [
                pl.when(pl.col("__hit")).then(e.to_polars()).otherwise(pl.col(c)).alias(c)
                for c, e in self.assignments
            ]
        ).drop("__hit")
        return updated, changed, None


@dataclass(frozen=True, slots=True)
class MergeRows:
    """Apply MERGE clauses to one target file against the (broadcast) source rows."""

    keys: tuple[str, ...]  # target key columns
    source_keys: tuple[str, ...]  # matching source columns
    source: pa.Table  # source rows, columns prefixed "source."
    update: tuple[tuple[str, ir.Expr], ...] | None = None
    update_condition: ir.Expr | None = None
    delete: bool = False
    delete_condition: ir.Expr | None = None

    def apply(self, df: pl.DataFrame) -> tuple[pl.DataFrame, int, pl.DataFrame | None]:
        src = pl.from_arrow(self.source)
        assert isinstance(src, pl.DataFrame)
        src = src.with_columns(pl.lit(True).alias("__src_hit"))
        joined = df.join(
            src,
            left_on=list(self.keys),
            right_on=[f"source.{k}" for k in self.source_keys],
            how="left",
            coalesce=False,
        )
        hit = pl.col("__src_hit").fill_null(False)
        matched = joined.filter(hit).select(list(self.keys)).unique()
        dele = hit & _mask(self.delete_condition) if self.delete else pl.lit(False)
        upd = (hit & _mask(self.update_condition) & ~dele) if self.update else pl.lit(False)
        tagged = joined.with_columns(dele.alias("__del"), upd.alias("__upd"))
        changed = int(tagged.select((pl.col("__del") | pl.col("__upd")).sum()).item())
        if not changed:
            return df, 0, matched
        out = tagged
        if self.update:
            out = out.with_columns(
                [
                    pl.when(pl.col("__upd")).then(e.to_polars()).otherwise(pl.col(c)).alias(c)
                    for c, e in self.update
                ]
            )
        out = out.filter(~pl.col("__del")).select(df.columns)
        return out, changed, matched


@dataclass(frozen=True, slots=True)
class Compact:
    def apply(self, df: pl.DataFrame) -> tuple[pl.DataFrame, int, pl.DataFrame | None]:
        return df, df.height, None


Action = DeleteRows | UpdateRows | MergeRows | Compact


# =========================================================================== jobs
@dataclass(frozen=True, slots=True)
class RewriteJob:
    files: tuple[DataFile, ...]
    read_ctx: ReadContext
    s3: S3Settings
    write: WriteSpec
    action: Action
    task_id: int


@dataclass(slots=True)
class RewriteResult:
    originals: tuple[DataFile, ...]
    new_files: list[DataFile] = field(default_factory=list)
    rows_in: int = 0
    rows_out: int = 0
    changed_rows: int = 0
    changed: bool = False
    matched_keys: pa.Table | None = None


def run_rewrite(job: RewriteJob) -> RewriteResult:
    """Task body: read the file(s), apply the action, write replacements if anything changed."""
    frames = []
    for f in job.files:
        sl = FileSlice(
            path=f.file_path,
            file_size=f.file_size_in_bytes,
            record_count=f.record_count,
            start=0,
            length=f.file_size_in_bytes,
        )
        df, _ = read_slice(job.read_ctx, sl, job.s3)
        frames.append(df)
    df = frames[0] if len(frames) == 1 else pl.concat(frames, how="vertical")
    new_df, changed, matched = job.action.apply(df)
    result = RewriteResult(
        originals=job.files,
        rows_in=df.height,
        rows_out=new_df.height,
        changed_rows=changed,
        matched_keys=matched.to_arrow() if matched is not None else None,
    )
    if changed == 0:
        result.rows_out = df.height
        return result
    result.changed = True
    result.new_files = write_frame(new_df, job.write, job.task_id)
    return result


def make_read_context(table: Table) -> ReadContext:
    """Read every column of the current schema, no predicate (rewrites keep all rows' data)."""
    schema = table.metadata.schema()
    names = tuple(f.name for f in schema.fields)
    return ReadContext(
        schema_json=schema.model_dump_json(),
        read_columns=names,
        output_columns=names,
        predicate=None,
        name_mapping_json=table.metadata.properties.get("schema.name-mapping.default"),
    )


def rewrite_jobs(
    table: Table,
    targets: Sequence[FileTarget] | Sequence[tuple[DataFile, ...]],
    action: Action,
    s3: S3Settings,
    write: WriteSpec,
) -> list[RewriteJob]:
    ctx = make_read_context(table)
    jobs = []
    for i, t in enumerate(targets):
        files = (t.data_file,) if isinstance(t, FileTarget) else tuple(t)
        jobs.append(RewriteJob(files, ctx, s3, write, action, i))
    return jobs
