"""Worker-side Iceberg split reader.

For each file slice:
  1. open the Parquet footer (pyarrow, S3 or local);
  2. map Iceberg field ids → file columns (Parquet field ids, else the table's name mapping,
     else column names) — this is what makes renamed / reordered / added columns work;
  3. pick row groups whose start offset lies in the slice's byte range, then drop row groups
     whose statistics cannot satisfy the predicate;
  4. read only the needed columns of the surviving row groups;
  5. project to the requested Iceberg schema (casts for type promotion, nulls for columns the
     file predates) and convert to Polars zero-copy;
  6. apply the residual predicate in Polars (skipped when the partition already proves it).

Workers never talk to the catalog: everything needed is in :class:`ReadContext` + the split.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.io.pyarrow import _get_field_id, schema_to_pyarrow
from pyiceberg.schema import Schema
from pyiceberg.table.name_mapping import parse_mapping_from_json

from polaray.config import S3Settings
from polaray.iceberg.io import filesystem_for
from polaray.iceberg.pruning import file_column_index, select_row_groups
from polaray.iceberg.splits import FileSlice, ScanSplit
from polaray.plan import expressions as ir


@dataclass(frozen=True, slots=True)
class ReadContext:
    """Everything a worker needs to read splits of one scan (small and picklable)."""

    schema_json: str
    read_columns: tuple[str, ...]
    output_columns: tuple[str, ...]
    #: excluded from ``==`` (Expr equality builds expressions); compare with ``.equals``
    predicate: ir.Expr | None = field(default=None, compare=False)
    name_mapping_json: str | None = None


@dataclass(slots=True)
class ReadMetrics:
    slices: int = 0
    row_groups_in_range: int = 0
    row_groups_pruned: int = 0
    row_groups_read: int = 0
    rows_read: int = 0
    rows_output: int = 0
    bytes_read: int = 0
    open_seconds: float = 0.0
    read_seconds: float = 0.0
    filter_seconds: float = 0.0
    files: set[str] = field(default_factory=set)

    def merge(self, other: ReadMetrics) -> ReadMetrics:
        for name in (
            "slices",
            "row_groups_in_range",
            "row_groups_pruned",
            "row_groups_read",
            "rows_read",
            "rows_output",
            "bytes_read",
            "open_seconds",
            "read_seconds",
            "filter_seconds",
        ):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.files |= other.files
        return self

    def to_dict(self) -> dict[str, object]:
        return {
            "files": len(self.files),
            "slices": self.slices,
            "row_groups_in_range": self.row_groups_in_range,
            "row_groups_pruned": self.row_groups_pruned,
            "row_groups_read": self.row_groups_read,
            "rows_read": self.rows_read,
            "rows_output": self.rows_output,
            "bytes_read": self.bytes_read,
            "open_seconds": round(self.open_seconds, 4),
            "read_seconds": round(self.read_seconds, 4),
            "filter_seconds": round(self.filter_seconds, 4),
        }


# --------------------------------------------------------------------------- cached decoding
@lru_cache(maxsize=64)
def _schema(schema_json: str) -> Schema:
    return Schema.model_validate_json(schema_json)


@lru_cache(maxsize=256)
def _target(schema_json: str, read_columns: tuple[str, ...]) -> tuple[pa.Schema, tuple[int, ...]]:
    """Arrow target schema (Polars-compatible) + field ids of the read columns."""
    schema = _schema(schema_json)
    fields = [schema.find_field(name) for name in read_columns]
    arrow = schema_to_pyarrow(Schema(*fields), include_field_ids=False)
    return pa.schema([_polars_compatible(f) for f in arrow]), tuple(f.field_id for f in fields)


@lru_cache(maxsize=64)
def _name_mapping(mapping_json: str) -> dict[str, int]:
    """Top-level ``name → field id`` from a table's ``schema.name-mapping.default``."""
    out: dict[str, int] = {}
    for mf in parse_mapping_from_json(mapping_json):
        if mf.field_id is None:
            continue
        for name in mf.names:
            out[name] = mf.field_id
    return out


def _polars_compatible(f: pa.Field) -> pa.Field:
    t = f.type
    if isinstance(t, pa.ExtensionType):  # e.g. arrow.uuid → fixed_size_binary(16)
        return f.with_type(pa.large_binary())
    if pa.types.is_fixed_size_binary(t):
        return f.with_type(pa.large_binary())
    return f.with_metadata(None)


# --------------------------------------------------------------------------- reading
def _file_field_map(
    file_schema: pa.Schema, ctx: ReadContext, field_ids: tuple[int, ...]
) -> dict[int, str]:
    """Iceberg field id → top-level file column name."""
    by_id: dict[int, str] = {}
    for f in file_schema:
        fid = _get_field_id(f)
        if fid is not None:
            by_id[fid] = f.name
    if by_id:
        return by_id
    if ctx.name_mapping_json:
        mapping = _name_mapping(ctx.name_mapping_json)
        return {mapping[f.name]: f.name for f in file_schema if f.name in mapping}
    # No ids and no mapping: fall back to current names (files written outside Iceberg).
    schema = _schema(ctx.schema_json)
    out: dict[int, str] = {}
    for fid in field_ids:
        name = schema.find_column_name(fid)
        if name is not None and name in file_schema.names:
            out[fid] = name
    return out


def read_slice(ctx: ReadContext, sl: FileSlice, s3: S3Settings) -> tuple[pl.DataFrame, ReadMetrics]:
    """Read one file slice into a Polars frame with ``ctx.output_columns``."""
    m = ReadMetrics(slices=1, files={sl.path})
    # When the partition proves the predicate, skip the filter *and* the predicate-only columns.
    predicate = None if sl.residual_true else ctx.predicate
    columns = ctx.read_columns if predicate is not None else ctx.output_columns
    target, field_ids = _target(ctx.schema_json, columns)

    t0 = time.perf_counter()
    fs, path = filesystem_for(sl.path, s3)
    with fs.open_input_file(path) as f:
        pf = pq.ParquetFile(f, pre_buffer=True)
        md = pf.metadata
        id_to_file = _file_field_map(pf.schema_arrow, ctx, field_ids)
        name_to_file = {
            name: id_to_file[fid]
            for name, fid in zip(columns, field_ids, strict=True)
            if fid in id_to_file
        }
        m.open_seconds = time.perf_counter() - t0

        # Row-group selection: byte range, then statistics.
        pred_cols = sorted(predicate.columns()) if predicate is not None else []
        file_pred_cols = {name_to_file[c]: c for c in pred_cols if c in name_to_file}
        chunk_index = file_column_index(md, list(file_pred_cols))
        stats_index = {file_pred_cols[fname]: idx for fname, idx in chunk_index.items()}
        selected, in_range, pruned = select_row_groups(
            md,
            byte_range=None if sl.whole_file else (sl.start, sl.length),
            predicate=predicate,
            column_index=stats_index,
        )
        m.row_groups_in_range, m.row_groups_pruned, m.row_groups_read = (
            in_range,
            pruned,
            len(selected),
        )

        t1 = time.perf_counter()
        file_cols = list(dict.fromkeys(name_to_file.values()))
        if selected:
            table = pf.read_row_groups(selected, columns=file_cols, use_threads=True)
            m.bytes_read = _compressed_bytes(md, selected, set(file_cols))
        else:
            table = pa.Table.from_batches([], schema=pf.schema_arrow).select(file_cols)
        m.read_seconds = time.perf_counter() - t1

    projected = _project(table, target, columns, name_to_file)
    m.rows_read = projected.num_rows
    df = pl.from_arrow(projected, rechunk=False)
    assert isinstance(df, pl.DataFrame)

    t2 = time.perf_counter()
    if predicate is not None and df.height:
        df = df.filter(predicate.to_polars())
    if tuple(df.columns) != ctx.output_columns:
        df = df.select(ctx.output_columns)
    m.filter_seconds = time.perf_counter() - t2
    m.rows_output = df.height
    return df, m


def read_split(
    ctx: ReadContext, split: ScanSplit, s3: S3Settings
) -> tuple[pl.DataFrame, ReadMetrics]:
    """Read all slices of a split and concatenate them."""
    frames: list[pl.DataFrame] = []
    metrics = ReadMetrics()
    for sl in split.slices:
        df, m = read_slice(ctx, sl, s3)
        frames.append(df)
        metrics.merge(m)
    if not frames:
        return empty_frame(ctx), metrics
    return (frames[0] if len(frames) == 1 else pl.concat(frames, how="vertical")), metrics


def empty_frame(ctx: ReadContext) -> pl.DataFrame:
    target, _ = _target(ctx.schema_json, ctx.read_columns)
    df = pl.from_arrow(target.empty_table())
    assert isinstance(df, pl.DataFrame)
    return df.select(ctx.output_columns)


def _project(
    table: pa.Table,
    target: pa.Schema,
    read_columns: tuple[str, ...],
    name_to_file: dict[str, str],
) -> pa.Table:
    arrays: list[pa.ChunkedArray | pa.Array] = []
    for name, tf in zip(read_columns, target, strict=True):
        fname = name_to_file.get(name)
        if fname is None:
            arrays.append(pa.nulls(table.num_rows, tf.type))  # column added after this file
            continue
        arr = table.column(fname)
        if arr.type != tf.type:
            try:
                arr = arr.cast(tf.type)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as e:
                raise TypeError(
                    f"cannot read column {name!r}: file type {arr.type} → table type {tf.type}: {e}"
                ) from e
        arrays.append(arr)
    return pa.Table.from_arrays(arrays, schema=target)


def _compressed_bytes(md: pq.FileMetaData, row_groups: list[int], top_level: set[str]) -> int:
    total = 0
    for rg_idx in row_groups:
        rg = md.row_group(rg_idx)
        for i in range(rg.num_columns):
            c = rg.column(i)
            if c.path_in_schema.split(".", 1)[0] in top_level:
                total += c.total_compressed_size
    return total
