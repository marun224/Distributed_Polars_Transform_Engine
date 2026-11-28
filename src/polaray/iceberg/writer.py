"""Worker-side Iceberg data-file writer.

A write task receives one partition of rows (Polars) plus a small :class:`WriteSpec` and:

1. aligns the rows to the table schema (casts; nulls for missing optional columns; errors for
   unknown columns or nulls in required columns);
2. splits rows by partition value with pyiceberg's own transforms (``pyiceberg-core``), so
   bucket/truncate/time partitions follow the Iceberg spec exactly;
3. sorts each partition by the table sort order (identity fields);
4. bin-packs rows into files of ~``target_file_size`` (uncompressed Arrow bytes), writes them
   through pyiceberg's Parquet writer (field ids, compression and column metrics per table
   properties) and returns :class:`~pyiceberg.manifest.DataFile` entries.

File names are deterministic per (write, task, file), so a retried task overwrites its own
partial output instead of leaving orphans. Only the driver commits.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import polars as pl
import pyarrow as pa
from pyiceberg.io import load_file_io
from pyiceberg.io.fileformat import FileFormatFactory
from pyiceberg.io.pyarrow import _determine_partitions, bin_pack_arrow_table, schema_to_pyarrow
from pyiceberg.manifest import DataFile, DataFileContent, FileFormat
from pyiceberg.partitioning import PartitionKey, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table.locations import load_location_provider
from pyiceberg.table.sorting import NullOrder, SortDirection, SortOrder
from pyiceberg.transforms import IdentityTransform
from pyiceberg.typedef import Record

from polaray.errors import PlanningError
from polaray.plan.types import iceberg_schema_to_polars

if TYPE_CHECKING:
    from pyiceberg.table import Table

DEFAULT_TARGET_FILE_SIZE = 512 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class WriteSpec:
    """Everything a write task needs (small, picklable; no catalog access on workers)."""

    location: str
    schema_json: str
    spec_json: str
    spec_id: int
    sort_order_json: str
    properties: dict[str, str]
    io_properties: dict[str, str]
    write_uuid: str
    target_file_size: int

    @classmethod
    def for_table(
        cls, table: Table, *, write_uuid: str, target_file_size: int | None = None
    ) -> WriteSpec:
        md = table.metadata
        io_props = dict(table.io.properties)
        io_props["py-io-impl"] = f"{type(table.io).__module__}.{type(table.io).__qualname__}"
        target = target_file_size or int(
            md.properties.get("write.target-file-size-bytes", DEFAULT_TARGET_FILE_SIZE)
        )
        return cls(
            location=md.location,
            schema_json=md.schema().model_dump_json(),
            spec_json=md.spec().model_dump_json(),
            spec_id=md.default_spec_id,
            sort_order_json=md.sort_order().model_dump_json(),
            properties=dict(md.properties),
            io_properties=io_props,
            write_uuid=write_uuid,
            target_file_size=target,
        )


@lru_cache(maxsize=32)
def _schema(js: str) -> Schema:
    return Schema.model_validate_json(js)


@lru_cache(maxsize=32)
def _spec(js: str) -> PartitionSpec:
    return PartitionSpec.model_validate_json(js)


@lru_cache(maxsize=32)
def _order(js: str) -> SortOrder:
    return SortOrder.model_validate_json(js)


def align_frame(df: pl.DataFrame, schema: Schema) -> pa.Table:
    """Rows → an Arrow table exactly matching the Iceberg schema (with field ids)."""
    target_pl = iceberg_schema_to_polars(schema)
    unknown = [c for c in df.columns if c not in target_pl]
    if unknown:
        raise PlanningError(f"columns not in the table schema: {unknown}")
    exprs = []
    for f in schema.fields:
        dtype = target_pl[f.name]
        if f.name in df.columns:
            exprs.append(pl.col(f.name).cast(dtype))
        elif f.required:
            raise PlanningError(f"required column {f.name!r} is missing")
        else:
            exprs.append(pl.lit(None, dtype).alias(f.name))
    aligned = df.select(exprs)
    for f in schema.fields:
        if f.required and aligned.get_column(f.name).null_count():
            raise PlanningError(f"required column {f.name!r} contains nulls")
    arrow = aligned.to_arrow(compat_level=pl.CompatLevel.oldest())
    return arrow.cast(schema_to_pyarrow(schema, include_field_ids=True))


def _sort_frame(df: pl.DataFrame, schema: Schema, order: SortOrder) -> pl.DataFrame:
    """Sort rows by the table sort order (identity fields). Partition filtering keeps row order,
    so every written file is sorted."""
    names: list[str] = []
    desc: list[bool] = []
    nulls_last: list[bool] = []
    for f in order.fields:
        if not isinstance(f.transform, IdentityTransform):
            return df  # non-identity sort transforms: leave input order
        name = schema.find_column_name(f.source_id)
        if name is None or name not in df.columns:
            return df
        names.append(name)
        desc.append(f.direction == SortDirection.DESC)
        nulls_last.append(f.null_order == NullOrder.NULLS_LAST)
    if not names:
        return df
    return df.sort(names, descending=desc, nulls_last=nulls_last, maintain_order=True)


def _partitions(
    spec: PartitionSpec, schema: Schema, table: pa.Table
) -> Iterable[tuple[PartitionKey | None, pa.Table]]:
    if not spec.fields:
        yield None, table
        return
    for part in _determine_partitions(spec, schema, table):
        yield part.partition_key, part.arrow_table_partition


def write_frame(df: pl.DataFrame, spec: WriteSpec, task_id: int) -> list[DataFile]:
    """Write one partition of rows as Iceberg data files; returns their manifest entries."""
    if df.height == 0:
        return []
    schema, pspec, order = (
        _schema(spec.schema_json),
        _spec(spec.spec_json),
        _order(spec.sort_order_json),
    )
    table = align_frame(_sort_frame(df, schema, order), schema)
    io = load_file_io(spec.io_properties, spec.location)
    provider = load_location_provider(spec.location, spec.properties)
    model = FileFormatFactory.get(FileFormat.PARQUET)

    files: list[DataFile] = []
    seq = 0
    for key, part in _partitions(pspec, schema, table):
        for batches in bin_pack_arrow_table(part, spec.target_file_size):
            name = f"{task_id:05d}-{seq:04d}-{spec.write_uuid}.parquet"
            seq += 1
            path = provider.new_data_location(data_file_name=name, partition_key=key)
            out = io.new_output(path)
            writer = model.create_writer(out, schema, spec.properties)
            with writer:
                writer.write(pa.Table.from_batches(batches, schema=part.schema))
            stats = writer.result()
            data_file = DataFile.from_args(
                content=DataFileContent.DATA,
                file_path=path,
                file_format=FileFormat.PARQUET,
                partition=key.partition if key is not None else Record(),
                file_size_in_bytes=len(out),
                sort_order_id=None,
                spec_id=spec.spec_id,
                equality_ids=None,
                key_metadata=None,
                **stats.to_serialized_dict(),
            )
            data_file.spec_id = spec.spec_id  # from_args does not set it (pyiceberg quirk)
            files.append(data_file)
    return files


def delete_files(io_properties: dict[str, str], location: str, paths: Iterable[str]) -> int:
    """Best-effort removal of written-but-uncommitted files. Returns how many were deleted."""
    io = load_file_io(io_properties, location)
    n = 0
    for p in paths:
        try:
            io.delete(p)
            n += 1
        except Exception:  # already gone / permissions: nothing more to do
            continue
    return n


__all__ = ["WriteSpec", "align_frame", "delete_files", "write_frame"]
