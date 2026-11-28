"""DDL: partition specs, sort orders and table creation from Polars schemas.

Partition fields are written with small builder functions mirroring Iceberg transforms::

    partition_by=["vendor", pr.day("pickup_ts"), pr.bucket(16, "zone_id")]
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import polars as pl
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table.sorting import NullOrder, SortDirection, SortField, SortOrder
from pyiceberg.transforms import (
    BucketTransform,
    DayTransform,
    HourTransform,
    IdentityTransform,
    MonthTransform,
    Transform,
    TruncateTransform,
    YearTransform,
)

from polaray.errors import PlanningError
from polaray.plan import expressions as ir
from polaray.plan.types import polars_schema_to_iceberg

if TYPE_CHECKING:
    from pyiceberg.catalog import Catalog
    from pyiceberg.table import Table

TransformName = Literal["identity", "bucket", "truncate", "year", "month", "day", "hour"]

DEFAULT_TABLE_PROPERTIES = {
    "format-version": "2",
    "write.parquet.compression-codec": "zstd",
}


@dataclass(frozen=True, slots=True)
class PartitionTransform:
    source: str
    transform: TransformName = "identity"
    param: int | None = None
    name: str | None = None

    def iceberg_transform(self) -> Transform:  # type: ignore[type-arg]
        match self.transform:
            case "identity":
                return IdentityTransform()
            case "bucket":
                assert self.param is not None
                return BucketTransform(self.param)
            case "truncate":
                assert self.param is not None
                return TruncateTransform(self.param)
            case "year":
                return YearTransform()
            case "month":
                return MonthTransform()
            case "day":
                return DayTransform()
            case "hour":
                return HourTransform()

    def field_name(self) -> str:
        if self.name:
            return self.name
        if self.transform == "identity":
            return self.source
        suffix = f"_{self.param}" if self.param is not None else ""
        return f"{self.source}_{self.transform}{suffix}"


# ------------------------------------------------------------------ public builders
def identity(column: str) -> PartitionTransform:
    return PartitionTransform(column)


def bucket(n: int, column: str) -> PartitionTransform:
    if n <= 0:
        raise ValueError("bucket count must be positive")
    return PartitionTransform(column, "bucket", n)


def truncate(width: int, column: str) -> PartitionTransform:
    if width <= 0:
        raise ValueError("truncate width must be positive")
    return PartitionTransform(column, "truncate", width)


def year(column: str) -> PartitionTransform:
    return PartitionTransform(column, "year")


def month(column: str) -> PartitionTransform:
    return PartitionTransform(column, "month")


def day(column: str) -> PartitionTransform:
    return PartitionTransform(column, "day")


def hour(column: str) -> PartitionTransform:
    return PartitionTransform(column, "hour")


PartitionArg = str | PartitionTransform
SortArg = str | tuple[str, Literal["asc", "desc"]]


# ------------------------------------------------------------------ spec builders
def build_partition_spec(schema: Schema, fields: Sequence[PartitionArg] | None) -> PartitionSpec:
    if not fields:
        return PartitionSpec()
    out = []
    for i, f in enumerate(fields):
        pt = PartitionTransform(f) if isinstance(f, str) else f
        try:
            source = schema.find_field(pt.source)
        except ValueError:
            raise ir.ColumnNotFoundError(pt.source, [x.name for x in schema.fields]) from None
        transform = pt.iceberg_transform()
        if not transform.can_transform(source.field_type):
            raise PlanningError(
                f"cannot partition by {pt.transform}({pt.source}): type {source.field_type}"
            )
        out.append(
            PartitionField(
                source_id=source.field_id,
                field_id=1000 + i,
                transform=transform,
                name=pt.field_name(),
            )
        )
    return PartitionSpec(*out)


def build_sort_order(schema: Schema, sort_by: Sequence[SortArg] | None) -> SortOrder:
    if not sort_by:
        return SortOrder()
    fields = []
    for s in sort_by:
        name, direction = (s, "asc") if isinstance(s, str) else s
        try:
            field = schema.find_field(name)
        except ValueError:
            raise ir.ColumnNotFoundError(name, [x.name for x in schema.fields]) from None
        desc = direction == "desc"
        fields.append(
            SortField(
                source_id=field.field_id,
                transform=IdentityTransform(),
                direction=SortDirection.DESC if desc else SortDirection.ASC,
                null_order=NullOrder.NULLS_LAST if desc else NullOrder.NULLS_FIRST,
            )
        )
    return SortOrder(*fields)


def create_table(
    catalog: Catalog,
    identifier: str,
    schema: pl.Schema,
    *,
    partition_by: Sequence[PartitionArg] | None = None,
    sort_by: Sequence[SortArg] | None = None,
    properties: dict[str, str] | None = None,
    required: set[str] | None = None,
    location: str | None = None,
) -> Table:
    """Create an Iceberg (v2) table whose schema is derived from a Polars schema."""
    ice_schema = polars_schema_to_iceberg(schema, required=required)
    spec = build_partition_spec(ice_schema, partition_by)
    order = build_sort_order(ice_schema, sort_by)
    props = {**DEFAULT_TABLE_PROPERTIES, **(properties or {})}
    return catalog.create_table(
        identifier,
        schema=ice_schema,
        partition_spec=spec,
        sort_order=order,
        properties=props,
        location=location,
    )


def distribution_keys(schema: Schema, spec: PartitionSpec) -> tuple[ir.Expr, ...]:
    """Row-wise expressions grouping rows by partition, used to hash-distribute writes.

    Rows with equal keys always land in the same partition value, so each write task produces
    few files. Time transforms map exactly; bucket/truncate fall back to the source column
    (same values → same task; one bucket may span tasks).
    """
    exact: list[ir.Expr] = []  # same key ⇔ same partition value
    approx: list[ir.Expr] = []  # bucket/truncate: raw source column (finer than the partition)
    for f in spec.fields:
        name = schema.find_column_name(f.source_id)
        if name is None:
            continue
        c = ir.col(name)
        t = f.transform
        if isinstance(t, YearTransform):
            exact.append(c.dt.year())
        elif isinstance(t, MonthTransform):
            exact.append(c.dt.year() * 100 + c.dt.month())
        elif isinstance(t, DayTransform):
            exact.append(c.dt.date())
        elif isinstance(t, HourTransform):
            exact.append(c.dt.truncate("1h"))
        elif isinstance(t, IdentityTransform):
            exact.append(c)
        else:
            approx.append(c)
    # Distributing by a raw bucket/truncate source column would split each partition across
    # tasks (more, smaller files); use only exact keys when there are any.
    keys = exact or approx
    return tuple(k.alias(f"__dist{i}") for i, k in enumerate(keys))
