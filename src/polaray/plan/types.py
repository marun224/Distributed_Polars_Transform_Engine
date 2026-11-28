"""Type mapping between Apache Iceberg, Apache Arrow and Polars.

Polars dtypes are the engine's canonical type system (expression typing, schemas shown to users).
Iceberg ↔ Arrow conversion is delegated to pyiceberg (``schema_to_pyarrow``) so on-disk layout
matches the reference implementation; Iceberg ↔ Polars is defined here explicitly.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import count
from typing import Any

import polars as pl
import pyarrow as pa
from pyiceberg.io.pyarrow import schema_to_pyarrow
from pyiceberg.schema import Schema
from pyiceberg.types import (
    BinaryType,
    BooleanType,
    DateType,
    DecimalType,
    DoubleType,
    FixedType,
    FloatType,
    IcebergType,
    IntegerType,
    ListType,
    LongType,
    MapType,
    NestedField,
    PrimitiveType,
    StringType,
    StructType,
    TimestampNanoType,
    TimestampType,
    TimestamptzNanoType,
    TimestamptzType,
    TimeType,
    UUIDType,
)


class UnsupportedTypeError(TypeError):
    """Raised when a type has no mapping in the requested direction."""


# --------------------------------------------------------------------------- Iceberg -> Polars
def iceberg_to_polars(t: IcebergType) -> pl.DataType:
    """Map an Iceberg type to the Polars dtype the engine uses for it."""
    match t:
        case BooleanType():
            return pl.Boolean()
        case IntegerType():
            return pl.Int32()
        case LongType():
            return pl.Int64()
        case FloatType():
            return pl.Float32()
        case DoubleType():
            return pl.Float64()
        case DecimalType():
            return pl.Decimal(precision=t.precision, scale=t.scale)
        case DateType():
            return pl.Date()
        case TimeType():
            return pl.Time()
        case TimestampType():
            return pl.Datetime("us")
        case TimestamptzType():
            return pl.Datetime("us", "UTC")
        case TimestampNanoType():
            return pl.Datetime("ns")
        case TimestamptzNanoType():
            return pl.Datetime("ns", "UTC")
        case StringType():
            return pl.String()
        case UUIDType() | FixedType() | BinaryType():
            return pl.Binary()
        case StructType():
            return pl.Struct([pl.Field(f.name, iceberg_to_polars(f.field_type)) for f in t.fields])
        case ListType():
            return pl.List(iceberg_to_polars(t.element_type))
        case MapType():
            return pl.List(
                pl.Struct(
                    [
                        pl.Field("key", iceberg_to_polars(t.key_type)),
                        pl.Field("value", iceberg_to_polars(t.value_type)),
                    ]
                )
            )
    raise UnsupportedTypeError(f"Iceberg type {t} is not supported by polaray")


def iceberg_schema_to_polars(schema: Schema) -> pl.Schema:
    """Polars schema for an Iceberg schema (top-level column order preserved)."""
    return pl.Schema({f.name: iceberg_to_polars(f.field_type) for f in schema.fields})


def iceberg_schema_to_arrow(schema: Schema, *, include_field_ids: bool = False) -> pa.Schema:
    """Arrow schema for an Iceberg schema, exactly as pyiceberg lays it out."""
    return schema_to_pyarrow(schema, include_field_ids=include_field_ids)


# --------------------------------------------------------------------------- Polars -> Iceberg
def polars_to_iceberg(
    dtype: pl.DataType,
    next_id: Callable[[], int],
    *,
    nanosecond_timestamps: bool = False,
) -> IcebergType:
    """Map a Polars dtype to an Iceberg type, assigning nested field ids via ``next_id``.

    Iceberg (v2) has no 8/16-bit or unsigned integers, so they are widened. Nanosecond datetimes
    map to microsecond timestamps unless ``nanosecond_timestamps`` (format v3) is requested.
    """
    match dtype:
        case pl.Boolean():
            return BooleanType()
        case pl.Int8() | pl.Int16() | pl.Int32() | pl.UInt8() | pl.UInt16():
            return IntegerType()
        case pl.Int64() | pl.UInt32():
            return LongType()
        case pl.Float32():
            return FloatType()
        case pl.Float64():
            return DoubleType()
        case pl.Decimal():
            precision = dtype.precision if dtype.precision is not None else 38
            return DecimalType(precision, dtype.scale)
        case pl.Date():
            return DateType()
        case pl.Time():
            return TimeType()
        case pl.Datetime():
            tz = dtype.time_zone is not None
            if dtype.time_unit == "ns" and nanosecond_timestamps:
                return TimestamptzNanoType() if tz else TimestampNanoType()
            return TimestamptzType() if tz else TimestampType()
        case pl.String() | pl.Categorical() | pl.Enum():
            return StringType()
        case pl.Binary():
            return BinaryType()
        case pl.List() | pl.Array():
            inner = _instance(dtype.inner)
            element_id = next_id()
            return ListType(
                element_id,
                polars_to_iceberg(inner, next_id, nanosecond_timestamps=nanosecond_timestamps),
                element_required=False,
            )
        case pl.Struct():
            fields = []
            for f in dtype.fields:
                fid = next_id()
                fields.append(
                    NestedField(
                        fid,
                        f.name,
                        polars_to_iceberg(
                            _instance(f.dtype), next_id, nanosecond_timestamps=nanosecond_timestamps
                        ),
                        required=False,
                    )
                )
            return StructType(*fields)
    raise UnsupportedTypeError(f"Polars dtype {dtype} has no Iceberg equivalent")


def polars_schema_to_iceberg(
    schema: pl.Schema | dict[str, pl.DataType],
    *,
    required: set[str] | None = None,
    nanosecond_timestamps: bool = False,
) -> Schema:
    """Build an Iceberg schema (fresh field ids) from a Polars schema.

    Top-level columns get ids ``1..n`` first, then nested ids are assigned depth-first — the same
    layout Spark/Java produce for new tables.
    """
    items = list(schema.items())
    nested_ids = count(len(items) + 1)
    fields = [
        NestedField(
            idx,
            name,
            polars_to_iceberg(
                dtype, lambda: next(nested_ids), nanosecond_timestamps=nanosecond_timestamps
            ),
            required=name in (required or set()),
        )
        for idx, (name, dtype) in enumerate(items, start=1)
    ]
    return Schema(*fields)


def is_primitive(t: IcebergType) -> bool:
    return isinstance(t, PrimitiveType)


def _instance(dtype: Any) -> pl.DataType:
    if dtype is None:
        raise UnsupportedTypeError("nested dtype without inner type")
    return dtype() if isinstance(dtype, type) else dtype
