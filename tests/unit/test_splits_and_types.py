from __future__ import annotations

import datetime as dt
import itertools

import polars as pl
import pytest
from pyiceberg.schema import Schema
from pyiceberg.types import (
    BinaryType,
    BooleanType,
    DateType,
    DecimalType,
    DoubleType,
    FixedType,
    FloatType,
    IntegerType,
    ListType,
    LongType,
    MapType,
    NestedField,
    StringType,
    StructType,
    TimestampType,
    TimestamptzType,
    TimeType,
    UUIDType,
)

from polaray.iceberg.snapshots import to_epoch_millis
from polaray.iceberg.splits import (
    FileSlice,
    effective_split_target,
    pack_slices,
    slice_ranges,
)
from polaray.plan.types import (
    UnsupportedTypeError,
    iceberg_schema_to_arrow,
    iceberg_schema_to_polars,
    iceberg_to_polars,
    polars_schema_to_iceberg,
)

MiB = 1 << 20


# --------------------------------------------------------------------------- splits
def test_slice_ranges_small_file_untouched() -> None:
    assert slice_ranges(10 * MiB, [4, 5 * MiB], 128 * MiB) == [(0, 10 * MiB)]
    assert slice_ranges(500 * MiB, None, 128 * MiB) == [(0, 500 * MiB)]


def test_slice_ranges_cut_at_row_groups_contiguous() -> None:
    offsets = [4, 100 * MiB, 200 * MiB, 300 * MiB, 400 * MiB]
    ranges = slice_ranges(500 * MiB, offsets, 128 * MiB)
    assert ranges == [(0, 200 * MiB), (200 * MiB, 200 * MiB), (400 * MiB, 100 * MiB)]
    # contiguous and complete
    assert ranges[0][0] == 0
    assert all(a[0] + a[1] == b[0] for a, b in itertools.pairwise(ranges))
    assert sum(length for _, length in ranges) == 500 * MiB


def test_slice_ranges_merges_tiny_tail() -> None:
    offsets = [4, 130 * MiB, 260 * MiB]
    ranges = slice_ranges(270 * MiB, offsets, 128 * MiB)
    assert ranges == [(0, 130 * MiB), (130 * MiB, 140 * MiB)]


def _slice(name: str, size: int) -> FileSlice:
    return FileSlice(path=name, file_size=size, record_count=size // 10, start=0, length=size)


def test_pack_slices_first_fit_decreasing() -> None:
    slices = [_slice(f"f{i}", s) for i, s in enumerate([90, 60, 40, 30, 10, 5])]
    splits = pack_slices(slices, target_split_bytes=100, open_file_cost=8)
    loads = [sum(max(s.length, 8) for s in sp.slices) for sp in splits]
    assert all(load <= 100 for load in loads)
    assert sorted(s.path for sp in splits for s in sp.slices) == sorted(s.path for s in slices)
    assert len(splits) == 3  # 90+8 | 60+40 | 30+... ; open cost keeps tiny files from overpacking
    assert [sp.split_id for sp in splits] == [0, 1, 2]


def test_effective_split_target() -> None:
    assert effective_split_target(1000 * MiB, 128 * MiB, 4 * MiB, None) == 128 * MiB
    assert effective_split_target(100 * MiB, 128 * MiB, 4 * MiB, 10) == 10 * MiB
    assert effective_split_target(1 * MiB, 128 * MiB, 4 * MiB, 10) == 4 * MiB


def test_estimated_records() -> None:
    s = FileSlice(path="p", file_size=1000, record_count=500, start=0, length=1000)
    assert s.whole_file and s.estimated_records == 500
    half = FileSlice(path="p", file_size=1000, record_count=500, start=500, length=500)
    assert not half.whole_file and half.estimated_records == 250


def test_epoch_millis() -> None:
    assert to_epoch_millis(0) == 0
    assert to_epoch_millis("1970-01-01T00:00:01") == 1000
    assert to_epoch_millis(dt.date(1970, 1, 2)) == 86_400_000
    assert (
        to_epoch_millis(dt.datetime(1970, 1, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=1)))) == 0
    )
    with pytest.raises(TypeError):
        to_epoch_millis(True)


# --------------------------------------------------------------------------- types
@pytest.mark.parametrize(
    ("ice", "pol"),
    [
        (BooleanType(), pl.Boolean()),
        (IntegerType(), pl.Int32()),
        (LongType(), pl.Int64()),
        (FloatType(), pl.Float32()),
        (DoubleType(), pl.Float64()),
        (DecimalType(12, 3), pl.Decimal(12, 3)),
        (DateType(), pl.Date()),
        (TimeType(), pl.Time()),
        (TimestampType(), pl.Datetime("us")),
        (TimestamptzType(), pl.Datetime("us", "UTC")),
        (StringType(), pl.String()),
        (BinaryType(), pl.Binary()),
        (FixedType(16), pl.Binary()),
        (UUIDType(), pl.Binary()),
    ],
)
def test_iceberg_to_polars_primitives(ice, pol) -> None:  # type: ignore[no-untyped-def]
    assert iceberg_to_polars(ice) == pol


def test_nested_types() -> None:
    st = StructType(NestedField(10, "x", LongType()), NestedField(11, "y", StringType()))
    assert iceberg_to_polars(st) == pl.Struct({"x": pl.Int64, "y": pl.String})
    assert iceberg_to_polars(ListType(12, DoubleType())) == pl.List(pl.Float64)
    m = MapType(13, StringType(), 14, LongType())
    assert iceberg_to_polars(m) == pl.List(pl.Struct({"key": pl.String, "value": pl.Int64}))


def test_polars_schema_round_trip() -> None:
    src = pl.Schema(
        {
            "a": pl.Int64(),
            "b": pl.Int16(),
            "c": pl.String(),
            "ts": pl.Datetime("ns", "UTC"),
            "dec": pl.Decimal(10, 2),
            "tags": pl.List(pl.String()),
            "pt": pl.Struct({"x": pl.Float64, "y": pl.Float64}),
        }
    )
    schema = polars_schema_to_iceberg(src, required={"a"})
    assert [f.field_id for f in schema.fields] == [1, 2, 3, 4, 5, 6, 7]
    assert schema.find_field("a").required and not schema.find_field("c").required
    assert len(schema.field_ids) == len(set(schema.field_ids))  # nested ids unique
    back = iceberg_schema_to_polars(schema)
    assert back["b"] == pl.Int32()  # widened
    assert back["ts"] == pl.Datetime("us", "UTC")  # v2: microseconds
    assert back["tags"] == pl.List(pl.String())
    assert back["pt"] == src["pt"]
    arrow = iceberg_schema_to_arrow(schema)
    assert arrow.names == list(src.names())


def test_unsupported_types() -> None:
    with pytest.raises(UnsupportedTypeError):
        polars_schema_to_iceberg({"d": pl.Duration()})
    with pytest.raises(UnsupportedTypeError):
        polars_schema_to_iceberg({"u": pl.UInt64()})


def test_schema_helper_preserves_order() -> None:
    schema = Schema(NestedField(2, "b", LongType()), NestedField(1, "a", StringType()))
    assert iceberg_schema_to_polars(schema).names() == ["b", "a"]
