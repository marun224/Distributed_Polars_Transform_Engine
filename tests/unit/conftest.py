"""Hermetic Iceberg fixtures: a SQLite-backed catalog with a local file warehouse."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pyarrow as pa
import pytest
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table import Table
from pyiceberg.transforms import DayTransform, IdentityTransform
from pyiceberg.types import (
    DoubleType,
    IntegerType,
    LongType,
    NestedField,
    StringType,
    TimestampType,
)

from polaray.config import PolarayConfig

BASE_TS = dt.datetime(2024, 1, 1)
CATS = ("A", "B", "C", "D")

SCHEMA = Schema(
    NestedField(1, "id", LongType(), required=False),
    NestedField(2, "cat", StringType(), required=False),
    NestedField(3, "ts", TimestampType(), required=False),
    NestedField(4, "amount", DoubleType(), required=False),
    NestedField(5, "qty", IntegerType(), required=False),
    NestedField(6, "name", StringType(), required=False),
)
SPEC = PartitionSpec(
    PartitionField(source_id=3, field_id=1000, transform=DayTransform(), name="ts_day"),
    PartitionField(source_id=2, field_id=1001, transform=IdentityTransform(), name="cat"),
)
ARROW_SCHEMA = pa.schema(
    [
        pa.field("id", pa.int64()),
        pa.field("cat", pa.string()),
        pa.field("ts", pa.timestamp("us")),
        pa.field("amount", pa.float64()),
        pa.field("qty", pa.int32()),
        pa.field("name", pa.string()),
    ]
)


def make_rows(start: int, n: int) -> pa.Table:
    """``n`` rows with ids ``start..start+n``; ts advances 7 min per id (≈ 205 rows/day)."""
    ids = list(range(start, start + n))
    return pa.table(
        {
            "id": ids,
            "cat": [CATS[i % 4] for i in ids],
            "ts": [BASE_TS + dt.timedelta(minutes=7 * i) for i in ids],
            "amount": [None if i % 50 == 0 else i / 10 for i in ids],
            "qty": [i % 7 for i in ids],
            "name": [f"n{i:05d}" for i in ids],
        },
        schema=ARROW_SCHEMA,
    )


def to_polars(t: pa.Table) -> pl.DataFrame:
    df = pl.from_arrow(t)
    assert isinstance(df, pl.DataFrame)
    return df


@pytest.fixture
def local_catalog(tmp_path: Path) -> SqlCatalog:
    warehouse = tmp_path / "warehouse"
    warehouse.mkdir()
    catalog = SqlCatalog(
        "local",
        uri=f"sqlite:///{(tmp_path / 'catalog.db').as_posix()}",
        warehouse=warehouse.as_uri(),
        # PyArrowFileIO mangles Windows file URIs ("/C:/..."); fsspec handles them.
        **{"py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"},
    )
    catalog.create_namespace("t")
    return catalog


@pytest.fixture
def make_table(local_catalog: SqlCatalog) -> Callable[..., Table]:
    def _make(name: str = "events", *, row_group_limit: int = 10, batches: int = 1) -> Table:
        table = local_catalog.create_table(
            f"t.{name}",
            schema=SCHEMA,
            partition_spec=SPEC,
            properties={"write.parquet.row-group-limit": str(row_group_limit)},
        )
        for b in range(batches):
            table.append(make_rows(b * 1000, 1000))
        return table

    return _make


@pytest.fixture
def local_config() -> PolarayConfig:
    """Config with no S3 settings (local warehouse only)."""
    return PolarayConfig()
