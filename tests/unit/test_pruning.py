"""Row-group statistics pruning against real Parquet footers."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from polaray.iceberg.pruning import (
    ColumnStats,
    file_column_index,
    might_match,
    row_group_start,
    select_row_groups,
)
from polaray.plan.expressions import col


@pytest.fixture
def parquet_md(tmp_path: Path) -> pq.FileMetaData:
    """100 rows in 10 row groups: id 0..99, s = 'k{id:03d}', x all-null in row group 3."""
    n = 100
    table = pa.table(
        {
            "id": list(range(n)),
            "s": [f"k{i:03d}" for i in range(n)],
            "x": [None if 30 <= i < 40 else i for i in range(n)],
            "f": [i / 2 for i in range(n)],
            "ts": [dt.datetime(2024, 1, 1) + dt.timedelta(hours=i) for i in range(n)],
        }
    )
    path = tmp_path / "data.parquet"
    pq.write_table(table, path, row_group_size=10)
    return pq.ParquetFile(path).metadata


def selected(md: pq.FileMetaData, expr) -> list[int]:  # type: ignore[no-untyped-def]
    idx = file_column_index(md, sorted(expr.columns()))
    rgs, _, _ = select_row_groups(md, byte_range=None, predicate=expr, column_index=idx)
    return rgs


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (col("id") == 42, [4]),
        (col("id") < 15, [0, 1]),
        (col("id") <= 10, [0, 1]),
        (col("id") > 89, [9]),
        (col("id") >= 90, [9]),
        (col("id") != 5, list(range(10))),  # min==max never true here
        (col("id").is_in([5, 95]), [0, 9]),
        (col("id").is_in([1000]), []),
        ((col("id") < 10) | (col("id") > 89), [0, 9]),
        ((col("id") > 20) & (col("id") < 35), [2, 3]),
        (col("s").str.starts_with("k05"), [5]),
        (col("s") == "k071", [7]),
        (col("x").is_null(), [3]),
        (~col("x").is_null(), [0, 1, 2, 4, 5, 6, 7, 8, 9]),
        (col("x").is_not_null(), [0, 1, 2, 4, 5, 6, 7, 8, 9]),
        (col("x") > 0, [0, 1, 2, 4, 5, 6, 7, 8, 9]),  # all-null group never compares
        (col("ts") >= dt.datetime(2024, 1, 4, 10), [8, 9]),  # hour 82+
        (col("id") * 2 == 4, list(range(10))),  # unknown expression → keep all
        (col("missing") == 1, list(range(10))),  # no stats → keep all
    ],
)
def test_select_row_groups(parquet_md: pq.FileMetaData, expr, expected) -> None:  # type: ignore[no-untyped-def]
    assert selected(parquet_md, expr) == expected


def test_float_columns_conservative_for_gt(parquet_md: pq.FileMetaData) -> None:
    # Polars orders NaN above all numbers, and Parquet stats ignore NaN → never prune > on floats
    assert selected(parquet_md, col("f") > 1000.0) == list(range(10))
    assert selected(parquet_md, col("f") < 1.0) == [0]  # < is still safe


def test_byte_range_assignment_covers_each_row_group_once(parquet_md: pq.FileMetaData) -> None:
    starts = [row_group_start(parquet_md.row_group(i)) for i in range(parquet_md.num_row_groups)]
    assert starts == sorted(starts)
    size = parquet_md.serialized_size + starts[-1] + 10_000
    mid = starts[5]
    a, _, _ = select_row_groups(parquet_md, byte_range=(0, mid), predicate=None, column_index={})
    b, _, _ = select_row_groups(
        parquet_md, byte_range=(mid, size - mid), predicate=None, column_index={}
    )
    assert a == [0, 1, 2, 3, 4] and b == [5, 6, 7, 8, 9]


def test_might_match_type_mismatch_is_conservative() -> None:
    st = ColumnStats(min=1, max=5, null_count=0, num_rows=10, has_min_max=True)
    assert might_match(col("a") == "text", lambda _n: st) is True
    tz = ColumnStats(
        min=dt.datetime(2024, 1, 1, tzinfo=dt.UTC),
        max=dt.datetime(2024, 1, 2, tzinfo=dt.UTC),
        null_count=0,
        num_rows=10,
        has_min_max=True,
    )
    assert might_match(col("t") > dt.datetime(2024, 1, 3), lambda _n: tz) is False
    assert might_match(col("t") == dt.date(2024, 1, 1), lambda _n: tz) is True
