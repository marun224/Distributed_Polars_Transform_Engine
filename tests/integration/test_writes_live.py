"""Phase 5 exit criteria on the live REST catalog + MinIO (namespace ``polaray_test``).

Writes go to a fresh table per run (dropped with purge at the end); ``nyc.yellow_tripdata`` is
only read.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Iterator

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig

pytestmark = pytest.mark.integration

NS = "polaray_test"


@pytest.fixture(scope="module")
def s(live_config: PolarayConfig) -> pr.Session:
    session = pr.Session(live_config, configure_logs=False)
    session.create_namespace(NS)
    return session


@pytest.fixture(scope="module")
def ident(s: pr.Session) -> Iterator[str]:
    name = f"{NS}.trips_{uuid.uuid4().hex[:8]}"
    yield name
    if s.table_exists(name):
        s.drop_table(name, purge=True)


@pytest.fixture(scope="module")
def day(s: pr.Session) -> pl.DataFrame:
    return (
        s.table("nyc.yellow_tripdata")
        .filter(col("tpep_pickup_datetime").is_between("2024-03-05", "2024-03-05 23:59:59"))
        .select(
            "VendorID", "tpep_pickup_datetime", "PULocationID", "DOLocationID", "trip_distance",
            "fare_amount", "total_amount",
        )
        .with_columns(trip_id=pr.row_number().over("VendorID", order_by="tpep_pickup_datetime"))
        .with_columns(trip_id=col("trip_id") + col("VendorID") * 10_000_000)
        .collect()
    )  # fmt: skip


def test_live_write_lifecycle(s: pr.Session, ident: str, day: pl.DataFrame) -> None:
    # CTAS with hidden partitioning, then read back
    r = s.from_polars(day).write_iceberg(
        ident, partition_by=[pr.hour("tpep_pickup_datetime"), pr.bucket(4, "PULocationID")]
    )
    assert r.committed and r.records_added == day.height
    t = s.iceberg_table(ident)
    first = t.current_snapshot_id
    got = s.table(ident).collect().sort("trip_id")
    assert_frame_equal(got, day.sort("trip_id"))

    # copy-on-write delete with partition pruning on the hidden hour partition
    r = t.delete(col("tpep_pickup_datetime") < "2024-03-05 06:00:00")
    assert r.files_rewritten == 0 and r.rows_changed > 0  # whole hours dropped without reading
    expected = day.filter(pl.col("tpep_pickup_datetime") >= dt.datetime(2024, 3, 5, 6))
    assert s.table(ident).count() == expected.height

    # update + merge
    t.update({"fare_amount": col("fare_amount") * 2}, where=col("PULocationID") == 132)
    expected = expected.with_columns(
        pl.when(pl.col("PULocationID") == 132)
        .then(pl.col("fare_amount") * 2)
        .otherwise(pl.col("fare_amount"))
        .alias("fare_amount")
    )
    changes = (
        expected.head(3)
        .with_columns(pl.col("total_amount") * 0 - 1)
        .vstack(expected.head(1).with_columns(pl.lit(999_999_999, pl.Int64).alias("trip_id")))
    )
    r = (
        t.merge(changes, on="trip_id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute()
    )
    assert r.rows_changed == 3 and r.rows_inserted == 1
    got = s.table(ident).collect()
    assert got.height == expected.height + 1
    assert got.filter(pl.col("total_amount") == -1).height == 3

    # time travel to the CTAS snapshot, tag, compaction, expiry, orphan dry run
    assert first is not None
    assert s.table(ident, snapshot_id=first).count() == day.height
    t.create_tag("after-merge")
    t.compact(target_file_size=256 * 1024 * 1024)
    assert s.table(ident).count() == expected.height + 1
    t.expire_snapshots(retain_last=2)
    assert s.table(ident, ref="after-merge").count() == expected.height + 1
    report = t.remove_orphan_files(older_than=dt.timedelta(days=3), dry_run=True)
    assert report.scanned > 0 and report.orphans == []  # all files are young
