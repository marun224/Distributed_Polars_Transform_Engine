"""Phase 5 demo: Iceberg writes, copy-on-write DML and snapshot management on MinIO.

Creates ``polaray_test.demo_trips`` from one day of nyc.yellow_tripdata (the source table is
only read), runs DML + maintenance, and drops the demo table at the end (``--keep`` to keep it).

Usage (inside the project venv):
    uv run python scripts/phase5_demo.py [--engine ray|local] [--keep]
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys

import polars as pl

import polaray as pr
from polaray import col

TABLE = "polaray_test.demo_trips"


def show(title: str, result: object = None) -> None:
    print(f"\n▶ {title}")
    if result is not None:
        print(f"  {result}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="ray", choices=["ray", "local"])
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    s = pr.Session.from_config(
        execution={"engine": args.engine},
        ray={"num_cpus": 4, "object_store_memory_bytes": 400 * 1024 * 1024},
        observability={"log_level": "WARNING"},
    )
    with s:
        s.create_namespace("polaray_test")
        if s.table_exists(TABLE):
            s.drop_table(TABLE, purge=True)
        day = (
            s.table("nyc.yellow_tripdata")
            .filter(col("tpep_pickup_datetime").is_between("2024-03-05", "2024-03-05 23:59:59"))
            .select(
                "VendorID", "tpep_pickup_datetime", "PULocationID", "fare_amount", "total_amount"
            )
            .with_columns(
                trip_id=pr.row_number().over("VendorID", order_by="tpep_pickup_datetime")
                + col("VendorID") * 10_000_000
            )
        )
        show(
            "CTAS: one day of trips, partitioned by hour(pickup) and bucket(8, zone)",
            day.write_iceberg(
                TABLE, partition_by=[pr.hour("tpep_pickup_datetime"), pr.bucket(8, "PULocationID")]
            ),
        )
        t = s.iceberg_table(TABLE)
        v0 = t.current_snapshot_id
        print(f"  rows: {s.table(TABLE).count():,}")

        show("DELETE trips before 05:00 (whole hour partitions → dropped without reading)",
             t.delete(col("tpep_pickup_datetime") < "2024-03-05 05:00:00"))  # fmt: skip
        show("DELETE non-positive fares (copy-on-write rewrite of affected files)",
             t.delete(col("fare_amount") <= 0))  # fmt: skip
        show("UPDATE: 10% surcharge on JFK pickups (zone 132)",
             t.update({"total_amount": col("total_amount") * 1.1}, where=col("PULocationID") == 132))  # fmt: skip

        changes = s.table(TABLE).head(2).collect().with_columns(pl.lit(0.0).alias("total_amount"))
        new_trip = changes.head(1).with_columns(pl.lit(999_999_999, pl.Int64).alias("trip_id"))
        src = pl.concat([changes, new_trip])
        show("MERGE: 2 corrections + 1 new trip",
             t.merge(src, on="trip_id").when_matched_update_all().when_not_matched_insert_all().execute())  # fmt: skip

        t.create_tag("after-dml")
        print(f"\n  rows now: {s.table(TABLE).count():,} | at CTAS snapshot: "
              f"{s.table(TABLE, snapshot_id=v0).count():,}")  # fmt: skip
        show("COMPACT small files", t.compact(target_file_size=256 * 1024 * 1024))
        print("\n  snapshots:")
        print(t.snapshots().select("committed_at", "snapshot_id", "operation").sort("committed_at"))
        show(
            f"EXPIRE snapshots (keep last 2 + tags): expired {len(t.expire_snapshots(retain_last=2))}"
        )
        rep = t.remove_orphan_files(older_than=dt.timedelta(days=3), dry_run=True)
        show(
            f"ORPHAN scan (dry run, 3-day safety window): {rep.scanned} files, {len(rep.orphans)} orphans"
        )
        print(f"  tag 'after-dml' still readable: {s.table(TABLE, ref='after-dml').count():,} rows")
        if not args.keep:
            s.drop_table(TABLE, purge=True)
            print(f"\n(dropped {TABLE}; use --keep to keep it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
