"""Phase 1 demo: Iceberg-aware scan planning + split reading on nyc.yellow_tripdata.

Shows partition pruning (month partitions), metrics pruning, row-group stats pruning,
projection, residual-free partitions and row-group splitting, and cross-checks the result
against pyiceberg's own reader.

Usage (inside the project venv):
    uv run python scripts/phase1_demo.py [--no-verify]
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time

import polars as pl
from pyiceberg.expressions import And, GreaterThanOrEqual, In, LessThan

from polaray.config import load_config
from polaray.iceberg.catalog import connect_catalog, load_table
from polaray.iceberg.scan import read_table
from polaray.observability.logging import configure_logging
from polaray.plan.expressions import col

TABLE = "nyc.yellow_tripdata"
COLUMNS = ["tpep_pickup_datetime", "PULocationID", "trip_distance", "total_amount"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-verify", action="store_true", help="skip the pyiceberg cross-check")
    args = ap.parse_args()

    cfg = load_config()
    configure_logging("WARNING", cfg.observability.log_format)
    table = load_table(connect_catalog(cfg), TABLE, cfg)

    # 1) Selective query: one week, two pickup zones.
    lo, hi = dt.datetime(2024, 3, 4), dt.datetime(2024, 3, 11)
    pred = (
        (col("tpep_pickup_datetime") >= lo)
        & (col("tpep_pickup_datetime") < hi)
        & col("PULocationID").is_in([132, 138])
    )
    res = read_table(table, cfg, columns=COLUMNS, filter=pred)
    print("=" * 72, "\n1) one week + JFK/LGA pickups\n" + "=" * 72)
    print(res.summary())
    print(res.frame.head(3))

    if not args.no_verify:
        t0 = time.perf_counter()
        ref = table.scan(
            row_filter=And(
                And(
                    GreaterThanOrEqual("tpep_pickup_datetime", lo.isoformat()),
                    LessThan("tpep_pickup_datetime", hi.isoformat()),
                ),
                In("PULocationID", {132, 138}),
            ),
            selected_fields=tuple(COLUMNS),
        ).to_arrow()
        ref_df = pl.from_arrow(ref)
        assert isinstance(ref_df, pl.DataFrame)
        ours = res.frame.sort(COLUMNS)
        theirs = ref_df.select(COLUMNS).sort(COLUMNS)
        same = ours.equals(theirs)
        print(
            f"\npyiceberg cross-check: {'MATCH' if same else 'MISMATCH'} "
            f"({theirs.height:,} rows, pyiceberg {time.perf_counter() - t0:.2f}s)"
        )
        if not same:
            return 1

    # 2) Partition-aligned predicate: whole months → residual-free files (no row filter).
    pred2 = (col("tpep_pickup_datetime") >= "2024-06-01") & (
        col("tpep_pickup_datetime") < "2024-08-01"
    )
    res2 = read_table(table, cfg, columns=["PULocationID"], filter=pred2)
    print("\n" + "=" * 72, "\n2) two whole months (partition-aligned)\n" + "=" * 72)
    print(res2.summary())

    # 3) Row-group splitting: small split target cuts large files at row groups.
    cfg_small = cfg.model_copy(
        update={"execution": cfg.execution.model_copy(update={"target_split_bytes": 16 << 20})}
    )
    res3 = read_table(table, cfg_small, columns=["VendorID"], filter=pred2)
    print("\n" + "=" * 72, "\n3) same scan, 16 MiB split target\n" + "=" * 72)
    print(res3.summary())
    assert res3.frame.height == res2.frame.height, "split read must return the same rows"
    print(f"\nrow counts equal across split targets: {res3.frame.height:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
