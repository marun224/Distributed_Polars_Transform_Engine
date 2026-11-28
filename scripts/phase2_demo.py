"""Phase 2 demo: the lazy DistFrame API + optimizer + local executor on nyc.yellow_tripdata.

Usage (inside the project venv):
    uv run python scripts/phase2_demo.py
"""

from __future__ import annotations

import sys
import time

import polaray as pr
from polaray import col, when


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main() -> int:
    s = pr.Session.from_config(observability={"log_level": "WARNING"})
    trips = s.table("nyc.yellow_tripdata")
    print(f"schema: {len(trips.columns)} columns, e.g. {trips.columns[:4]}")

    # 1) Revenue by pickup zone for Q2 2024, with derived columns and a HAVING filter.
    q1 = (
        trips.filter(col("tpep_pickup_datetime").is_between("2024-04-01", "2024-06-30 23:59:59"))
        .with_columns(
            tip_pct=when(col("fare_amount") > 0)
            .then(col("tip_amount") / col("fare_amount") * 100)
            .otherwise(None),
            long_trip=col("trip_distance") > 10,
            unused=col("extra") * 1000,  # never used → optimizer drops it
        )
        .group_by("PULocationID")
        .agg(
            trips=pr.len(),
            revenue=col("total_amount").sum(),
            avg_tip_pct=col("tip_pct").mean(),
            long_share=col("long_trip").mean(),
        )
        .filter(col("trips") > 1000)
        .sort("revenue", descending=True)
        .head(10)
    )
    banner("1) Q2 2024 top-10 zones by revenue — plan")
    print(q1.explain(iceberg=True))
    t0 = time.perf_counter()
    res = q1.execute()
    banner(f"1) result ({time.perf_counter() - t0:.2f}s)")
    print(res.frame)

    # 2) Window: busiest hour per weekday.
    q2 = (
        trips.filter(col("tpep_pickup_datetime").is_between("2024-03-01", "2024-03-31 23:59:59"))
        .group_by(
            weekday=col("tpep_pickup_datetime").dt.weekday(),
            hour=col("tpep_pickup_datetime").dt.hour(),
        )
        .agg(trips=pr.len())
        .with_columns(rk=col("trips").rank("ordinal", descending=True).over("weekday"))
        .filter(col("rk") == 1)
        .sort("weekday")
    )
    banner("2) March 2024 — busiest pickup hour per weekday (window rank)")
    print(q2.explain())
    t0 = time.perf_counter()
    print(q2.collect())
    print(f"({time.perf_counter() - t0:.2f}s)")

    # 3) Limit pushdown: first rows stop scanning early.
    t0 = time.perf_counter()
    res3 = trips.select("VendorID", "total_amount").head(5).execute()
    banner(f"3) head(5) — {time.perf_counter() - t0:.2f}s")
    m = res3.scans[0].metrics
    print(res3.frame)
    print(f"read {m.slices} of {res3.scans[0].plan.report.slices} slices, {m.rows_read:,} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
