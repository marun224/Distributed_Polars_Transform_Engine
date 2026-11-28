"""Phase 3 demo: distributed execution on a local Ray cluster (4 workers) vs the local engine.

Usage (inside the project venv):
    uv run python scripts/phase3_demo.py
"""

from __future__ import annotations

import sys
import time

from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main() -> int:
    s = pr.Session.from_config(
        ray={"num_cpus": 4, "object_store_memory_bytes": 400 * 1024 * 1024},
        execution={"engine": "ray", "target_split_bytes": 32 << 20},
        observability={"log_level": "WARNING"},
    )
    with s:
        trips = s.table("nyc.yellow_tripdata")
        q = (
            trips.filter(
                col("tpep_pickup_datetime").is_between("2024-03-01", "2024-03-31 23:59:59")
            )
            .filter(col("trip_distance") > 0)
            .with_columns(
                per_mile=col("fare_amount") / col("trip_distance"),
                hour=col("tpep_pickup_datetime").dt.hour(),
            )
            .group_by("hour")
            .agg(
                trips=pr.len(),
                avg_per_mile=col("per_mile").median(),
                revenue=col("total_amount").sum(),
            )
            .sort("hour")
        )
        banner("March 2024 by pickup hour — plans")
        print(q.explain(physical=True))

        t0 = time.perf_counter()
        res = q.execute(engine="ray")  # first query also starts Ray
        banner(f"Ray engine ({time.perf_counter() - t0:.2f}s incl. Ray startup)")
        print(res.profile())
        print(res.frame.head(6))

        t0 = time.perf_counter()
        res2 = q.execute(engine="ray")
        print(f"\nRay engine, warm: {time.perf_counter() - t0:.2f}s")
        t0 = time.perf_counter()
        local = q.collect(engine="local")
        print(f"Local engine:     {time.perf_counter() - t0:.2f}s")
        assert_frame_equal(res2.frame, local, check_exact=False)
        print("results identical: OK")

        banner("head(5) — limit-aware waves stop scanning early")
        r = trips.select("VendorID", "total_amount").head(5).execute(engine="ray")
        print(r.frame)
        print(f"launched {r.stages[0].tasks} scan tasks of {len(r.scans[0].plan.splits)} splits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
