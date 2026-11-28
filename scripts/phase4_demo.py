"""Phase 4 demo: shuffles on Ray — two-phase aggregation, partitioned join, range sort, windows.

Usage (inside the project venv):
    uv run python scripts/phase4_demo.py
"""

from __future__ import annotations

import sys
import time

from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def run(q: pr.DistFrame, title: str) -> None:
    banner(title)
    print(q.explain(physical=True).split("== Physical")[1].strip())
    q.collect(engine="ray")  # warm
    t0 = time.perf_counter()
    res = q.execute(engine="ray")
    t_ray = time.perf_counter() - t0
    t0 = time.perf_counter()
    local = q.collect(engine="local")
    t_local = time.perf_counter() - t0
    assert_frame_equal(res.frame, local, check_exact=False)
    print("\n" + res.profile())
    print(f"\nray {t_ray:.2f}s | local {t_local:.2f}s | identical results ✓")
    print(res.frame.head(5))


def main() -> int:
    s = pr.Session.from_config(
        ray={"num_cpus": 4, "object_store_memory_bytes": 600 * 1024 * 1024},
        execution={
            "engine": "ray",
            "target_split_bytes": 32 << 20,
            "broadcast_threshold_bytes": 0,  # force partitioned joins for the demo
        },
        observability={"log_level": "WARNING"},
    )
    with s:
        t = s.table("nyc.yellow_tripdata").filter(
            col("tpep_pickup_datetime").is_between("2024-04-01", "2024-04-30 23:59:59")
        )
        run(
            t.group_by("PULocationID", hour=col("tpep_pickup_datetime").dt.hour())
            .agg(trips=pr.len(), fare=col("fare_amount").mean(), sd=col("fare_amount").std())
            .sort("trips", "PULocationID", descending=[True, False])
            .head(5),
            "1) two-phase aggregation (partial → hash shuffle → final) + top-n",
        )
        out_trips = t.group_by("PULocationID").agg(out_trips=pr.len())
        in_trips = (
            t.group_by("DOLocationID")
            .agg(in_trips=pr.len())
            .rename({"DOLocationID": "PULocationID"})
        )
        run(
            out_trips.join(in_trips, on="PULocationID")
            .with_columns(balance=col("out_trips") - col("in_trips"))
            .sort("balance", "PULocationID", descending=[True, False])
            .head(5),
            "2) join of two aggregates (one-sided exchange reuse) + top-n",
        )
        run(
            t.select("PULocationID", "fare_amount", "trip_distance")
            .with_columns(
                rk=col("fare_amount").rank("ordinal", descending=True).over("PULocationID")
            )
            .filter(col("rk") == 1)
            .sort("fare_amount", "PULocationID", descending=[True, False])
            .head(5),
            "3) window per zone (hash shuffle on PARTITION BY) + top-n",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
