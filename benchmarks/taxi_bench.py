"""Taxi benchmarks: local engine vs Ray engine on nyc.yellow_tripdata.

Each query runs once to warm up, then ``--repeat`` times per engine; the best wall time is
reported along with the Ray physical strategy. Results are appended to benchmarks/RESULTS.md.

Usage (inside the project venv):
    uv run python benchmarks/taxi_bench.py [--months 1] [--repeat 2] [--cpus 4]
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col

Query = Callable[[pr.DistFrame, pr.Session], pr.DistFrame]


def queries(lo: str, hi: str) -> list[tuple[str, Query]]:
    def base(t: pr.DistFrame) -> pr.DistFrame:
        return t.filter(col("tpep_pickup_datetime").is_between(lo, hi))

    def zones(s: pr.Session) -> pr.DistFrame:
        return s.from_polars(
            {"LocationID": list(range(1, 266)), "borough": [f"B{i % 6}" for i in range(1, 266)]}
        )

    return [
        (
            "Q1 aggregate by hour (two-phase)",
            lambda t, s: (
                base(t)
                .group_by(hour=col("tpep_pickup_datetime").dt.hour())
                .agg(
                    trips=pr.len(),
                    revenue=col("total_amount").sum(),
                    avg_tip=col("tip_amount").mean(),
                )
                .sort("hour")
            ),
        ),
        (
            "Q2 join zones (broadcast) + aggregate",
            lambda t, s: (
                base(t)
                .join(zones(s), left_on="PULocationID", right_on="LocationID")
                .group_by("borough")
                .agg(trips=pr.len(), fare=col("fare_amount").mean())
                .sort("borough")
            ),
        ),
        (
            "Q3 join of two zone aggregates",
            lambda t, s: (
                base(t)
                .group_by("PULocationID")
                .agg(out_trips=pr.len())
                .join(
                    base(t).group_by("DOLocationID").agg(in_trips=pr.len()),
                    left_on="PULocationID",
                    right_on="DOLocationID",
                )
                .sort("PULocationID")
            ),
        ),
        (
            "Q4 window: top-3 fares per zone",
            lambda t, s: (
                base(t)
                .select("PULocationID", "fare_amount", "tpep_pickup_datetime")
                .with_columns(
                    rk=col("fare_amount").rank("ordinal", descending=True).over("PULocationID")
                )
                .filter(col("rk") <= 3)
                .select("PULocationID", "fare_amount", "rk")
                .sort("PULocationID", "rk")
            ),
        ),
        (
            "Q5 distinct OD pairs",
            lambda t, s: base(t).select("PULocationID", "DOLocationID").unique().select(pr.len()),
        ),
        (
            "Q6 global sort (range shuffle), 2 cols",
            lambda t, s: (
                base(t)
                .select("total_amount", "trip_distance")
                .sort("total_amount", "trip_distance", descending=True)
                .select(pr.len(), col("total_amount").first().alias("max_amount"))
            ),
        ),
    ]


def timed(fn: Callable[[], pl.DataFrame], repeat: int) -> tuple[float, pl.DataFrame]:
    fn()  # warm-up
    best, out = float("inf"), pl.DataFrame()
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--cpus", type=int, default=4)
    args = ap.parse_args()

    start = dt.date(2024, 3, 1)
    end = dt.date(2024, 3 + args.months, 1) - dt.timedelta(days=1)
    lo, hi = start.isoformat(), f"{end.isoformat()} 23:59:59"
    s = pr.Session.from_config(
        ray={"num_cpus": args.cpus, "object_store_memory_bytes": 600 * 1024 * 1024},
        execution={"engine": "ray", "target_split_bytes": 32 << 20},
        observability={"log_level": "WARNING"},
    )
    rows: list[str] = []
    with s:
        trips = s.table("nyc.yellow_tripdata")
        scanned = trips.filter(col("tpep_pickup_datetime").is_between(lo, hi)).count(engine="local")
        print(f"window {lo} .. {hi}: {scanned:,} trips; ray cpus={args.cpus}")
        for name, q in queries(lo, hi):
            frame = q(trips, s)
            t_local, out_local = timed(lambda f=frame: f.collect(engine="local"), args.repeat)
            t_ray, out_ray = timed(lambda f=frame: f.collect(engine="ray"), args.repeat)
            assert_frame_equal(out_ray, out_local, check_exact=False)
            physical = s.explain(frame.plan, optimized=True, physical=True).split("== Physical")[1]
            strategy = ", ".join(
                k
                for k in (
                    "BroadcastJoinStage",
                    "PartitionedJoinStage",
                    "RangeShuffleStage",
                    "ShuffleStage",
                    "gather",
                )
                if k in physical
            )
            line = f"| {name} | {t_local:.2f} | {t_ray:.2f} | {strategy} |"
            print(line)
            rows.append(line)

    out = Path(__file__).with_name("RESULTS.md")
    header = "" if out.exists() else "# Benchmark results\n"
    with out.open("a", encoding="utf-8") as fh:
        fh.write(
            f"{header}\n## {dt.datetime.now():%Y-%m-%d %H:%M} — {args.months} month(s), {scanned:,} trips\n\n"
            f"Machine: {platform.system()} {platform.release()}, {os.cpu_count()} logical CPUs; "
            f"Ray local cluster with {args.cpus} CPUs; best of {args.repeat} warm runs (seconds).\n\n"
            "| query | local | ray | ray strategy |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"
        )
    print(f"\nappended to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
