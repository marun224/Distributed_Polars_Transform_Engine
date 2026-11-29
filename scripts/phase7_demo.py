"""Phase 7 demo: query profiles, metrics and memory management on the live taxi table.

Profiles a join + aggregation over nyc.yellow_tripdata (read only), prints the per-stage /
per-operator profile and the Prometheus metrics, shows the Polars engine switch and, on Ray,
an out-of-memory task being recovered by re-running with smaller partitions (on an
in-memory frame: Iceberg scan splits cannot go below one Parquet row group).

Usage (inside the project venv):
    uv run python scripts/phase7_demo.py [--engine ray|local] [--json profile.json]
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import polars as pl

import polaray as pr
from polaray import col

TAXI = "nyc.yellow_tripdata"
LO, HI = dt.datetime(2024, 4, 1), dt.datetime(2024, 4, 8)


def trips_in_week(s: pr.Session) -> pr.DistFrame:
    return s.table(TAXI).filter(
        (col("tpep_pickup_datetime") >= LO) & (col("tpep_pickup_datetime") < HI)
    )


def busiest_zones(s: pr.Session) -> pr.DistFrame:
    trips = trips_in_week(s)
    big = (
        trips.group_by("PULocationID")
        .agg(zone_trips=pr.len())
        .filter(col("zone_trips") > 5000)
        .rename({"PULocationID": "zone"})
    )
    return (
        trips.join(big, left_on="PULocationID", right_on="zone")
        .group_by("PULocationID")
        .agg(trips=pr.len(), revenue=col("total_amount").sum(), tip=col("tip_amount").mean())
        .sort("revenue", descending=True)
        .head(10)
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="ray", choices=["ray", "local"])
    ap.add_argument("--json", type=Path, help="also write the profile as JSON here")
    args = ap.parse_args()
    s = pr.Session.from_config(
        execution={"engine": args.engine},
        ray={"num_cpus": 4, "object_store_memory_bytes": 400 * 1024 * 1024},
        observability={"log_level": "WARNING"},
    )
    with s:
        print(f"\n▶ Profile of a join + aggregation over one week of trips ({args.engine})")
        df, prof = busiest_zones(s).profile()
        with pl.Config(tbl_rows=10, tbl_hide_dataframe_shape=True):
            print(df)
        print(prof.render())
        if args.json:
            args.json.write_text(prof.to_json(), encoding="utf-8")
            print(f"  (JSON profile written to {args.json})")

        print("\n▶ The same query without profile mode (fused pipeline) — stage/scan summary only")
        res = busiest_zones(s).execute()
        assert res.query_profile is not None
        print(f"  wall {res.query_profile.wall_seconds:.2f}s vs profiled {prof.wall_seconds:.2f}s")

        print("\n▶ Polars engine switch: streaming above streaming_threshold_bytes")
        small = pr.Session.from_config(
            execution={"engine": args.engine, "streaming_threshold_bytes": 1024 * 1024},
            observability={"log_level": "WARNING"},
        )
        r2 = busiest_zones(small).execute()
        assert r2.query_profile is not None
        engines = r2.query_profile.polars_engine or ", ".join(
            f"stage {st.stage_id}: {st.engines}" for st in r2.query_profile.stages
        )
        print(f"  threshold 1 MiB → {engines}")
        small.close()

        if args.engine == "ray":
            print(
                "\n▶ OOM split-and-retry (emulated memory limit: tasks above 150k input rows fail)"
            )
            # ~870k rows → 4 partitions of ~218k rows fail; the retry uses 8 of ~109k
            week = trips_in_week(s).select("PULocationID", "total_amount").collect()
            oom = pr.Session.from_config(
                execution={"engine": "ray", "fault_injection": "oom_rows:150000",
                           "default_partitions": 4},
                observability={"log_level": "ERROR"},
            )  # fmt: skip
            r3 = (
                oom.from_polars(week)
                .filter(col("total_amount") > 0)
                .with_columns(fare_bucket=(col("total_amount") // 10) * 10)
                .execute()
            )
            assert r3.query_profile is not None
            print(
                f"  {week.height:,} rows in → {r3.frame.height:,} rows out after "
                f"{r3.query_profile.oom_retries} retry(ies), "
                f"{r3.query_profile.stages[0].tasks} tasks in the final attempt"
            )
            oom.close()

        print("\n▶ Session history")
        for p in s.history:
            print(f"  {p.query_id} {p.engine} {p.status} {p.wall_seconds:.2f}s rows={p.rows_out}")

        print("\n▶ Metrics (Prometheus text, excerpt)")
        for line in s.metrics.to_prometheus().splitlines():
            if line.startswith(("polaray_queries_total", "polaray_bytes_read_total",
                                "polaray_files_pruned_total", "polaray_tasks_total",
                                "polaray_oom_retries_total", "polaray_query_duration_seconds_count")):  # fmt: skip
                print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
