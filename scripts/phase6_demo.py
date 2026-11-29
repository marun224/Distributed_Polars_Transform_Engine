"""Phase 6 demo: Spark SQL on the distributed engine, against the live catalog + MinIO.

Runs analytical SQL over nyc.yellow_tripdata (read only), shows EXPLAIN with the Iceberg
pushdowns, mixes SQL with the DataFrame API, then runs SQL DDL/DML on
``polaray_test.demo_sql`` and drops it at the end (``--keep`` to keep it).

Usage (inside the project venv):
    uv run python scripts/phase6_demo.py [--engine ray|local] [--keep]
"""

from __future__ import annotations

import argparse
import sys
import time

import polars as pl

import polaray as pr
from polaray import col

TABLE = "polaray_test.demo_sql"
TAXI = "nyc.yellow_tripdata"


def run(s: pr.Session, title: str, sql: str) -> object:
    print(f"\n▶ {title}")
    print("  " + " ".join(sql.split())[:160] + ("…" if len(" ".join(sql.split())) > 160 else ""))
    t0 = time.perf_counter()
    out = s.sql(sql)
    if isinstance(out, pr.DistFrame):
        res = out.execute()
        print(f"  [{res.engine}, {time.perf_counter() - t0:.2f}s, {res.frame.height:,} rows]")
        with pl.Config(tbl_rows=12, tbl_width_chars=140, tbl_hide_dataframe_shape=True):
            print(res.frame)
        return res.frame
    print(f"  [{time.perf_counter() - t0:.2f}s] {out if out is not None else 'ok'}")
    return out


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
        run(
            s,
            "Top pickup zones in the first week of April 2024",
            f"""
            SELECT PULocationID AS zone, COUNT(*) AS trips,
                   ROUND(SUM(total_amount), 2) AS revenue, ROUND(AVG(tip_amount), 2) AS avg_tip
            FROM {TAXI}
            WHERE tpep_pickup_datetime >= '2024-04-01' AND tpep_pickup_datetime < '2024-04-08'
            GROUP BY PULocationID ORDER BY revenue DESC LIMIT 10
            """,
        )
        print("\n▶ EXPLAIN (filters and columns pushed into the Iceberg scan)")
        print(
            s.sql(
                f"EXPLAIN SELECT PULocationID, SUM(total_amount) FROM {TAXI} "
                "WHERE tpep_pickup_datetime >= '2024-04-01' AND tpep_pickup_datetime < '2024-04-08' "
                "GROUP BY PULocationID"
            )
        )
        run(
            s,
            "Window + CTE: busiest 3 zones per day, share of the day's trips",
            f"""
            WITH daily AS (
                SELECT CAST(tpep_pickup_datetime AS DATE) AS d, PULocationID AS zone, COUNT(*) AS trips
                FROM {TAXI}
                WHERE tpep_pickup_datetime >= '2024-04-01' AND tpep_pickup_datetime < '2024-04-04'
                GROUP BY 1, 2
            ),
            ranked AS (
                SELECT d, zone, trips,
                       ROUND(100.0 * trips / SUM(trips) OVER (PARTITION BY d), 2) AS pct,
                       ROW_NUMBER() OVER (PARTITION BY d ORDER BY trips DESC, zone) AS rn
                FROM daily
            )
            SELECT d, zone, trips, pct FROM ranked WHERE rn <= 3 ORDER BY d, rn
            """,
        )

        # SQL and the DataFrame API compose: register an API frame as a temp view
        airports = (
            s.table(TAXI)
            .filter(col("PULocationID").is_in([132, 138]))
            .select("tpep_pickup_datetime", "PULocationID", "trip_distance", "total_amount")
        )
        s.register("airport_trips", airports)
        run(
            s,
            "Temp view from the DataFrame API: airport trips by hour (March 2024)",
            """
            SELECT HOUR(tpep_pickup_datetime) AS hr,
                   COUNT(*) FILTER (WHERE PULocationID = 132) AS jfk,
                   COUNT(*) FILTER (WHERE PULocationID = 138) AS lga,
                   ROUND(AVG(trip_distance), 2) AS avg_miles
            FROM airport_trips
            WHERE tpep_pickup_datetime >= '2024-03-01' AND tpep_pickup_datetime < '2024-04-01'
            GROUP BY 1 ORDER BY 1 LIMIT 8
            """,
        )

        # ------------------------------------------------------------ DDL / DML
        run(s, "DROP the demo table if it exists", f"DROP TABLE IF EXISTS {TABLE} PURGE")
        run(
            s,
            "CTAS: one day of trips, hidden partitioning hours(pickup) x bucket(8, zone)",
            f"""
            CREATE TABLE {TABLE} USING iceberg
            PARTITIONED BY (hours(pickup), bucket(8, zone))
            AS SELECT VendorID * 10000000
                      + ROW_NUMBER() OVER (PARTITION BY VendorID ORDER BY tpep_pickup_datetime)
                        AS trip_id,
                      tpep_pickup_datetime AS pickup, PULocationID AS zone,
                      fare_amount, total_amount
               FROM {TAXI}
               WHERE tpep_pickup_datetime BETWEEN '2024-03-05' AND '2024-03-05 23:59:59'
            """,
        )
        v0 = s.iceberg_table(TABLE).current_snapshot_id
        run(s, "DESCRIBE", f"DESCRIBE {TABLE}")
        run(s, "DELETE early trips and bad fares (copy-on-write)",
            f"DELETE FROM {TABLE} WHERE pickup < '2024-03-05 05:00:00' OR fare_amount <= 0")  # fmt: skip
        run(s, "UPDATE: 10% surcharge on JFK pickups",
            f"UPDATE {TABLE} SET total_amount = ROUND(total_amount * 1.1, 2) WHERE zone = 132")  # fmt: skip
        run(
            s,
            "MERGE: zero the 05:00-05:10 zone-230 trips + insert one new trip",
            f"""
            MERGE INTO {TABLE} t
            USING (
                SELECT trip_id, 0.0 AS total FROM {TABLE}
                WHERE zone = 230 AND pickup < '2024-03-05 05:10:00'
                UNION ALL
                SELECT * FROM VALUES (999999999, 12.5) AS v(trip_id, total)
            ) AS c
            ON t.trip_id = c.trip_id
            WHEN MATCHED THEN UPDATE SET total_amount = c.total
            WHEN NOT MATCHED THEN INSERT (trip_id, zone, total_amount)
                 VALUES (c.trip_id, 0, c.total)
            """,
        )
        run(
            s,
            "Time travel: row counts now vs the CTAS snapshot",
            f"""
            SELECT 'now' AS version, COUNT(*) AS trips FROM {TABLE}
            UNION ALL
            SELECT 'ctas', COUNT(*) FROM {TABLE} VERSION AS OF {v0}
            """,
        )
        run(s, "SHOW TABLES IN polaray_test", "SHOW TABLES IN polaray_test")
        if not args.keep:
            run(s, f"DROP {TABLE}", f"DROP TABLE {TABLE} PURGE")
        else:
            print(f"\n(kept {TABLE})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
