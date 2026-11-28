# Benchmark results

`benchmarks/taxi_bench.py` runs six queries over `nyc.yellow_tripdata` on the **local engine**
(in-process Polars, all 8 threads) and the **Ray engine** (local Ray cluster, 4 CPUs,
`task_cpus=1` → one Polars thread per task). Best of 2 warm runs, seconds. Every Ray result is
asserted equal to the local result.

**How to read these numbers:** this is a single 8-thread Windows laptop with ~2.5 GB free RAM
running the catalog, MinIO and kind in Docker; run-to-run noise is ±30 %. The Ray engine here
has *half* the threads of the local engine and pays object-store/IPC costs, so parity with
in-process Polars is the realistic target on this box. Distribution pays off when data or
compute exceeds one machine.

## Phase 4 — 3 months (2024-03-01 .. 2024-05-31), 10,820,749 trips

| query | local | ray | ray strategy |
|---|---|---|---|
| Q1 aggregate by hour (two-phase) | 0.70 | 1.12 | partial agg → hash shuffle → final; small final sort |
| Q2 join zones + aggregate | 0.56 | 0.82 | broadcast join (265-row dim) + two-phase agg |
| Q3 join of two zone aggregates | 0.77 | 0.80 | two-phase aggs, broadcast join (aggregates are small) |
| Q4 window: top-3 fares per zone | 0.87–1.60 | 1.15–1.46 | hash shuffle on PARTITION BY (beat local in one run) |
| Q5 distinct OD pairs | 0.55 | 1.10 | hash shuffle on all columns |
| Q6 global sort, 2 cols | 4.38 | 4.43 | sampled range shuffle on first key + local sort |

## Phase 4 — 1 month (2024-03), 3,582,611 trips (before the sort optimization)

| query | local | ray |
|---|---|---|
| Q1 aggregate by hour | 0.28 | 0.33 |
| Q2 join zones + aggregate | 0.31 | 0.38 |
| Q3 join of two zone aggregates | 0.50 | 0.72 |
| Q4 window: top-3 fares per zone | 0.46 | 0.70 |
| Q5 distinct OD pairs | 0.50 | 0.57 |
| Q6 global sort, 2 cols | 1.00 | 2.09 |

## What changed along the way

| change | effect |
|---|---|
| Phase 3 → Phase 4: gather → two-phase aggregation | March aggregation demo on Ray **3.6 s → 0.33–0.44 s** (3.5 M rows → ~18 K partial rows cross the shuffle) |
| Range-partition on the first sort key + binary-search bucketing (was: sort every partition with the boundaries) | Q6 range-split task time **13.2 s → 0.66 s**; Q6 wall **7.3 s → 4.4 s** (= local) |
| Partitioning tracked through renames + one-sided join exchange reuse | demo join of two aggregates: no re-shuffle of either side; Ray 0.57 s vs local 0.71 s |

## Known headroom (later phases)
* `task_cpus=1`: reducers sort single-threaded; more CPUs per task or more workers scale this.
* Small final sorts still range-shuffle; runtime-statistics planning (AQE-lite, Phase 9) would
  gather tiny inputs instead.
* Memory-aware task sizing and spilling configuration — Phase 7.
