# Distributed Polars Transform Engine — Implementation Plan

> Status: **v1.0 — decisions confirmed (§15)**. Phase 0 ✅ · Phase 1 ✅ · Phase 2 ✅ · Phase 3 ✅ · Phase 4 ✅ · Phase 5 ✅ · Phase 6 ✅ · Phase 7 ✅ · next: Phase 8.
> Name: **`polaray`** (Polars + Ray), Apache-2.0. "Polaris" is deliberately avoided because Apache Polaris is itself an Iceberg catalog.

---

## 1. Goals

Build an open-source, production-grade **distributed ETL engine** that:

| # | Goal |
|---|------|
| G1 | Uses **Polars** as the per-partition compute kernel (vectorized, multi-threaded, Arrow-native). |
| G2 | Uses **Ray** for distributed scheduling, data exchange (object store), shuffles and fault tolerance. |
| G3 | Deploys on **Kubernetes via KubeRay** (RayCluster / RayJob CRs, autoscaling, resource management). |
| G4 | Reads and writes **Apache Iceberg** tables through a **REST catalog** with data on **MinIO (S3)**. |
| G5 | Does **Iceberg-aware scan planning**: snapshot selection, partition pruning, predicate pushdown, manifest/file metrics pruning, Parquet row-group statistics pruning. |
| G6 | Supports distributed **joins, aggregations, window functions, sorts** via **hash/range shuffles**. |
| G7 | Writes with **Copy-on-Write (CoW)** only (no position/equality delete files are produced or read). |
| G8 | Offers a **Polars-inspired lazy Python API** plus **SQL** (via `sqlglot`). |
| G9 | Ships **execution planning (EXPLAIN), query profiling (EXPLAIN ANALYZE), memory management, metrics and structured logging**. |

### Non-goals (for now)
- Merge-on-Read: reading or writing position deletes / equality deletes. Tables containing delete files are **rejected with a clear error** at scan time.
- Streaming / incremental (micro-batch) processing — deferred.
- A cost-based optimizer with full join reordering — Phase 9+ (rule-based + stats-based heuristics first).
- Non-Iceberg catalogs (Hive, Glue, Nessie) — REST only; the catalog layer is abstracted so others can be added.

---

## 2. Target environment (as given)

| Item | Value |
|------|-------|
| Iceberg REST catalog | `http://<host>:8181` |
| Warehouse | `s3://warehouse/` |
| S3 endpoint (MinIO) | `http://<host>:9100` |
| S3 credentials | `minioadmin` / `minioadmin`, region `us-east-1` |
| Sample table | `nyc.yellow_tripdata` |

**Observed on this workstation (2026-11-28):** the catalog and MinIO run as local Docker containers (`iceberg-nyc-*`):
- REST catalog (`tabulario/iceberg-rest:1.6.0`) is published on host port **8182** → container 8181. From this PC: `http://localhost:8182`.
- MinIO S3 API on `http://localhost:9100` (console on 9101).
- From kind pods both are reached via the Docker host (`host.docker.internal` or host IP) — validated in Phase 8.

Local workstation: Windows 11, Python 3.12.10, Docker 29.8, kubectl 1.36, kind context `kind-temporal-poc` exists (not used — a dedicated `polaray` kind cluster will be created). **Not installed:** `uv` (installed inside the venv via pip), `kind`, `helm` (installed in Phase 8).

All connection values live in config (`polaray.toml` / env vars `POLARAY_*` / `.env`, gitignored) — never hard-coded.

---

## 3. Technology stack

| Concern | Choice | Notes |
|---|---|---|
| Package / env manager | **uv** | `.venv` inside the project; every dependency declared in `pyproject.toml`; `uv.lock` committed. |
| Python | 3.12 | Matches installed interpreter and Ray/Polars wheel support. |
| Compute kernel | `polars` | Lazy + streaming engine inside each task. |
| Distribution | `ray[default]` | Tasks, actors, object store, dashboard, `ray.util.metrics`. |
| Iceberg | `pyiceberg[s3fs,pyarrow]` | REST catalog client, metadata, manifest evaluation, transactions/commits. |
| Columnar I/O | `pyarrow` | Parquet footer/row-group access, S3 filesystem, field-id aware schemas. |
| SQL | `sqlglot` | Parse + normalize + qualify; translated into our logical plan. |
| Config | `pydantic` + `pydantic-settings` | Typed config from TOML/env. |
| Logging | `structlog` (JSON in cluster, pretty locally) | Correlated by `query_id` / `stage_id` / `task_id`. |
| Metrics | `ray.util.metrics` → Prometheus | Plus in-process profiler objects. |
| Tracing (optional) | `opentelemetry-sdk` | Off by default. |
| CLI | `typer` | `polaray sql`, `polaray explain`, `polaray submit`. |
| Notebooks | `ipykernel` | Registered kernel bound to the project venv. |
| Dev tooling | `pytest`, `pytest-xdist`, `pytest-cov`, `hypothesis`, `ruff`, `ty` (type checker), `pre-commit` | In a `dev` dependency group. mypy dropped — blocked by local Application Control (see §12). |
| Deploy | Docker, KubeRay operator (Helm), kind for local | Manifests under `deploy/`. |

Versions: latest stable at bootstrap time, lower-bounded in `pyproject.toml`, pinned exactly via `uv.lock`.

---

## 4. High-level architecture

```
            ┌──────────────────────────────────────────────────────────────┐
 User code  │  Python API (LazyFrame-like)        SQL (sqlglot)             │
            └───────────────┬──────────────────────────┬───────────────────┘
                            ▼                          ▼
                     ┌─────────────────────────────────────┐
                     │        Logical Plan (IR)            │  expressions IR, schema inference
                     └─────────────────┬───────────────────┘
                                       ▼
                     ┌─────────────────────────────────────┐
                     │   Rule/Stats-based Optimizer        │  pushdown, pruning, 2-phase agg,
                     └─────────────────┬───────────────────┘  broadcast selection, limit pushdown
                                       ▼
   Iceberg  ◄────────┤  Iceberg Scan Planner  │  snapshot → manifests → files → splits
   REST catalog      └─────────────────┬───────┘  (partition + metrics + row-group pruning)
                                       ▼
                     ┌─────────────────────────────────────┐
                     │  Physical Planner → Stage DAG       │  stages split at exchanges
                     └─────────────────┬───────────────────┘
                                       ▼
                     ┌─────────────────────────────────────┐
                     │  Ray Executor / Scheduler           │  tasks, retries, backpressure,
                     │  (driver)                           │  memory budgets, profiling
                     └──────┬──────────────────────┬───────┘
                            ▼                      ▼
                 Ray workers (Polars kernels)   Ray object store (Arrow shuffle blocks, spill)
                            │
                            ▼
              MinIO / S3 (Parquet data files)  ──►  Driver commits Iceberg snapshot (CoW)
```

### 4.1 Key design decisions (proposed — see §15 for confirmations)

1. **Own expression IR** that mirrors Polars syntax (`col("fare") > 10`, `.sum()`, `.over()`), instead of passing opaque `pl.Expr` around. Reason: we must *inspect* predicates to push them into Iceberg (`pyiceberg.expressions`) and Parquet stats, compute column lineage for projection pruning, and serialize plans stably across Polars versions. Each IR node compiles to (a) `pl.Expr` for execution, (b) a pyiceberg `BooleanExpression` where possible, (c) a SQL string for EXPLAIN. An escape hatch `pl_expr(...)` / `map_batches(fn)` accepts raw Polars (opaque → no pushdown through it).
2. **Lazy-only frames**. Nothing runs until `.collect()`, `.to_polars()`, `.to_arrow()`, `.write_iceberg()`, `.explain()` etc.
3. **Stage-based execution** (Spark-style): the physical plan is cut at exchange boundaries into stages; each stage = N Ray tasks running a fused pipeline of Polars operators on one partition.
4. **Shuffle via Ray object store**: map tasks return `num_returns=P` Arrow blocks (one per output partition); reduce tasks take refs. Ray handles spilling to disk and lineage reconstruction. A push-based / pre-merge variant is added for large P.
5. **Iceberg metadata via pyiceberg on the driver; data I/O on workers**. Workers never talk to the catalog; they receive serialized `FileScanTask`s/splits and return `DataFile` metadata for writes. Only the driver commits.
6. **CoW writes with an all-or-nothing commit**: tasks write uniquely named Parquet files; the driver commits one Iceberg snapshot (append / overwrite / replace) with optimistic-concurrency retry. On failure, written-but-uncommitted files are deleted (best-effort) and reported.
7. **Local executor = reference implementation**: the same physical operators run in-process with plain Polars. Used for unit tests and **differential testing** (distributed result == single-node Polars result).

---

## 5. Repository layout (target)

```
Distributed_Polars_Transform_Engine/
├── pyproject.toml            # all deps (runtime + groups: dev, k8s, notebook, bench)
├── uv.lock
├── .python-version
├── .env.example              # POLARAY_CATALOG_URI, S3 endpoint/keys … (.env gitignored)
├── polaray.example.toml
├── plan.md  TRACKER.md  COMMANDS.md  README.md
├── src/polaray/
│   ├── __init__.py           # public API: Session, col, lit, functions …
│   ├── config.py             # pydantic settings
│   ├── session.py            # Session: catalog, ray init, sql(), table(), read_iceberg()
│   ├── api/
│   │   ├── frame.py          # DistFrame (lazy)
│   │   ├── expr.py           # Expr builder (Polars-like)
│   │   ├── functions.py      # col, lit, when/then, sum, count, …
│   │   ├── group_by.py  window.py  join.py
│   │   └── writer.py         # DataFrameWriter: append/overwrite/delete/update/merge
│   ├── plan/
│   │   ├── expressions.py    # expression IR + type inference
│   │   ├── logical.py        # logical nodes
│   │   ├── schema.py         # Polars ↔ Arrow ↔ Iceberg type mapping
│   │   └── visitor.py
│   ├── optimizer/
│   │   ├── optimizer.py      # rule driver (fixed-point batches)
│   │   ├── rules/            # predicate_pushdown, projection_pruning, constant_folding,
│   │   │                     # filter_merge, limit_pushdown, agg_split, join_strategy, …
│   │   └── stats.py          # row/byte estimates (from Iceberg metadata)
│   ├── physical/
│   │   ├── planner.py        # logical → physical, exchange insertion
│   │   ├── operators/        # scan, filter, project, partial/final agg, hash join,
│   │   │                     # broadcast join, sort, window, limit, union, write
│   │   ├── partitioning.py   # Hash / Range / Single / RoundRobin / Broadcast
│   │   └── stages.py         # stage DAG
│   ├── execution/
│   │   ├── executor.py       # interface
│   │   ├── local.py          # in-process executor
│   │   ├── ray_executor.py   # Ray stage scheduler
│   │   ├── shuffle.py        # map/reduce exchange, pre-merge
│   │   ├── tasks.py          # remote task bodies
│   │   └── fault.py          # retry policy, error classification
│   ├── iceberg/
│   │   ├── catalog.py        # REST catalog wrapper / table resolution
│   │   ├── scan_planner.py   # snapshot select, plan_files, stats
│   │   ├── splits.py         # file → row-group splits, bin-packing
│   │   ├── pruning.py        # row-group stats pruning
│   │   ├── expr_convert.py   # IR → pyiceberg expressions
│   │   ├── reader.py         # worker-side split reader (field-id aware)
│   │   ├── writer.py         # worker-side Parquet writer + DataFile stats
│   │   ├── transforms.py     # partition transforms in Polars (identity/bucket/truncate/time)
│   │   ├── commit.py         # append/overwrite/replace with retries
│   │   ├── snapshots.py      # time travel, tags, branches, rollback, expire
│   │   └── maintenance.py    # compaction (rewrite data files), orphan cleanup
│   ├── sql/
│   │   ├── parser.py         # sqlglot parse/qualify
│   │   ├── translator.py     # sqlglot AST → logical plan
│   │   └── functions.py      # SQL function → IR mapping
│   ├── memory/
│   │   ├── estimator.py      # bytes/row estimates, partition sizing
│   │   └── budget.py         # per-task memory requests, in-flight limits
│   ├── observability/
│   │   ├── logging.py  metrics.py  profiler.py  tracing.py
│   └── cli.py
├── tests/
│   ├── unit/  integration/  distributed/  differential/  sql/
│   └── conftest.py
├── deploy/
│   ├── docker/Dockerfile
│   ├── kind/kind-cluster.yaml
│   ├── kuberay/ (operator values, raycluster.yaml, rayjob.yaml, secret.yaml)
│   └── monitoring/ (prometheus/grafana, optional)
├── examples/  notebooks/  benchmarks/  docs/
```

---

## 6. Python API (target shape)

```python
import polaray as pr
from polaray import col, lit

s = pr.Session.from_config()          # reads polaray.toml / env; ray.init(address=...)

trips = s.table("nyc.yellow_tripdata")            # current snapshot
old   = s.table("nyc.yellow_tripdata", snapshot_id=123)    # or as_of="2026-01-01T00:00:00"

daily = (
    trips
    .filter((col("trip_distance") > 0) & (col("tpep_pickup_datetime") >= "2024-01-01"))
    .with_columns(pickup_date=col("tpep_pickup_datetime").dt.date())
    .group_by("pickup_date", "PULocationID")
    .agg(trips=pr.len(), revenue=col("total_amount").sum(), avg_tip=col("tip_amount").mean())
    .with_columns(rank=col("revenue").rank("dense", descending=True).over("pickup_date"))
)

daily.explain()                  # optimized logical + physical plan + pruning stats
df = daily.collect()             # -> polars.DataFrame on the driver
prof = daily.collect(profile=True)  # -> (DataFrame, QueryProfile)

daily.write_iceberg("analytics.daily_zone_revenue", mode="overwrite",
                    partition_by=[pr.day("pickup_date")])          # CTAS/overwrite

s.table("analytics.daily_zone_revenue").delete(col("trips") < 5)    # CoW delete
s.table("t").update(set={"x": col("x") * 2}, where=col("y") == 1)   # CoW update
s.table("t").merge(source_df, on="id").when_matched_update_all() \
                                     .when_not_matched_insert_all().execute()

s.sql("SELECT PULocationID, count(*) FROM nyc.yellow_tripdata GROUP BY 1 ORDER BY 2 DESC LIMIT 10").collect()
```

---

## 7. Detailed component design

### 7.1 Expression IR
- Nodes: `Column`, `Literal`, `Alias`, `BinaryOp` (arith/compare/logic), `UnaryOp`, `IsNull/IsIn/Between`, `Cast`, `Case(when/then/otherwise)`, `FunctionCall` (string/temporal/math namespaces), `AggExpr` (sum, count, min, max, mean, count_distinct, first, last, std/var, quantile[approx]), `WindowExpr` (func + partition_by + order_by + frame), `OpaquePolars` (escape hatch).
- Type inference against input schema (Polars dtypes as the canonical type system).
- Compilers: `to_polars()`, `to_iceberg()` (returns `None` when not convertible → filter stays engine-side), `to_sql()`.
- Predicate utilities: conjunct splitting, column refs, determinism flag, "is partition-prunable".

### 7.2 Logical plan
`IcebergScan`, `InMemoryScan` (from Polars/Arrow), `Filter`, `Project`, `WithColumns`, `Aggregate`, `Join` (inner/left/right/full/semi/anti/cross), `Window`, `Sort`, `Limit/TopN`, `Distinct`, `Union`, `Repartition`, `Write` (append/overwrite/dynamic-overwrite/delete/update/merge). Immutable dataclasses; schema computed lazily and cached.

### 7.3 Optimizer (rule-based, fixed-point batches)
1. Constant folding & boolean simplification.
2. Filter merge / split conjuncts.
3. **Predicate pushdown** through Project/WithColumns/Join (per join side & join type)/Union/Window (only on partition keys) into `IcebergScan.filter`.
4. **Projection pruning** down to `IcebergScan.columns` (Iceberg column projection by field id).
5. **Limit pushdown** / Sort+Limit → TopN (per-partition top-N then final merge).
6. **Aggregate split** into partial (map side) + final (reduce side) for decomposable aggs (`mean`→`sum,count`, `count_distinct`→ exact two-level or approx HLL option).
7. **Join strategy selection** using stats from Iceberg metadata (record counts, file sizes after pruning): broadcast if build side < `broadcast_threshold` (default 64 MB est.), else shuffle-hash join.
8. Exchange elimination when inputs already hash-partitioned on the needed keys (e.g., agg after join on same keys).

### 7.4 Iceberg scan planning
1. **Snapshot selection**: current, `snapshot_id`, `as_of` timestamp, branch or tag ref.
2. **Manifest pruning** using manifest-list partition summaries (pyiceberg `plan_files`).
3. **Partition pruning** (hidden partitioning: predicates on source columns projected through transforms — identity, bucket, truncate, year/month/day/hour), handling **partition-spec evolution** (per-spec evaluation).
4. **File-level metrics pruning** (lower/upper bounds, null counts, value counts) via inclusive metrics evaluation.
5. **Delete-file guard**: if any task carries delete files → raise `UnsupportedMergeOnReadError`.
6. **Split planning**: files larger than `target_split_bytes` (default 128 MB) are split at row-group boundaries (Parquet footer / `split_offsets`); small files are **bin-packed** into one task (`open_file_cost` weighted, like Spark/Iceberg).
7. **Row-group stats pruning** on workers (or at planning time when footers are cached): row groups whose min/max cannot satisfy the predicate are skipped; residual predicate applied by Polars after read.
8. **Planning report**: manifests total/scanned, files total/pruned-by-partition/pruned-by-metrics, row groups pruned, bytes to read → surfaced in `explain()` and profiles.
9. For very large tables (10k+ manifests): **distributed manifest reading** as Ray tasks (Phase 9 optimization).

Worker read path: field-id–based projection (handles renamed/reordered/added columns and type promotion via pyiceberg's Arrow schema projection), S3 via pyarrow `S3FileSystem` against MinIO endpoint, Arrow → Polars zero-copy, residual filter in Polars.

### 7.5 Physical planning & stages
- Partitioning schemes: `SinglePartition`, `RoundRobin(n)`, `Hash(keys, n)`, `Range(keys, bounds, n)`, `Broadcast`.
- Exchange inserted where required distribution ≠ child distribution.
- Operators inside a stage are **fused** into one Polars `LazyFrame` pipeline per task (so Polars' own optimizer/streaming engine works within the partition).
- Stage DAG executed in topological order; independent stages run concurrently.
- Shuffle partition count: `auto` = clamp(total_input_bytes / target_partition_bytes, min=cluster_cpus, max=configured) — configurable per query.

### 7.6 Distributed operators
| Operator | Strategy |
|---|---|
| Aggregation | Partial agg per input partition → hash shuffle on group keys → final agg. Global (no keys) agg → single reducer. |
| Join (large/large) | Hash-shuffle both sides on join keys with same P → per-partition Polars join. Null-key handling per SQL semantics. |
| Join (small/large) | Broadcast small side (`ray.put` once, refs passed to all tasks). |
| Semi/anti | Same as above; build side deduplicated. |
| Sort (global) | Sample keys (reservoir per partition) → compute range bounds → range shuffle → local sort; output partition order preserved. |
| TopN | Local top-N → single-partition final top-N. |
| Window | Hash shuffle on `partition_by` keys → local sort by `order_by` → Polars `over(...)` / rolling. No `partition_by` → single-partition fallback (with warning). Frames: ROWS / RANGE where Polars supports them. |
| Distinct | Partial distinct → hash shuffle → final distinct. |
| Union | Concatenate partition lists (no shuffle). |
| Skew handling | Detect heavy hitter keys from map-side stats; split skewed partitions (salting) — Phase 9. |

### 7.7 Writes (Copy-on-Write only)
- **Create table**: from Polars schema → Iceberg schema (field ids assigned), partition spec (`identity`, `bucket[N]`, `truncate[W]`, `year/month/day/hour`), sort order, table properties (format-version=2, target file size, compression=zstd).
- **Worker write path**: compute partition values with Polars expressions mirroring Iceberg transforms (bucket uses Iceberg's Murmur3 spec — validated against pyiceberg), optionally sort within file by table sort order, write Parquet with Iceberg field-ids in Arrow schema metadata, roll files at `target_file_size_bytes`, collect column stats from Parquet footers → build `DataFile` (partition tuple, record count, size, bounds, null counts, split offsets). File names: `{query_id}-{stage}-{task}-{attempt}-{uuid}.parquet` (attempt-unique → safe retries).
- **Operations**:
  - `append` → fast-append snapshot.
  - `overwrite` (full) → delete all current files + add new.
  - `overwrite` dynamic partition → replace only partitions present in the new data.
  - `overwrite(where=...)` → replace files matching filter (validated).
  - `delete(where)` (CoW) → plan files that may match; files **fully** matched (by partition/metrics) dropped without reading; partially matched files rewritten minus deleted rows; single `overwrite` snapshot.
  - `update(set, where)` (CoW) → rewrite affected files with updated values.
  - `merge` (CoW) → join source with target (only files that can contain matching keys, pruned by key min/max) → produce rewritten files + inserts; single snapshot.
- **Commit protocol** (single writer per table assumed for v1 — Q16): driver gathers `DataFile`s → one transaction → commit. On `CommitFailedException` the table is refreshed and the commit retried with backoff only if the base snapshot is unchanged for rewritten files (appends always retry); otherwise the query fails with a clear "concurrent modification" error. On final failure → cleanup written files. Full multi-writer conflict validation is deferred.
- Snapshot summary properties: `polaray.query-id`, engine version, operation.

### 7.8 Snapshot & table management
Time travel (id / timestamp / ref), list history & snapshots, tags & branches (create/replace/remove), rollback / set-current-snapshot, expire snapshots, remove orphan files, **compaction** (bin-pack rewrite of small files — itself a CoW `replace`), schema evolution (add/rename/drop/widen column), partition-spec evolution. Exact coverage depends on Q14/Q15 and pyiceberg API support; any gaps implemented on top of pyiceberg's transaction API.

### 7.9 SQL layer
- `sqlglot.parse_one(sql, read=<dialect>)` → `qualify` (resolve columns/aliases, expand `*`) using a schema provider backed by the catalog + registered temp views → translate AST into logical plan.
- Coverage (phased): SELECT / WHERE / GROUP BY / HAVING / ORDER BY / LIMIT / DISTINCT, JOINs, subqueries in FROM, CTEs, UNION [ALL], CASE, CAST, common scalar/date/string functions, window functions, `IN (subquery)`/`EXISTS` (→ semi/anti join), DDL & DML: `CREATE TABLE [AS]`, `INSERT INTO`, `INSERT OVERWRITE`, `DELETE`, `UPDATE`, `MERGE INTO`, time travel (`FOR VERSION AS OF` / `FOR TIMESTAMP AS OF`), `EXPLAIN [ANALYZE]`.
- `s.register("view", frame)` to mix SQL and DataFrame API.

### 7.10 Memory management
- Partition sizing from Iceberg metadata (file sizes, record counts → bytes/row estimates, adjusted by projection ratio).
- Per-task Ray resource requests (`num_cpus`, `memory`) derived from estimated partition size × operator multiplier; `POLARS_MAX_THREADS` set to the task's `num_cpus` to avoid oversubscription.
- **Backpressure**: cap in-flight tasks per stage by object-store and memory budgets; reduce tasks start only when inputs ready.
- Polars **streaming engine** for large per-task pipelines (scan→filter→agg) to bound memory.
- Ray object store spilling configured (spill dir on node-local volume in k8s).
- OOM handling: Ray OOM-killed tasks retried with **split input** (halve partition) up to N times before failing the query.
- Driver protection: `collect()` guarded by `max_collect_bytes`; suggest `write_iceberg`/`iter_batches` for large results.

### 7.11 Observability
- **EXPLAIN**: logical (pre/post optimization), physical stage DAG, Iceberg pruning report.
- **EXPLAIN ANALYZE / `collect(profile=True)`**: per stage & operator — wall time, task count, retries, rows/bytes in/out, shuffle bytes, spill bytes, peak memory estimate, skew (max/median task time); exportable as JSON and rendered as a text tree (and HTML in notebooks).
- **Metrics** (Prometheus via Ray): queries_total/failed, query_duration, stage_duration, tasks_retried, bytes_read/written, files_pruned, shuffle_bytes, commit_retries.
- **Logging**: structlog JSON with `query_id/stage_id/task_id/attempt`; worker logs collected by Ray; log level per module.
- **Query history**: last N profiles kept in session; optional persistence to an Iceberg table (`polaray_system.query_log`) — later.

### 7.12 Fault tolerance
- Ray task `max_retries` with exception classification (transient S3/network → retry; user errors → fail fast).
- Lineage reconstruction of lost shuffle blocks (Ray default) with node failure.
- Idempotent, attempt-unique output files; commit only by driver; cleanup on failure.
- Driver failure → query fails, uncommitted files left as orphans → `remove_orphan_files` maintenance.
- (Optional, Q22) stage checkpointing to S3 for very long jobs.

### 7.13 Kubernetes / KubeRay
- Docker image: `python:3.12-slim` (or `rayproject/ray:<ver>-py312` base) + project wheel installed by `uv`.
- KubeRay operator via Helm; `RayCluster` with head + autoscaling worker group(s) (min/max replicas, CPU/memory requests/limits, `/dev/shm` sizing for object store), `RayJob` for batch ETL submission, `RayService` not needed.
- MinIO/catalog creds via k8s `Secret` → env vars; config via `ConfigMap`.
- Local dev cluster on **kind** with the image side-loaded (`kind load docker-image`).
- Ray dashboard + Prometheus scraping (optional Grafana dashboards).

---

## 8. Configuration (sketch)

```toml
[catalog]
name = "rest"
uri = "http://localhost:8182"      # in-cluster: http://host.docker.internal:8182
warehouse = "s3://warehouse/"

[s3]
endpoint = "http://localhost:9100"
access_key_id = "${POLARAY_S3_ACCESS_KEY}"
secret_access_key = "${POLARAY_S3_SECRET_KEY}"
region = "us-east-1"
path_style_access = true

[ray]
address = "auto"           # "local" for in-process local cluster
namespace = "polaray"

[execution]
target_split_bytes = 134217728
target_partition_bytes = 268435456
shuffle_partitions = "auto"
broadcast_threshold_bytes = 67108864
max_task_retries = 3

[write]
target_file_size_bytes = 536870912
compression = "zstd"
commit_retries = 5

[observability]
log_format = "json"        # or "console"
log_level = "INFO"
metrics = true
```

---

## 9. Testing strategy

| Layer | What | Where |
|---|---|---|
| Unit | IR, type inference, optimizer rules, SQL translation, partition transforms (bucket hash vs pyiceberg), split planning | `tests/unit`, no network |
| Integration | Live REST catalog + MinIO: scan planning numbers, read correctness, create/write/delete/merge, commit conflicts | `tests/integration`, marker `@pytest.mark.integration`, dedicated test namespace (Q19) |
| Distributed | Local Ray cluster (multi-worker) — shuffles, retries (fault injection), OOM split | `tests/distributed` |
| Differential | Same query: distributed engine vs plain Polars on identical data → assert frame equality (Hypothesis-generated data for joins/aggs/windows) | `tests/differential` |
| SQL | Query corpus → compare with DataFrame API / Polars SQL / DuckDB (optional) | `tests/sql` |
| K8s smoke | RayJob on kind running an end-to-end ETL against the real catalog | Phase 8 |
| Benchmarks | NYC taxi + TPC-H-like generated tables (SF1/SF10) | `benchmarks/` |

All tests run inside the project venv: `uv run pytest ...`.

---

## 10. Phased implementation

Each phase ends with: tests green, `TRACKER.md` updated (completed/deferred), `COMMANDS.md` updated, short demo (notebook or script). **No git commits until you say "start".**

### Phase 0 — Bootstrap & connectivity *(small)*
- Create `.venv` with Python 3.12 (`py -3.12 -m venv .venv`), activate it, `pip install uv` **inside the venv**; then `pyproject.toml` (src layout, dependency groups; `uv` itself listed in the `dev` group so `uv sync` keeps it), `uv.lock`.
- Dependencies incl. `ipykernel`; register a Jupyter kernel for the venv.
- ruff / mypy / pytest / pre-commit config; `.gitignore`, `.env.example`, `polaray.example.toml`.
- `config.py` (pydantic-settings), `observability/logging.py` skeleton.
- **Connectivity smoke script**: list namespaces, load `nyc.yellow_tripdata`, print schema/partition spec/snapshots, read one file from MinIO.
- **Exit criteria**: `uv run pytest` passes a trivial suite; smoke script prints table metadata.

### Phase 1 — Iceberg read foundation (single process) *(medium)*
- Catalog wrapper, table resolution, schema mapping Iceberg ↔ Arrow ↔ Polars.
- Expression IR (filters subset) + `to_iceberg()` / `to_polars()`.
- Scan planner: snapshot selection (id/timestamp/ref), manifest/partition/metrics pruning, delete-file guard, split planning (row-group splits + bin-packing), planning report.
- Worker-side split reader (field-id projection, row-group stats pruning, residual filter) — run in-process.
- **Exit**: read `nyc.yellow_tripdata` with filters/projection; pruning report shows reduced files/row groups; result equals `pyiceberg` `scan().to_arrow()` for the same filter.

### Phase 2 — Logical plan, API, optimizer, local executor *(large)*
- Full expression IR (scalar fns, aggs, window exprs, when/then), type inference.
- Logical nodes + `DistFrame` lazy API (filter/select/with_columns/group_by/agg/join/sort/limit/unique/union/window via `.over()`).
- Rule optimizer (§7.3 rules 1–5) + `explain()`.
- Physical operators + **local executor** (in-process Polars) = reference engine.
- **Exit**: rich unit tests; API queries on the taxi table run locally; explain shows pushdowns.

### Phase 3 — Distributed execution on Ray (narrow ops) *(large)*
- Physical planner → stage DAG; partitioning model.
- Ray executor: scan/filter/project/with_columns/limit stages, operator fusion, `collect`/`to_arrow`/`iter_batches`.
- Task resource sizing, `POLARS_MAX_THREADS`, retries & error classification, cancellation.
- Session `ray.init` modes: local, existing cluster address, Ray Client.
- Basic per-stage profiling + structured logging with ids.
- **Exit**: distributed scan of taxi table across ≥4 Ray workers; differential tests pass; fault-injection test (killed task) recovers.

### Phase 4 — Shuffles & distributed operators *(large)*
- Hash shuffle (map → P blocks → reduce), range shuffle (sampling), broadcast exchange, exchange elimination.
- Two-phase aggregation, shuffle-hash join, broadcast join (all join types), global sort, TopN, distinct, window functions (partition_by shuffle + local `over`/rolling, global-window fallback).
- Stats-based broadcast selection, auto shuffle partitions.
- **Exit**: differential tests for joins/aggs/windows/sorts (Hypothesis) pass on multi-worker Ray; taxi benchmarks recorded.

### Phase 5 — Iceberg writes (CoW) & snapshot management *(large)*
- Create table / CTAS (schema, partition spec, sort order, properties); partition transforms in Polars (validated vs pyiceberg).
- Distributed Parquet writer + `DataFile` stats; append, full overwrite, dynamic partition overwrite, overwrite-by-filter.
- CoW `delete`, `update`, `merge` (with file-level pruning of affected files).
- Commit protocol (single snapshot, optimistic retries, conflict validation, cleanup).
- Snapshot management: time travel, history, tags/branches, rollback, expire snapshots; orphan cleanup; compaction (per Q15).
- **Exit**: integration tests on a test namespace — write → read back equality, delete/update/merge correctness, concurrent-commit retry test, time travel to pre-write snapshot.

### Phase 6 — SQL layer (sqlglot) *(medium-large)*
- Parser/qualifier with catalog-backed schema, translator to logical plan, function mapping.
- SELECT surface (joins, CTEs, subqueries, windows, set ops), `EXISTS/IN` → semi/anti.
- DDL/DML: CREATE TABLE [AS], INSERT INTO/OVERWRITE, DELETE, UPDATE, MERGE INTO, time travel clauses, EXPLAIN [ANALYZE].
- Temp views, mixing SQL and API.
- **Exit**: SQL corpus tests (≥80 queries) equal to API/Polars results.
- **Done (2026-11-29)**: Spark dialect via sqlglot → DistFrame calls (`src/polaray/sql/`); 104-query corpus equal to Polars SQL / Polars references on both engines; DDL/DML/time travel against hermetic and live catalogs. Gaps tracked in TRACKER.md.

### Phase 7 — Profiling, metrics, memory management (hardening) *(medium)*
- EXPLAIN ANALYZE / QueryProfile (text + JSON + notebook HTML), skew indicators.
- Prometheus metrics via `ray.util.metrics`; optional OpenTelemetry spans.
- Memory: size-based task resource requests, backpressure, streaming engine selection, OOM → split-and-retry, `max_collect_bytes`, spill config.
- **Exit**: profile of a join+agg query shows per-operator stats; metrics visible on Ray dashboard/Prometheus; OOM-retry test passes.
- **Done (2026-11-29)**: `observability/profiler.py`, `metrics.py`, `tracing.py`, `memory/budget.py`, executor changes; exit criteria verified in a Linux container (Windows Smart App Control blocks Ray here). Per-operator stats come from profile mode (Polars 2.2 dropped `LazyFrame.profile()`); OOM recovery re-runs the query with half-size partitions and stops when the tasks cannot shrink. Also fixed Ray block serialization on Linux (view-typed Arrow → `large_string`).

### Phase 8 — Kubernetes / KubeRay deployment *(medium)*
- Dockerfile (multi-stage, uv), image build, kind cluster config, KubeRay operator install (Helm), `RayCluster` (autoscaling worker group), `RayJob` for ETL, Secrets/ConfigMaps, object-store `/dev/shm`, spill volume.
- `polaray submit` CLI (RayJob or Ray Jobs API).
- Optional Prometheus/Grafana manifests.
- **Exit**: end-to-end ETL (read taxi → aggregate → write new Iceberg table) runs as a RayJob on kind with autoscaling from min→max workers.

### Phase 9 — Performance, robustness, docs & release *(medium, ongoing)*
- Benchmarks (NYC taxi, TPC-H-like SF1/SF10) vs single-node Polars (and optionally Spark).
- Skew handling (salting), push-based shuffle pre-merge, distributed manifest planning, adaptive partition coalescing (AQE-lite), footer caching.
- Docs site (mkdocs), examples, notebooks, CONTRIBUTING, license, GitHub Actions CI (lint, unit, docker-compose integration), packaging & versioning.

### Phase dependency graph
```
P0 → P1 → P2 → P3 → P4 ─┬→ P5 ─┬→ P6
                        │      └→ P8 (can start after P3 for infra, finalize after P5)
                        └→ P7 (incremental from P3, finalized after P5)
                                       → P9
```

---

## 11. Deliverables tracking
- `TRACKER.md` — per-phase task checklist with **Completed / In-progress / Deferred** (+ reason) sections.
- `COMMANDS.md` — every shell command executed, in order, with purpose.

## 12. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Ray on native Windows is limited (single-node only, some features beta). | Develop/unit-test locally on Windows; run multi-node and k8s tests in Linux containers / kind (or WSL2 per Q2). |
| pyiceberg write internals (DataFile stats, transaction snapshot producers) are partly private APIs and change between versions. | Isolate in `iceberg/writer.py` & `commit.py`, pin version in lock, contract tests per upgrade. |
| Bucket transform must match Iceberg Murmur3 exactly. | Property-test our Polars implementation against pyiceberg's transform functions. |
| Polars expression coverage vs SQL semantics (null ordering, integer division, string collation). | Documented semantics; SQL corpus differential tests. |
| Large shuffles exhaust object store. | Partition sizing, backpressure, spill dirs, push-based pre-merge (P9). |
| Host reachability from kind pods to `<host>` (catalog & MinIO). | Validate in P0 from host, in P8 from pods; use host IP/DNS rather than `localhost`. |
| Commit conflicts with concurrent writers. | Single writer assumed (Q16); simple retry + clear error. |
| **Windows Application Control (Smart App Control) on this PC** blocks some unsigned binaries: console-script `.exe` shims (`pytest.exe`, `jupyter-kernelspec.exe`) and mypy's `librt` DLL persistently; other native modules (pyarrow `_dataset`) only on first load. | Always invoke tools as `uv run python -m <tool>`; type checking uses **ty** instead of mypy; if a first-load block appears, re-run. Linux containers/CI are unaffected. |
| **Low free RAM locally** (15.8 GB total, ~2.5 GB free; Ray got 1.6 GB + 725 MB object store). | Keep local Ray tests small (`num_cpus=4`, small data); in Phase 8 stop the unrelated `temporal-poc` kind cluster if needed, and size `polaray` kind workers conservatively. |
| REST server returns `s3.endpoint=http://localhost:9100` in table config — wrong inside pods. | `polaray.iceberg.catalog.load_table` always applies client-side S3 settings (implemented & tested in P0). |
| More Application Control blocks (Phase 1): SQLAlchemy Cython modules and hypothesis `_native` (persistent); `pyroaring` (first load only). | SQLAlchemy built from source as pure Python (`[tool.uv] no-binary-package` + `DISABLE_SQLALCHEMY_CEXT=1`); hypothesis removed until Phase 4. |
| pyiceberg `PyArrowFileIO` mangles Windows `file:///C:/…` URIs (local warehouses only). | Local test catalog uses `FsspecFileIO`; polaray's reader resolves local URIs via `pyarrow.fs.FileSystem.from_uri`. S3 unaffected. |
| Iceberg vs Polars NaN semantics (Polars orders NaN above all numbers). | Row-group pruner never prunes `>`, `>=`, `!=` on floats; the full predicate is re-applied unless the partition proves it. |
| The local REST catalog (iceberg-rest 1.6 reference image) rejects `remove-snapshots` updates with more than one id. | `expire_snapshots` commits one snapshot id per commit (works on every REST server). |
| Exact partition transforms (bucket/truncate/time) need `pyiceberg-core` (Rust) on workers. | Runtime dependency via `pyiceberg[pyarrow,pyiceberg-core]`; first-load Application Control block observed once locally. |
| Ray 2.60 enables token auth by default (token in `~/.ray/auth_token`). | Handle in session/KubeRay config (Phase 3/8). |

## 13. Definition of "production-grade" for v1
Typed public API with docstrings, ≥85% unit coverage on core modules, differential test suite, integration suite against real catalog, structured logs & metrics, documented config, container image + KubeRay manifests, reproducible env via `uv.lock`, CI pipeline, Apache-2.0 license (Q8).

## 14. Glossary
- **Split**: unit of scan work (whole file, row-group range, or bin-packed set of small files).
- **Stage**: set of tasks running the same fused operator pipeline between exchanges.
- **Exchange**: data redistribution (hash/range/broadcast/single).
- **CoW**: Copy-on-Write — modified data files are fully rewritten; no delete files.

---

## 15. Confirmed decisions (2026-11-28)

| # | Topic | Decision |
|---|---|---|
| 1 | Host | Catalog + MinIO reachable from this PC and from kind pods. Locally: catalog `http://localhost:8182`, MinIO `http://localhost:9100` |
| 2 | Dev platform | Native Windows for dev/unit tests; Linux containers/kind for multi-node |
| 3 | K8s target | New kind cluster `polaray`; install kind + helm (Phase 8) |
| 4 | uv install | `py -3.12 -m venv .venv` → activate → `pip install uv` inside the venv |
| 5 | Python | 3.12 |
| 6 | Container registry | Local only (`kind load docker-image`) |
| 7 | Credentials | `.env` (gitignored) locally, k8s Secret in cluster |
| 8 | Name / license | `polaray`, Apache-2.0 |
| 9 | Scale | Up to ~1 TB tables, 4–32 workers |
| 10 | Expressions | Own Polars-like IR + `pl.Expr` escape hatch |
| 11 | API | Lazy-only |
| 12 | SQL dialect | Spark SQL |
| 13 | Write ops | append, overwrite (full/dynamic/by-filter), delete, update, merge — all CoW |
| 14 | Table mgmt | create/CTAS/drop, schema evolution, partition evolution |
| 15 | Snapshot/maintenance | time travel, tags/branches, rollback, expire, orphan cleanup, compaction |
| 16 | Concurrency | **Single writer per table for now** (simple retry; multi-writer validation deferred) |
| 17 | Format version | v2 |
| 18 | Test data | `nyc.yellow_tripdata` read-only; tests write to namespace `polaray_test` |
| 19 | Windows | ranking, lag/lead, cumulative, rolling ROWS frames; RANGE where Polars supports |
| 20 | Joins | inner/left/right/full/semi/anti/cross; asof deferred |
| 21 | Fault tolerance | Ray retries + lineage; no S3 stage checkpointing in v1 |
| 22 | Observability | Ray dashboard + Prometheus; Grafana optional; OTel off by default |
| 23 | Interfaces | Python library + CLI; no REST job server in v1 |
| 24 | CI | docker-compose (REST catalog + MinIO) + GitHub Actions in Phase 9 |
| 25 | Phase gating | Pause for review at end of each phase |
| 26 | Benchmarks | NYC taxi + TPC-H-like vs single-node Polars |
| 27 | Notebooks | ipykernel + registered kernel; no JupyterLab |
| 28 | Git | Nothing committed until "start"; then one commit per completed phase on `main` |
