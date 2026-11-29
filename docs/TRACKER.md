# Task Tracker

Legend: `[x]` completed · `[~]` in progress · `[ ]` pending · `[-]` deferred (see Deferred section for reason)

Last updated: 2026-11-28 (Phase 5 complete)

---

## Planning
- [x] Inspect workspace & local tooling (Python 3.12.10, Docker, kubectl present; uv/kind/helm missing)
- [x] Draft `plan.md` v0.1 (phased plan, architecture, open questions)
- [x] Create `TRACKER.md` and `COMMANDS.md`
- [x] Collect answers to open questions → `plan.md` v1.0 (§15 confirmed decisions)

## Phase 0 — Bootstrap & connectivity ✅ (awaiting review)
- [x] Discover endpoints: catalog `http://localhost:8182` (container 8181), MinIO `http://localhost:9100`
- [x] `.venv` via `py -3.12 -m venv`, `pip install uv` inside venv (uv 0.13.10)
- [x] `pyproject.toml` (src layout, `uv_build`, groups `dev` + `notebook`, `uv`/`pip` kept in dev group), `uv.lock`, `.python-version`
- [x] Resolved stack: polars 2.2.0, pyarrow 26.0.1, ray 2.60.1, pyiceberg 0.12.0, sqlglot 30.35.0, pydantic 2.14, ipykernel 7.4
- [x] Jupyter kernel `polaray` registered ("Python 3.12 (polaray)") → venv python
- [x] ruff / ty / pytest / pre-commit config, `.gitignore`, `.env.example`, `.env` (local, gitignored), `polaray.example.toml`
- [x] `polaray.config` (pydantic-settings: defaults < TOML < .env < env < kwargs; pyiceberg / Polars / pyarrow S3 adapters; secret redaction)
- [x] `polaray.observability.logging` (structlog console/JSON, `log_context` for query/stage/task ids)
- [x] `polaray.iceberg.catalog` (`connect_catalog`, `load_table` with client-side S3 override)
- [x] `polaray` CLI (`version`, `config`, `catalog-check`)
- [x] `scripts/smoke_connectivity.py` — catalog, metadata, scan planning (62 files / 41.2M rows / 679 MiB, 0 delete files), pyarrow + Polars S3 reads, created namespace `polaray_test`
- [x] `scripts/smoke_ray.py` — local Ray cluster, Polars in remote tasks, Arrow via object store
- [x] Tests: 18 unit + 5 integration = 23 passing; ruff + ty clean
- [x] `pre-commit install` (ruff check, ruff format, ty) — done with first commit
- [x] LICENSE (Apache-2.0, official text) — added with first commit

## Phase 1 — Iceberg read foundation ✅ (awaiting review)
- [x] Type mapping Iceberg ↔ Polars (both directions, nested, v2 timestamp rules) + Arrow via pyiceberg — `plan/types.py`
- [x] Expression IR: Polars-like builders, SQL repr, structural equality, pickling, literal coercion/binding with column suggestions — `plan/expressions.py`
- [x] IR → pyiceberg filter conversion (inclusive vs exact, lossy-literal guard, NULL/NaN rules) — `iceberg/expr_convert.py`; compact renderer — `iceberg/render.py`
- [x] Snapshot selection: id / `as_of` timestamp / branch or tag ref; time travel uses the snapshot schema, current & branch reads use the current schema — `iceberg/snapshots.py`
- [x] Scan planner with measured stages: manifest-list → partition (hidden partitioning, per spec) → file metrics → delete-file guard → residual-free detection — `iceberg/scan_planner.py`
- [x] Split planning: row-group cuts from manifest `split_offsets`, contiguous byte ranges, first-fit-decreasing bin packing, `min_splits` fan-out — `iceberg/splits.py`
- [x] Row-group stats pruning (conservative for floats; tz/date alignment; all-null groups) — `iceberg/pruning.py`
- [x] Worker split reader: field-id projection (renamed/added columns), name-mapping fallback, promotion casts, residual filter, skips predicate-only columns for residual-free files, read metrics — `iceberg/reader.py`
- [x] In-process scan driver + `ScanResult.summary()` — `iceberg/scan.py`; S3/local FS resolution — `iceberg/io.py`
- [x] `PlanningReport` (text + dict): files/bytes/records per pruning stage, projected-bytes estimate, splits
- [x] `scripts/phase1_demo.py` — live nyc demo; **matches pyiceberg's reader row-for-row**
- [x] Tests: 110 unit (hermetic SQLite catalog + local warehouse) + 10 integration = **120 passing**; ruff + ty clean
- [-] Nested-field rename projection (top-level fields resolved by id; nested structs cast by name)
- [-] Polars-native Parquet fast path (pyarrow read → zero-copy Polars today) — Phase 7
- [-] Distributed manifest planning / footer caching — Phase 9
- [-] Delete guard on a real merge-on-read table (verified via proxy manifest) — when such a table exists

## Phase 2 — Logical plan, API, optimizer, local executor ✅ (awaiting review)
- [x] Expression IR extended — `FunctionCall` registry (math, string, temporal, rank/lag/cum/rolling), `Case` (when/then/otherwise), `AggExpr`, `WindowExpr` (`.over(partition…, order_by=…)`), `Wildcard` (`all()/cols()/exclude()`), analysis helpers (row-dependence, aggregation, substitution) — `plan/expressions.py`, `plan/functions.py`
- [x] Type inference: each node's semantics defined once (`apply` on LazyFrames) → schema = `apply` on empty frames, so planned schema ≡ executed schema — `plan/logical.py`
- [x] Logical nodes: IcebergScan, InMemoryScan, Filter, Project, WithColumns, Aggregate, Join (inner/left/right/full/semi/anti/cross), Sort, TopN, Limit, Distinct, Union
- [x] Optimizer (fixed point + final pruning) — constant folding & boolean simplification; filter merging; predicate pushdown with substitution through projections, aggregate keys, join side/type rules (incl. shared-key both sides), union, distinct subset; barriers for windows and row-dependent predicates; limit pushdown (TopN, through row-wise projections, into scans/unions, limit merging); column pruning (scans keep ≥1 column); redundant-project removal — `optimizer/`
- [x] `explain(optimized=…, iceberg=…)` — plan tree, rules applied, Iceberg scan planning reports
- [x] Local executor (reference engine): optimized plan → one Polars LazyFrame; Iceberg scans with pushed columns/predicate/limit (slice-level early stop) — `execution/local.py`
- [x] `DistFrame` API: select / with_columns / filter(+kwargs) / sort / head / slice / unique / drop / rename / group_by(named keys).agg / len / join / union / concat / explain / execute / collect / to_arrow / count — `api/frame.py`, `api/functions.py`
- [x] `Session`: from_config, lazy catalog, `table()` with time travel, from_polars/from_arrow, list namespaces/tables — `session.py`
- [x] Library logging stays quiet until `configure_logging()`
- [x] `scripts/phase2_demo.py` — live: Q2 revenue (10.8M rows) in ~1.2 s, window rank, limit early-stop
- [x] Tests: **193 passing** (179 unit incl. 25-query differential corpus vs plain Polars + optimizer on/off; 14 live integration); ruff + ty clean
- [-] Stage-based physical operators → Phase 3 (local executor compiles straight to one Polars plan; the distributed stage/exchange layer is where physical operators earn their keep)
- [-] Mixed ASC/DESC keys in a window `order_by`; list/explode functions; pivot/unpivot; raw `pl.Expr` escape hatch
- [-] Row-group-level early stop for `LIMIT` (currently per file slice) — Phase 7

## Phase 3 — Distributed execution on Ray (narrow ops) ✅ (awaiting review)
- [x] Physical plan model — IcebergScanStage / MemoryScanStage / MapStage (per-partition or gather) / MultiInputStage / UnionStage; `explain(physical=True)` — `physical/plan.py`
- [x] Physical planner — narrow ops fused into the producing stage (scan → filter → project = one task per split); Limit/TopN local per partition + global; vertical union = partition concat; wide ops gather (Phase 4 replaces with shuffles); size-based partitioning of in-memory frames — `physical/planner.py`
- [x] Operator templates: inputs replaced by `Placeholder(schema)` → small picklable tasks (never the pyiceberg Table) — `plan/logical.py`
- [x] Task bodies (scan / map / multi-input) returning `(Arrow table, TaskMetrics)`; Arrow through the object store, zero-copy Polars on both ends — `execution/tasks.py`
- [x] Ray executor — stage submission, limit-aware waves (early stop), `max_collect_bytes` guard, `iter_batches`, per-stage metrics & `profile()` — `execution/ray_executor.py`
- [x] Fault tolerance — Ray retries for worker crashes + transient `OSError`/timeouts; user errors fail fast as `ExecutionError` annotated with query/stage/task; outstanding tasks cancelled
- [x] Resources — `task_cpus` per task, `POLARS_MAX_THREADS` via runtime env
- [x] Ray modes — local cluster / `address="auto"` / `ray://` client (`execution/ray_runtime.py`); session owns & shuts down only Ray it started
- [x] Engine selection — `execution.engine` config, per-call `engine="local"|"ray"`; `Session` context manager / `close()`
- [x] Structured logs with `query_id` / `stage_id` / `task_id`
- [x] Tests: **240 passing** — Phase 2 differential corpus re-run on Ray vs local (25 queries), physical-planner unit tests, Iceberg-on-Ray, limit early stop, crash + transient fault injection, fail-fast errors, collect guard, iter_batches; live taxi tests on Ray (≥4 tasks per scan stage)
- [x] `scripts/phase3_demo.py` — live, 4 workers, results identical to local
- [-] Ray token auth for remote clusters (local cluster auto-generates a token) — Phase 8
- [-] Task memory requests / OOM split-retry — Phase 7
- **Known (by design until Phase 4):** wide operators gather all rows into one task, so e.g. the demo aggregation is slower on Ray (3.6 s warm) than locally (0.6 s); two-phase aggregation and shuffles fix this. → fixed in Phase 4 (0.33–0.44 s).

## Phase 4 — Shuffles & distributed operators ✅ (awaiting review)
- [x] Partitioning primitives — hash (`struct(keys).hash(seed) % n`, optional common-type casts) and range (sampled boundaries; binary-search fast path, exact sort-based general path); order-preserving blocks — `execution/partitioning.py`
- [x] Hash exchange fused into producer tasks (`num_returns = n + 1`): no extra hop; reducers get block *j* of every producer
- [x] Two-phase aggregation — sum/count/len/null_count/min/max/any/all/first/last/mean/var/std (+ expressions over them), deduped partials, dtype-exact final cast; non-decomposable (median/n_unique/quantile) shuffle raw rows; global aggregates gather only partials — `physical/aggregation.py`
- [x] Joins — broadcast small side when the join type allows (inner/left/semi/anti → right; inner/right → left; cross → smaller), else partitioned hash join with common key types (Int32↔Int64 etc.); all 7 join types
- [x] Global sort — sampled range shuffle on the first key + local sort (globally ordered partitions); TopN local+global
- [x] Distinct — hash shuffle on subset (keep first/last correct via order-preserving blocks); ordered distinct gathers
- [x] Windows — hash shuffle on common `PARTITION BY` (rank/lag/cum/rolling/agg-over, frame-order windows); global/mixed windows gather; row-dependent filters likewise
- [x] Exchange elimination — partitioning tracked through narrow ops and renames; aggregate→window/aggregate/distinct reuse; co-partitioned joins; one-sided reuse (shuffle only the other side)
- [x] Size-based decisions — auto shuffle partitions (`ceil(bytes / target_partition_bytes)`, ≥ parallelism, ≤ max), broadcast threshold on estimated bytes
- [x] Executor — partitions as block lists, per-call `num_returns`, sample → boundaries → range split, broadcast & partitioned join tasks
- [x] Tests: **337 passing** — 85-case randomized shuffle corpus on Ray (21 patterns × 2 forced configs × 2 seeds, nulls/NaN/skew/cast keys, plan-strategy assertions), 22 physical-planner tests, two-phase vs single-phase equivalence, Phase 2/3 suites unchanged
- [x] Benchmarks — `benchmarks/taxi_bench.py`, results in `benchmarks/RESULTS.md` (10.8 M trips: Ray ≈ local on this laptop; sort 7.3 s → 4.4 s after optimization)
- [x] `scripts/phase4_demo.py` — live: two-phase agg, exchange-reusing join, partitioned window; Ray ≤ local, identical results
- [-] Hypothesis-based property tests — still blocked by Application Control (`_native`); seeded randomized corpus used instead; revisit in Linux CI (Phase 9)
- [-] Skew handling (salting / split heavy keys) — Phase 9 (heavy-hitter key tested for correctness only)
- [-] Runtime-statistics planning (AQE-lite: gather tiny sorts, coalesce partitions) — Phase 9
- [-] Cross-machine hash stability relies on one Polars build per cluster (single image in KubeRay) — documented

## Phase 5 — Iceberg writes (CoW) & snapshot management ✅ (awaiting review)
- [x] DDL — `create_table` from Polars schema (v2, zstd), partition builders `identity/bucket/truncate/year/month/day/hour`, sort orders, required columns, `create_namespace`, `drop_table(purge)`, `table_exists` — `iceberg/ddl.py`
- [x] Partition transforms with exact Iceberg semantics via pyiceberg's own (pyiceberg-core) transforms — **pyiceberg-core moved to runtime deps** (`pyiceberg[pyarrow,pyiceberg-core]`)
- [x] Distributed writer — schema alignment & validation, partition split, sort order, bin-packed files, pyiceberg Parquet writer (field ids + column metrics), deterministic retry-safe file names — `iceberg/writer.py`; write tasks on Ray with hash distribution by exact partition keys (one file per partition value per task)
- [x] Commit protocol — one snapshot per operation (fast-append / overwrite), retry with backoff on `CommitFailedException`, `ConcurrentModificationError` when replaced files changed, cleanup of written files on failure, snapshot summary (`polaray.operation`, query id, engine) — `iceberg/commit.py`
- [x] Writes — append (incl. to branches), full overwrite, overwrite-by-filter, dynamic partition overwrite, CTAS via `DistFrame.write_iceberg(mode=…)`
- [x] CoW DML — affected-file planning with strict evaluation (files fully matched by partition/metrics dropped without reading), rewrite jobs on Ray/thread pool, unchanged files left alone, NULL-safe predicates; `delete`, `update` (rows may move partitions), `merge` (matched update/update_all/delete with conditions, not-matched insert/insert_all with condition, duplicate-source-key check, key-based target pruning) — `iceberg/dml.py`, `api/table.py`
- [x] Snapshot management — time travel (id/timestamp/ref), tags, branches, rollback, rollback-to-timestamp, set-current, snapshots/history/refs frames — `iceberg/maintenance.py`
- [x] Maintenance — `expire_snapshots(older_than, retain_last)` keeping refs (one id per commit for REST-server compatibility), `remove_orphan_files` (reachable-set diff, safety window, dry run), `compact` (bin-pack small files per partition)
- [x] Tests: **361 passing** — 21 write/DML unit tests (each op vs Polars, retries, concurrent modification + cleanup, refs, expiry, orphans, compaction), Ray writes (partition-grouped files, DML parity, write survives worker crash), live MinIO lifecycle in `polaray_test` (temp table, purged)
- [x] `scripts/phase5_demo.py` — live on Ray: CTAS (192 files = 24 h × 8 buckets), hour-aligned delete without reading, CoW delete/update/merge, tag, compaction, expiry, orphan scan
- [-] Multi-writer serializable conflict validation (only replaced-file liveness is checked) — single writer by decision (Q16)
- [-] Overwrite-by-filter does not validate that new rows satisfy the filter (Spark `replaceWhere` does)
- [-] MERGE source is collected on the driver and broadcast to rewrite tasks — fine for change sets, not for huge sources
- [-] Schema evolution / partition evolution API (pyiceberg supports it directly: `table.update_schema()` / `update_spec()`) — wrapper deferred
- [-] Compaction commits as `overwrite` (pyiceberg has no public `replace` producer); tagged via `polaray.operation=compact`

## Phase 6 — SQL layer (Spark SQL dialect) ✅ (awaiting review)
- [x] `sql/scope.py` — alias-prefixed internal columns (`o.id`), case-insensitive resolution, ambiguity errors, USING keys first in `*`, star duplicates named `alias.col`
- [x] `sql/expressions.py` — operators, generic `negate` flag (NOT LIKE/IN/BETWEEN), LIKE fast paths, CASE/IF, non-strict CAST + typed DATE/TIMESTAMP literals, EXTRACT, ~60 functions, aggregates (+FILTER, COUNT DISTINCT null-safe), windows (rank/row_number/lag/lead/first/last, ROWS frames → rolling/cumulative, mixed ASC/DESC keys via descending dense rank — any dtype)
- [x] `sql/translator.py` — SELECT (joins incl. comma→inner, USING, semi/anti), WHERE subqueries (IN/NOT IN/EXISTS → semi/anti, scalar → cross join), GROUP BY/HAVING/ORDER BY (ordinals, aliases), DISTINCT, CTEs, VALUES (constant expressions), set ops (nulls_equal joins), time travel (`VERSION AS OF` id/tag, `TIMESTAMP AS OF`); CREATE TABLE/CTAS/TEMP VIEW (partition transforms, TBLPROPERTIES, NOT NULL), INSERT INTO/OVERWRITE/VALUES, DELETE, UPDATE, MERGE, DROP, DESCRIBE, SHOW, USE, EXPLAIN [ANALYZE], multi-statement scripts
- [x] `Session.sql/register/unregister/use/views`; IR `Cast(strict=)`, `Join(nulls_equal=)`, `dt.total_days`; ruff N802 ignore for sql/expressions.py
- [x] Spark type semantics: `TIMESTAMP` = zoned (Iceberg `timestamptz`), `TIMESTAMP_NTZ` = naive
- [x] Tests: **716 passing** (full suite incl. live) — 104-query corpus vs Polars SQL / Polars refs + API/error tests; 21 statement tests on a hermetic catalog; corpus + SQL DML on Ray under default and forced-shuffle planning (207); live SQL vs DataFrame API on the taxi table, SQL write lifecycle in `polaray_test`, SQL on Ray
- [x] `scripts/phase6_demo.py` — live on Ray: analytics with EXPLAIN pushdowns, CTE+windows, temp view from the API, CTAS (192 files), CoW DELETE/UPDATE/MERGE, time travel, SHOW, DROP PURGE
- [x] **Review (2026-11-29)** — probed Spark semantics with targeted queries; fixed:
  - **data loss**: `INSERT OVERWRITE t PARTITION (c = v) …` ignored the clause and replaced the whole table → static values fill `c` and only `c = v` rows are replaced; `PARTITION (c)` → dynamic partition overwrite; `INSERT INTO … PARTITION (c = v)` fills `c`
  - `COUNT(*)`/`COUNT`/`COUNT(DISTINCT)`/`COUNT_IF`/`RANK`/`DENSE_RANK` were `UInt32` and wrapped below zero (`COUNT(*) - 1000` → 4294966300) → BIGINT
  - `%` and `DIV` floored (Polars) instead of truncating; `/`, `%`, `DIV` by zero gave inf instead of NULL; `ROUND` was half-to-even instead of HALF_UP
  - `NOT IN (…, NULL)` / `NOT IN (subquery with a NULL)` returned rows (must return none); `x NOT IN (empty subquery)` keeps every row
  - scalar subquery with no rows dropped every outer row; with several rows it multiplied them → NULL / execution error
  - windows with `ORDER BY` used a ROWS frame; Spark's default is `RANGE … CURRENT ROW` where ties share a value → helper columns computed in stages (Polars evaluates nested windows per outer group); `SUM(1) OVER (…)` gave 1; running SUM/MIN/MAX went NULL at NULL rows; Spark null ordering (ASC nulls first, DESC nulls last, explicit NULLS FIRST/LAST); `RANGE n PRECEDING` now rejected instead of silently computed as ROWS
  - `LTRIM`/`RTRIM` trimmed both sides; `TRIM(LEADING|TRAILING c FROM s)`; `SUBSTRING` negative start; LIKE `\_` / `\%` escapes and `ESCAPE 'c'`; `||` was unsupported
  - `HAVING` on select aliases; DELETE/UPDATE with `IN (subquery)` (materialized); `CREATE TABLE … COMMENT` (was a crash); `LOCATION` and CTAS with a column list rejected clearly
  - statement splitting via the sqlglot tokenizer (quotes inside comments, leading comments before SHOW/EXPLAIN)
  - tests: `tests/unit/test_sql_semantics.py` (75, incl. a brute-force reference for ROWS/RANGE frames over random data with ties and NULLs) and 5 more statement tests
  - verified: ruff/ty clean; the 372 unit tests that need no partitioned Iceberg writes pass (corpus + semantics); live read tests (16) pass; reviewed DML paths checked on an unpartitioned table. **Not re-run yet**: partitioned-write tests (`test_sql_statements`, `test_writes`, `test_scan_local`, `test_session_iceberg`), Ray tests, live write tests — Windows Smart App Control started blocking `pyiceberg_core_rust.pyd` and `raylet.exe` at ~10:40
- [-] `QUALIFY`, `LATERAL VIEW`/`explode`, `PIVOT`, `GROUPING SETS/ROLLUP/CUBE`, correlated scalar subqueries, non-equi join conditions beyond inner filters — not needed for core ETL yet
- [-] `WHEN NOT MATCHED BY SOURCE` in MERGE; multiple `WHEN MATCHED THEN UPDATE` clauses
- [-] Persistent (catalog) views — temp views only
- [-] `ALTER TABLE` (schema / partition evolution) — tied to the deferred evolution API (Phase 5)

## Phase 7 — Profiling, metrics, memory management ✅ (2026-11-29)
Built while Windows Smart App Control blocks `raylet.exe` and `pyiceberg_core_rust.pyd`; Ray / partitioned-write / live checks then run in a Linux container (`scripts/linux_test.sh`, user's choice) — which also surfaced the Linux-only Arrow serialization bug below.
- [x] `observability/profiler.py` — `QueryProfile` (query / scans / stages / operators): wall + planning time, rows/bytes, tasks, shuffle bytes, per-stage wall (first task start → last task end), task-time sum/max/median, skew (max/median), peak task bytes, Polars engine per stage, OOM retries; `render()` text tree, `to_dict()`/`to_json()`, `_repr_html_()` (escaped)
- [x] Profile mode (`collect(profile=True)`, `DistFrame.profile()`, `execute(profile=True)`, `EXPLAIN ANALYZE`): each operator materialized on its own → exclusive time + rows in/out per operator (local: every logical node; Ray: per fused op in every task, aggregated per stage; joins' template op first). Polars 2.2 has no `LazyFrame.profile()` (its "monitoring" reports to Polars Cloud → not used)
- [x] Every query recorded: `ExecutionResult.query_profile`, `Session.history` (last `history_size`), `Session.last_profile`; failed queries recorded with status/error
- [x] `observability/metrics.py` — process registry (counters + histograms, label validation, `snapshot()`, `value()`, `to_prometheus()` text format with escaping and exact values), mirrored to `ray.util.metrics` when Ray is up (never breaks a query): queries, query/stage durations, tasks, OOM retries, bytes/rows read, files pruned (partition/metrics), shuffle bytes, commits/commit retries, files/records/bytes written; `observability.metrics=false` disables
- [x] `observability/tracing.py` — optional OpenTelemetry (`otel` extra; off by default): `polaray.query` span + post-hoc `polaray.stage` spans with real timestamps
- [x] `memory/budget.py` — size estimates (scan bytes x decompression factor, frame sizes, inherited downstream), Polars engine choice (`polars_engine`, `streaming_threshold_bytes`; local pipeline and every Ray task), Ray `memory` request per task (estimate x operator multiplier, floor, cap at a fraction of the smallest node), OOM classification, `smaller_partitions()`
- [x] Ray executor: per-stage in-flight cap (`max_inflight_tasks`, default 2 x parallelism) via `ray.wait`; memory requests on every task; OOM → re-plan with half-size partitions and re-run (`oom_retries`, recorded in the profile + metric); `ExecutionError.oom`; testing hook `fault_injection="oom_rows:<n>"`
- [x] OOM retry stops early when re-planning gives the same tasks (scan splits cannot go below one Parquet row group — the taxi files have ~736k-row row groups), with that reason in the error
- [x] Ray startup no longer counted as planning time in profiles
- [x] Ray runtime: `spill_dir`, `memory_usage_threshold`, `metrics_export_port` for local clusters; `max_collect_bytes` (existing) documented in `polaray.example.toml`
- [x] Fix: task bodies asked Ray for the node id even outside Ray, which tried to start Ray (60 s stall when run in-process)
- [x] Fix (since Phase 3, Linux only): Ray blocks were Arrow with view types (`string_view`), which Ray's Linux Arrow serializer rejects (tests raise; outside tests it silently falls back to IPC with a warning per block) — and a view-typed slice still references its parent's whole string buffers (1k-row slice of a 1M-row frame pickled 18 MB vs 34 KB). Blocks now use `CompatLevel.oldest()` (`large_string`), ~8 ms per 1M strings
- [x] Test fixes found on Linux: `test_writes` file-URI → path helper (`file:///tmp/...`); dynamic-partition test expectation (`dt.month_start()` keeps the time of day → `dt.truncate("1mo")`)
- [x] Tests: `tests/unit/test_observability.py` (13), `tests/unit/test_memory.py` (14); `tests/distributed/test_observability_ray.py` (10: profile of join+agg with per-operator stats, OOM split-and-retry, retry limit, no-progress stop, backpressure ordering, memory requests, streaming on Ray, Ray metrics mirror, Prometheus endpoint); `tests/integration/test_profile_live.py` (local + Ray on the taxi table); `scripts/phase7_demo.py`
- [x] Verified: ruff/ty clean; Windows: 398 unit tests (excl. partitioned-write files); Linux container: full suite 836 (unit + distributed + integration incl. live writes and the Phase 7 exit criteria: per-operator join+agg profile, OOM split-and-retry, Prometheus endpoint) — one run had a transient REST-catalog disconnect in `test_connectivity`, passed on re-run; `phase7_demo.py --engine ray` end to end
- [x] `scripts/linux_test.sh` — run tests / demos in a `python:3.12` container with the project venv in a docker volume
- [-] Per-operator stats need profile mode (Polars no longer exposes node timings); spill bytes not reported (Ray exposes them only via internal APIs)
- [-] OOM recovery re-runs the whole query (not just the failed task) — simple and correct for every stage type; task-level split is a Phase 9 refinement
- [-] Sub-row-group scan splits (row ranges inside one Parquet row group) so OOM retry can shrink scans of files with huge row groups — Phase 9
- [-] Query history persistence to an Iceberg table (`polaray_system.query_log`) — later, as planned

## Phase 8 — Kubernetes / KubeRay
- [ ] Install kind + helm; create kind cluster `polaray`
- [ ] Dockerfile, KubeRay operator (Helm)
- [ ] RayCluster (autoscaling), RayJob, Secrets/ConfigMaps
- [ ] `polaray submit` CLI
- [ ] End-to-end RayJob ETL on kind

## Phase 9 — Performance, robustness, docs & release
- [ ] Benchmarks (NYC taxi, TPC-H-like)
- [ ] Skew handling, push-based shuffle, distributed manifest planning, AQE-lite
- [ ] Docs, examples, notebooks, docker-compose + GitHub Actions CI, LICENSE, packaging

---

## Deferred (with reason)
| Item | Reason | Revisit |
|---|---|---|
| Merge-on-Read (position / equality deletes) | Out of scope by decision — CoW only | Post v1 |
| Multi-writer conflict validation | Single writer per table for now (Q16) | Post v1 |
| Streaming / incremental processing | Out of scope for v1 | Post v1 |
| Full cost-based join reordering | Rule/stats heuristics first | Phase 9+ |
| Non-REST catalogs | REST only for now; catalog layer abstracted | Post v1 |
| Asof joins | Deferred (Q20) | Post v1 |
| mypy | Blocked by Windows Application Control (`librt` DLL); replaced by `ty` | If policy changes / in Linux CI |
| hypothesis (property tests) | Native `_native` module blocked by Application Control; seeded randomized corpus used instead | Phase 9 (Linux CI) |
| Nested-field rename projection | Top-level field-id projection covers common evolution | On demand |
| Polars-native Parquet reader path | pyarrow + zero-copy conversion is correct and fast enough now | Phase 7 |
| Physical operator layer | Local engine compiles to one Polars plan; stages/exchanges arrive with Ray | Phase 3 |
| list/explode, pivot, `pl.Expr` escape hatch (mixed-direction window ORDER BY done in Phase 6) | Not needed for core ETL yet | On demand |
| Row-group-level LIMIT early stop | Slice-level stop already avoids most I/O | Phase 7 |
