# Task Tracker

Legend: `[x]` completed · `[~]` in progress · `[ ]` pending · `[-]` deferred (see Deferred section for reason)

Last updated: 2026-11-28 (Phase 3 complete)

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
- **Known (by design until Phase 4):** wide operators gather all rows into one task, so e.g. the demo aggregation is slower on Ray (3.6 s warm) than locally (0.6 s); two-phase aggregation and shuffles fix this.

## Phase 4 — Shuffles & distributed operators
- [ ] Hash / range / broadcast exchanges, exchange elimination
- [ ] Two-phase aggregation
- [ ] Shuffle-hash & broadcast joins (all supported types)
- [ ] Global sort, TopN, distinct
- [ ] Window functions
- [ ] Stats-based broadcast selection, auto shuffle partitions

## Phase 5 — Iceberg writes (CoW) & snapshot management
- [ ] Create table / CTAS, partition transforms (validated vs pyiceberg)
- [ ] Distributed Parquet writer + DataFile stats
- [ ] append / overwrite (full, dynamic, by-filter)
- [ ] CoW delete / update / merge
- [ ] Commit protocol (single writer: retry + cleanup)
- [ ] Snapshot mgmt: time travel, tags/branches, rollback, expire, orphan cleanup, compaction

## Phase 6 — SQL layer (Spark SQL dialect)
- [ ] Parser/qualifier with catalog schema provider
- [ ] SELECT surface (joins, CTEs, subqueries, windows, set ops)
- [ ] DDL/DML + time travel + EXPLAIN [ANALYZE]
- [ ] Temp views; SQL corpus tests

## Phase 7 — Profiling, metrics, memory management
- [ ] EXPLAIN ANALYZE / QueryProfile (text/JSON/HTML)
- [ ] Prometheus metrics, optional OTel
- [ ] Memory budgets, backpressure, streaming engine, OOM split-retry, max_collect_bytes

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
| hypothesis (property tests) | Native `_native` module blocked by Application Control; removed from dev deps | Phase 4 (pure-Python pin or Linux CI) |
| Nested-field rename projection | Top-level field-id projection covers common evolution | On demand |
| Polars-native Parquet reader path | pyarrow + zero-copy conversion is correct and fast enough now | Phase 7 |
| Physical operator layer | Local engine compiles to one Polars plan; stages/exchanges arrive with Ray | Phase 3 |
| Mixed-direction window ORDER BY, list/explode, pivot, `pl.Expr` escape hatch | Not needed for core ETL yet | On demand |
| Row-group-level LIMIT early stop | Slice-level stop already avoids most I/O | Phase 7 |
