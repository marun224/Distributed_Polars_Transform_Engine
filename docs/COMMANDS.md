# Command Log

Every shell command executed for this project, in order. Shell: PowerShell (Windows) unless noted.
Python/package/test commands run inside the project venv (`.\.venv\Scripts\Activate.ps1`, then `uv ...`).

> **Note (this PC):** Windows Application Control blocks venv console-script launchers such as
> `pytest.exe`. Always run tools as modules: `uv run python -m pytest`, `uv run python -m ruff`,
> `uv run python -m ty`. Native modules can also be blocked the first time they load; re-running fixes it.

---

## 2026-11-28 — Planning (read-only environment inspection)

| # | Command | Purpose |
|---|---------|---------|
| 1 | `Get-ChildItem -Force` | List workspace contents (empty) |
| 2 | `uv --version` | Check uv (not installed) |
| 3 | `python --version` | Check Python (3.12.10) |
| 4 | `kubectl version --client` | Check kubectl (v1.36.1) |
| 5 | `docker --version` | Check Docker (29.8.0) |
| 6 | `git --version` | Check git (2.55.0) |
| 7 | `kubectl config get-contexts` | List k8s contexts (`kind-temporal-poc` current) |
| 8 | `Get-Command kind,minikube,helm,k3d` | Check local cluster tools (none on PATH) |
| 9 | `py -0p` | List installed Python interpreters (3.12 only) |

## 2026-11-28 — Phase 0: bootstrap & connectivity

| # | Command | Purpose |
|---|---------|---------|
| 10 | `docker ps --format "table {{.Names}}\t{{.Image}}\t{{.Ports}}"` | Locate catalog/MinIO containers (catalog on host port 8182) |
| 11 | `Invoke-WebRequest http://localhost:{8181,8182}/v1/config` ; `Invoke-WebRequest http://localhost:9100/minio/health/live` | Probe REST catalog ports and MinIO health |
| 12 | `py -3.12 -m venv .venv` | Create project virtual environment (Python 3.12.10) |
| 13 | `.\.venv\Scripts\Activate.ps1` | Activate venv (prefix for all following commands) |
| 14 | `python -m pip install --upgrade pip uv` | Install uv inside the venv (uv 0.13.10, pip 26.3) |
| 15 | `mkdir -p src/polaray/{api,plan,optimizer,physical,execution,iceberg,sql,memory,observability} tests/{unit,integration} scripts notebooks examples deploy docs benchmarks` (bash) | Create project skeleton |
| 16 | `Set-Content .python-version "3.12"` | Pin interpreter for uv |
| 17 | `uv sync` | Resolve deps → `uv.lock`, install into `.venv` |
| 18 | `uv pip list` ; `uv run polaray version` | Verify installed versions and CLI |
| 19 | `uv sync` | Re-sync after raising lower bounds |
| 20 | `uv run python -m ipykernel install --user --name polaray --display-name "Python 3.12 (polaray)"` | Register Jupyter kernel for the venv |
| 21 | `uv run jupyter kernelspec list` | Verify kernel (blocked by Application Control → checked `kernel.json` instead) |
| 22 | `Get-Content $env:APPDATA\jupyter\kernels\polaray\kernel.json` | Confirm kernel points to venv python |
| 23 | `Copy-Item .env.example .env` | Create local (gitignored) env config |
| 24 | `uv run pytest tests/unit -q` | Run unit tests (blocked: `pytest.exe` launcher) |
| 25 | `uv run python -m pytest tests/unit -q` | Run unit tests as module (first-load DLL block, then pass) |
| 26 | `uv run --no-sync python -c "import <polars|pyarrow|pyiceberg|sqlglot|ray>"` | Isolate blocked DLL |
| 27 | `uv run --no-sync python -m ruff check src tests` | Lint |
| 28 | `uv run --no-sync python -m ruff format src tests` | Format |
| 29 | `uv run --no-sync python -m mypy` | Type-check (blocked: `librt\internal.pyd`) |
| 30 | `uv add --dev ty` ; `uv run --no-sync python -m ty check src` | Add + run ty type checker |
| 31 | `uv remove --dev mypy` | Drop mypy (unusable on this PC) |
| 32 | `uv run --no-sync python -m ty check` ; `uv run --no-sync python -m pytest tests/unit -q` | Type-check + unit tests (18 passed) |
| 33 | `uv run --no-sync python scripts/smoke_connectivity.py` | Connectivity smoke (1st run: pyarrow `_dataset` first-load block) |
| 34 | `uv run --no-sync python -c "import pyarrow.dataset, pyarrow._s3fs, pyarrow.parquet"` | Confirm pyarrow modules load on retry |
| 35 | `uv run --no-sync python scripts/smoke_connectivity.py` | Connectivity smoke — OK; created namespace `polaray_test` |
| 36 | `uv run --no-sync python scripts/smoke_ray.py` | Local Ray cluster + Polars tasks — OK |
| 37 | `Get-CimInstance Win32_ComputerSystem / Win32_OperatingSystem` | Check RAM/CPU (15.8 GB total, ~2.5 GB free, 8 CPUs) |
| 38 | `uv run --no-sync python -m ruff check src tests scripts --fix` ; `... ruff format src tests scripts` ; `... ty check src tests scripts` ; `... pytest -q` | Final checks — 23 passed, lint/types clean |

## 2026-11-28 — Phase 1: Iceberg read foundation

> Small file-editing helper snippets (bash heredocs) were run with the system Python 3.12 early in
> this phase; they only rewrite source text, no packages involved. Later ones use `.venv/Scripts/python.exe`.

| # | Command | Purpose |
|---|---------|---------|
| 39 | `grep` / `sed` over `.venv/Lib/site-packages/pyiceberg/...` (bash) | Study pyiceberg 0.12 scan planning, literals, schema & Arrow helpers |
| 40 | `uv add --dev "sqlalchemy>=2.0"` | SQLite-backed local Iceberg catalog for hermetic unit tests |
| 41 | `uv run --no-sync python -c "<expression IR smoke test>"` | Validate IR semantics on Polars 2.2 |
| 42 | `uv run --no-sync python -m ruff check/format src` ; `uv run --no-sync python -m ty check src --output-format concise` | Lint / format / type-check (iterated) |
| 43 | `uv run --no-sync python scripts/phase1_demo.py` | Live demo (1st run: `pyroaring` first-load block; then OK, pyiceberg cross-check MATCH) |
| 44 | `uv run --no-sync python -m pytest tests/unit/test_scan_local.py -q` | Local-catalog tests (blocked: SQLAlchemy Cython `_result_cy.pyd`, persistent) |
| 45 | `grep -rn DISABLE_SQLALCHEMY_CEXT_RUNTIME .venv/Lib/site-packages/sqlalchemy` ; `grep ... pyiceberg/catalog/memory.py` | Look for a runtime switch / non-SQLAlchemy catalog (none) |
| 46 | `uv sync --reinstall-package sqlalchemy` (pyproject: `no-binary-package` + `DISABLE_SQLALCHEMY_CEXT=1`) | Rebuild SQLAlchemy as pure Python (0 `.pyd` files) |
| 47 | `New-Item -ItemType File tests\__init__.py, tests\unit\__init__.py, tests\integration\__init__.py` | Make test dirs packages |
| 48 | `uv remove --dev hypothesis` | Hypothesis `_native` DLL blocked persistently; unused so far → deferred |
| 49 | `uv add --dev pyiceberg-core` ; `uv run --no-sync python -c "import pyiceberg_core"` | Needed by pyiceberg to write `day()`-partitioned test tables |
| 50 | `uv run --no-sync python -m pytest tests/unit -q --tb=short` | Unit tests (iterated to green: 110 passed) |
| 51 | `uv run --no-sync python -m pytest -q --tb=short` | Full suite incl. live integration — **120 passed** |
| 52 | `uv run --no-sync python -m ruff check src tests scripts --fix` ; `... ruff format ...` ; `... ty check src tests scripts` | Final lint / format / types — clean |
| 53 | `uv run --no-sync python scripts/phase1_demo.py [--no-verify]` | Final demo (planner estimates match bytes read) |

## 2026-11-28 — Git + GitHub (user approved: public repo `marun224/Distributed_Polars_Transform_Engine`)

| # | Command | Purpose |
|---|---------|---------|
| 54 | `gh --version` ; `gh auth status` ; `git config --global user.name/user.email` ; `Test-Path .git` | Check GitHub CLI login (marun224), git identity, repo state |
| 55 | `git init -b main` | Create repository on `main` |
| 56 | `git config user.name marun224` ; `git config user.email <id>+marun224@users.noreply.github.com` (id via `gh api user --jq .id`) | Repo-local author with GitHub noreply email |
| 57 | `gh api /licenses/apache-2.0 --jq .body \| Out-File LICENSE -Encoding ascii` | Official Apache-2.0 license text |
| 58 | `git config core.autocrlf false` ; `git add -A` ; `git add --renormalize .` | Stage files; LF line endings enforced by `.gitattributes` |
| 59 | `git check-ignore -v .env .venv polaray.toml` ; `git grep --cached -n -I -i -E "gho_\|ghp_\|github_pat_\|aws_secret\|PRIVATE\|@gmail\.com\|password\s*="` | Verify secrets are ignored; scan staged content |
| 60 | `uv run --no-sync python -m pre_commit install` ; `uv run --no-sync python -m pre_commit run --all-files` | Install hooks (ruff check, ruff format, ty) — all passed |
| 61 | `uv run --no-sync python -m pytest -q` | Pre-commit test run (1st: first-load DLL block; re-run: 120 passed) |
| 62 | `git commit -F <message file>` | Initial commit: Phase 0 + Phase 1 |
| 63 | `gh repo create Distributed_Polars_Transform_Engine --public --source . --remote origin --push --description "..."` | Create public GitHub repo and push `main` |

## 2026-11-28 — Phase 2: logical plan, API, optimizer, local executor

| # | Command | Purpose |
|---|---------|---------|
| 64 | `uv run --no-sync python -c "import inspect, polars as pl; ... inspect.signature(...)"` | Check Polars 2.2 signatures (over, rolling_*, rank, str/dt namespaces, join, unique, sort, top_k, concat) |
| 65 | `.venv/Scripts/python.exe -m ruff format/check src/polaray/plan` ; `... -m ty check src --output-format concise` | Lint / type-check extended IR (iterated through the phase) |
| 66 | `uv run --no-sync python <scratchpad>/ir_smoke.py` | Smoke-test windows, CASE, functions, wildcards against Polars |
| 67 | `uv run --no-sync python <scratchpad>/api_smoke.py` | End-to-end API check, optimizer on/off; confirm debug logs silent |
| 68 | `uv run --no-sync python -m pytest tests/unit/test_logging.py -q` | Logging still correct after quiet default |
| 69 | `uv run --no-sync python -m pytest tests/unit/test_optimizer.py tests/unit/test_frame_api.py -q --tb=short` | Optimizer + differential corpus (iterated: tolerant float compare) |
| 70 | `uv run --no-sync python -m pytest tests/unit/test_session_iceberg.py -q --tb=short` | Session over hermetic local Iceberg catalog |
| 71 | `uv run --no-sync python -m pytest tests/integration/test_api_nyc.py -q --tb=short` | Live taxi API tests (iterated: named group_by keys added) |
| 72 | `uv run --no-sync python scripts/phase2_demo.py` | Phase 2 demo (Git Bash run hit a console-encoding error; PowerShell run OK) |
| 73 | `uv run --no-sync python -m ruff check src tests scripts --fix` ; `... ruff format ...` ; `... ty check src tests scripts` ; `... pytest -q` | Final checks — clean, **193 passed** |
| 74 | `git add -A` ; `git commit -F <message file>` (venv active) | Phase 2 commit |
| 75 | `git push origin main` | Push Phase 2 (`6e17fac..6789cd3`) to GitHub (user approved) |

## 2026-11-28 — Phase 3: distributed execution on Ray

| # | Command | Purpose |
|---|---------|---------|
| 76 | `.venv/Scripts/python.exe -m ruff format/check src` ; `... -m ty check src --output-format concise` | Lint / type-check new physical + execution modules (iterated) |
| 77 | `uv run --no-sync python <scratchpad>/ray_smoke2.py` | First Ray run: `raylet.exe` first-launch block by Application Control; retry OK, results = local |
| 78 | `uv run --no-sync python -m pytest tests/unit/test_physical_planner.py -q` | Physical planner unit tests (no Ray) |
| 79 | `uv run --no-sync python -m pytest tests/distributed -q -p no:cacheprovider` | Distributed suite on a local 4-CPU Ray cluster (iterated) |
| 80 | `uv run --no-sync python -m pytest tests/integration/test_ray_nyc.py -q -p no:cacheprovider` | Live taxi tests on Ray |
| 81 | `uv run --no-sync python scripts/phase3_demo.py` | Phase 3 demo (4 workers, identical results, early-stop limit) |
| 82 | `uv run --no-sync python -m ruff check/format src tests scripts` ; `... ty check ...` ; `... pytest -q -p no:cacheprovider` | Final checks — clean, **240 passed** |
| 83 | `git add -A` ; `git commit -F <message file>` (venv active) | Phase 3 commit |
| 84 | `git push origin main` | Push Phase 3 (`6789cd3..42c156d`) to GitHub (user approved) |

## 2026-11-28 — Phase 4: shuffles & distributed operators

| # | Command | Purpose |
|---|---------|---------|
| 85 | `uv run --no-sync python -c "<polars agg dtype / std edge / hash stability checks>"` (×2 processes) | Confirm two-phase dtype consistency and cross-process hash determinism |
| 86 | `uv run --no-sync python <scratchpad>/part_smoke.py` | Hash/range partitioning correctness (all direction/null combos) |
| 87 | `uv run --no-sync python <scratchpad>/agg_smoke.py` | Two-phase aggregation == single-phase (iterated: partial dedupe) |
| 88 | `.venv/Scripts/python.exe -m ruff format/check src` ; `... -m ty check src --output-format concise` | Lint / type-check (iterated) |
| 89 | `uv run --no-sync python -m pytest tests/distributed -q -p no:cacheprovider` | Distributed suite on shuffles (1st: Ray `.options()` re-wrap bug; fixed) |
| 90 | `uv run --no-sync python -m pytest tests/unit -q --tb=line -p no:cacheprovider` | Unit suite after planner rewrite |
| 91 | `uv run --no-sync python -m pytest tests/unit/test_physical_planner.py -q -p no:cacheprovider` | Rewritten physical planner tests |
| 92 | `uv run --no-sync python -m pytest tests/distributed/test_shuffles.py -q -p no:cacheprovider` | Randomized shuffle corpus (85 cases) |
| 93 | `uv run --no-sync python benchmarks/taxi_bench.py --months 1/3 --repeat 2 --cpus 4` | Taxi benchmarks (4 runs; results consolidated in `benchmarks/RESULTS.md`) |
| 94 | `uv run --no-sync python <scratchpad>/range_fast.py` ; `<scratchpad>/q6_profile.py` | Verify fast range bucketing; profile global sort stages |
| 95 | `uv run --no-sync python scripts/phase4_demo.py` | Phase 4 demo (iterated: tie-breakers, rename/one-sided exchange reuse) |
| 96 | `uv run --no-sync python -m ruff check/format src tests scripts benchmarks` ; `... ty check ...` ; `... pytest -q -p no:cacheprovider` | Final checks — clean, **337 passed** |
| 97 | `git add -A` ; `git commit -F <message file>` (venv active) | Phase 4 commit |
| 98 | `git push origin main` | Push Phase 4 (`42c156d..403e440`) to GitHub (user approved) |

## 2026-11-28 — Phase 5: Iceberg writes (CoW) & snapshot management

| # | Command | Purpose |
|---|---------|---------|
| 99 | `grep` / `sed` over `.venv/Lib/site-packages/pyiceberg/{io/pyarrow.py,table/update/snapshot.py,table/__init__.py,expressions/visitors.py,...}` (bash) | Study pyiceberg 0.12 writer, snapshot producers, maintenance, strict evaluation |
| 100 | `uv run --no-sync python <scratchpad>/datafile_probe.py` | DataFile pickling/equality, FileIO class, `inspect` API |
| 101 | `uv remove --dev pyiceberg-core` ; `uv add "pyiceberg[pyarrow,pyiceberg-core]>=0.12"` | Exact partition transforms needed on workers → runtime dependency |
| 102 | `uv run --no-sync python <scratchpad>/writer_smoke.py` | Writer end-to-end (1st: pyiceberg_core first-load block; then OK) |
| 103 | `uv run --no-sync python -c "import pyiceberg_core"` (×3) | Confirm the first-load block cleared |
| 104 | `uv run --no-sync python <scratchpad>/dml_smoke.py local` ; `... ray` | Full write/DML/maintenance walk-through on both engines (iterated: spec_id quirk, test data) |
| 105 | `.venv/Scripts/python.exe -m ruff format/check src` ; `... -m ty check src --output-format concise` | Lint / type-check (iterated) |
| 106 | `uv run --no-sync python -m pytest tests/unit/test_writes.py -q -p no:cacheprovider` | Write/DML unit tests (iterated: MERGE insert binding fix) |
| 107 | `uv run --no-sync python -m pytest tests/distributed/test_writes_ray.py -q -p no:cacheprovider` | Ray write tests |
| 108 | `uv run --no-sync python -m pytest tests/integration/test_writes_live.py -q -p no:cacheprovider` | Live MinIO lifecycle (iterated: REST server single-id expiry limit) |
| 109 | `uv run --no-sync python -c "... s.list_tables('polaray_test')"` | Confirm no leftover test tables |
| 110 | `uv run --no-sync python scripts/phase5_demo.py --engine ray` | Phase 5 demo (iterated: distribution keys → 192 files instead of 731) |
| 111 | `uv run --no-sync python -m ruff check/format src tests scripts benchmarks` ; `... ty check ...` ; `... pytest -q -p no:cacheprovider` | Final checks — clean, **361 passed** |
| 112 | `git add -A` ; `git commit -F <message file>` (venv active) | Phase 5 commit |
| 113 | `git push origin main` | Push Phase 5 (`403e440..443b795`) to GitHub (user approved) |

## 2026-11-28/29 — Phase 6: SQL layer (Spark SQL via sqlglot)

| # | Command | Purpose |
|---|---------|---------|
| 114 | `uv run --no-sync python <scratchpad>/sqlglot_probe*.py` | Inspect sqlglot 30 Spark ASTs (NOT LIKE `negate` flag, EXTRACT, typed literals, MERGE, partition transforms) |
| 115 | `uv run --no-sync python -m pytest tests/unit/test_sql.py -q -p no:cacheprovider` | SQL corpus vs Polars SQL / Polars references (iterated: NOT LIKE, EXTRACT, typed literals, mixed-direction windows, USING `*` order) |
| 116 | `uv run --no-sync python -m pytest tests/unit/test_sql_statements.py -q -p no:cacheprovider` | DDL/DML/time travel/SHOW on a hermetic catalog (fix: VALUES with constant expressions) |
| 117 | `python -m pytest tests/distributed/test_sql_ray.py -q -p no:cacheprovider` (venv active, ×2) | Corpus on Ray, default + forced-shuffle planning, and SQL DML on Ray (1st run: raylet first-load block; then **207 passed**) |
| 118 | `docker ps -a` ; `Test-NetConnection localhost -Port 9100` | Live tests failed: REST catalog / MinIO containers had exited |
| 119 | `docker start iceberg-nyc-postgres-1 iceberg-nyc-minio-1` ; `docker start iceberg-nyc-iceberg-rest-1` | Restart the existing local catalog stack (:8182 / :9100) |
| 120 | `python -m pytest tests/integration/test_sql_live.py -q -p no:cacheprovider` (venv active) | Live SQL tests (fix: mixed ASC/DESC windows on unsigned `COUNT(*)` keys → dense-rank ordering) |
| 121 | `python scripts/phase6_demo.py` (venv active, `PYTHONIOENCODING=utf-8`) | Phase 6 demo on Ray (iterated: MERGE source matching real rows) |
| 122 | `.venv/Scripts/python.exe <scratchpad>/merge_self.py` | Check which zones have trips in the demo's MERGE window |
| 123 | `python -m ruff format src tests scripts` ; `python -m ruff check src tests scripts` ; `python -m ty check src tests scripts` | Lint / format / type-check — clean |
| 124 | `python -m pytest tests -q -p no:cacheprovider` (venv active) | Full suite incl. live integration — **716 passed** |
| 125 | `git add -A` ; `git commit -F <message file>` (venv active) | Phase 6 commit |

## 2026-11-29 — Phase 6 code review

| # | Command | Purpose |
|---|---------|---------|
| 126 | `git diff 443b795 HEAD -- src/polaray/api src/polaray/plan src/polaray/session.py pyproject.toml` | Review Phase 6 changes outside `sql/` |
| 127 | `.venv/Scripts/python.exe <scratchpad>/review_probe.py` ; `... review_probe2.py` (`PYTHONIOENCODING=utf-8`) | Probe Spark semantics (arithmetic, counts, NULLs, subqueries, windows, LIKE, INSERT PARTITION, CREATE options), before and after fixes |
| 128 | `.venv/Scripts/python.exe -c "<sqlglot tokenizer / TRIM / ESCAPE AST probe>"` | Token positions for statement splitting; AST shapes |
| 129 | `python <scratchpad>/patch_translator.py <repo>` ; `patch_insert.py` ; `patch_range.py` ; `patch_docs.py` | Apply review fixes (scripted multi-hunk edits) |
| 130 | `.venv/Scripts/python.exe -c "<nested window probe>"` | Polars evaluates nested windows per outer group → hoist RANGE-frame helper columns |
| 131 | `python -m pytest tests/unit/test_sql_semantics.py -q -p no:cacheprovider` (venv active) | New semantics tests (first run exposed a NULL-ordering bug in the test's own reference) — **75 passed** |
| 132 | `python -m pytest tests/unit/test_sql_statements.py -q -p no:cacheprovider` (×2) ; `python -c "import pyiceberg_core"` (×5) | Blocked: Smart App Control rejects `pyiceberg_core_rust.pyd` on every load |
| 133 | `Get-WinEvent -LogName Microsoft-Windows-CodeIntegrity/Operational` | Confirm the blocks (events 3033/3077/3118) for `pyiceberg_core_rust.pyd` and `raylet.exe` |
| 134 | `python -m ruff format/check src tests scripts` ; `python -m ty check src tests scripts` | Clean |
| 135 | `python -m pytest tests/unit -q -p no:cacheprovider --deselect tests/unit/test_sql_statements.py --deselect tests/unit/test_writes.py` | 372 passed; the 23 failures/errors all come from the blocked module (partitioned fixture writes) |
| 136 | `python -m pytest tests/distributed/test_sql_ray.py -q -p no:cacheprovider` (×2) | Blocked: `raylet.exe` rejected (WinError 4551) |
| 137 | `python -m pytest tests/integration/test_sql_live.py::test_sql_matches_api_with_pushdowns tests/integration/test_sql_live.py::test_sql_window_and_join_on_taxi tests/integration/test_api_nyc.py tests/integration/test_scan_nyc.py tests/integration/test_connectivity.py -q` | Live read tests on the REST catalog — **16 passed** |
| 138 | `python <scratchpad>/unpartitioned_dml.py` (venv active) | Reviewed INSERT PARTITION / DML IN-subquery / COMMENT paths on an unpartitioned table — passed |
| 139 | `git add -A` ; `git commit -F <message file>` (venv active) | Commit review fixes + docs/ move (user asked to commit before the blocked tests could be re-run) |
| 140 | `git push origin main` | Push Phase 6 + review (`443b795..a5afddd`) to GitHub (user approved) |

## 2026-11-29 — Phase 7: profiling, metrics, memory management

| # | Command | Purpose |
|---|---------|---------|
| 141 | `python -c "import pyiceberg_core"` ; `python -c "import ray; ray.init(num_cpus=1)"` ; `docker ps` (venv active) | Still blocked by Smart App Control (both); catalog containers up → user chose "build now, verify Ray later" |
| 142 | `.venv/Scripts/python.exe -c "<Polars profile / engine / collect signature probe>"` | Polars 2.2 has no `LazyFrame.profile()`; `collect(engine="streaming")` available |
| 143 | `.venv/Scripts/python.exe -c "<ray.init / ray.util.metrics signature probe>"` | `_metrics_export_port`, `_system_config` exist; `Counter(name, description, tag_keys)` |
| 144 | `python <scratchpad>/patch_tasks.py <repo>` ; `patch_local.py` ; `patch_ray.py` ; `patch_session.py` ; `patch_docs7.py` | Apply Phase 7 changes (scripted multi-hunk edits) |
| 145 | `python -m uv add --optional otel "opentelemetry-sdk>=1.28" "opentelemetry-api>=1.28"` ; `python -m uv add --dev "opentelemetry-sdk>=1.28"` | OpenTelemetry for tracing tests (already installed via Ray; first run briefly lowered the floor to 1.27, restored) |
| 146 | `python -m ruff format/check src tests scripts` ; `python -m ty check src tests scripts` | Lint / type-check (iterated) — clean |
| 147 | `python -m pytest tests/unit/test_observability.py tests/unit/test_memory.py -q -p no:cacheprovider` | New tests (iterated: filter pushed into scan; in-process node-id lookup started Ray) — 13 + 14 passed |
| 148 | `python -m pytest tests/unit -q -p no:cacheprovider --deselect <4 partitioned-write files>` | 398 passed |
| 149 | `python -m pytest tests/integration/test_profile_live.py::test_local_profile_on_taxi <live read tests> -q -p no:cacheprovider` | 17 passed (live REST catalog + MinIO) |
| 150 | `python scripts/phase7_demo.py --engine local` (`PYTHONIOENCODING=utf-8`) | Demo on the local engine (iterated: optimizer time, exact counter values) |
| 151 | `.\.venv\Scripts\python.exe -c "import pyiceberg_core"` ; `... -c "import ray; ray.init(num_cpus=1)"` ; `docker ps` | Still blocked by Smart App Control → user chose to verify in a Linux container |
| 152 | `docker run --rm --shm-size=2g -v "${PWD}:/work" -v polaray-venv:/venv -v polaray-uv-cache:/root/.cache/uv -e POLARAY_CATALOG__URI=http://host.docker.internal:8182 -e POLARAY_S3__ENDPOINT=http://host.docker.internal:9100 python:3.12-bookworm bash <run script> python -m pytest tests/unit tests/distributed -q -p no:cacheprovider` | Container venv (`uv sync --frozen --all-extras` into a volume): 338 failed — Ray's Linux Arrow serializer rejects `string_view` blocks; 2 Windows-only test assumptions |
| 153 | `.venv/Scripts/python.exe -c "<pickle size of a sliced string_view vs large_string table>"` | 1k-row slice of a 1M-row frame: 18 MB (view) vs 34 KB (`large_string`) → blocks use `CompatLevel.oldest()` |
| 154 | same `docker run ...` (unit + distributed) | 810 passed |
| 155 | same `docker run ...` `pytest tests/integration` + `python scripts/phase7_demo.py --engine ray` | 24 passed; demo OOM step failed: a scan split is one 736k-row Parquet row group → OOM retry made no progress |
| 156 | `python <scratchpad>/patch_oom.py` ; `patch_demo7.py` ; `patch_docs7b.py` | OOM retry stops when re-planning gives the same tasks (+ test); demo OOM step on an in-memory frame; Ray start excluded from planning time; docs |
| 157 | `python -m ruff format/check src tests scripts` ; `python -m ty check src tests scripts` | Clean |
| 158 | `docker run ... bash scripts/linux_test.sh python -m pytest tests/unit tests/distributed tests/integration -q -p no:cacheprovider` (+ `test_connectivity.py` re-run) | 831 passed + 4 transient REST disconnects in one fixture → 5/5 on re-run; `phase7_demo.py --engine ray` OK (OOM retry 4 → 8 tasks) |

### Re-run checks
```powershell
.\.venv\Scripts\Activate.ps1
uv run python -m pytest -q
uv run python scripts/smoke_connectivity.py
uv run python scripts/smoke_ray.py
uv run python scripts/phase1_demo.py
uv run python scripts/phase2_demo.py
uv run python scripts/phase3_demo.py
uv run python scripts/phase4_demo.py
uv run python scripts/phase5_demo.py --engine ray
uv run python scripts/phase6_demo.py --engine ray
uv run python scripts/phase7_demo.py --engine ray
uv run python benchmarks/taxi_bench.py --months 1
```

Linux container (Windows hosts where Smart App Control blocks Ray / pyiceberg-core):
```powershell
docker run --rm --shm-size=2g -v "${PWD}:/work" -v polaray-venv:/venv -v polaray-uv-cache:/root/.cache/uv -e POLARAY_CATALOG__URI=http://host.docker.internal:8182 -e POLARAY_S3__ENDPOINT=http://host.docker.internal:9100 python:3.12-bookworm bash /work/scripts/linux_test.sh
```
