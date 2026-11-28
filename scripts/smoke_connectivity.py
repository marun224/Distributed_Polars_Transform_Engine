"""Phase 0 connectivity smoke test.

Verifies, end to end, from the current machine:
  1. Iceberg REST catalog reachable; namespaces listed.
  2. ``nyc.yellow_tripdata`` metadata: schema, partition spec, sort order, snapshots.
  3. Scan planning works (file count, bytes, delete-file guard).
  4. MinIO reachable via pyarrow S3FileSystem (Parquet footer of one data file).
  5. MinIO reachable via Polars ``scan_parquet`` (head of one data file).
  6. Test namespace ``polaray_test`` exists (created if missing).

Usage (inside the project venv):
    uv run python scripts/smoke_connectivity.py [--table nyc.yellow_tripdata] [--test-namespace polaray_test]
"""

from __future__ import annotations

import argparse
import sys
import time
from urllib.parse import urlparse

import polars as pl
import pyarrow.fs as pafs
import pyarrow.parquet as pq
from pyiceberg.exceptions import NamespaceAlreadyExistsError

from polaray.config import load_config
from polaray.iceberg.catalog import connect_catalog, load_table
from polaray.observability.logging import configure_logging, get_logger


def _human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024:
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} PiB"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default="nyc.yellow_tripdata")
    parser.add_argument("--test-namespace", default="polaray_test")
    args = parser.parse_args()

    cfg = load_config()
    configure_logging(cfg.observability.log_level, cfg.observability.log_format)
    log = get_logger("polaray.smoke")
    log.info("config", catalog_uri=cfg.catalog.uri, s3_endpoint=cfg.s3.endpoint)

    # 1. catalog -----------------------------------------------------------------
    t0 = time.perf_counter()
    catalog = connect_catalog(cfg)
    namespaces = [".".join(ns) for ns in catalog.list_namespaces()]
    log.info("catalog_ok", namespaces=namespaces, ms=round((time.perf_counter() - t0) * 1e3))

    # 2. table metadata ------------------------------------------------------------
    raw = catalog.load_table(args.table)
    server_endpoint = raw.io.properties.get("s3.endpoint")
    table = load_table(catalog, args.table, cfg)
    md = table.metadata
    snap = table.current_snapshot()
    print("\n=== Table", args.table, "===")
    print("location        :", md.location)
    print("format-version  :", md.format_version)
    print("server s3 endpoint (table config):", server_endpoint)
    print("client s3 endpoint (effective)   :", table.io.properties.get("s3.endpoint"))
    print("partition spec  :", table.spec())
    print("sort order      :", table.sort_order())
    print("snapshots       :", len(md.snapshots))
    print("current snapshot:", snap.snapshot_id if snap else None)
    if snap and snap.summary:
        keys = (
            "operation",
            "total-records",
            "total-data-files",
            "total-files-size",
            "total-delete-files",
            "total-position-deletes",
            "total-equality-deletes",
        )
        for k in keys:
            v = snap.summary.get(k) if k != "operation" else snap.summary.operation.value
            print(f"  {k:24s}: {v}")
    print("schema:\n", table.schema())
    print("properties      :", md.properties)

    # 3. scan planning -------------------------------------------------------------
    t0 = time.perf_counter()
    tasks = list(table.scan().plan_files())
    plan_ms = round((time.perf_counter() - t0) * 1e3)
    total_bytes = sum(t.file.file_size_in_bytes for t in tasks)
    total_rows = sum(t.file.record_count for t in tasks)
    with_deletes = sum(1 for t in tasks if t.delete_files)
    print(f"\n=== Scan planning ({plan_ms} ms) ===")
    print("data files      :", len(tasks))
    print("total size      :", _human(total_bytes))
    print("total rows      :", f"{total_rows:,}")
    print("tasks w/ deletes:", with_deletes, "(must be 0 for CoW-only engine)")
    if not tasks:
        log.warning("table_empty")
        return 0

    # 4. pyarrow S3 footer -----------------------------------------------------------
    first = tasks[0].file.file_path
    parsed = urlparse(first)
    fs = pafs.S3FileSystem(**cfg.pyarrow_s3_kwargs())
    t0 = time.perf_counter()
    meta = pq.ParquetFile(f"{parsed.netloc}{parsed.path}", filesystem=fs).metadata
    print(f"\n=== Parquet footer via pyarrow ({round((time.perf_counter() - t0) * 1e3)} ms) ===")
    print("file            :", first)
    print("rows / row groups:", meta.num_rows, "/", meta.num_row_groups)
    rg = meta.row_group(0)
    print("row group 0     :", rg.num_rows, "rows,", _human(rg.total_byte_size))
    col0 = rg.column(0)
    if col0.statistics is not None and col0.statistics.has_min_max:
        print(f"  {col0.path_in_schema}: min={col0.statistics.min} max={col0.statistics.max}")

    # 5. polars S3 read ---------------------------------------------------------------
    t0 = time.perf_counter()
    head = pl.scan_parquet(first, storage_options=cfg.polars_storage_options()).head(5).collect()
    print(f"\n=== Polars scan_parquet head ({round((time.perf_counter() - t0) * 1e3)} ms) ===")
    print(head)

    # 6. test namespace ---------------------------------------------------------------
    try:
        catalog.create_namespace(args.test_namespace)
        log.info("test_namespace_created", namespace=args.test_namespace)
    except NamespaceAlreadyExistsError:
        log.info("test_namespace_exists", namespace=args.test_namespace)

    log.info("smoke_ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
