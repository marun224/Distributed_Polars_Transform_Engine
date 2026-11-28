"""Live connectivity checks against the REST catalog + MinIO (run with ``-m integration``)."""

from __future__ import annotations

from urllib.parse import urlparse

import polars as pl
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest

from polaray.config import PolarayConfig
from polaray.iceberg.catalog import connect_catalog, load_table

pytestmark = pytest.mark.integration

TABLE = "nyc.yellow_tripdata"


@pytest.fixture(scope="module")
def table(live_config: PolarayConfig):  # type: ignore[no-untyped-def]
    return load_table(connect_catalog(live_config), TABLE, live_config)


def test_catalog_lists_namespaces(live_config: PolarayConfig) -> None:
    namespaces = {".".join(ns) for ns in connect_catalog(live_config).list_namespaces()}
    assert "nyc" in namespaces


def test_table_metadata(table) -> None:  # type: ignore[no-untyped-def]
    assert table.metadata.format_version == 2
    assert table.schema().find_field("tpep_pickup_datetime") is not None
    assert table.current_snapshot() is not None


def test_client_s3_endpoint_wins(table, live_config: PolarayConfig) -> None:  # type: ignore[no-untyped-def]
    assert table.io.properties["s3.endpoint"] == live_config.s3.endpoint


def test_cow_only_no_delete_files(table) -> None:  # type: ignore[no-untyped-def]
    tasks = list(table.scan().plan_files())
    assert tasks
    assert all(not t.delete_files for t in tasks)


def test_read_parquet_via_pyarrow_and_polars(table, live_config: PolarayConfig) -> None:  # type: ignore[no-untyped-def]
    path = next(iter(table.scan().plan_files())).file.file_path
    parsed = urlparse(path)
    fs = pafs.S3FileSystem(**live_config.pyarrow_s3_kwargs())
    meta = pq.ParquetFile(f"{parsed.netloc}{parsed.path}", filesystem=fs).metadata
    assert meta.num_rows > 0

    head = pl.scan_parquet(path, storage_options=live_config.polars_storage_options()).head(3)
    assert head.collect().height == 3
