"""Shared local Ray cluster (started once per test session) + hermetic Iceberg catalog."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from pyiceberg.catalog.sql import SqlCatalog

import polaray as pr
from polaray.config import PolarayConfig
from polaray.execution.ray_executor import RayExecutor

from ..unit.conftest import SCHEMA, SPEC, make_rows

RAY = {"num_cpus": 4, "object_store_memory_bytes": 300 * 1024 * 1024}


def ray_config(**execution: object) -> PolarayConfig:
    return PolarayConfig(ray=RAY, execution={"engine": "ray", "default_partitions": 4, **execution})


@pytest.fixture(scope="session")
def ray_session() -> Iterator[pr.Session]:
    s = pr.Session(ray_config(), configure_logs=False)
    ex = s._executor("ray")
    assert isinstance(ex, RayExecutor)
    _ = ex.parallelism  # start Ray once for the whole test session
    yield s
    s.close()


@pytest.fixture(scope="module")
def ice_catalog(tmp_path_factory: pytest.TempPathFactory) -> SqlCatalog:
    root: Path = tmp_path_factory.mktemp("ice")
    (root / "wh").mkdir()
    catalog = SqlCatalog(
        "dist",
        uri=f"sqlite:///{(root / 'catalog.db').as_posix()}",
        warehouse=(root / "wh").as_uri(),
        **{"py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"},
    )
    catalog.create_namespace("t")
    table = catalog.create_table(
        "t.events",
        schema=SCHEMA,
        partition_spec=SPEC,
        properties={"write.parquet.row-group-limit": "50"},
    )
    table.append(make_rows(0, 2000))
    return catalog
