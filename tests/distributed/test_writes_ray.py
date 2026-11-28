"""Iceberg writes and copy-on-write DML on the Ray engine (distributed writers + rewrite jobs)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from pyiceberg.catalog.sql import SqlCatalog

import polaray as pr
from polaray import col

from .conftest import ray_config

pytestmark = pytest.mark.distributed

BASE = pl.DataFrame(
    {
        "id": list(range(2000)),
        "cat": [("a", "b", "c", "d")[i % 4] for i in range(2000)],
        "ts": [dt.datetime(2024, 1, 1) + dt.timedelta(hours=3 * i) for i in range(2000)],
        "amount": [float(i % 97) for i in range(2000)],
    }
)


@pytest.fixture
def cat(tmp_path: Path) -> SqlCatalog:
    (tmp_path / "wh").mkdir()
    c = SqlCatalog(
        "rw",
        uri=f"sqlite:///{(tmp_path / 'c.db').as_posix()}",
        warehouse=(tmp_path / "wh").as_uri(),
        **{"py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"},
    )
    c.create_namespace("n")
    return c


def rows(s: pr.Session, ident: str = "n.t") -> pl.DataFrame:
    return s.table(ident).collect(engine="local").sort("id")


def test_distributed_write_groups_partitions(ray_session: pr.Session, cat: SqlCatalog) -> None:
    s = pr.Session(ray_config(), catalog=cat, configure_logs=False)
    r = s.from_polars(BASE).write_iceberg("n.t", partition_by=["cat", pr.month("ts")])
    assert r.committed and r.records_added == 2000
    assert_frame_equal(rows(s), BASE)
    # hash distribution by partition keys → one file per (cat, month), not per task x partition
    n_partitions = BASE.select("cat", pl.col("ts").dt.strftime("%Y-%m")).unique().height
    assert r.files_added == n_partitions


def test_dml_on_ray_matches_local(ray_session: pr.Session, cat: SqlCatalog) -> None:
    s = pr.Session(ray_config(), catalog=cat, configure_logs=False)
    s.from_polars(BASE).write_iceberg("n.t", partition_by=["cat"])
    t = s.iceberg_table("n.t")
    expected = BASE
    t.delete(col("amount") > 90)
    expected = expected.filter(~(pl.col("amount") > 90))
    t.update({"amount": col("amount") + 1000}, where=col("id") % 10 == 0)
    expected = expected.with_columns(
        pl.when(pl.col("id") % 10 == 0)
        .then(pl.col("amount") + 1000)
        .otherwise(pl.col("amount"))
        .alias("amount")
    )
    src = pl.DataFrame(
        {
            "id": [0, 1, 99999],
            "cat": ["a", "b", "z"],
            "ts": [dt.datetime(2024, 1, 1)] * 3,
            "amount": [-1.0, -2.0, -3.0],
        }
    )
    r = t.merge(src, on="id").when_matched_update_all().when_not_matched_insert_all().execute()
    assert r.rows_changed == 2 and r.rows_inserted == 1
    # update_all replaces every non-key column of matched rows with the source values
    matched = expected.join(src, on="id", how="semi")["id"].to_list()
    expected = pl.concat(
        [
            expected.filter(~pl.col("id").is_in(matched)),
            src.filter(pl.col("id").is_in(matched)),
            src.filter(pl.col("id") == 99999),
        ]
    )
    assert_frame_equal(rows(s), expected.sort("id"))
    r = t.compact(target_file_size=100_000_000)
    assert_frame_equal(rows(s), expected.sort("id"))


def test_write_survives_worker_crash(
    ray_session: pr.Session, cat: SqlCatalog, tmp_path: Path
) -> None:
    s = pr.Session(
        ray_config(fault_injection=f"crash:{tmp_path / 'faults'}"),
        catalog=cat,
        configure_logs=False,
    )
    r = s.from_polars(BASE).write_iceberg("n.t", partition_by=["cat"])
    assert list((tmp_path / "faults").glob("*.fault")), "a task crashed"
    assert r.committed
    assert_frame_equal(rows(s), BASE)  # no duplicate or missing rows after the retry
