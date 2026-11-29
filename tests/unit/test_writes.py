"""Iceberg writes, copy-on-write DML, commits, snapshots and maintenance (hermetic catalog)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import CommitFailedException

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig
from polaray.iceberg import ddl
from polaray.iceberg.commit import ConcurrentModificationError
from polaray.iceberg.writer import WriteSpec, align_frame, write_frame

BASE = pl.DataFrame(
    {
        "id": list(range(120)),
        "cat": [("a", "b", "c")[i % 3] for i in range(120)],
        "ts": [dt.datetime(2024, 1, 1) + dt.timedelta(hours=13 * i) for i in range(120)],
        "amount": [float(i) for i in range(120)],
        "note": [None if i % 5 else f"n{i}" for i in range(120)],
    }
)


def local_path(uri: str) -> str:
    """file:// URI → local path (file:///E:/x on Windows, file:///tmp/x on Linux)."""
    return url2pathname(urlparse(uri).path)


@pytest.fixture
def cat(tmp_path: Path) -> SqlCatalog:
    (tmp_path / "wh").mkdir()
    c = SqlCatalog(
        "w",
        uri=f"sqlite:///{(tmp_path / 'c.db').as_posix()}",
        warehouse=(tmp_path / "wh").as_uri(),
        **{"py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"},
    )
    c.create_namespace("n")
    return c


@pytest.fixture
def s(cat: SqlCatalog) -> pr.Session:
    cfg = PolarayConfig(write={"commit_backoff_ms": 1})
    return pr.Session(cfg, catalog=cat, configure_logs=False)


@pytest.fixture
def t(s: pr.Session) -> pr.IcebergTable:
    s.from_polars(BASE).write_iceberg("n.t", partition_by=["cat", pr.month("ts")])
    return s.iceberg_table("n.t")


def table_df(s: pr.Session, ident: str = "n.t") -> pl.DataFrame:
    return s.table(ident).collect().sort("id")


def assert_rows(s: pr.Session, expected: pl.DataFrame) -> None:
    assert_frame_equal(table_df(s), expected.sort("id"), check_exact=False)


# --------------------------------------------------------------------------- DDL
def test_partition_and_sort_specs(s: pr.Session) -> None:
    it = s.create_table(
        "n.spec",
        BASE.schema,
        partition_by=["cat", pr.day("ts"), pr.bucket(8, "id"), pr.truncate(2, "note")],
        sort_by=[("amount", "desc"), "id"],
        required={"id"},
        properties={"write.target-file-size-bytes": "1000000"},
    )
    tbl = it.table
    names = [f.name for f in tbl.spec().fields]
    assert names == ["cat", "ts_day", "id_bucket_8", "note_truncate_2"]
    assert [str(f.direction).lower() for f in tbl.sort_order().fields] == ["desc", "asc"]
    assert tbl.metadata.format_version == 2
    assert tbl.schema().find_field("id").required
    assert tbl.properties["write.parquet.compression-codec"] == "zstd"


def test_ddl_errors(s: pr.Session) -> None:
    with pytest.raises(pr.ColumnNotFoundError):
        s.create_table("n.bad", BASE.schema, partition_by=["nope"])
    with pytest.raises(pr.PlanningError, match="cannot partition"):
        s.create_table("n.bad2", BASE.schema, partition_by=[pr.day("cat")])
    with pytest.raises(ValueError):
        pr.bucket(0, "id")
    s.create_table("n.dup", BASE.schema)
    assert s.create_table("n.dup", BASE.schema, exists_ok=True).identifier == "n.dup"


def test_distribution_keys_prefer_exact_partition_keys() -> None:
    from polaray.plan.types import polars_schema_to_iceberg

    ice = polars_schema_to_iceberg(BASE.schema)
    spec = ddl.build_partition_spec(ice, [pr.month("ts"), "cat", pr.bucket(4, "id")])
    keys = ddl.distribution_keys(ice, spec)
    # month + identity are exact; the bucket's raw column is left out (it would split partitions)
    assert [k.columns() for k in keys] == [{"ts"}, {"cat"}]
    only_bucket = ddl.build_partition_spec(ice, [pr.bucket(4, "id")])
    assert [k.columns() for k in ddl.distribution_keys(ice, only_bucket)] == [{"id"}]


# --------------------------------------------------------------------------- writer
def test_writer_validates_schema(cat: SqlCatalog) -> None:
    tbl = ddl.create_table(cat, "n.v", BASE.schema, required={"id"})
    schema = tbl.metadata.schema()
    with pytest.raises(pr.PlanningError, match="not in the table schema"):
        align_frame(BASE.with_columns(extra=pl.lit(1)), schema)
    with pytest.raises(pr.PlanningError, match="contains nulls"):
        align_frame(BASE.with_columns(pl.lit(None, pl.Int64).alias("id")), schema)
    with pytest.raises(pr.PlanningError, match="missing"):
        align_frame(BASE.drop("id"), schema)
    aligned = align_frame(BASE.drop("note").with_columns(pl.col("id").cast(pl.Int32)), schema)
    assert aligned.column("note").null_count == 120  # optional column filled with nulls
    assert write_frame(BASE.clear(), WriteSpec.for_table(tbl, write_uuid="x"), 0) == []


def test_writer_partitions_and_sorts(cat: SqlCatalog) -> None:
    tbl = ddl.create_table(
        cat, "n.w", BASE.schema, partition_by=["cat"], sort_by=[("amount", "desc")]
    )
    files = write_frame(BASE, WriteSpec.for_table(tbl, write_uuid="u"), 7)
    assert len(files) == 3
    assert all("/cat=" in f.file_path and "00007-" in f.file_path for f in files)
    assert sum(f.record_count for f in files) == 120
    assert {f.spec_id for f in files} == {0}
    one = pl.read_parquet(local_path(files[0].file_path))
    assert one["amount"].to_list() == sorted(one["amount"].to_list(), reverse=True)


# --------------------------------------------------------------------------- write modes
def test_ctas_append_and_modes(s: pr.Session, t: pr.IcebergTable) -> None:
    assert_rows(s, BASE)
    more = BASE.with_columns(pl.col("id") + 1000)
    r = t.append(more)
    assert r.committed and r.records_added == 120 and r.operation == "append"
    assert_rows(s, pl.concat([BASE, more]))
    with pytest.raises(pr.PlanningError, match="already exists"):
        s.from_polars(BASE).write_iceberg("n.t", mode="error_if_exists")
    with pytest.raises(pr.PlanningError, match="does not exist"):
        s.from_polars(BASE).write_iceberg("n.missing", create=False)
    r = s.from_polars(BASE.head(5)).write_iceberg("n.t", mode="overwrite")
    assert r.files_removed > 0
    assert_rows(s, BASE.head(5))


def test_overwrite_where_and_partitions(s: pr.Session, t: pr.IcebergTable) -> None:
    repl = BASE.filter(pl.col("cat") == "b").with_columns(pl.col("amount") * -1)
    r = t.overwrite(repl, where=col("cat") == "b")
    assert r.files_rewritten == 0  # whole partitions → dropped without reading
    expected = pl.concat([BASE.filter(pl.col("cat") != "b"), repl])
    assert_rows(s, expected)
    partial = BASE.filter(pl.col("id") < 10).with_columns(pl.col("amount") + 0.5)
    r = t.overwrite(partial, where=col("id") < 10)
    assert r.files_rewritten > 0
    expected = pl.concat([expected.filter(pl.col("id") >= 10), partial])
    assert_rows(s, expected)
    newc = BASE.filter(
        (pl.col("cat") == "c") & (pl.col("ts") < dt.datetime(2024, 2, 1))
    ).with_columns(pl.col("id") + 7000)
    t.overwrite_partitions(newc)
    replaced = (pl.col("cat") == "c") & (pl.col("ts") < dt.datetime(2024, 2, 1))
    assert_rows(s, pl.concat([expected.filter(~replaced), newc]))


# --------------------------------------------------------------------------- DML
def test_delete_cases(s: pr.Session, t: pr.IcebergTable) -> None:
    r = t.delete(col("amount") >= 100)
    assert r.rows_changed == 20
    expected = BASE.filter(pl.col("amount") < 100)
    assert_rows(s, expected)
    r = t.delete(col("cat") == "a")
    assert r.files_rewritten == 0 and r.details["files_dropped_without_reading"] > 0
    expected = expected.filter(pl.col("cat") != "a")
    assert_rows(s, expected)
    r = t.delete(col("amount") > 10_000)  # matches nothing
    assert not r.committed
    r = t.delete(col("note") == "zzz")  # predicate NULL for most rows: none deleted
    assert not r.committed
    assert_rows(s, expected)


def test_update_cases(s: pr.Session, t: pr.IcebergTable) -> None:
    r = t.update({"amount": col("amount") * 2, "note": pr.lit("upd")}, where=col("id") < 5)
    assert r.rows_changed == 5
    expected = BASE.with_columns(
        pl.when(pl.col("id") < 5)
        .then(pl.col("amount") * 2)
        .otherwise(pl.col("amount"))
        .alias("amount"),
        pl.when(pl.col("id") < 5).then(pl.lit("upd")).otherwise(pl.col("note")).alias("note"),
    )
    assert_rows(s, expected)
    t.update({"cat": "z"}, where=col("id") == 7)  # partition column → row moves partitions
    expected = expected.with_columns(
        pl.when(pl.col("id") == 7).then(pl.lit("z")).otherwise(pl.col("cat")).alias("cat")
    )
    assert_rows(s, expected)
    assert s.table("n.t").filter(col("cat") == "z").count() == 1
    with pytest.raises(pr.ColumnNotFoundError):
        t.update({"nope": 1})
    r = t.update({"amount": 0.0}, where=col("id") > 10_000)
    assert not r.committed


def test_merge_full(s: pr.Session, t: pr.IcebergTable) -> None:
    src = pl.DataFrame(
        {
            "id": [3, 4, 5, None, 500, 501],
            "cat": ["a", "b", "c", "a", "q", "q"],
            "ts": [dt.datetime(2024, 1, 1)] * 6,
            "amount": [-3.0, -4.0, -5.0, -9.0, 50.0, 51.0],
            "note": ["m"] * 6,
        }
    )
    r = (
        t.merge(src, on="id")
        .when_matched_delete(condition=col("source.amount") == -4.0)
        .when_matched_update({"amount": col("source.amount") + col("target.amount")})
        .when_not_matched_insert_all(condition=col("amount") > 0)
        .execute()
    )
    assert r.rows_changed == 3 and r.rows_inserted == 2
    expected = BASE.filter(pl.col("id") != 4).with_columns(
        pl.when(pl.col("id") == 3)
        .then(pl.lit(0.0))
        .when(pl.col("id") == 5)
        .then(pl.lit(0.0))
        .otherwise(pl.col("amount"))
        .alias("amount")
    )
    inserted = src.filter(pl.col("id").is_in([500, 501]))
    assert_rows(s, pl.concat([expected, inserted]))


def test_merge_update_all_insert_values_and_errors(s: pr.Session, t: pr.IcebergTable) -> None:
    src = pl.DataFrame({"key": [1, 2, 999], "amount": [10.0, 20.0, 30.0], "cat": ["a", "b", "c"]})
    r = (
        t.merge(src, on="id", source_on="key")
        .when_matched_update_all()
        .when_not_matched_insert({"id": col("key"), "cat": col("cat"), "amount": col("amount") * 2})
        .execute()
    )
    assert r.rows_changed == 2 and r.rows_inserted == 1
    got = table_df(s)
    assert got.filter(pl.col("id") == 1)["amount"].item() == 10.0
    assert got.filter(pl.col("id") == 999).select("amount", "ts").row(0) == (60.0, None)
    dup = pl.DataFrame({"id": [1, 1], "amount": [0.0, 1.0]})
    with pytest.raises(pr.PlanningError, match="duplicate key"):
        t.merge(dup, on="id").when_matched_update_all().execute()
    with pytest.raises(pr.ColumnNotFoundError):
        t.merge(src, on="nope").when_matched_update_all().execute()


def test_merge_on_empty_target(s: pr.Session) -> None:
    it = s.create_table("n.empty", BASE.schema)
    r = (
        it.merge(BASE.head(3), on="id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute()
    )
    assert r.rows_inserted == 3
    assert table_df(s, "n.empty").height == 3


# --------------------------------------------------------------------------- commit protocol
def test_commit_retries_on_conflict(
    s: pr.Session, t: pr.IcebergTable, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pyiceberg.table import Transaction

    original = Transaction.commit_transaction
    calls = {"n": 0}

    def flaky(self: Transaction):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise CommitFailedException("simulated conflict")
        return original(self)

    monkeypatch.setattr(Transaction, "commit_transaction", flaky)
    r = t.delete(col("id") < 3)
    assert r.committed and r.retries == 1
    assert_rows(s, BASE.filter(pl.col("id") >= 3))


def test_concurrent_modification_detected_and_cleaned(
    s: pr.Session, t: pr.IcebergTable, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from pyiceberg.table import Transaction

    original = Transaction.commit_transaction
    state = {"n": 0}

    def conflict(self: Transaction):  # type: ignore[no-untyped-def]
        state["n"] += 1
        if state["n"] == 1:
            # someone else rewrites the same rows first, then our commit conflicts
            monkeypatch.setattr(Transaction, "commit_transaction", original)
            s2 = pr.Session(PolarayConfig(), catalog=s.catalog, configure_logs=False)
            s2.iceberg_table("n.t").delete(col("id") < 50)
            monkeypatch.setattr(Transaction, "commit_transaction", conflict)
            raise CommitFailedException("simulated conflict")
        return original(self)

    before = {p.name for p in Path(local_path(t.table.metadata.location)).rglob("*.parquet")}
    monkeypatch.setattr(Transaction, "commit_transaction", conflict)
    with pytest.raises(ConcurrentModificationError):
        t.update({"amount": 0.0}, where=col("id") < 10)
    after = {p.name for p in Path(local_path(t.table.metadata.location)).rglob("*.parquet")}
    new_files = after - before
    # only the concurrent delete's files remain; our rewritten files were cleaned up
    assert all("-r." not in n.split("-")[-1] for n in new_files)
    assert table_df(s).filter(pl.col("id") < 10).height == 0  # the other writer's delete won


# --------------------------------------------------------------------------- snapshots & maintenance
def test_tags_branches_rollback(s: pr.Session, t: pr.IcebergTable) -> None:
    first = t.current_snapshot_id
    assert first is not None
    t.create_tag("v1")
    t.create_branch("dev")
    t.append(BASE.with_columns(pl.col("id") + 1000))
    second = t.current_snapshot_id
    assert s.table("n.t", ref="v1").count() == 120
    assert s.table("n.t", ref="dev").count() == 120
    assert s.table("n.t").count() == 240
    t.rollback_to(first)
    assert s.table("n.t").count() == 120
    assert second is not None
    t.set_current_snapshot(second)
    assert s.table("n.t").count() == 240
    refs = set(t.refs()["name"].to_list())
    assert {"main", "v1", "dev"} <= refs
    t.remove_tag("v1")
    t.remove_branch("dev")
    assert set(t.refs()["name"].to_list()) == {"main"}
    assert t.history().height >= 3 and t.snapshots().height >= 2


def test_branch_append(s: pr.Session, t: pr.IcebergTable) -> None:
    t.create_branch("staging")
    t.append(BASE.with_columns(pl.col("id") + 500), branch="staging")
    assert s.table("n.t", ref="staging").count() == 240
    assert s.table("n.t").count() == 120  # main untouched


def test_expire_snapshots_keeps_refs_and_last(s: pr.Session, t: pr.IcebergTable) -> None:
    for i in range(3):
        t.append(BASE.with_columns(pl.col("id") + 1000 * (i + 1)))
    snaps = t.snapshots().sort("committed_at")["snapshot_id"].to_list()
    t.create_tag("keep", snaps[0])
    expired = t.expire_snapshots(retain_last=2)
    remaining = set(t.snapshots()["snapshot_id"].to_list())
    assert snaps[0] in remaining  # tagged
    assert set(snaps[-2:]) <= remaining  # newest two
    assert set(expired) == set(snaps[1:2])
    assert s.table("n.t").count() == 480
    with pytest.raises(ValueError):
        t.expire_snapshots(retain_last=0)


def test_orphan_files_and_compaction(s: pr.Session, t: pr.IcebergTable) -> None:
    for i in range(3):  # many small appends → small files per partition
        t.append(BASE.with_columns(pl.col("id") + 1000 * (i + 1)))
    files_before = len(t.table.inspect.files())
    r = t.compact(target_file_size=50_000_000)
    assert r.committed and r.files_rewritten > 0
    assert len(t.table.inspect.files()) < files_before
    assert s.table("n.t").count() == 480
    t.expire_snapshots(retain_last=1)
    young = t.remove_orphan_files(dry_run=True)  # default 3-day window: nothing old enough
    assert young.orphans == []
    rep = t.remove_orphan_files(older_than=dt.timedelta(0), dry_run=True)
    assert rep.orphans and rep.deleted == 0
    rep = t.remove_orphan_files(older_than=dt.timedelta(0))
    assert rep.deleted == len(rep.orphans) > 0
    assert s.table("n.t").count() == 480  # still readable after cleanup
    assert t.remove_orphan_files(older_than=dt.timedelta(0)).orphans == []


def test_drop_table(s: pr.Session, t: pr.IcebergTable) -> None:
    s.drop_table("n.t")
    assert not s.table_exists("n.t")


def test_merge_insert_condition_on_source_only_column(s: pr.Session, t: pr.IcebergTable) -> None:
    src = pl.DataFrame({"key": [900, 901], "amount": [1.0, 2.0], "flag": [True, False]})
    r = (
        t.merge(src, on="id", source_on="key")
        .when_not_matched_insert({"id": col("key"), "amount": col("amount")}, condition=col("flag"))
        .execute()
    )
    assert r.rows_inserted == 1
    assert table_df(s).filter(pl.col("id") >= 900)["id"].to_list() == [900]
