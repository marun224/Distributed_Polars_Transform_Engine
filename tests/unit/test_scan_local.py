"""End-to-end scan planning + reading against a hermetic local Iceberg catalog."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import polars as pl
import pytest
from pyiceberg.table import Table
from pyiceberg.table.snapshots import Snapshot
from pyiceberg.types import StringType

from polaray.config import PolarayConfig
from polaray.errors import SnapshotNotFoundError, UnsupportedMergeOnReadError
from polaray.iceberg.scan import read_table
from polaray.iceberg.scan_planner import plan_scan
from polaray.plan.expressions import ColumnNotFoundError, col

from .conftest import BASE_TS, make_rows, to_polars

MakeTable = Callable[..., Table]


def _expected(n_batches: int = 1) -> pl.DataFrame:
    return pl.concat([to_polars(make_rows(b * 1000, 1000)) for b in range(n_batches)])


def _sorted(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort("id") if "id" in df.columns else df.sort(df.columns)


def test_full_scan_matches_source(make_table: MakeTable, local_config: PolarayConfig) -> None:
    res = read_table(make_table(), local_config)
    assert _sorted(res.frame).equals(_expected())
    r = res.plan.report
    assert r.data_files_total == r.files_selected > 1
    assert r.records_total == r.records_selected == 1000
    assert res.metrics.rows_output == 1000


def test_identity_partition_pruning_is_residual_free(
    make_table: MakeTable, local_config: PolarayConfig
) -> None:
    res = read_table(make_table(), local_config, filter=col("cat") == "A")
    exp = _expected().filter(pl.col("cat") == "A")
    assert _sorted(res.frame).equals(exp)
    r = res.plan.report
    assert r.files_selected == r.data_files_total // 4
    assert r.files_pruned_by_partition == r.data_files_total - r.files_selected
    assert r.filter_fully_pushed
    assert r.files_residual_free == r.files_selected  # partition proves cat = 'A'


def test_hidden_partition_pruning_on_timestamp(
    make_table: MakeTable, local_config: PolarayConfig
) -> None:
    lo, hi = BASE_TS + dt.timedelta(days=2), BASE_TS + dt.timedelta(days=3, hours=12)
    pred = (col("ts") >= lo) & (col("ts") < hi)
    res = read_table(make_table(), local_config, filter=pred)
    exp = _expected().filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))
    assert _sorted(res.frame).equals(exp)
    r = res.plan.report
    assert r.files_pruned_by_partition > 0
    # day 2 fully inside the range → residual free; day 3 is cut mid-day → needs the filter
    assert 0 < r.files_residual_free < r.files_selected


def test_string_literal_coerced_for_timestamp(
    make_table: MakeTable, local_config: PolarayConfig
) -> None:
    res = read_table(make_table(), local_config, filter=col("ts") < "2024-01-02")
    exp = _expected().filter(pl.col("ts") < dt.datetime(2024, 1, 2))
    assert _sorted(res.frame).equals(exp)


def test_metrics_and_row_group_pruning(make_table: MakeTable, local_config: PolarayConfig) -> None:
    res = read_table(make_table(), local_config, filter=col("id") == 421)
    assert res.frame["id"].to_list() == [421]
    r = res.plan.report
    # ids interleave across the 4 `cat` partitions of a day: only that day's 4 files overlap
    assert r.files_selected == 4
    assert r.files_pruned_by_metrics == r.data_files_total - 4
    assert res.metrics.row_groups_pruned > 0  # 10-row row groups inside each file
    assert res.metrics.rows_read <= 40  # at most one row group per file


def test_projection_excludes_predicate_columns(
    make_table: MakeTable, local_config: PolarayConfig
) -> None:
    res = read_table(
        make_table(), local_config, columns=["name", "qty"], filter=col("amount").is_null()
    )
    assert res.frame.columns == ["name", "qty"]
    exp = _expected().filter(pl.col("amount").is_null()).select("name", "qty")
    assert res.frame.sort("name").equals(exp.sort("name"))
    assert res.plan.read_columns == ("name", "qty", "amount")


def test_complex_predicate(make_table: MakeTable, local_config: PolarayConfig) -> None:
    pred = (
        (col("qty").is_in([1, 3]) | col("name").str.starts_with("n009"))
        & ~col("amount").is_null()
        & (col("amount") * 2 > 50)
    )
    res = read_table(make_table(), local_config, filter=pred)
    exp = _expected().filter(
        (pl.col("qty").is_in([1, 3]) | pl.col("name").str.starts_with("n009"))
        & pl.col("amount").is_not_null()
        & (pl.col("amount") * 2 > 50)
    )
    assert _sorted(res.frame).equals(_sorted(exp))
    assert not res.plan.report.filter_fully_pushed  # arithmetic stays engine-side


def test_row_group_splits_return_same_rows(
    make_table: MakeTable, local_config: PolarayConfig
) -> None:
    table = make_table("big", row_group_limit=20)
    # Merge everything into few large files is not possible here; instead force tiny splits.
    cfg = local_config.model_copy(
        update={
            "execution": local_config.execution.model_copy(
                update={"target_split_bytes": 1024, "open_file_cost_bytes": 512}
            )
        }
    )
    res = read_table(table, cfg)
    assert res.plan.report.slices > res.plan.report.files_selected  # files were cut
    assert _sorted(res.frame).equals(_expected())
    assert res.metrics.row_groups_read == res.metrics.row_groups_in_range


def test_min_splits_fan_out(make_table: MakeTable, local_config: PolarayConfig) -> None:
    plan_default = plan_scan(make_table(), settings=local_config.execution)
    assert len(plan_default.splits) == 1  # tiny table packs into one split
    plan_fan = plan_scan(
        make_table("t2"),
        settings=local_config.execution.model_copy(update={"open_file_cost_bytes": 1}),
        min_splits=4,
    )
    assert len(plan_fan.splits) >= 4


def test_time_travel_by_id_timestamp_and_ref(
    make_table: MakeTable, local_config: PolarayConfig
) -> None:
    table = make_table(batches=1)
    first = table.current_snapshot()
    assert first is not None
    table.append(make_rows(1000, 500))
    table.manage_snapshots().create_tag(first.snapshot_id, "v1").commit()

    assert read_table(table, local_config).frame.height == 1500
    by_id = read_table(table, local_config, snapshot_id=first.snapshot_id)
    assert by_id.frame.height == 1000
    by_ts = read_table(table, local_config, as_of=first.timestamp_ms)
    assert by_ts.frame.height == 1000
    by_ref = read_table(table, local_config, ref="v1")
    assert by_ref.frame.height == 1000

    with pytest.raises(SnapshotNotFoundError):
        read_table(table, local_config, as_of=dt.datetime(2000, 1, 1))
    with pytest.raises(SnapshotNotFoundError, match="available"):
        read_table(table, local_config, ref="nope")
    with pytest.raises(ValueError, match="at most one"):
        read_table(table, local_config, ref="v1", snapshot_id=first.snapshot_id)


def test_schema_evolution_rename_and_add(
    make_table: MakeTable, local_config: PolarayConfig
) -> None:
    table = make_table()
    with table.update_schema() as upd:
        upd.rename_column("amount", "fare")
        upd.add_column("note", StringType())

    res = read_table(table, local_config, columns=["id", "fare", "note"])
    exp = _expected().select("id", pl.col("amount").alias("fare"))
    assert res.frame.sort("id").select("id", "fare").equals(exp)  # read by field id
    assert res.frame["note"].null_count() == 1000  # column predates the files

    filtered = read_table(table, local_config, columns=["id"], filter=col("fare") > 99.0)
    assert filtered.frame.height == exp.filter(pl.col("fare") > 99.0).height

    # Time travel projects to the schema the snapshot was written with (old column name).
    snap = table.current_snapshot()
    assert snap is not None
    old = read_table(table, local_config, snapshot_id=snap.snapshot_id)
    assert "amount" in old.frame.columns and "fare" not in old.frame.columns


def test_empty_table(local_catalog, local_config: PolarayConfig) -> None:  # type: ignore[no-untyped-def]
    from .conftest import SCHEMA

    table = local_catalog.create_table("t.empty", schema=SCHEMA)
    res = read_table(table, local_config, columns=["id", "ts"])
    assert res.frame.height == 0
    assert res.frame.schema == pl.Schema({"id": pl.Int64(), "ts": pl.Datetime("us")})
    assert res.plan.report.snapshot_id is None


def test_unknown_column_errors(make_table: MakeTable, local_config: PolarayConfig) -> None:
    table = make_table()
    with pytest.raises(ColumnNotFoundError, match="did you mean 'amount'"):
        read_table(table, local_config, filter=col("amonut") > 1)
    with pytest.raises(ColumnNotFoundError):
        read_table(table, local_config, columns=["nope"])


def test_delete_file_guard(
    make_table: MakeTable, local_config: PolarayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delete manifests that survive pruning make the scan fail (CoW-only engine)."""
    from pyiceberg.manifest import ManifestContent

    table = make_table()
    original = Snapshot.manifests

    class FakeDeleteManifest:
        """Proxy that presents a data manifest as a delete manifest."""

        content = ManifestContent.DELETES

        def __init__(self, inner: object) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    def with_fake_delete_manifest(self: Snapshot, io):  # type: ignore[no-untyped-def]
        manifests = original(self, io)
        return [*manifests, FakeDeleteManifest(manifests[0])]

    monkeypatch.setattr(Snapshot, "manifests", with_fake_delete_manifest)
    with pytest.raises(UnsupportedMergeOnReadError, match="copy-on-write"):
        plan_scan(table, settings=local_config.execution)


def test_report_render_and_dict(make_table: MakeTable, local_config: PolarayConfig) -> None:
    plan = plan_scan(make_table(), predicate=col("cat") == "B", settings=local_config.execution)
    text = plan.report.render()
    assert "cat = 'B'" in text and "data files" in text
    d = plan.report.to_dict()
    assert d["files_pruned_by_partition"] == plan.report.files_pruned_by_partition


def test_plan_is_picklable(make_table: MakeTable, local_config: PolarayConfig) -> None:
    import pickle

    plan = plan_scan(make_table(), predicate=col("id") < 10, settings=local_config.execution)
    ctx = plan.read_context()
    clone = pickle.loads(pickle.dumps(ctx))
    assert clone == ctx
    assert clone.predicate is not None and clone.predicate.equals(ctx.predicate)
    split = pickle.loads(pickle.dumps(plan.splits[0]))
    assert split == plan.splits[0]
