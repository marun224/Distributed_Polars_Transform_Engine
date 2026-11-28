"""Physical planning (no Ray needed): fusion, shuffles, broadcast, range sort, elimination."""

from __future__ import annotations

import polars as pl
import pytest

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig
from polaray.execution import tasks
from polaray.execution.partitioning import HashSpec
from polaray.optimizer.optimizer import optimize
from polaray.physical import plan as pp
from polaray.physical.planner import is_narrow, plan_physical, window_keys
from polaray.plan import logical as lp

CFG = PolarayConfig(execution={"default_partitions": 4})
NO_BROADCAST = PolarayConfig(execution={"default_partitions": 4, "broadcast_threshold_bytes": 0})


@pytest.fixture
def s() -> pr.Session:
    return pr.Session(CFG, configure_logs=False)


@pytest.fixture
def frame(s: pr.Session) -> pr.DistFrame:
    return s.from_polars(
        {
            "id": list(range(100)),
            "k": [i % 5 for i in range(100)],
            "v": [float(i) for i in range(100)],
        }
    )


@pytest.fixture
def dims(s: pr.Session) -> pr.DistFrame:
    return s.from_polars({"k": [0, 1, 2, 3], "name": ["a", "b", "c", "d"]})


def phys(f: pr.DistFrame, cfg: PolarayConfig = CFG) -> pp.PhysicalNode:
    return plan_physical(optimize(f.plan).plan, cfg, parallelism=4)


def op_names(node: pp.PhysicalNode) -> list[str]:
    return [type(o).__name__ for o in getattr(node, "ops", ())]


def kinds(node: pp.PhysicalNode) -> list[str]:
    out = [type(node).__name__]
    for c in node.children():
        out += kinds(c)
    return out


# --------------------------------------------------------------------------- narrow
def test_narrow_ops_fuse_into_scan(frame: pr.DistFrame) -> None:
    p = phys(frame.filter(col("v") > 3).with_columns(w=col("v") * 2).select("id", "w"))
    assert isinstance(p, pp.MemoryScanStage) and p.num_partitions == 4
    assert op_names(p) == ["Filter", "Project", "WithColumns", "Project"]


def test_limit_and_topn_local_then_global(frame: pr.DistFrame) -> None:
    p = phys(frame.with_columns(z=col("id") + 1).head(7))
    assert isinstance(p, pp.MapStage) and p.gather and op_names(p)[0] == "Limit"
    assert "Limit" in op_names(p.input)
    t = phys(frame.sort("v", descending=True).head(3))
    assert isinstance(t, pp.MapStage) and t.gather and op_names(t) == ["TopN"]
    assert op_names(t.input)[-1] == "TopN"


def test_vertical_union_concatenates_partitions(frame: pr.DistFrame) -> None:
    p = phys(pr.concat([frame, frame]).filter(col("id") < 10))
    assert isinstance(p, pp.UnionStage) and p.num_partitions == 8


# --------------------------------------------------------------------------- aggregation
def test_two_phase_aggregation(frame: pr.DistFrame) -> None:
    p = phys(frame.group_by("k").agg(s=col("v").sum(), m=col("v").mean(), n=pr.len()))
    assert isinstance(p, pp.MapStage) and not p.gather and p.partitioning == ("k",)
    assert isinstance(p.ops[0], lp.Aggregate)  # final aggregate
    shuffle = p.input
    assert isinstance(shuffle, pp.ShuffleStage) and shuffle.spec.n == 4
    producer = shuffle.input
    assert isinstance(producer, pp.MemoryScanStage) and op_names(producer)[-1] == "Aggregate"
    partial = producer.ops[-1]
    assert isinstance(partial, lp.Aggregate) and len(partial.aggs) == 3  # sum, count, len (deduped)


def test_non_decomposable_aggregate_shuffles_rows(frame: pr.DistFrame) -> None:
    p = phys(frame.group_by(col("k") * 2).agg(col("v").median(), col("id").n_unique()))
    assert isinstance(p, pp.MapStage) and isinstance(p.input, pp.ShuffleStage)
    assert op_names(p.input.input)[-1] == "WithColumns"  # computed keys materialized first


def test_global_aggregate_gathers_only_partials(frame: pr.DistFrame) -> None:
    p = phys(frame.select(col("v").sum(), pr.len()))
    assert isinstance(p, pp.MapStage) and p.gather
    assert op_names(p.input)[-1] == "Aggregate"  # partial per partition
    g = phys(frame.select(col("v").median()))  # not decomposable → plain gather
    assert isinstance(g, pp.MapStage) and g.gather and op_names(g.input) == ["Project"]


def test_ordered_group_by_gathers(frame: pr.DistFrame) -> None:
    p = phys(frame.group_by("k", maintain_order=True).agg(pr.len()))
    assert isinstance(p, pp.MapStage) and p.gather


# --------------------------------------------------------------------------- joins
def test_small_side_is_broadcast(frame: pr.DistFrame, dims: pr.DistFrame) -> None:
    p = phys(frame.join(dims, on="k"))
    assert isinstance(p, pp.BroadcastJoinStage) and not p.build_is_left
    assert p.num_partitions == 4


def test_broadcast_respects_join_type(frame: pr.DistFrame, dims: pr.DistFrame) -> None:
    right = phys(dims.join(frame, on="k", how="right"))  # left side small, RIGHT join
    assert isinstance(right, pp.BroadcastJoinStage) and right.build_is_left
    full = phys(frame.join(dims, on="k", how="full"))  # full joins never broadcast
    assert isinstance(full, pp.PartitionedJoinStage)


def test_large_join_shuffles_both_sides(frame: pr.DistFrame, dims: pr.DistFrame) -> None:
    p = phys(frame.join(dims, on="k"), NO_BROADCAST)
    assert isinstance(p, pp.PartitionedJoinStage)
    assert isinstance(p.left, pp.ShuffleStage) and isinstance(p.right, pp.ShuffleStage)
    assert p.left.spec.n == p.right.spec.n


def test_join_key_dtype_mismatch_gets_common_hash_type(s: pr.Session) -> None:
    a = s.from_polars(pl.DataFrame({"k": pl.Series(range(50), dtype=pl.Int32), "x": range(50)}))
    b = s.from_polars(pl.DataFrame({"k2": pl.Series(range(50), dtype=pl.Int64), "y": range(50)}))
    p = phys(a.join(b, left_on="k", right_on="k2"), NO_BROADCAST)
    assert isinstance(p, pp.PartitionedJoinStage) and isinstance(p.left, pp.ShuffleStage)
    assert p.left.spec.casts == (pl.Int64(),)
    assert isinstance(p.right, pp.ShuffleStage) and p.right.spec.casts == (pl.Int64(),)


def test_co_partitioned_join_skips_shuffles(frame: pr.DistFrame, s: pr.Session) -> None:
    other = s.from_polars({"k": [i % 5 for i in range(60)], "w": list(range(60))})
    left = frame.group_by("k").agg(sv=col("v").sum())
    right = other.group_by("k").agg(sw=col("w").sum())
    p = phys(left.join(right, on="k"), NO_BROADCAST)
    assert isinstance(p, pp.PartitionedJoinStage)
    # both inputs are the aggregates' reduce stages — no extra ShuffleStage on top
    assert not isinstance(p.left, pp.ShuffleStage) and not isinstance(p.right, pp.ShuffleStage)
    assert kinds(p).count("ShuffleStage") == 2  # only the two aggregation shuffles


def test_cross_join_broadcasts_smaller(frame: pr.DistFrame, dims: pr.DistFrame) -> None:
    p = phys(frame.join(dims, how="cross"))
    assert isinstance(p, pp.BroadcastJoinStage) and not p.build_is_left


# --------------------------------------------------------------------------- sort / distinct / windows
def test_global_sort_uses_range_shuffle(frame: pr.DistFrame) -> None:
    p = phys(frame.sort("v", "id", descending=[True, False]))
    assert isinstance(p, pp.MapStage) and isinstance(p.input, pp.RangeShuffleStage)
    # partitioned on the first key only (cheap bucketing); the local sort keeps every key
    assert [repr(k) for k in p.input.spec.keys] == ["v"] and p.input.spec.descending == (True,)
    (local_sort,) = p.ops
    assert isinstance(local_sort, lp.Sort) and local_sort.descending == (True, False)


def test_distinct_shuffles_on_subset(frame: pr.DistFrame) -> None:
    p = phys(frame.unique(subset=["k"], keep="first"))
    assert isinstance(p, pp.MapStage) and isinstance(p.input, pp.ShuffleStage)
    assert [repr(k) for k in p.input.spec.keys] == ["k"]
    ordered = phys(frame.unique(maintain_order=True))
    assert isinstance(ordered, pp.MapStage) and ordered.gather


def test_partitioned_window_shuffles_global_window_gathers(frame: pr.DistFrame) -> None:
    w = phys(
        frame.with_columns(
            r=col("v").rank().over("k"), c=col("v").cum_sum().over("k", order_by="id")
        )
    )
    assert isinstance(w, pp.MapStage) and isinstance(w.input, pp.ShuffleStage)
    assert w.partitioning == ("k",)
    g = phys(frame.with_columns(c=col("v").cum_sum()))  # no PARTITION BY → whole frame
    assert isinstance(g, pp.MapStage) and g.gather
    mixed = phys(frame.with_columns(a=col("v").rank().over("k"), b=col("v").rank().over("id")))
    assert isinstance(mixed, pp.MapStage) and mixed.gather


def test_window_after_aggregate_reuses_partitioning(frame: pr.DistFrame) -> None:
    q = (
        frame.group_by("k", "id")
        .agg(t=col("v").sum())
        .with_columns(rk=col("t").rank().over("k", "id"))
    )
    assert kinds(phys(q)).count("ShuffleStage") == 1  # the aggregate's shuffle is reused


def test_window_keys_helper() -> None:
    base = lp.Placeholder(pl.Schema({"a": pl.Int64, "b": pl.Int64}))
    wc = lp.WithColumns(base, (col("a").sum().over("b").alias("x"), (col("a") + 1).alias("y")))
    assert [repr(k) for k in window_keys(wc) or ()] == ["b"]
    assert window_keys(lp.WithColumns(base, (col("a").cum_sum().alias("c"),))) is None
    assert window_keys(lp.Filter(base, col("a") > col("a").mean())) is None


def test_is_narrow() -> None:
    base = lp.Placeholder(pl.Schema({"a": pl.Int64}))
    assert is_narrow(lp.Filter(base, col("a") > 1))
    assert not is_narrow(lp.Filter(base, col("a") > col("a").mean()))
    assert not is_narrow(lp.Sort(base, (col("a"),), (False,), (False,)))


def test_auto_shuffle_partitions_scale_with_size(s: pr.Session) -> None:
    cfg = PolarayConfig(execution={"default_partitions": 4, "target_partition_bytes": 1000})
    big = s.from_polars({"k": list(range(5000)), "v": [1.0] * 5000})
    p = plan_physical(optimize(big.group_by("k").agg(col("v").sum()).plan).plan, cfg, 4)
    assert isinstance(p, pp.MapStage) and isinstance(p.input, pp.ShuffleStage)
    assert p.input.spec.n > 4  # ~80 KB / 1 KB target


# --------------------------------------------------------------------------- task bodies
def test_task_bodies_run_without_ray() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4], "g": [0, 1, 0, 1]})
    base = lp.Placeholder(df.schema)
    ops = (lp.Filter(base, col("a") > 1), lp.WithColumns(base, ((col("a") * 10).alias("b"),)))
    ctx = tasks.TaskContext("q", 0, 0, (df.schema,))
    *tables, m = tasks.run_map(
        ctx, ops, None, tasks.to_arrow(df.slice(0, 2)), tasks.to_arrow(df.slice(2))
    )
    out = pl.from_arrow(tables[0])
    assert isinstance(out, pl.DataFrame) and out["b"].to_list() == [20, 30, 40]
    assert (m.rows_in, m.rows_out) == (4, 3)
    *blocks, _ = tasks.run_map(ctx, (), HashSpec((col("g"),), 2), tasks.to_arrow(df))
    assert len(blocks) == 2 and sum(b.num_rows for b in blocks) == 4
    groups = {tuple(sorted(set(b.column("g").to_pylist()))) for b in blocks}
    assert groups == {(0,), (1,)}


def test_rename_keeps_partitioning_and_one_sided_join_reuse(
    frame: pr.DistFrame, s: pr.Session
) -> None:
    other = s.from_polars({"j": [i % 5 for i in range(60)], "w": list(range(60))})
    left = frame.group_by("k").agg(sv=col("v").sum())
    right = other.group_by("j").agg(sw=col("w").sum()).rename({"j": "k"})  # partitioning renamed
    p = phys(left.join(right, on="k"), NO_BROADCAST)
    assert isinstance(p, pp.PartitionedJoinStage)
    assert not isinstance(p.left, pp.ShuffleStage) and not isinstance(p.right, pp.ShuffleStage)
    # unpartitioned right side: only that side is shuffled to the left's layout
    raw = s.from_polars({"k": [i % 5 for i in range(60)], "w": list(range(60))})
    q = phys(left.join(raw, on="k"), NO_BROADCAST)
    assert isinstance(q, pp.PartitionedJoinStage)
    assert not isinstance(q.left, pp.ShuffleStage) and isinstance(q.right, pp.ShuffleStage)
    assert q.right.spec.n == q.left.num_partitions
