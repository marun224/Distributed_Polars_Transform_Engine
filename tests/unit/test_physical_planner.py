"""Physical planning (no Ray needed): fusion, gathers, local+global limits, unions."""

from __future__ import annotations

import polars as pl
import pytest

import polaray as pr
from polaray import col
from polaray.config import PolarayConfig
from polaray.execution import tasks
from polaray.optimizer.optimizer import optimize
from polaray.physical import plan as pp
from polaray.physical.planner import is_narrow, plan_physical
from polaray.plan import logical as lp

CFG = PolarayConfig(execution={"default_partitions": 4})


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


def phys(f: pr.DistFrame) -> pp.PhysicalNode:
    return plan_physical(optimize(f.plan).plan, CFG, parallelism=4)


def op_names(node: pp.PhysicalNode) -> list[str]:
    return [type(o).__name__ for o in getattr(node, "ops", ())]


def test_narrow_ops_fuse_into_scan(frame: pr.DistFrame) -> None:
    p = phys(frame.filter(col("v") > 3).with_columns(w=col("v") * 2).select("id", "w"))
    assert isinstance(p, pp.MemoryScanStage) and p.num_partitions == 4
    assert op_names(p) == ["Filter", "Project", "WithColumns", "Project"]
    assert p.schema.names() == ["id", "w"]


def test_wide_op_gathers(frame: pr.DistFrame) -> None:
    p = phys(frame.group_by("k").agg(col("v").sum()).sort("k"))
    assert isinstance(p, pp.MapStage) and p.gather and p.num_partitions == 1
    assert op_names(p) == ["Aggregate", "Sort"]  # consecutive single-partition ops fused


def test_topn_local_then_global(frame: pr.DistFrame) -> None:
    p = phys(frame.sort("v", descending=True).head(3))
    assert isinstance(p, pp.MapStage) and p.gather and op_names(p) == ["TopN"]
    assert op_names(p.input) == ["Project", "TopN"] or op_names(p.input)[-1] == "TopN"


def test_limit_local_then_global(frame: pr.DistFrame) -> None:
    p = phys(frame.with_columns(z=col("id") + 1).head(7))
    assert isinstance(p, pp.MapStage) and p.gather
    assert op_names(p)[0] == "Limit"
    assert "Limit" in op_names(p.input)


def test_window_and_row_dependent_filter_gather(frame: pr.DistFrame) -> None:
    pw = phys(frame.with_columns(r=col("v").rank().over("k")))
    assert isinstance(pw, pp.MapStage) and pw.gather
    pf = phys(frame.filter(col("v") > col("v").mean()))
    assert isinstance(pf, pp.MapStage) and pf.gather


def test_join_is_multi_input(frame: pr.DistFrame, s: pr.Session) -> None:
    dims = s.from_polars({"k": [0, 1, 2], "name": ["a", "b", "c"]})
    p = phys(frame.join(dims, on="k").filter(col("v") > 1))
    assert isinstance(p, pp.MultiInputStage)
    assert isinstance(p.template, lp.Join)
    assert all(isinstance(c, lp.Placeholder) for c in p.template.children())  # small templates


def test_vertical_union_concatenates_partitions(frame: pr.DistFrame) -> None:
    p = phys(pr.concat([frame, frame]).filter(col("id") < 10))
    assert isinstance(p, pp.UnionStage) and p.num_partitions == 8


def test_small_frame_single_partition_without_override() -> None:
    s = pr.Session(PolarayConfig(), configure_logs=False)
    f = s.from_polars({"a": [1, 2, 3]})
    p = plan_physical(optimize(f.plan).plan, PolarayConfig(), parallelism=8)
    assert p.num_partitions == 1


def test_is_narrow() -> None:
    base = lp.Placeholder(pl.Schema({"a": pl.Int64}))
    assert is_narrow(lp.Filter(base, col("a") > 1))
    assert not is_narrow(lp.Filter(base, col("a") > col("a").mean()))
    assert not is_narrow(lp.WithColumns(base, (col("a").cum_sum().alias("c"),)))
    assert not is_narrow(lp.Sort(base, (col("a"),), (False,), (False,)))


def test_task_bodies_run_without_ray() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4]})
    base = lp.Placeholder(df.schema)
    ops = (lp.Filter(base, col("a") > 1), lp.WithColumns(base, ((col("a") * 10).alias("b"),)))
    ctx = tasks.TaskContext("q", 0, 0, (df.schema,))
    table, m = tasks.run_map(ctx, ops, tasks.to_arrow(df.slice(0, 2)), tasks.to_arrow(df.slice(2)))
    out = pl.from_arrow(table)
    assert isinstance(out, pl.DataFrame) and out["b"].to_list() == [20, 30, 40]
    assert (m.rows_in, m.rows_out) == (4, 3)
    empty, _ = tasks.run_map(ctx, ops)
    assert empty.num_rows == 0 and empty.schema.names == ["a", "b"]
