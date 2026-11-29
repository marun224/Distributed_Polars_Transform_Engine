"""Memory management: estimates, engine choice, task memory requests, OOM detection/retry config,
and the task bodies' profiling / engine / OOM hooks (run in-process, without Ray)."""

from __future__ import annotations

import polars as pl
import pyarrow as pa
import pytest
from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col
from polaray.config import ExecutionSettings, PolarayConfig
from polaray.execution import tasks
from polaray.memory import budget

from .test_frame_api import CUSTS, ORDERS

MiB = 1024 * 1024


# ---------------------------------------------------------------- engine choice
@pytest.mark.parametrize(
    ("mode", "size", "expected"),
    [
        ("auto", 10 * MiB, "in-memory"),
        ("auto", 600 * MiB, "streaming"),
        ("in-memory", 10_000 * MiB, "in-memory"),
        ("streaming", 1, "streaming"),
    ],
)
def test_choose_engine(mode: str, size: int, expected: str) -> None:
    settings = ExecutionSettings.model_validate({"polars_engine": mode})
    assert budget.choose_engine(size, settings) == expected
    ctx = tasks.TaskContext("q", 0, 0, polars_engine=mode)
    assert ctx.engine_for(size) == expected


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_local_engine_results_match(engine: str) -> None:
    s = pr.Session(PolarayConfig(execution={"polars_engine": engine}), configure_logs=False)
    q = (
        s.from_polars(ORDERS)
        .join(s.from_polars(CUSTS), on="cust", suffix="_c")
        .group_by("tier")
        .agg(n=pr.len(), total=col("amount").sum())
        .sort("tier")
    )
    res = q.execute()
    assert res.query_profile is not None and res.query_profile.polars_engine == engine
    ref = (
        ORDERS.join(CUSTS, on="cust", suffix="_c")
        .group_by("tier")
        .agg(n=pl.len(), total=pl.col("amount").sum())
        .sort("tier")
    )
    assert_frame_equal(res.frame, ref, check_dtypes=False)


def test_auto_switches_to_streaming_above_threshold() -> None:
    cfg = PolarayConfig(execution={"streaming_threshold_bytes": 1024})
    s = pr.Session(cfg, configure_logs=False)
    res = s.from_polars(ORDERS).filter(col("qty") > 3).execute()
    assert res.query_profile is not None and res.query_profile.polars_engine == "streaming"
    small = pr.Session(configure_logs=False).from_polars(ORDERS).head(3).execute()
    assert small.query_profile is not None and small.query_profile.polars_engine == "in-memory"


# ---------------------------------------------------------------- task memory requests
def test_task_memory_request() -> None:
    st = ExecutionSettings()
    assert budget.task_memory_request(100 * MiB, "multi", st, None) == 300 * MiB
    assert budget.task_memory_request(10 * MiB, "map", st, None) == 32 * MiB  # floor
    capped = budget.task_memory_request(10_000 * MiB, "map", st, 4096 * MiB)
    assert capped == 2048 * MiB  # 0.5 x node memory
    assert (
        budget.task_memory_request(10 * MiB, "map", ExecutionSettings(task_memory="off"), None)
        is None
    )


# ---------------------------------------------------------------- OOM detection & retry config
class OutOfMemoryError(Exception):  # same name as Ray's exception class
    pass


class FakeRayTaskError(Exception):
    def __init__(self, cause: BaseException) -> None:
        super().__init__("task failed")
        self.cause = cause


def test_is_oom() -> None:
    assert budget.is_oom(MemoryError("x"))
    assert budget.is_oom(OutOfMemoryError("killed by the memory monitor"))
    assert budget.is_oom(FakeRayTaskError(MemoryError("in task")))
    chained = RuntimeError("outer")
    chained.__cause__ = MemoryError("inner")
    assert budget.is_oom(chained)
    assert not budget.is_oom(ValueError("bad value"))
    assert not budget.is_oom(FakeRayTaskError(KeyError("k")))


def test_smaller_partitions_halves_sizes() -> None:
    cfg = PolarayConfig(execution={"shuffle_partitions": 6, "default_partitions": 3})
    smaller = budget.smaller_partitions(cfg, parallelism=4)
    a, b = cfg.execution, smaller.execution
    assert b.default_partitions == 6 and b.shuffle_partitions == 12
    assert b.target_split_bytes == a.target_split_bytes // 2
    assert b.target_partition_bytes == a.target_partition_bytes // 2
    assert b.broadcast_threshold_bytes == a.broadcast_threshold_bytes // 2
    auto = budget.smaller_partitions(PolarayConfig(), parallelism=4).execution
    assert auto.default_partitions == 8 and auto.shuffle_partitions == "auto"
    assert cfg.execution.default_partitions == 3  # original untouched


# ---------------------------------------------------------------- task bodies
def _arrow(df: pl.DataFrame) -> pa.Table:
    return tasks.to_arrow(df)


def test_run_map_profiles_operators() -> None:
    s = pr.Session(configure_logs=False)
    filtered = s.from_polars(ORDERS).filter(col("amount") > 50)
    derived = filtered.with_columns(d=col("qty") * 2)
    ops = (filtered._plan, derived._plan)  # each op applies its own step to the task input
    ctx = tasks.TaskContext("q", 3, 1, (ORDERS.schema,), profile=True)
    *tables, m = tasks.run_map(ctx, ops, None, _arrow(ORDERS))
    out = tasks.from_arrow(tuple(tables), pl.Schema())
    expected = ORDERS.filter(pl.col("amount") > 50).with_columns(d=pl.col("qty") * 2)
    assert out.height == expected.height
    assert m.rows_in == ORDERS.height and m.rows_out == expected.height
    assert m.bytes_in > 0 and m.ended >= m.started > 0 and m.engine == "in-memory"
    assert [o.operator.split()[0] for o in m.operators] == ["Filter", "WithColumns"]
    assert [(o.rows_in, o.rows_out) for o in m.operators] == [
        (ORDERS.height, expected.height),
        (expected.height, expected.height),
    ]
    assert all(o.seconds >= 0 for o in m.operators)


def test_run_map_without_profile_has_no_operator_stats() -> None:
    ctx = tasks.TaskContext("q", 0, 0, (ORDERS.schema,), polars_engine="streaming")
    *_, m = tasks.run_map(ctx, (), None, _arrow(ORDERS))
    assert m.operators == [] and m.engine == "streaming"


def test_injected_oom_raises_memory_error() -> None:
    ctx = tasks.TaskContext("q", 2, 0, (ORDERS.schema,), fault_injection="oom_rows:100")
    with pytest.raises(MemoryError, match="emulated limit"):
        tasks.run_map(ctx, (), None, _arrow(ORDERS))
    *_, m = tasks.run_map(ctx, (), None, _arrow(ORDERS.head(100)))  # at the limit: fine
    assert m.rows_out == 100


def test_run_multi_profiles_join_first() -> None:
    s = pr.Session(configure_logs=False)
    joined = s.from_polars(ORDERS).join(s.from_polars(CUSTS), on="cust", suffix="_c")
    template = joined._plan
    ctx = tasks.TaskContext("q", 1, 0, (ORDERS.schema, CUSTS.schema), profile=True)
    *tables, m = tasks.run_multi(ctx, template, (), (1, 1), None, _arrow(ORDERS), _arrow(CUSTS))
    out = tasks.from_arrow(tuple(tables), pl.Schema())
    assert out.height == ORDERS.join(CUSTS, on="cust").height
    assert m.operators[0].operator.startswith("Join")
    assert m.operators[0].rows_in == ORDERS.height + CUSTS.height
