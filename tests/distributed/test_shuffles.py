"""Shuffle-based operators on Ray vs the local engine, over seeded random data.

Each query runs under configurations that force specific strategies (broadcast off, odd shuffle
partition counts) so hash shuffles, partitioned joins, range sorts and partitioned windows are
all exercised — and the physical plan is checked to confirm the intended strategy ran.
"""

from __future__ import annotations

import random
from collections.abc import Callable

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col
from polaray.execution.local import ExecutionResult

from .conftest import ray_config

pytestmark = pytest.mark.distributed

SEEDS = (11, 29)
CONFIGS = {
    "shuffle3": {"broadcast_threshold_bytes": 0, "shuffle_partitions": 3},
    "shuffle7": {"broadcast_threshold_bytes": 0, "shuffle_partitions": 7},
}


def make_data(seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    rnd = random.Random(seed)
    n = 3000

    def key() -> int | None:
        r = rnd.random()
        if r < 0.05:
            return None
        if r < 0.45:
            return 7  # heavy hitter (skew)
        return rnd.randrange(60)

    facts = pl.DataFrame(
        {
            "id": list(range(n)),
            "k": pl.Series([key() for _ in range(n)], dtype=pl.Int32),
            "g": [rnd.choice(["x", "y", "z", None]) for _ in range(n)],
            "v": [None if rnd.random() < 0.05 else rnd.uniform(-100, 100) for _ in range(n)],
            "q": [rnd.randrange(10) for _ in range(n)],
            "f": [float("nan") if rnd.random() < 0.02 else rnd.random() for _ in range(n)],
        }
    )
    dims = pl.DataFrame(
        {
            "k": pl.Series([None, *range(0, 80, 2)], dtype=pl.Int64),  # Int64 vs Int32 keys
            "g": [None, *[rnd.choice(["x", "y", "z"]) for _ in range(40)]],
            "label": [f"L{i}" for i in range(41)],
            "w": [rnd.randrange(100) for _ in range(41)],
        }
    )
    return facts, dims


Query = Callable[[pr.DistFrame, pr.DistFrame], pr.DistFrame]

QUERIES: list[tuple[str, Query, str, bool]] = [
    # (name, query, physical node that must appear, result is ordered)
    (
        "agg_decomposable",
        lambda f, d: f.group_by("k", "g").agg(
            n=pr.len(),
            s=col("v").sum(),
            m=col("v").mean(),
            lo=col("v").min(),
            hi=col("v").max(),
            c=col("v").count(),
            nc=col("v").null_count(),
            sd=col("v").std(),
            vr=col("v").var(0),
            any_big=(col("q") > 8).any(),
            ratio=col("v").sum() / pr.len(),
        ),
        "ShuffleStage",
        False,
    ),
    (
        "agg_not_decomposable",
        lambda f, d: f.group_by(col("q") % 3).agg(
            med=col("v").median(), nu=col("k").n_unique(), p90=col("v").quantile(0.9)
        ),
        "ShuffleStage",
        False,
    ),
    (
        "global_agg_two_phase",
        lambda f, d: f.select(s=col("v").sum(), sd=col("v").std(), n=pr.len(), fm=col("f").max()),
        "MapStage gather",
        False,
    ),
    (
        "inner_join_cast_keys",
        lambda f, d: f.join(d.select("k", "label"), on="k"),
        "PartitionedJoinStage",
        False,
    ),
    (
        "left_join",
        lambda f, d: f.join(d.select("k", "w"), on="k", how="left"),
        "PartitionedJoinStage",
        False,
    ),
    (
        "right_join",
        lambda f, d: f.select("k", "id").join(d.select("k", "w"), on="k", how="right"),
        "PartitionedJoinStage",
        False,
    ),
    (
        "full_join",
        lambda f, d: f.select("k", "id").join(d.select("k", "label"), on="k", how="full"),
        "PartitionedJoinStage",
        False,
    ),
    ("semi_join", lambda f, d: f.join(d, on="k", how="semi"), "PartitionedJoinStage", False),
    ("anti_join", lambda f, d: f.join(d, on="k", how="anti"), "PartitionedJoinStage", False),
    (
        "multi_key_join_with_nulls",
        lambda f, d: f.join(d.select("k", "g", "label"), on=["k", "g"]),
        "PartitionedJoinStage",
        False,
    ),
    (
        "join_then_aggregate",
        lambda f, d: (
            f.join(d.select("k", "label"), on="k")
            .group_by("label")
            .agg(t=col("v").sum(), n=pr.len())
        ),
        "PartitionedJoinStage",
        False,
    ),
    (
        "cross_join",
        lambda f, d: f.filter(col("id") < 40).select("id").join(d.select("w").head(5), how="cross"),
        "BroadcastJoinStage",
        False,
    ),
    (
        "global_sort_multi_key",
        lambda f, d: f.sort(
            "g", "v", "id", descending=[False, True, False], nulls_last=[True, False, False]
        ),
        "RangeShuffleStage",
        True,
    ),
    (
        "sort_then_project",
        lambda f, d: f.sort("k", "id", nulls_last=True).select("k", "id"),
        "RangeShuffleStage",
        True,
    ),
    (
        "distinct_subset_first",
        lambda f, d: f.unique(subset=["k", "g"], keep="first"),
        "ShuffleStage",
        False,
    ),
    ("distinct_last", lambda f, d: f.unique(subset=["q"], keep="last"), "ShuffleStage", False),
    ("distinct_none", lambda f, d: f.select("k", "q").unique(keep="none"), "ShuffleStage", False),
    (
        "partitioned_windows",
        lambda f, d: f.with_columns(
            rk=col("v").rank("ordinal", descending=True).over("k"),
            lag=col("v").shift(1).over("k", order_by="id"),
            cs=col("q").cum_sum().over("k", order_by="id"),
            tot=col("v").sum().over("k"),
            rm=col("v").rolling_mean(3, min_samples=1).over("k", order_by="id"),
        ),
        "ShuffleStage",
        False,
    ),
    (
        "frame_order_window",
        lambda f, d: f.with_columns(cs=col("q").cum_sum().over("g")),  # relies on input order
        "ShuffleStage",
        False,
    ),
    (
        "window_filter_top2",
        lambda f, d: f.filter(col("v").rank("ordinal", descending=True).over("g") <= 2).select(
            "g", "v", "id"
        ),
        "ShuffleStage",
        False,
    ),
    (
        "agg_then_window_reuses_shuffle",
        lambda f, d: (
            f.group_by("k", "q")
            .agg(t=col("v").sum())
            .with_columns(rk=col("t").rank("ordinal").over("k", "q"))
        ),
        "ShuffleStage",
        False,
    ),
]


def _canon(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort(df.columns, nulls_last=True)


@pytest.fixture(scope="module", params=SEEDS, ids=[f"seed{s}" for s in SEEDS])
def data(request: pytest.FixtureRequest) -> tuple[pl.DataFrame, pl.DataFrame]:
    return make_data(request.param)


@pytest.mark.parametrize("cfg_name", sorted(CONFIGS))
@pytest.mark.parametrize(("name", "query", "node", "ordered"), QUERIES, ids=[q[0] for q in QUERIES])
def test_shuffle_operators_match_local(  # type: ignore[no-untyped-def]
    ray_session, data, cfg_name: str, name: str, query: Query, node: str, ordered: bool
) -> None:
    facts, dims = data
    s = pr.Session(ray_config(**CONFIGS[cfg_name]), configure_logs=False)
    frame = query(s.from_polars(facts), s.from_polars(dims))
    res: ExecutionResult = frame.execute(engine="ray")
    assert res.physical is not None
    assert node in res.physical.explain(), f"{name}: expected {node} in plan"
    expected = frame.collect(engine="local")
    assert res.frame.schema == expected.schema, name
    if ordered:
        assert_frame_equal(res.frame, expected)
    else:
        assert_frame_equal(_canon(res.frame), _canon(expected), check_exact=False)


def test_shuffle_partition_counts_in_stages(ray_session: pr.Session) -> None:
    facts, _ = make_data(5)
    s = pr.Session(ray_config(shuffle_partitions=6), configure_logs=False)
    res = s.from_polars(facts).group_by("k").agg(pr.len()).execute(engine="ray")
    reduce_stage = res.stages[-1]
    assert reduce_stage.tasks == 6  # one reducer per shuffle partition
    producer = res.stages[0]
    assert producer.tasks == 4 and "hash[k] → 6" in producer.description
    assert producer.rows_out < facts.height  # partial aggregation shrank the shuffle
