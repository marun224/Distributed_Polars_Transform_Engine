"""The SQL corpus on the Ray engine, plus SQL DML through distributed writers.

Queries run twice: with default planning (broadcast joins for the small tables) and with
broadcasts disabled and an odd shuffle partition count, so joins, aggregations, sorts and windows
go through hash/range shuffles. Results are compared against the same independent references as
the local corpus (Polars SQL or hand-written Polars).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterator
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from pyiceberg.catalog.sql import SqlCatalog

import polaray as pr

from ..unit.test_frame_api import CUSTS, ORDERS
from ..unit.test_sql import DIMS, POLARS_SQL, SPARK_ONLY, _check
from .conftest import ray_config

pytestmark = pytest.mark.distributed

CONFIGS = {
    "default": {},
    "shuffle5": {"broadcast_threshold_bytes": 0, "shuffle_partitions": 5},
}


@pytest.fixture(scope="module", params=list(CONFIGS), ids=list(CONFIGS))
def rs(request: pytest.FixtureRequest, ray_session: pr.Session) -> Iterator[pr.Session]:
    s = pr.Session(ray_config(**CONFIGS[request.param]), configure_logs=False)
    s.register("orders", ORDERS)
    s.register("custs", CUSTS)
    s.register("dims", DIMS)
    yield s


@pytest.fixture(scope="module")
def ctx() -> pl.SQLContext:
    return pl.SQLContext(orders=ORDERS, custs=CUSTS, dims=DIMS, eager=True)


@pytest.mark.parametrize(
    ("sql", "ordered"), POLARS_SQL, ids=[f"q{i:02d}" for i in range(len(POLARS_SQL))]
)
def test_corpus_on_ray(sql: str, ordered: bool, rs: pr.Session, ctx: pl.SQLContext) -> None:
    res = rs.sql(sql).execute()
    assert res.engine == "ray"
    _check(res.frame, ctx.execute(sql), ordered)


@pytest.mark.parametrize(
    ("sql", "ref", "ordered"), SPARK_ONLY, ids=[f"spark{i:02d}" for i in range(len(SPARK_ONLY))]
)
def test_spark_syntax_on_ray(
    sql: str, ref: Callable[[], pl.DataFrame], ordered: bool, rs: pr.Session
) -> None:
    _check(rs.sql(sql).collect(), ref(), ordered)


def test_shuffle_config_really_shuffles(rs: pr.Session) -> None:
    sql = "SELECT c.name, SUM(o.amount) AS t FROM orders o JOIN custs c ON o.cust = c.cust GROUP BY c.name"
    plan = rs.sql(sql).explain(physical=True)
    if rs.config.execution.broadcast_threshold_bytes == 0:
        assert "BroadcastJoin" not in plan and "PartitionedJoin" in plan
    else:
        assert "BroadcastJoin" in plan


# ---------------------------------------------------------------- DML through Ray writers
BASE = pl.DataFrame(
    {
        "id": list(range(1500)),
        "cat": [("a", "b", "c")[i % 3] for i in range(1500)],
        "ts": [dt.datetime(2024, 1, 1) + dt.timedelta(hours=5 * i) for i in range(1500)],
        "amount": [float(i % 89) for i in range(1500)],
    }
)


@pytest.fixture
def cat(tmp_path: Path) -> SqlCatalog:
    (tmp_path / "wh").mkdir()
    c = SqlCatalog(
        "sr",
        uri=f"sqlite:///{(tmp_path / 'c.db').as_posix()}",
        warehouse=(tmp_path / "wh").as_uri(),
        **{"py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"},
    )
    c.create_namespace("n")
    return c


def test_sql_dml_on_ray(ray_session: pr.Session, cat: SqlCatalog) -> None:
    s = pr.Session(ray_config(), catalog=cat, configure_logs=False)
    s.register("base", BASE)
    s.sql("CREATE TABLE n.t PARTITIONED BY (cat, months(ts)) AS SELECT * FROM base")
    s.sql("DELETE FROM n.t WHERE amount > 80")
    s.sql("UPDATE n.t SET amount = -amount WHERE cat = 'b' AND id < 600")
    s.register("chg", pl.DataFrame({"id": [0, 1, 5000], "amount": [9.0, 9.0, 1.0]}))
    s.sql(
        "MERGE INTO n.t t USING chg c ON t.id = c.id "
        "WHEN MATCHED THEN UPDATE SET amount = c.amount "
        "WHEN NOT MATCHED THEN INSERT (id, cat, amount) VALUES (c.id, 'z', c.amount)"
    )
    got = s.table("n.t").collect(engine="local").sort("id")

    m = (pl.col("cat") == "b") & (pl.col("id") < 600)
    exp = (
        BASE.filter(pl.col("amount") <= 80)
        .with_columns(
            pl.when(m).then(-pl.col("amount")).otherwise(pl.col("amount")).alias("amount")
        )
        .with_columns(
            pl.when(pl.col("id").is_in([0, 1]))
            .then(9.0)
            .otherwise(pl.col("amount"))
            .alias("amount")
        )
    )
    new = pl.DataFrame(
        {"id": [5000], "cat": ["z"], "ts": [None], "amount": [1.0]}, schema=BASE.schema
    )
    assert_frame_equal(got, pl.concat([exp, new]).sort("id"))
    agg = s.sql("SELECT cat, COUNT(*) AS n FROM n.t GROUP BY cat ORDER BY cat").execute()
    assert agg.engine == "ray"
    assert agg.frame["n"].sum() == got.height
