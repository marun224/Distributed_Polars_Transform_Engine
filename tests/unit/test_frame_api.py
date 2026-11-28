"""DistFrame API: a differential corpus against plain Polars (+ optimizer on/off), and errors."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col, lit, when
from polaray.api.frame import DistFrame

N = 500
ORDERS = pl.DataFrame(
    {
        "id": list(range(N)),
        "cust": [None if i % 97 == 0 else i % 23 for i in range(N)],
        "amount": [round((i * 7919) % 1000 / 10, 1) for i in range(N)],
        "qty": [i % 9 for i in range(N)],
        "status": [("ok", "bad", "refund")[i % 3] for i in range(N)],
        "ts": [dt.datetime(2024, 1, 1) + dt.timedelta(hours=5 * i) for i in range(N)],
        "note": [None if i % 4 else f" Note-{i} " for i in range(N)],
    }
)
CUSTS = pl.DataFrame(
    {
        "cust": list(range(0, 30, 2)),
        "name": [f"c{i}" for i in range(0, 30, 2)],
        "tier": [i % 3 for i in range(0, 30, 2)],
        "amount": [float(i) for i in range(0, 30, 2)],  # name clash with orders.amount
    }
)


@pytest.fixture(scope="module")
def s() -> pr.Session:
    return pr.Session(configure_logs=False)


@pytest.fixture(scope="module")
def o(s: pr.Session) -> DistFrame:
    return s.from_polars(ORDERS)


@pytest.fixture(scope="module")
def c(s: pr.Session) -> DistFrame:
    return s.from_polars(CUSTS)


OL, CL = ORDERS.lazy(), CUSTS.lazy()

# (name, polaray query, equivalent polars query)
CASES: list[tuple[str, Callable[[DistFrame, DistFrame], DistFrame], Callable[[], pl.LazyFrame]]] = [
    (
        "filter_select",
        lambda o, c: o.filter((col("amount") > 50) & (col("status") != "bad")).select(
            "id", "amount"
        ),
        lambda: OL.filter((pl.col("amount") > 50) & (pl.col("status") != "bad")).select(
            "id", "amount"
        ),
    ),
    (
        "with_columns_arith_functions",
        lambda o, c: o.with_columns(
            total=col("amount") * col("qty"),
            r=(col("amount") / 3).round(2),
            n=col("note").str.strip_chars().str.to_lowercase(),
            day=col("ts").dt.date(),
            hr=col("ts").dt.hour(),
        ),
        lambda: OL.with_columns(
            total=pl.col("amount") * pl.col("qty"),
            r=(pl.col("amount") / 3).round(2),
            n=pl.col("note").str.strip_chars().str.to_lowercase(),
            day=pl.col("ts").dt.date(),
            hr=pl.col("ts").dt.hour(),
        ),
    ),
    (
        "when_then_otherwise",
        lambda o, c: o.select(
            "id",
            band=when(col("amount") > 80)
            .then(lit("high"))
            .when(col("amount") > 30)
            .then(lit("mid"))
            .otherwise(lit("low")),
            flag=when(col("qty") == 0).then(lit(1)),
        ),
        lambda: OL.select(
            "id",
            band=pl.when(pl.col("amount") > 80)
            .then(pl.lit("high"))
            .when(pl.col("amount") > 30)
            .then(pl.lit("mid"))
            .otherwise(pl.lit("low")),
            flag=pl.when(pl.col("qty") == 0).then(pl.lit(1)),
        ),
    ),
    (
        "group_by_many_aggs",
        lambda o, c: o.group_by("status", "qty").agg(
            n=pr.len(),
            s=col("amount").sum(),
            m=col("amount").mean(),
            lo=col("amount").min(),
            hi=col("amount").max(),
            nu=col("cust").n_unique(),
            nn=col("note").count(),
            sd=col("amount").std(),
            md=col("amount").median(),
        ),
        lambda: OL.group_by("status", "qty").agg(
            n=pl.len(),
            s=pl.col("amount").sum(),
            m=pl.col("amount").mean(),
            lo=pl.col("amount").min(),
            hi=pl.col("amount").max(),
            nu=pl.col("cust").n_unique(),
            nn=pl.col("note").count(),
            sd=pl.col("amount").std(),
            md=pl.col("amount").median(),
        ),
    ),
    (
        "group_by_expression_key_and_post_agg_math",
        lambda o, c: o.group_by(col("ts").dt.month().alias("month")).agg(
            avg_ticket=col("amount").sum() / pr.len(), share=(col("qty") > 4).mean()
        ),
        lambda: OL.group_by(pl.col("ts").dt.month().alias("month")).agg(
            avg_ticket=pl.col("amount").sum() / pl.len(), share=(pl.col("qty") > 4).mean()
        ),
    ),
    (
        "global_aggregate",
        lambda o, c: o.select(
            pr.sum("amount"), pr.len().alias("rows"), col("cust").max().alias("mx")
        ),
        lambda: OL.select(
            pl.sum("amount"), pl.len().alias("rows"), pl.col("cust").max().alias("mx")
        ),
    ),
    (
        "having",
        lambda o, c: o.group_by("cust").agg(t=col("amount").sum()).filter(col("t") > 1000),
        lambda: OL.group_by("cust").agg(t=pl.col("amount").sum()).filter(pl.col("t") > 1000),
    ),
    (
        "inner_join_with_suffix",
        lambda o, c: o.join(c, on="cust").select("id", "name", "amount", "amount_right"),
        lambda: OL.join(CL, on="cust").select("id", "name", "amount", "amount_right"),
    ),
    (
        "left_join_then_filter_right",
        lambda o, c: o.join(c, on="cust", how="left").filter(
            col("tier").is_null() | (col("tier") == 1)
        ),
        lambda: OL.join(CL, on="cust", how="left").filter(
            pl.col("tier").is_null() | (pl.col("tier") == 1)
        ),
    ),
    (
        "full_join",
        lambda o, c: o.select("cust", "id").join(c.select("cust", "name"), on="cust", how="full"),
        lambda: OL.select("cust", "id").join(CL.select("cust", "name"), on="cust", how="full"),
    ),
    (
        "right_join",
        lambda o, c: o.select("cust", "id").join(c.select("cust", "tier"), on="cust", how="right"),
        lambda: OL.select("cust", "id").join(CL.select("cust", "tier"), on="cust", how="right"),
    ),
    (
        "semi_anti_join",
        lambda o, c: pr.concat(
            [
                o.join(c, on="cust", how="semi").with_columns(kind=lit("semi")),
                o.join(c, on="cust", how="anti").with_columns(kind=lit("anti")),
            ]
        ),
        lambda: pl.concat(
            [
                OL.join(CL, on="cust", how="semi").with_columns(kind=pl.lit("semi")),
                OL.join(CL, on="cust", how="anti").with_columns(kind=pl.lit("anti")),
            ]
        ),
    ),
    (
        "join_different_key_names",
        lambda o, c: o.join(c.rename({"cust": "cid"}), left_on="cust", right_on="cid").select(
            "id", "name"
        ),
        lambda: OL.join(CL.rename({"cust": "cid"}), left_on="cust", right_on="cid").select(
            "id", "name"
        ),
    ),
    (
        "cross_join_small",
        lambda o, c: (
            o.filter(col("id") < 3).select("id").join(c.select("tier").unique(), how="cross")
        ),
        lambda: (
            OL.filter(pl.col("id") < 3).select("id").join(CL.select("tier").unique(), how="cross")
        ),
    ),
    (
        "windows_rank_lag_cum_rolling",
        lambda o, c: o.with_columns(
            rk=col("amount").rank("min", descending=True).over("status"),
            lag=col("amount").shift(1).over("status", order_by="ts"),
            cs=col("qty").cum_sum().over("status", order_by="ts"),
            rm=col("amount").rolling_mean(3, min_samples=1).over("status", order_by="ts"),
            tot=col("amount").sum().over("status"),
            rn=pr.row_number().over("status", order_by="id"),
        ),
        lambda: OL.with_columns(
            rk=pl.col("amount").rank("min", descending=True).over("status"),
            lag=pl.col("amount").shift(1).over("status", order_by="ts"),
            cs=pl.col("qty").cum_sum().over("status", order_by="ts"),
            rm=pl.col("amount").rolling_mean(3, min_samples=1).over("status", order_by="ts"),
            tot=pl.col("amount").sum().over("status"),
            rn=pl.int_range(1, pl.len() + 1).over("status", order_by="id"),
        ),
    ),
    (
        "top_per_group_via_window",
        lambda o, c: (
            o.with_columns(rk=col("amount").rank("ordinal", descending=True).over("cust"))
            .filter(col("rk") <= 2)
            .select("cust", "amount", "rk")
        ),
        lambda: (
            OL.with_columns(rk=pl.col("amount").rank("ordinal", descending=True).over("cust"))
            .filter(pl.col("rk") <= 2)
            .select("cust", "amount", "rk")
        ),
    ),
    (
        "above_average_filter",
        lambda o, c: o.filter(col("amount") > col("amount").mean()).select("id"),
        lambda: OL.filter(pl.col("amount") > pl.col("amount").mean()).select("id"),
    ),
    (
        "sort_head_topn",
        lambda o, c: (
            o.sort("amount", "id", descending=[True, False]).head(7).select("id", "amount")
        ),
        lambda: OL.sort("amount", "id", descending=[True, False]).head(7).select("id", "amount"),
    ),
    (
        "sort_nulls_last",
        lambda o, c: o.sort("cust", nulls_last=True).select("cust").head(30),
        lambda: OL.sort("cust", nulls_last=True).select("cust").head(30),
    ),
    (
        "unique_subset_and_full",
        lambda o, c: o.select("status", "qty").unique(),
        lambda: OL.select("status", "qty").unique(),
    ),
    (
        "wildcards",
        lambda o, c: o.select(pr.cols("amount", "qty").max(), pr.len()),
        lambda: OL.select(pl.col("amount", "qty").max(), pl.len()),
    ),
    (
        "exclude_and_rename_drop",
        lambda o, c: o.select(pr.exclude("note", "ts")).rename({"amount": "amt"}).drop("qty"),
        lambda: OL.select(pl.exclude("note", "ts")).rename({"amount": "amt"}).drop("qty"),
    ),
    (
        "coalesce_fill_null_is_in",
        lambda o, c: o.select(
            "id",
            k=pr.coalesce("cust", lit(-1)),
            f=col("note").fill_null(lit("none")),
            hit=col("qty").is_in([1, 2, 3]),
        ),
        lambda: OL.select(
            "id",
            k=pl.coalesce("cust", pl.lit(-1)),
            f=pl.col("note").fill_null(pl.lit("none")),
            hit=pl.col("qty").is_in([1, 2, 3]),
        ),
    ),
    (
        "temporal_string_filter",
        lambda o, c: (
            o.filter(col("ts") >= "2024-02-01")
            .filter(col("ts") < dt.date(2024, 2, 15))
            .select("id")
        ),
        lambda: (
            OL.filter(pl.col("ts") >= dt.datetime(2024, 2, 1))
            .filter(pl.col("ts") < dt.datetime(2024, 2, 15))
            .select("id")
        ),
    ),
    (
        "nested_pipeline",
        lambda o, c: (
            o.join(c.select("cust", "tier"), on="cust")
            .with_columns(val=col("amount") * col("qty"))
            .filter(col("status") == "ok")
            .group_by("tier")
            .agg(v=col("val").sum(), n=pr.len())
            .sort("v", descending=True)
        ),
        lambda: (
            OL.join(CL.select("cust", "tier"), on="cust")
            .with_columns(val=pl.col("amount") * pl.col("qty"))
            .filter(pl.col("status") == "ok")
            .group_by("tier")
            .agg(v=pl.col("val").sum(), n=pl.len())
            .sort("v", descending=True)
        ),
    ),
]


def _canon(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort(df.columns, nulls_last=True)


@pytest.mark.parametrize(("name", "query", "reference"), CASES, ids=[c[0] for c in CASES])
def test_matches_polars(name, query, reference, o: DistFrame, c: DistFrame) -> None:  # type: ignore[no-untyped-def]
    frame = query(o, c)
    expected = reference().collect()
    got = frame.collect()
    unopt = frame.collect(optimize=False)
    assert got.schema == expected.schema, name
    # Float aggregates may differ in the last bits (parallel summation order) → tolerant compare.
    if name in ("sort_head_topn", "sort_nulls_last", "nested_pipeline"):
        assert_frame_equal(got, expected, check_exact=False)  # ordered results
    else:
        assert_frame_equal(_canon(got), _canon(expected), check_exact=False)
    assert_frame_equal(_canon(unopt), _canon(got), check_exact=False)
    assert frame.schema == expected.schema


# --------------------------------------------------------------------------- API behaviour
def test_lazy_until_collect_and_schema(o: DistFrame) -> None:
    q = o.filter(col("amount") > 1).select("id", x=col("amount") * 2)
    assert q.columns == ["id", "x"] and q.schema["x"] == pl.Float64
    assert "Project" in repr(q)


def test_count_to_arrow_slice(o: DistFrame) -> None:
    assert o.count() == N
    assert o.filter(col("status") == "ok").count() == len([i for i in range(N) if i % 3 == 0])
    assert o.select("id").to_arrow().num_rows == N
    assert o.sort("id").slice(10, 3).collect()["id"].to_list() == [10, 11, 12]


def test_filter_constraints_kwargs(o: DistFrame) -> None:
    assert (
        o.filter(status="ok", qty=0).count()
        == ORDERS.filter((pl.col("status") == "ok") & (pl.col("qty") == 0)).height
    )


def test_group_by_len_helper(o: DistFrame) -> None:
    got = o.group_by("status").len().collect().sort("status")
    assert got.equals(ORDERS.group_by("status").len().sort("status"))


def test_execute_reports(o: DistFrame) -> None:
    res = o.filter(col("id") < 5).execute()
    assert res.frame.height == 5 and res.seconds >= 0 and res.scans == []


@pytest.mark.parametrize(
    ("build", "error", "match"),
    [
        (lambda o: o.select(col("amount").sum(), "id"), pr.PlanningError, "cannot mix"),
        (lambda o: o.group_by("status").agg(col("amount")), pr.PlanningError, "not an aggregation"),
        (lambda o: o.filter(col("amont") > 1), pr.ColumnNotFoundError, "did you mean 'amount'"),
        (lambda o: o.select("nope"), pr.ColumnNotFoundError, "nope"),
        (lambda o: o.filter(col("amount") + 1), pr.PlanningError, "not boolean"),
        (lambda o: o.drop("zzz"), pr.ColumnNotFoundError, "zzz"),
        (lambda o: o.join(o, how="inner"), pr.PlanningError, "needs on="),
        (lambda o: o.slice(-1, 3), pr.PlanningError, "negative"),
        (lambda o: o.sort("id", "qty", descending=[True]), pr.PlanningError, "one value per"),
        (lambda o: o.group_by(col("amount").sum()), pr.PlanningError, "row-wise"),
        (lambda o: o.select(pl.col("id")), TypeError, "polaray expressions"),
    ],
)
def test_errors(o: DistFrame, build, error, match) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(error, match=match):
        build(o)


def test_cross_session_join_rejected(o: DistFrame) -> None:
    other = pr.Session(configure_logs=False).from_polars(CUSTS)
    with pytest.raises(pr.PlanningError, match="different sessions"):
        o.join(other, on="cust")
