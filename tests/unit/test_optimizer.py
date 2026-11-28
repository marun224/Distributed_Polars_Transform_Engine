"""Optimizer rules: each rewrite is checked structurally *and* for unchanged results."""

from __future__ import annotations

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polaray as pr
from polaray import col
from polaray.api.frame import DistFrame
from polaray.optimizer.optimizer import optimize
from polaray.optimizer.rules import simplify_expr
from polaray.plan import logical as lp
from polaray.plan.expressions import Literal, lit


@pytest.fixture
def s() -> pr.Session:
    return pr.Session(configure_logs=False)


@pytest.fixture
def orders(s: pr.Session) -> DistFrame:
    return s.from_polars(
        {
            "id": list(range(12)),
            "cust": [1, 2, 1, 3, 2, 1, 4, 3, 2, 1, 5, None],
            "amount": [10.0, 20, 5, 7, 3, 8, 1, 2, 9, 4, 6, 11],
            "status": ["ok", "ok", "bad", "ok", "ok", "bad", "ok", "ok", "ok", "ok", "bad", "ok"],
        }
    )


@pytest.fixture
def custs(s: pr.Session) -> DistFrame:
    return s.from_polars({"cust": [1, 2, 3, 5, 6], "name": list("abcef"), "tier": [1, 2, 1, 3, 1]})


def opt(frame: DistFrame) -> lp.LogicalPlan:
    plan = optimize(frame.plan).plan
    on = frame.collect()
    off = frame.collect(optimize=False)
    key = on.columns
    assert_frame_equal(
        on.sort(key, nulls_last=True), off.sort(key, nulls_last=True), check_exact=False
    )
    return plan


def nodes(plan: lp.LogicalPlan, kind: type) -> list:  # type: ignore[type-arg]
    return [n for n in plan.walk() if isinstance(n, kind)]


def scan(plan: lp.LogicalPlan, i: int = 0) -> lp.InMemoryScan:
    found = nodes(plan, lp.InMemoryScan)
    return found[i]


# --------------------------------------------------------------------------- simplify
def test_constant_folding_and_boolean_simplification() -> None:
    assert repr(simplify_expr(lit(2) * 3 + 1)) == "7"
    assert repr(simplify_expr((col("a") > 1) & (lit(1) < 2))) == "(a > 1)"
    assert repr(simplify_expr((col("a") > 1) | (lit(5) == 5))) == "TRUE"
    assert repr(simplify_expr(~~(col("a") > 1))) == "(a > 1)"
    folded = simplify_expr(lit(1) / 4)
    assert isinstance(folded, Literal) and folded.value == 0.25


def test_true_filter_removed(orders: DistFrame) -> None:
    plan = opt(orders.filter(lit(1) == 1))
    assert not nodes(plan, lp.Filter)
    assert scan(plan).predicate is None


# --------------------------------------------------------------------------- predicates
def test_filters_merge_and_reach_scan(orders: DistFrame) -> None:
    plan = opt(orders.filter(col("amount") > 3).filter(col("status") == "ok"))
    assert not nodes(plan, lp.Filter)
    assert repr(scan(plan).predicate) == "((amount > 3) AND (status = 'ok'))"


def test_pushdown_substitutes_computed_columns(orders: DistFrame) -> None:
    q = orders.with_columns(doubled=col("amount") * 2).filter(col("doubled") > 10)
    plan = opt(q)
    assert repr(scan(plan).predicate) == "((amount * 2) > 10)"
    q2 = orders.select(col("amount").alias("amt"), "id").filter(col("amt") < 5)
    assert repr(scan(opt(q2)).predicate) == "(amount < 5)"


def test_window_is_a_barrier(orders: DistFrame) -> None:
    q = orders.with_columns(rk=col("amount").rank("dense").over("cust")).filter(col("id") > 3)
    plan = opt(q)
    assert scan(plan).predicate is None  # filtering first would change the ranks
    assert nodes(plan, lp.Filter)


def test_row_dependent_filter_is_a_barrier(orders: DistFrame) -> None:
    q = orders.filter(col("status") == "ok").filter(col("amount") > col("amount").mean())
    plan = opt(q)
    # the status filter still reaches the scan, the mean filter stays above it, unmerged
    assert repr(scan(plan).predicate) == "(status = 'ok')"
    assert len(nodes(plan, lp.Filter)) == 1
    q2 = orders.filter(col("amount") > col("amount").mean()).filter(col("status") == "ok")
    plan2 = opt(q2)
    assert scan(plan2).predicate is None  # must not be pushed below the mean filter


def test_aggregate_key_vs_having(orders: DistFrame) -> None:
    q = (
        orders.group_by("cust")
        .agg(total=col("amount").sum())
        .filter(col("cust") > 1)
        .filter(col("total") > 10)
    )
    plan = opt(q)
    assert repr(scan(plan).predicate) == "(cust > 1)"
    (having,) = nodes(plan, lp.Filter)
    assert repr(having.predicate) == "(total > 10)"


def test_join_pushdown_by_side_and_type(orders: DistFrame, custs: DistFrame) -> None:
    inner = orders.join(custs, on="cust").filter(
        (col("status") == "ok") & (col("tier") == 1) & (col("cust") > 1)
    )
    plan = opt(inner)
    left, right = scan(plan, 0), scan(plan, 1)
    assert repr(left.predicate) == "((status = 'ok') AND (cust > 1))"
    assert repr(right.predicate) == "((tier = 1) AND (cust > 1))"  # shared key → both sides

    left_join = orders.join(custs, on="cust", how="left").filter(
        (col("status") == "ok") & (col("tier") == 1)
    )
    plan = opt(left_join)
    assert repr(scan(plan, 0).predicate) == "(status = 'ok')"
    assert scan(plan, 1).predicate is None  # right side of a LEFT join is null-extended
    assert nodes(plan, lp.Filter)

    full = orders.join(custs, on="cust", how="full").filter(col("status") == "ok")
    plan = opt(full)
    assert all(s.predicate is None for s in nodes(plan, lp.InMemoryScan))

    semi = orders.join(custs, on="cust", how="semi").filter(col("amount") > 5)
    assert repr(scan(opt(semi), 0).predicate) == "(amount > 5)"


def test_union_and_sort_pushdown(orders: DistFrame) -> None:
    q = pr.concat([orders, orders]).sort("id").filter(col("id") < 4)
    plan = opt(q)
    assert all(repr(s.predicate) == "(id < 4)" for s in nodes(plan, lp.InMemoryScan))


def test_distinct_pushdown_only_on_subset(orders: DistFrame) -> None:
    q = orders.unique(subset=["cust"], keep="first", maintain_order=True)
    plan = opt(q.filter(col("cust") > 1))
    assert repr(scan(plan).predicate) == "(cust > 1)"
    plan2 = opt(q.filter(col("amount") > 1))
    assert scan(plan2).predicate is None


# --------------------------------------------------------------------------- limits
def test_sort_limit_becomes_topn(orders: DistFrame) -> None:
    plan = opt(orders.sort("amount", descending=True).head(3))
    (top,) = nodes(plan, lp.TopN)
    assert top.n == 3 and not nodes(plan, lp.Sort)


def test_limit_through_projection_into_scan(orders: DistFrame) -> None:
    plan = opt(orders.with_columns(y=col("id") + 1).head(4))
    assert scan(plan).limit == 4
    plan2 = opt(orders.head(8).slice(2, 3))  # limit of limit
    (lim,) = nodes(plan2, lp.Limit)
    assert (lim.n, lim.offset) == (3, 2)


def test_limit_after_filter_and_not_through_window(orders: DistFrame) -> None:
    # The filter reaches the scan first; scans apply predicate *then* limit, so pushing the
    # limit into the same scan is exact.
    plan = opt(orders.filter(col("amount") > 5).head(2))
    assert repr(scan(plan).predicate) == "(amount > 5)" and scan(plan).limit == 2
    # A scan that already limits must not absorb a later filter (limit-then-filter).
    plan_lf = opt(orders.head(3).filter(col("amount") > 5))
    assert scan(plan_lf).limit == 3 and scan(plan_lf).predicate is None
    plan2 = opt(orders.with_columns(c=col("amount").cum_sum().over("cust", order_by="id")).head(2))
    assert scan(plan2).limit is None


def test_limit_into_union_inputs(orders: DistFrame) -> None:
    plan = opt(pr.concat([orders, orders]).head(3))
    assert all(s.limit == 3 for s in nodes(plan, lp.InMemoryScan))


# --------------------------------------------------------------------------- pruning
def test_columns_pruned_to_what_is_needed(orders: DistFrame, custs: DistFrame) -> None:
    q = (
        orders.join(custs, on="cust")
        .with_columns(unused=col("amount") * 100)
        .group_by("name")
        .agg(col("amount").sum())
    )
    plan = opt(q)
    assert scan(plan, 0).columns == ("cust", "amount")
    assert scan(plan, 1).columns == ("cust", "name")
    assert not nodes(plan, lp.WithColumns)  # unused computed column dropped


def test_count_star_keeps_one_column(orders: DistFrame) -> None:
    plan = opt(orders.select(pr.len()))
    assert scan(plan).columns == ("id",)
    assert orders.count() == 12


def test_distinct_without_subset_keeps_all_columns(orders: DistFrame) -> None:
    plan = opt(orders.unique().select("id"))
    assert scan(plan).columns == ("id", "cust", "amount", "status")


def test_explain_lists_rules(orders: DistFrame) -> None:
    text = orders.filter(col("id") > 1).select("id").explain()
    assert "Optimized Logical Plan" in text and "push_down_predicates" in text
    raw = orders.filter(col("id") > 1).explain(optimized=False)
    assert "Filter (id > 1)" in raw


def test_optimizer_reaches_fixed_point(orders: DistFrame) -> None:
    res = optimize(orders.filter(col("id") > 1).filter(col("id") < 9).head(2).plan)
    assert res.iterations <= 4
    again = optimize(res.plan)
    assert again.plan.key() == res.plan.key()
    assert pl.DataFrame  # keep import used
