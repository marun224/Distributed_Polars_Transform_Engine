"""Logical optimizer rules.

Every rule is a pure function ``LogicalPlan -> LogicalPlan`` that preserves results exactly.
Correctness guards worth knowing:

* rows are never filtered or limited *below* row-dependent expressions (windows, rank/cum/shift,
  bare aggregates) — that would change their values;
* outer joins only receive predicates on their preserved side;
* scans always keep at least one column so row counts survive (``count(*)``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import polars as pl

from polaray.plan import expressions as ir
from polaray.plan import logical as lp


# =========================================================================== helpers
def _wrap(node: lp.LogicalPlan, preds: list[ir.Expr]) -> lp.LogicalPlan:
    combined = ir.all_of(*preds)
    return lp.Filter(node, combined) if combined is not None else node


def _rebuild(node: lp.LogicalPlan, **changes: Any) -> lp.LogicalPlan:
    return replace(cast(Any, node), **changes)


def _map_exprs(node: lp.LogicalPlan, f: Callable[[ir.Expr], ir.Expr]) -> lp.LogicalPlan:
    """Apply ``f`` to every expression held by ``node``."""
    match node:
        case lp.Filter():
            return _rebuild(node, predicate=f(node.predicate))
        case lp.Project() | lp.WithColumns():
            return _rebuild(node, exprs=tuple(f(e) for e in node.exprs))
        case lp.Aggregate():
            return _rebuild(
                node, keys=tuple(f(k) for k in node.keys), aggs=tuple(f(a) for a in node.aggs)
            )
        case lp.IcebergScan() | lp.InMemoryScan() if node.predicate is not None:
            return _rebuild(node, predicate=f(node.predicate))
    return node


def _is_true(e: ir.Expr) -> bool:
    return isinstance(e, ir.Literal) and e.value is True


def _is_false(e: ir.Expr) -> bool:
    return isinstance(e, ir.Literal) and e.value is False


# =========================================================================== 1. simplify
def simplify_expr(expr: ir.Expr) -> ir.Expr:
    """Boolean simplification + constant folding (via Polars, so semantics match exactly)."""

    def step(e: ir.Expr) -> ir.Expr:
        if isinstance(e, ir.Not):
            if isinstance(e.operand, ir.Not):
                return e.operand.operand
            if isinstance(e.operand, ir.Literal) and isinstance(e.operand.value, bool):
                return ir.Literal(not e.operand.value)
        if isinstance(e, ir.BinaryOp) and e.op == "and":
            if _is_true(e.left):
                return e.right
            if _is_true(e.right):
                return e.left
            if _is_false(e.left) or _is_false(e.right):
                return ir.Literal(False)
        if isinstance(e, ir.BinaryOp) and e.op == "or":
            if _is_false(e.left):
                return e.right
            if _is_false(e.right):
                return e.left
            if _is_true(e.left) or _is_true(e.right):
                return ir.Literal(True)
        return _fold_constant(e)

    return expr.transform(step)


_FOLDABLE = (ir.BinaryOp, ir.Not, ir.Negate, ir.UnaryPredicate, ir.Cast, ir.FunctionCall, ir.IsIn)


def _fold_constant(e: ir.Expr) -> ir.Expr:
    if not isinstance(e, _FOLDABLE) or ir.is_row_dependent(e):
        return e
    kids = e.children()
    if not kids or not all(isinstance(k, ir.Literal) for k in kids):
        return e
    try:
        s = pl.select(e.to_polars()).to_series()
    except Exception:
        return e
    if s.len() != 1 or isinstance(s.dtype, (pl.List, pl.Struct, pl.Array, pl.Object)):
        return e
    value = s.item()
    if isinstance(s.dtype, pl.Null):
        return ir.Literal(None)
    return ir.Literal(value, s.dtype if not isinstance(value, bool) else None)


def simplify_expressions(plan: lp.LogicalPlan) -> lp.LogicalPlan:
    def rule(node: lp.LogicalPlan) -> lp.LogicalPlan:
        node = _map_exprs(node, simplify_expr)
        if isinstance(node, lp.Filter) and _is_true(node.predicate):
            return node.input
        if (
            isinstance(node, (lp.IcebergScan, lp.InMemoryScan))
            and node.predicate is not None
            and _is_true(node.predicate)
        ):
            return _rebuild(node, predicate=None)
        return node

    return plan.transform_up(rule)


# =========================================================================== 2. merge filters
def merge_filters(plan: lp.LogicalPlan) -> lp.LogicalPlan:
    def rule(node: lp.LogicalPlan) -> lp.LogicalPlan:
        if isinstance(node, lp.Filter) and isinstance(node.input, lp.Filter):
            inner = node.input
            if ir.is_row_dependent(inner.predicate) or ir.is_row_dependent(node.predicate):
                return node  # merging would change the rows a row-dependent predicate sees
            return lp.Filter(inner.input, inner.predicate & node.predicate)
        return node

    return plan.transform_up(rule)


# =========================================================================== 3. predicate pushdown
def push_down_predicates(plan: lp.LogicalPlan) -> lp.LogicalPlan:
    return _push(plan, [])


def _barrier(node: lp.LogicalPlan, preds: list[ir.Expr]) -> lp.LogicalPlan:
    return _wrap(node.with_children([_push(c, []) for c in node.children()]), preds)


def _push(node: lp.LogicalPlan, preds: list[ir.Expr]) -> lp.LogicalPlan:
    match node:
        case lp.Filter() if ir.is_row_dependent(node.predicate):
            # e.g. x > mean(x): its value depends on exactly which rows reach it → barrier
            return _wrap(_rebuild(node, input=_push(node.input, [])), preds)

        case lp.Filter():
            return _push(node.input, preds + ir.split_conjuncts(node.predicate))

        case lp.IcebergScan() | lp.InMemoryScan():
            if not preds:
                return node
            if node.limit is not None:  # limit then filter ≠ filter then limit
                return _wrap(node, preds)
            combined = ir.all_of(*ir.split_conjuncts(node.predicate), *preds)
            return _rebuild(node, predicate=combined)

        case lp.Project() | lp.WithColumns():
            if any(ir.is_row_dependent(e) for e in node.exprs):
                return _barrier(node, preds)
            mapping = _definitions(node)
            down, keep = [], []
            for p in preds:
                if p.columns() <= set(mapping):
                    down.append(ir.substitute(p, mapping))
                else:
                    keep.append(p)
            return _wrap(_rebuild(node, input=_push(node.input, down)), keep)

        case lp.Sort():
            return _rebuild(node, input=_push(node.input, preds))

        case lp.Distinct():
            allowed = set(node.subset) if node.subset else set(node.schema.names())
            down = [p for p in preds if p.columns() <= allowed]
            keep = [p for p in preds if not p.columns() <= allowed]
            return _wrap(_rebuild(node, input=_push(node.input, down)), keep)

        case lp.Aggregate():
            key_map: dict[str, ir.Expr] = {}
            for k in node.keys:
                base = ir.strip_alias(k)
                if isinstance(base, ir.Column):
                    key_map[k.output_name] = base
            down = [ir.substitute(p, key_map) for p in preds if p.columns() <= set(key_map)]
            keep = [p for p in preds if not p.columns() <= set(key_map)]
            return _wrap(_rebuild(node, input=_push(node.input, down)), keep)

        case lp.Join():
            return _push_join(node, preds)

        case lp.Union() if node.how == "vertical":
            return _rebuild(node, inputs=tuple(_push(c, list(preds)) for c in node.inputs))

    return _barrier(node, preds)


def _definitions(node: lp.Project | lp.WithColumns) -> dict[str, ir.Expr]:
    """Output column → expression over the node's input (for pushable, row-wise nodes)."""
    mapping: dict[str, ir.Expr] = {}
    if isinstance(node, lp.WithColumns):
        mapping = {c: ir.Column(c) for c in node.input.schema.names()}
    for e in node.exprs:
        mapping[e.output_name] = ir.strip_alias(e)
    return mapping


def _push_join(node: lp.Join, preds: list[ir.Expr]) -> lp.LogicalPlan:
    left_names = set(node.left.schema.names())
    right_names = set(node.right.schema.names())
    shared_keys = {
        a.name
        for a, b in zip(node.left_on, node.right_on, strict=True)
        if isinstance(a, ir.Column) and isinstance(b, ir.Column) and a.name == b.name
    }
    left_ok = node.how in ("inner", "left", "semi", "anti", "cross")
    right_ok = node.how in ("inner", "right", "cross")
    to_left: list[ir.Expr] = []
    to_right: list[ir.Expr] = []
    keep: list[ir.Expr] = []
    for p in preds:
        cols = p.columns()
        if node.how in ("semi", "anti"):
            (to_left if cols <= left_names else keep).append(p)
        elif left_ok and cols <= left_names and not cols & right_names:
            to_left.append(p)
        elif right_ok and cols <= right_names and not cols & left_names:
            to_right.append(p)
        elif node.how == "inner" and cols and cols <= shared_keys:
            to_left.append(p)
            to_right.append(p)  # same key on both sides: filter both inputs
        else:
            keep.append(p)
    new = _rebuild(node, left=_push(node.left, to_left), right=_push(node.right, to_right))
    return _wrap(new, keep)


# =========================================================================== 4. limits
def push_down_limits(plan: lp.LogicalPlan) -> lp.LogicalPlan:
    def rule(node: lp.LogicalPlan) -> lp.LogicalPlan:
        if not isinstance(node, lp.Limit):
            return node
        child = node.input
        match child:
            case lp.Limit():
                n = min(node.n, max(0, child.n - node.offset))
                return lp.Limit(child.input, n, child.offset + node.offset)
            case lp.Sort() if node.offset == 0:
                return lp.TopN(child.input, child.by, child.descending, child.nulls_last, node.n)
            case lp.TopN() if node.offset == 0:
                return _rebuild(child, n=min(child.n, node.n))
            case lp.Project() | lp.WithColumns() if not any(
                ir.is_row_dependent(e) for e in child.exprs
            ):
                return _rebuild(child, input=lp.Limit(child.input, node.n, node.offset))
            case lp.IcebergScan() | lp.InMemoryScan():
                want = node.n + node.offset
                if child.limit is None or want < child.limit:
                    return _rebuild(node, input=_rebuild(child, limit=want))
            case lp.Union():
                want = node.n + node.offset
                pushed = tuple(
                    c if isinstance(c, lp.Limit) and c.n <= want else lp.Limit(c, want)
                    for c in child.inputs
                )
                if any(a is not b for a, b in zip(pushed, child.inputs, strict=True)):
                    return _rebuild(node, input=_rebuild(child, inputs=pushed))
        return node

    return plan.transform_up(rule)


# =========================================================================== 5. projection pruning
def prune_columns(plan: lp.LogicalPlan) -> lp.LogicalPlan:
    return _prune(plan, set(plan.schema.names()))


def _cols(exprs: tuple[ir.Expr, ...] | list[ir.Expr]) -> set[str]:
    out: set[str] = set()
    for e in exprs:
        out |= e.columns()
    return out


def _prune(node: lp.LogicalPlan, required: set[str]) -> lp.LogicalPlan:
    match node:
        case lp.IcebergScan() | lp.InMemoryScan():
            names = (
                node.source.schema.names()
                if isinstance(node, lp.IcebergScan)
                else node.frame.schema.names()
            )
            cols = [c for c in names if c in required] or [names[0]]  # keep row count
            if node.columns is not None and tuple(cols) == node.columns:
                return node
            return _rebuild(node, columns=tuple(cols))

        case lp.Filter():
            return _rebuild(node, input=_prune(node.input, required | node.predicate.columns()))

        case lp.Project():
            kept = [e for e in node.exprs if e.output_name in required] or [node.exprs[0]]
            return _rebuild(node, input=_prune(node.input, _cols(kept)), exprs=tuple(kept))

        case lp.WithColumns():
            kept = [e for e in node.exprs if e.output_name in required]
            if not kept:
                return _prune(node.input, required)
            produced = {e.output_name for e in kept}
            child_req = (required - produced) | _cols(kept)
            return _rebuild(node, input=_prune(node.input, child_req), exprs=tuple(kept))

        case lp.Aggregate():
            kept = [a for a in node.aggs if a.output_name in required]
            if not kept and not node.keys:
                kept = [node.aggs[0]]  # a global aggregate must still return one row
            child_req = _cols(node.keys) | _cols(kept)
            return _rebuild(node, input=_prune(node.input, child_req), aggs=tuple(kept))

        case lp.Sort() | lp.TopN():
            return _rebuild(node, input=_prune(node.input, required | _cols(node.by)))

        case lp.Limit():
            return _rebuild(node, input=_prune(node.input, required))

        case lp.Distinct():
            child_req = (
                required | set(node.subset) if node.subset else set(node.input.schema.names())
            )
            return _rebuild(node, input=_prune(node.input, child_req))

        case lp.Join():
            left_names = set(node.left.schema.names())
            right_names = set(node.right.schema.names())
            left_req = (required & left_names) | _cols(node.left_on)
            right_req = _cols(node.right_on)
            if node.how not in ("semi", "anti"):
                right_req |= required & right_names
                right_req |= {
                    c[: -len(node.suffix)]
                    for c in required
                    if node.suffix
                    and c.endswith(node.suffix)
                    and c[: -len(node.suffix)] in right_names
                }
            return _rebuild(
                node, left=_prune(node.left, left_req), right=_prune(node.right, right_req)
            )

        case lp.Union():
            return _rebuild(
                node,
                inputs=tuple(
                    _prune(c, required & set(c.schema.names()) or {c.schema.names()[0]})
                    for c in node.inputs
                ),
            )

    return node.with_children([_prune(c, set(c.schema.names())) for c in node.children()])


# =========================================================================== 6. cleanup
def remove_redundant_projects(plan: lp.LogicalPlan) -> lp.LogicalPlan:
    def rule(node: lp.LogicalPlan) -> lp.LogicalPlan:
        if isinstance(node, lp.Project):
            names = node.input.schema.names()
            if len(node.exprs) == len(names) and all(
                isinstance(e, ir.Column) and e.name == n
                for e, n in zip(node.exprs, names, strict=True)
            ):
                return node.input
        return node

    return plan.transform_up(rule)
