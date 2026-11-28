"""Parquet row-group pruning from column statistics (min / max / null count).

:func:`might_match` evaluates a predicate against per-row-group statistics and answers
"can any row in this row group satisfy the predicate?". It is conservative: unknown
expressions, missing/incomparable statistics, or anything it is unsure about answer ``True``.

Float columns: Parquet min/max exclude NaN while Polars orders NaN above every number, so
``>``, ``>=`` and ``!=`` are never used to prune float columns.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pyarrow.parquet as pq

from polaray.plan import expressions as ir


@dataclass(frozen=True, slots=True)
class ColumnStats:
    min: Any
    max: Any
    null_count: int | None
    num_rows: int
    has_min_max: bool

    @property
    def all_null(self) -> bool:
        return self.null_count is not None and self.null_count >= self.num_rows


StatsLookup = Callable[[str], ColumnStats | None]


def row_group_stats(
    rg: pq.RowGroupMetaData, column_index: Mapping[str, int]
) -> dict[str, ColumnStats]:
    """Statistics for the requested top-level columns (``{name: column_chunk_index}``)."""
    out: dict[str, ColumnStats] = {}
    for name, idx in column_index.items():
        chunk = rg.column(idx)
        st = chunk.statistics
        if st is None:
            continue
        has_mm = bool(st.has_min_max)
        try:
            mn, mx = (st.min, st.max) if has_mm else (None, None)
        except Exception:  # undecodable logical type
            has_mm, mn, mx = False, None, None
        out[name] = ColumnStats(
            min=mn,
            max=mx,
            null_count=st.null_count if st.has_null_count else None,
            num_rows=rg.num_rows,
            has_min_max=has_mm,
        )
    return out


def row_group_start(rg: pq.RowGroupMetaData) -> int:
    """File offset where a row group's data begins."""
    starts = []
    for i in range(rg.num_columns):
        c = rg.column(i)
        off = c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
        if off is not None:
            starts.append(off)
    return min(starts) if starts else 0


def select_row_groups(
    metadata: pq.FileMetaData,
    *,
    byte_range: tuple[int, int] | None,
    predicate: ir.Expr | None,
    column_index: Mapping[str, int],
) -> tuple[list[int], int, int]:
    """Row groups to read for a slice.

    Returns ``(selected, in_range, pruned_by_stats)``: row groups whose start offset falls in
    ``byte_range`` (all when ``None``), minus those whose statistics cannot match ``predicate``.
    ``column_index`` maps predicate column names (table names) to file column-chunk indices.
    """
    candidates: list[int] = []
    for i in range(metadata.num_row_groups):
        rg = metadata.row_group(i)
        if byte_range is not None:
            start, length = byte_range
            if not (start <= row_group_start(rg) < start + length):
                continue
        candidates.append(i)
    if predicate is None or not column_index:
        return candidates, len(candidates), 0
    selected = []
    for i in candidates:
        stats = row_group_stats(metadata.row_group(i), column_index)
        if might_match(predicate, stats.get):
            selected.append(i)
    return selected, len(candidates), len(candidates) - len(selected)


def might_match(expr: ir.Expr, stats: StatsLookup) -> bool:
    """``False`` only if no row with these statistics can satisfy ``expr``."""
    match expr:
        case ir.BinaryOp(op="and"):
            return might_match(expr.left, stats) and might_match(expr.right, stats)
        case ir.BinaryOp(op="or"):
            return might_match(expr.left, stats) or might_match(expr.right, stats)
        case ir.BinaryOp() if (cl := ir.as_column_literal(expr)) is not None:
            name, op, value = cl
            st = stats(name)
            if st is None:
                return True
            if value is None or st.all_null:
                return False  # comparisons with NULL never hold; all-null rows never compare
            return _compare_might_match(op, value, st)
        case ir.UnaryPredicate(operand=ir.Column(name=name)):
            st = stats(name)
            if st is None or st.null_count is None:
                return True
            if expr.op == "is_null":
                return st.null_count > 0
            if expr.op == "is_not_null":
                return st.null_count < st.num_rows
            return True
        case ir.IsIn(operand=ir.Column(name=name), negated=False):
            st = stats(name)
            if st is None:
                return True
            values = [v for v in expr.values if v is not None]
            if not values or st.all_null:
                return False
            return any(_compare_might_match("eq", v, st) for v in values)
        case ir.StringPredicate(op="starts_with", operand=ir.Column(name=name)):
            st = stats(name)
            if st is None:
                return True
            if st.all_null:
                return False
            if not st.has_min_max or not isinstance(st.min, str) or not isinstance(st.max, str):
                return True
            p = expr.pattern
            return st.min[: len(p)] <= p <= st.max[: len(p)]
        case ir.Not(operand=ir.UnaryPredicate(op="is_null") as inner):
            return might_match(ir.UnaryPredicate("is_not_null", inner.operand), stats)
        case ir.Not(operand=ir.UnaryPredicate(op="is_not_null") as inner):
            return might_match(ir.UnaryPredicate("is_null", inner.operand), stats)
        case ir.Not(operand=ir.Not(operand=inner)):
            return might_match(inner, stats)
        case _:
            return True


def _compare_might_match(op: str, value: Any, st: ColumnStats) -> bool:
    if not st.has_min_max:
        return True
    lo, hi = st.min, st.max
    is_float = isinstance(lo, float) or isinstance(hi, float) or isinstance(value, float)
    if is_float and op in ("gt", "gt_eq", "neq"):
        return True
    lo, value_lo = _comparable(lo, value)
    hi, value_hi = _comparable(hi, value)
    try:
        match op:
            case "eq":
                return bool(lo <= value_lo and value_hi <= hi)
            case "neq":
                return not (lo == hi == value_lo)
            case "lt":
                return bool(lo < value_lo)
            case "lt_eq":
                return bool(lo <= value_lo)
            case "gt":
                return bool(hi > value_hi)
            case "gt_eq":
                return bool(hi >= value_hi)
    except TypeError:
        return True
    return True


def _comparable(stat: Any, value: Any) -> tuple[Any, Any]:
    """Align stat/literal representations (tz-awareness, date vs datetime)."""
    if isinstance(stat, dt.datetime) and isinstance(value, dt.datetime):
        if (stat.tzinfo is None) != (value.tzinfo is None):
            if stat.tzinfo is not None:
                stat = stat.astimezone(dt.UTC).replace(tzinfo=None)
            else:
                value = value.astimezone(dt.UTC).replace(tzinfo=None)
    elif isinstance(stat, dt.datetime) and type(value) is dt.date:
        value = dt.datetime.combine(value, dt.time())
        if stat.tzinfo is not None:
            value = value.replace(tzinfo=dt.UTC)
    elif type(stat) is dt.date and isinstance(value, dt.datetime):
        stat = dt.datetime.combine(stat, dt.time(), tzinfo=value.tzinfo)
    elif isinstance(stat, bytes) and isinstance(value, str):
        stat = stat.decode("utf-8", errors="replace")
    return stat, value


def file_column_index(metadata: pq.FileMetaData, names: Sequence[str]) -> dict[str, int]:
    """Map file top-level primitive column names to their column-chunk index."""
    wanted = set(names)
    index: dict[str, int] = {}
    schema = metadata.schema
    for i in range(len(schema)):
        path = schema.column(i).path
        if path in wanted:
            index[path] = i
    return index
