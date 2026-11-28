"""Partitioning primitives for exchanges (pure Polars; run inside tasks).

* **Hash**: ``struct(keys).hash(seed) % n``. Keys may be cast to a canonical dtype first so both
  sides of a join hash identically. Polars' hash is deterministic for a given seed and Polars
  build — the cluster must run one image (true for KubeRay deployments).
* **Range**: rows are bucketed against ``n-1`` boundary rows (from sampling) by sorting rows and
  boundaries together with the query's own sort keys / directions / null placement, so any
  multi-key ordering is handled exactly; rows equal to a boundary go to the lower bucket.

Row order *within* each block is the input order, and reducers concatenate blocks in producer
order — so order-sensitive operations (``keep="first"``, frame-ordered windows) stay correct.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from polaray.plan import expressions as ir

HASH_SEED = 0x5EED_CAFE
_PID = "__polaray_pid"


@dataclass(frozen=True, slots=True)
class HashSpec:
    keys: tuple[ir.Expr, ...]
    n: int
    #: per key: dtype to cast to before hashing (``None`` = as is)
    casts: tuple[pl.DataType | None, ...] = ()

    def describe(self) -> str:
        return f"hash[{', '.join(repr(k) for k in self.keys)}] → {self.n}"


@dataclass(frozen=True, slots=True)
class RangeSpec:
    keys: tuple[ir.Expr, ...]
    descending: tuple[bool, ...]
    nulls_last: tuple[bool, ...]
    n: int
    boundaries: pl.DataFrame | None = None  # filled at runtime from samples

    def describe(self) -> str:
        return f"range[{', '.join(repr(k) for k in self.keys)}] → {self.n}"


OutputSpec = HashSpec | RangeSpec


def _key_frame(df: pl.DataFrame, keys: tuple[ir.Expr, ...]) -> pl.DataFrame:
    return df.select([k.to_polars().alias(f"__k{i}") for i, k in enumerate(keys)])


def hash_ids(df: pl.DataFrame, spec: HashSpec) -> pl.Series:
    exprs = []
    for i, k in enumerate(spec.keys):
        e = k.to_polars()
        cast = spec.casts[i] if i < len(spec.casts) else None
        if cast is not None:
            e = e.cast(cast, strict=False)
        exprs.append(e.alias(f"__k{i}"))
    return df.select((pl.struct(exprs).hash(HASH_SEED) % spec.n).cast(pl.UInt32)).to_series()


def range_ids(df: pl.DataFrame, spec: RangeSpec) -> pl.Series:
    if spec.n == 1 or spec.boundaries is None or spec.boundaries.height == 0:
        return pl.Series(_PID, [0] * df.height, dtype=pl.UInt32)
    keys = _key_frame(df, spec.keys)
    bounds = spec.boundaries.cast(keys.schema)  # type: ignore[arg-type]
    fast = _range_ids_single_key(keys, bounds, spec)
    if fast is not None:
        return fast
    data = keys.with_columns(
        pl.int_range(pl.len(), dtype=pl.UInt32).alias("__row"), pl.lit(0, pl.UInt32).alias("__b")
    )
    marks = bounds.with_columns(
        pl.lit(None, pl.UInt32).alias("__row"), pl.lit(1, pl.UInt32).alias("__b")
    )
    names = [f"__k{i}" for i in range(len(spec.keys))]
    ordered = pl.concat([data, marks], how="vertical").sort(
        [*names, "__b"],
        descending=[*spec.descending, False],
        nulls_last=[*spec.nulls_last, False],
        maintain_order=True,
    )
    buckets = (
        ordered.with_columns(pl.col("__b").cum_sum().alias(_PID))
        .filter(pl.col("__b") == 0)
        .sort("__row")
    )
    return buckets.get_column(_PID).cast(pl.UInt32)


def _range_ids_single_key(
    keys: pl.DataFrame, bounds: pl.DataFrame, spec: RangeSpec
) -> pl.Series | None:
    """O(n log b) bucketing by binary search for the common single-key case.

    Same rule as the general path: a row's bucket is the number of boundaries ordered strictly
    before it (ties go to the lower bucket); null keys go first/last per ``nulls_last``. Falls
    back (``None``) for multi-key sorts, null boundaries, or NaN keys.
    """
    if keys.width != 1:
        return None
    values = keys.to_series()
    b = bounds.to_series()
    if b.null_count() or (values.dtype.is_float() and bool(values.is_nan().any())):
        return None
    if spec.descending[0]:
        asc = b.reverse()  # boundaries arrive sorted descending
        before = len(asc) - asc.search_sorted(values, side="right")  # count(b > x)
    else:
        before = b.search_sorted(values, side="left")  # count(b < x)
    ids = pl.Series(_PID, before, dtype=pl.UInt32)
    if values.null_count():
        null_bucket = len(b) if spec.nulls_last[0] else 0
        ids = pl.select(
            pl.when(values.is_null()).then(pl.lit(null_bucket, pl.UInt32)).otherwise(ids)
        ).to_series()
    return ids


def split(df: pl.DataFrame, spec: OutputSpec) -> list[pl.DataFrame]:
    """Cut one partition into ``spec.n`` blocks (block j → reducer j)."""
    if spec.n == 1:
        return [df]
    ids = hash_ids(df, spec) if isinstance(spec, HashSpec) else range_ids(df, spec)
    tagged = df.with_columns(ids.alias(_PID))
    groups = tagged.partition_by(_PID, as_dict=True, include_key=False, maintain_order=True)
    empty = df.clear()
    return [groups.get((j,), empty) for j in range(spec.n)]


def sample_keys(df: pl.DataFrame, keys: tuple[ir.Expr, ...], k: int, seed: int) -> pl.DataFrame:
    frame = _key_frame(df, keys)
    if frame.height <= k:
        return frame
    return frame.sample(n=k, seed=seed)


def boundaries_from_samples(samples: pl.DataFrame, spec: RangeSpec) -> pl.DataFrame:
    """``n-1`` evenly spaced boundary rows from the (sorted) sample."""
    if samples.height == 0 or spec.n <= 1:
        return samples.clear()
    ordered = samples.sort(
        samples.columns, descending=list(spec.descending), nulls_last=list(spec.nulls_last)
    )
    m = ordered.height
    idx = sorted({min(m - 1, (m * i) // spec.n) for i in range(1, spec.n)})
    return ordered[idx]
