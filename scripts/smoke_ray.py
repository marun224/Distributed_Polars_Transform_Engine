"""Phase 0 Ray smoke test: start a local Ray cluster, run Polars inside remote tasks, pass Arrow
tables through the object store.

Usage (inside the project venv):
    uv run python scripts/smoke_ray.py
"""

from __future__ import annotations

import sys
import time

import polars as pl
import pyarrow as pa
import ray


@ray.remote
def make_partition(i: int, rows: int) -> pa.Table:
    df = pl.DataFrame(
        {"k": pl.int_range(rows, eager=True) % 10, "v": pl.repeat(i, rows, eager=True)}
    )
    return df.to_arrow()


@ray.remote
def aggregate(*parts: pa.Table) -> pa.Table:
    df = pl.concat([pl.from_arrow(p) for p in parts])  # type: ignore[misc]
    assert isinstance(df, pl.DataFrame)
    return df.group_by("k").agg(pl.len().alias("n"), pl.col("v").sum()).sort("k").to_arrow()


def main() -> int:
    t0 = time.perf_counter()
    ray.init(num_cpus=4, include_dashboard=False, namespace="polaray-smoke", log_to_driver=True)
    print(f"ray.init: {time.perf_counter() - t0:.1f}s  resources={ray.cluster_resources()}")
    try:
        parts = [make_partition.remote(i, 100_000) for i in range(8)]
        out = pl.from_arrow(ray.get(aggregate.remote(*parts)))
        print(out)
        assert isinstance(out, pl.DataFrame)
        assert out["n"].sum() == 800_000
        assert out.height == 10
        print("ray_smoke_ok")
        return 0
    finally:
        ray.shutdown()


if __name__ == "__main__":
    sys.exit(main())
