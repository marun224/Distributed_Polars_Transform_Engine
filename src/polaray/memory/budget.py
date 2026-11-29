"""Memory budgets: size estimates, Polars engine choice, Ray task requests, OOM recovery.

* **Estimates** — a scan split reads ``estimated_read_bytes`` of compressed Parquet, which
  decompresses to roughly :data:`DECOMPRESSION_FACTOR` x that in memory; in-memory frames use
  Polars' own estimate; downstream partitions inherit their inputs' estimate (an upper bound
  for filters, an even share after a shuffle).
* **Polars engine** — partitions above ``streaming_threshold_bytes`` run on Polars' streaming
  engine (bounded memory, morsel-driven) instead of the in-memory one.
* **Task requests** — with ``task_memory = "auto"`` each Ray task asks for
  ``estimate x operator multiplier`` bytes of Ray's ``memory`` resource (clamped), so the
  scheduler never packs more concurrent work onto a node than its memory allows.
* **OOM recovery** — a query whose task ran out of memory is re-planned with partitions half
  the size (twice as many) and run again, up to ``oom_retries`` times.
"""

from __future__ import annotations

from typing import Any, Literal

import polars as pl

from polaray.config import ExecutionSettings, PolarayConfig

MiB = 1024 * 1024
DECOMPRESSION_FACTOR = 4
#: working memory ≈ input x multiplier (Polars needs room for intermediates + outputs)
OPERATOR_MULTIPLIER: dict[str, float] = {
    "scan": 2.0,
    "map": 2.0,
    "multi": 3.0,  # joins: build side hash table + probe + output
    "write": 2.0,
}

PolarsEngine = Literal["in-memory", "streaming"]


def frame_bytes(df: pl.DataFrame) -> int:
    return int(df.estimated_size())


def tables_bytes(tables: Any) -> int:
    return int(sum(t.nbytes for t in tables))


def choose_engine(input_bytes: int, settings: ExecutionSettings) -> PolarsEngine:
    """Polars engine for one task (or the local pipeline) given its input size."""
    if settings.polars_engine != "auto":
        return settings.polars_engine
    return "streaming" if input_bytes >= settings.streaming_threshold_bytes else "in-memory"


def task_memory_request(
    estimate_bytes: int, kind: str, settings: ExecutionSettings, node_memory_bytes: float | None
) -> int | None:
    """Bytes of Ray's ``memory`` resource to request for one task (``None`` = no request)."""
    if settings.task_memory == "off":
        return None
    want = int(estimate_bytes * OPERATOR_MULTIPLIER.get(kind, 2.0))
    request = max(settings.task_memory_min_bytes, want)
    if node_memory_bytes:
        request = min(request, int(node_memory_bytes * settings.task_memory_max_fraction))
    return max(1, request)


def is_oom(exc: BaseException) -> bool:
    """Did this failure come from running out of memory (in a task or the worker)?"""
    seen: set[int] = set()
    e: BaseException | None = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, MemoryError):
            return True
        name = type(e).__name__
        if name in ("OutOfMemoryError", "OutOfMemoryException"):
            return True
        if "out of memory" in str(e).lower() and "polars" in type(e).__module__:
            return True
        e = getattr(e, "cause", None) or e.__cause__
    return False


def smaller_partitions(config: PolarayConfig, parallelism: int) -> PolarayConfig:
    """The same config with every partition-size knob halved (≈ twice as many partitions)."""
    ex = config.execution
    shuffle = ex.shuffle_partitions
    updates: dict[str, Any] = {
        "default_partitions": 2 * (ex.default_partitions or parallelism),
        "target_split_bytes": max(MiB, ex.target_split_bytes // 2),
        "open_file_cost_bytes": max(64 * 1024, ex.open_file_cost_bytes // 2),
        "target_partition_bytes": max(MiB, ex.target_partition_bytes // 2),
        "broadcast_threshold_bytes": ex.broadcast_threshold_bytes // 2,
        "shuffle_partitions": shuffle if shuffle == "auto" else 2 * shuffle,
        "streaming_threshold_bytes": max(MiB, ex.streaming_threshold_bytes // 2),
    }
    return config.model_copy(update={"execution": ex.model_copy(update=updates)})
