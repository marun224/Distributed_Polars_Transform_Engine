"""polaray — distributed ETL on Polars + Ray + Apache Iceberg."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from polaray.config import PolarayConfig, load_config
from polaray.errors import (
    PlanningError,
    PolarayError,
    SnapshotNotFoundError,
    UnsupportedMergeOnReadError,
)
from polaray.plan.expressions import Expr, col, lit

try:
    __version__ = version("polaray")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.0.0+unknown"

__all__ = [
    "Expr",
    "PlanningError",
    "PolarayConfig",
    "PolarayError",
    "SnapshotNotFoundError",
    "UnsupportedMergeOnReadError",
    "__version__",
    "col",
    "lit",
    "load_config",
]
