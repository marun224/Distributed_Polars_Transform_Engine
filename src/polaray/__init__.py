"""polaray — distributed ETL on Polars + Ray + Apache Iceberg.

Polars-inspired, lazy API::

    import polaray as pr
    from polaray import col

    s = pr.Session.from_config()
    (s.table("nyc.yellow_tripdata")
      .filter(col("trip_distance") > 0)
      .group_by("PULocationID")
      .agg(trips=pr.len(), revenue=col("total_amount").sum())
      .sort("revenue", descending=True)
      .head(10)
      .collect())
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from polaray.api.frame import DistFrame, GroupBy, concat
from polaray.api.functions import (
    all,
    coalesce,
    cols,
    concat_str,
    count,
    exclude,
    first,
    last,
    len,
    max,
    max_horizontal,
    mean,
    median,
    min,
    min_horizontal,
    n_unique,
    row_number,
    std,
    sum,
    sum_horizontal,
    var,
)
from polaray.api.table import IcebergTable, MergeBuilder, WriteResult
from polaray.config import PolarayConfig, load_config
from polaray.errors import (
    PlanningError,
    PolarayError,
    SnapshotNotFoundError,
    UnsupportedMergeOnReadError,
)
from polaray.iceberg.commit import ConcurrentModificationError
from polaray.iceberg.ddl import bucket, day, hour, identity, month, truncate, year
from polaray.plan.expressions import ColumnNotFoundError, Expr, col, lit, when
from polaray.session import Session

try:
    __version__ = version("polaray")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.0.0+unknown"

__all__ = [
    "ColumnNotFoundError",
    "ConcurrentModificationError",
    "DistFrame",
    "Expr",
    "GroupBy",
    "IcebergTable",
    "MergeBuilder",
    "PlanningError",
    "PolarayConfig",
    "PolarayError",
    "Session",
    "SnapshotNotFoundError",
    "UnsupportedMergeOnReadError",
    "WriteResult",
    "__version__",
    "all",
    "bucket",
    "coalesce",
    "col",
    "cols",
    "concat",
    "concat_str",
    "count",
    "day",
    "exclude",
    "first",
    "hour",
    "identity",
    "last",
    "len",
    "lit",
    "load_config",
    "max",
    "max_horizontal",
    "mean",
    "median",
    "min",
    "min_horizontal",
    "month",
    "n_unique",
    "row_number",
    "std",
    "sum",
    "sum_horizontal",
    "truncate",
    "var",
    "when",
    "year",
]
