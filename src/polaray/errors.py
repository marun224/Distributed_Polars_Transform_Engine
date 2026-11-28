"""polaray exception hierarchy."""

from __future__ import annotations


class PolarayError(Exception):
    """Base class for all polaray errors."""


class UnsupportedMergeOnReadError(PolarayError):
    """The table contains delete files (merge-on-read); polaray is copy-on-write only."""


class SnapshotNotFoundError(PolarayError, LookupError):
    """A requested snapshot id / ref / timestamp does not resolve to a snapshot."""


class PlanningError(PolarayError):
    """Scan or query planning failed (invalid columns, incompatible predicate, …)."""
