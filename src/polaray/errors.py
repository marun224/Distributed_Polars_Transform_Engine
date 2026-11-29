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


class ExecutionError(PolarayError):
    """A task failed during distributed execution (after retries, or a non-retryable error)."""

    def __init__(
        self,
        message: str,
        *,
        stage: int | None = None,
        task: int | None = None,
        oom: bool = False,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.task = task
        #: the task ran out of memory (eligible for split-and-retry)
        self.oom = oom
