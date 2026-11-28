"""Split planning: turn selected data files into balanced units of scan work.

* Files larger than ``target_split_bytes`` are cut at row-group boundaries using the Iceberg
  ``split_offsets`` (row-group start positions recorded in the manifest), so no footer reads are
  needed at planning time. Byte ranges are contiguous and cover the whole file; a reader assigns
  each row group to the range containing its start offset, so every row group is read exactly once.
* Small slices are bin-packed (first-fit decreasing) into splits weighted by
  ``max(length, open_file_cost)`` — the same cost model Spark/Iceberg use.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class FileSlice:
    """A byte range of one Parquet data file."""

    path: str
    file_size: int
    record_count: int
    start: int
    length: int
    spec_id: int = 0
    partition: dict[str, Any] = field(default_factory=dict)
    #: The predicate is fully satisfied by this file's partition → no row filter needed.
    residual_true: bool = False
    #: Estimated bytes of projected columns in this slice (from manifest column sizes).
    estimated_read_bytes: int = 0
    #: Row-group start offsets recorded in the manifest (used to cut the file into slices).
    split_offsets: tuple[int, ...] | None = None

    @property
    def whole_file(self) -> bool:
        return self.start == 0 and self.length >= self.file_size

    @property
    def estimated_records(self) -> int:
        if self.file_size <= 0 or self.whole_file:
            return self.record_count
        return math.ceil(self.record_count * self.length / self.file_size)


@dataclass(frozen=True, slots=True)
class ScanSplit:
    """A unit of scan work (one task): one or more file slices."""

    split_id: int
    slices: tuple[FileSlice, ...]

    @property
    def length(self) -> int:
        return sum(s.length for s in self.slices)

    @property
    def estimated_records(self) -> int:
        return sum(s.estimated_records for s in self.slices)

    @property
    def estimated_read_bytes(self) -> int:
        return sum(s.estimated_read_bytes for s in self.slices)


def slice_ranges(
    file_size: int, split_offsets: Sequence[int] | None, target_split_bytes: int
) -> list[tuple[int, int]]:
    """Contiguous ``(start, length)`` ranges covering ``[0, file_size)`` cut at row groups."""
    if file_size <= target_split_bytes or not split_offsets or len(split_offsets) < 2:
        return [(0, file_size)]
    offsets = sorted(o for o in set(split_offsets) if 0 <= o < file_size)
    if len(offsets) < 2:
        return [(0, file_size)]
    # Boundaries are row-group starts (except the first, which absorbs the file header).
    bounds = [0, *offsets[1:], file_size]
    ranges: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(bounds)):
        end = bounds[i]
        is_last = i == len(bounds) - 1
        if end - start >= target_split_bytes or is_last:
            ranges.append((start, end - start))
            start = end
    # Merge a tiny trailing range into its predecessor.
    if len(ranges) > 1 and ranges[-1][1] < target_split_bytes // 4:
        (s0, l0), (_, l1) = ranges[-2], ranges[-1]
        ranges[-2:] = [(s0, l0 + l1)]
    return ranges


def pack_slices(
    slices: Iterable[FileSlice],
    target_split_bytes: int,
    open_file_cost: int,
) -> list[ScanSplit]:
    """First-fit-decreasing bin packing of slices into splits (deterministic)."""
    items = sorted(slices, key=lambda s: (-max(s.length, open_file_cost), s.path, s.start))
    bins: list[list[FileSlice]] = []
    loads: list[int] = []
    for s in items:
        w = max(s.length, open_file_cost)
        for i, load in enumerate(loads):
            if load + w <= target_split_bytes:
                bins[i].append(s)
                loads[i] += w
                break
        else:
            bins.append([s])
            loads.append(w)
    return [
        ScanSplit(i, tuple(sorted(b, key=lambda s: (s.path, s.start)))) for i, b in enumerate(bins)
    ]


def effective_split_target(
    total_bytes: int, target_split_bytes: int, open_file_cost: int, min_splits: int | None
) -> int:
    """Shrink the split target so small scans still fan out to ``min_splits`` tasks."""
    if not min_splits or min_splits <= 1 or total_bytes <= 0:
        return target_split_bytes
    return max(open_file_cost, min(target_split_bytes, math.ceil(total_bytes / min_splits)))
