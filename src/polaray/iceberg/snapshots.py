"""Snapshot selection for reads (time travel by id, timestamp, or branch/tag ref).

Write-side snapshot management (tags, branches, rollback, expiry) arrives in Phase 5.
"""

from __future__ import annotations

import datetime as dt

from pyiceberg.schema import Schema
from pyiceberg.table.metadata import TableMetadata
from pyiceberg.table.refs import SnapshotRefType
from pyiceberg.table.snapshots import Snapshot

from polaray.errors import SnapshotNotFoundError

AsOf = dt.datetime | dt.date | str | int


def to_epoch_millis(as_of: AsOf) -> int:
    """Normalize a point in time to epoch milliseconds (naive datetimes are UTC)."""
    if isinstance(as_of, bool):
        raise TypeError("as_of must be a datetime, date, ISO string or epoch milliseconds")
    if isinstance(as_of, int):
        return as_of
    if isinstance(as_of, str):
        as_of = dt.datetime.fromisoformat(as_of)
    if isinstance(as_of, dt.date) and not isinstance(as_of, dt.datetime):
        as_of = dt.datetime.combine(as_of, dt.time())
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=dt.UTC)
    return int(as_of.timestamp() * 1000)


def resolve_snapshot(
    metadata: TableMetadata,
    *,
    snapshot_id: int | None = None,
    as_of: AsOf | None = None,
    ref: str | None = None,
) -> Snapshot | None:
    """Pick the snapshot a read should use.

    Exactly one of ``snapshot_id`` / ``as_of`` / ``ref`` may be given; with none, the current
    snapshot is used (``None`` for a table that has never been written).
    """
    given = [x is not None for x in (snapshot_id, as_of, ref)]
    if sum(given) > 1:
        raise ValueError("specify at most one of snapshot_id, as_of, ref")

    if snapshot_id is not None:
        snap = metadata.snapshot_by_id(snapshot_id)
        if snap is None:
            raise SnapshotNotFoundError(f"snapshot id {snapshot_id} not found")
        return snap

    if ref is not None:
        snap = metadata.snapshot_by_name(ref)
        if snap is None:
            refs = ", ".join(sorted(metadata.refs)) or "<none>"
            raise SnapshotNotFoundError(f"ref {ref!r} not found (available: {refs})")
        return snap

    if as_of is not None:
        ts = to_epoch_millis(as_of)
        candidates = [e for e in metadata.snapshot_log if e.timestamp_ms <= ts]
        if not candidates:
            raise SnapshotNotFoundError(f"no snapshot at or before {as_of!r}")
        snap_id = max(candidates, key=lambda e: e.timestamp_ms).snapshot_id
        snap = metadata.snapshot_by_id(snap_id)
        if snap is None:  # expired snapshot still in the log
            raise SnapshotNotFoundError(f"snapshot {snap_id} current at {as_of!r} has been expired")
        return snap

    return metadata.current_snapshot()


def is_time_travel(
    metadata: TableMetadata,
    *,
    snapshot_id: int | None = None,
    as_of: AsOf | None = None,
    ref: str | None = None,
) -> bool:
    """Whether a read pins a historical snapshot (id, timestamp or *tag*).

    Branch reads are not time travel: like current reads they use the table's current schema.
    """
    if snapshot_id is not None or as_of is not None:
        return True
    if ref is not None and ref in metadata.refs:
        return metadata.refs[ref].snapshot_ref_type == SnapshotRefType.TAG
    return False


def read_schema(metadata: TableMetadata, snapshot: Snapshot | None, *, time_travel: bool) -> Schema:
    """Schema a read projects to: the snapshot's schema for time travel, else the current one."""
    return schema_for_snapshot(metadata, snapshot) if time_travel else metadata.schema()


def schema_for_snapshot(metadata: TableMetadata, snapshot: Snapshot | None) -> Schema:
    """Schema a snapshot was written with (current schema when unknown)."""
    if snapshot is not None and snapshot.schema_id is not None:
        for schema in metadata.schemas:
            if schema.schema_id == snapshot.schema_id:
                return schema
    return metadata.schema()
