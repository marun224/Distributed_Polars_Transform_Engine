"""Snapshot management and table maintenance.

* refs: tags / branches, rollback, set-current (pyiceberg ``manage_snapshots``);
* ``expire_snapshots(older_than, retain_last)`` — metadata-only expiry of old snapshots
  (pyiceberg offers ``older_than`` / ``by_ids``; ``retain_last`` is computed here);
* ``remove_orphan_files`` — files under the table location that no snapshot, manifest or
  metadata file references (pyiceberg has no equivalent); only files older than a safety window
  are removed, so in-flight writes are never touched;
* compaction planning — bin-pack small files per partition (the rewrite itself is a regular
  copy-on-write job, see :mod:`polaray.iceberg.dml`).
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import polars as pl
import pyarrow.fs as pafs
from pyiceberg.manifest import DataFile

from polaray.config import S3Settings
from polaray.errors import SnapshotNotFoundError
from polaray.iceberg.commit import live_data_files
from polaray.iceberg.dml import partition_key
from polaray.iceberg.io import filesystem_for

if TYPE_CHECKING:
    from pyiceberg.table import Table


# =========================================================================== introspection
def snapshots_frame(table: Table) -> pl.DataFrame:
    df = pl.from_arrow(table.inspect.snapshots())
    assert isinstance(df, pl.DataFrame)
    return df


def history_frame(table: Table) -> pl.DataFrame:
    df = pl.from_arrow(table.inspect.history())
    assert isinstance(df, pl.DataFrame)
    return df


def refs_frame(table: Table) -> pl.DataFrame:
    df = pl.from_arrow(table.inspect.refs())
    assert isinstance(df, pl.DataFrame)
    return df


# =========================================================================== refs
def _snapshot_or_current(table: Table, snapshot_id: int | None) -> int:
    if snapshot_id is not None:
        if table.metadata.snapshot_by_id(snapshot_id) is None:
            raise SnapshotNotFoundError(f"snapshot id {snapshot_id} not found")
        return snapshot_id
    snap = table.current_snapshot()
    if snap is None:
        raise SnapshotNotFoundError("table has no snapshots yet")
    return snap.snapshot_id


def create_tag(table: Table, name: str, snapshot_id: int | None = None) -> None:
    table.manage_snapshots().create_tag(_snapshot_or_current(table, snapshot_id), name).commit()


def create_branch(table: Table, name: str, snapshot_id: int | None = None) -> None:
    table.manage_snapshots().create_branch(_snapshot_or_current(table, snapshot_id), name).commit()


def remove_tag(table: Table, name: str) -> None:
    table.manage_snapshots().remove_tag(name).commit()


def remove_branch(table: Table, name: str) -> None:
    table.manage_snapshots().remove_branch(name).commit()


def rollback_to(table: Table, snapshot_id: int) -> None:
    """Make an *ancestor* snapshot current again (newer snapshots stay until expired)."""
    _snapshot_or_current(table, snapshot_id)
    table.manage_snapshots().rollback_to_snapshot(snapshot_id).commit()


def rollback_to_timestamp(table: Table, when: dt.datetime) -> None:
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.UTC)
    table.manage_snapshots().rollback_to_timestamp(int(when.timestamp() * 1000)).commit()


def set_current_snapshot(table: Table, snapshot_id: int) -> None:
    """Point ``main`` at any snapshot (not necessarily an ancestor)."""
    _snapshot_or_current(table, snapshot_id)
    table.manage_snapshots().set_current_snapshot(snapshot_id=snapshot_id).commit()


# =========================================================================== expiry
def expire_snapshots(
    table: Table, *, older_than: dt.datetime | None = None, retain_last: int = 1
) -> list[int]:
    """Expire snapshots older than ``older_than`` (default: now), always keeping the newest
    ``retain_last`` and every snapshot referenced by a branch/tag. Returns expired ids."""
    if retain_last < 1:
        raise ValueError("retain_last must be >= 1")
    cutoff = older_than or dt.datetime.now(dt.UTC)
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=dt.UTC)
    cutoff_ms = int(cutoff.timestamp() * 1000)
    snaps = sorted(table.metadata.snapshots, key=lambda s: s.timestamp_ms, reverse=True)
    protected = {s.snapshot_id for s in snaps[:retain_last]}
    protected |= {ref.snapshot_id for ref in table.metadata.refs.values()}
    ids = [
        s.snapshot_id
        for s in snaps
        if s.timestamp_ms < cutoff_ms and s.snapshot_id not in protected
    ]
    # One snapshot per commit: some REST catalogs (e.g. the 1.6 reference server) reject a
    # remove-snapshots update carrying more than one id.
    for sid in ids:
        table.maintenance.expire_snapshots().by_id(sid).commit()
        table.refresh()
    return ids


# =========================================================================== orphans
@dataclass(slots=True)
class OrphanReport:
    scanned: int = 0
    referenced: int = 0
    orphans: list[str] = field(default_factory=list)
    deleted: int = 0
    dry_run: bool = True


def reachable_files(table: Table) -> set[str]:
    """Every file any snapshot/metadata of the table references (data, manifests, lists, metadata)."""
    md = table.metadata
    paths: set[str] = set()
    if md.snapshots:
        files = table.inspect.all_files()
        paths |= set(files.column("file_path").to_pylist())
        manifests = table.inspect.all_manifests()
        paths |= set(manifests.column("path").to_pylist())
        paths |= {s.manifest_list for s in md.snapshots if s.manifest_list}
    paths |= {e.metadata_file for e in md.metadata_log}
    if table.metadata_location:
        paths.add(table.metadata_location)
    for st in getattr(md, "statistics", []) or []:
        paths.add(st.statistics_path)
    return paths


def remove_orphan_files(
    table: Table,
    s3: S3Settings,
    *,
    older_than: dt.timedelta = dt.timedelta(days=3),
    dry_run: bool = False,
) -> OrphanReport:
    """Delete unreferenced files under the table location older than ``older_than``."""
    report = OrphanReport(dry_run=dry_run)
    fs, root = filesystem_for(table.metadata.location, s3)
    reachable = {_fs_path(p, s3) for p in reachable_files(table)}
    report.referenced = len(reachable)
    cutoff = dt.datetime.now(dt.UTC) - older_than
    try:
        infos = fs.get_file_info(pafs.FileSelector(root, recursive=True, allow_not_found=True))
    except FileNotFoundError:
        return report
    for info in infos:
        if info.type != pafs.FileType.File:
            continue
        report.scanned += 1
        path = _norm(info.path)
        if path in reachable:
            continue
        mtime = info.mtime
        if mtime is not None:
            if mtime.tzinfo is None:
                mtime = mtime.replace(tzinfo=dt.UTC)
            if mtime > cutoff:
                continue  # too young: may belong to an in-flight write
        report.orphans.append(info.path)
    if not dry_run:
        for p in report.orphans:
            try:
                fs.delete_file(p)
                report.deleted += 1
            except OSError:
                continue
    return report


def _fs_path(uri: str, s3: S3Settings) -> str:
    _, path = filesystem_for(uri, s3)
    return _norm(path)


def _norm(path: str) -> str:
    return (
        path.replace("\\", "/").lstrip("/").lower() if ":" in path[:3] else path.replace("\\", "/")
    )


# =========================================================================== compaction
def plan_compaction(
    table: Table,
    *,
    target_file_size: int,
    min_input_files: int = 2,
    small_file_ratio: float = 0.75,
) -> list[tuple[DataFile, ...]]:
    """Groups of small files (same spec + partition) to merge, each ≈ ``target_file_size``."""
    small_limit = int(target_file_size * small_file_ratio)
    by_partition: dict[tuple[int, tuple[object, ...]], list[DataFile]] = defaultdict(list)
    for f in live_data_files(table):
        if f.file_size_in_bytes < small_limit:
            by_partition[partition_key(f)].append(f)
    groups: list[tuple[DataFile, ...]] = []
    for files in by_partition.values():
        if len(files) < min_input_files:
            continue
        for bin_ in _first_fit(files, target_file_size):
            if len(bin_) >= min_input_files:
                groups.append(tuple(bin_))
    return groups


def _first_fit(files: Sequence[DataFile], capacity: int) -> list[list[DataFile]]:
    bins: list[list[DataFile]] = []
    loads: list[int] = []
    for f in sorted(files, key=lambda x: -x.file_size_in_bytes):
        for i, load in enumerate(loads):
            if load + f.file_size_in_bytes <= capacity:
                bins[i].append(f)
                loads[i] += f.file_size_in_bytes
                break
        else:
            bins.append([f])
            loads.append(f.file_size_in_bytes)
    return bins
