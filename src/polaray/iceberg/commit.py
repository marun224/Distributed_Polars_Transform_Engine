"""Driver-side commit protocol (copy-on-write, single writer per table).

Every write operation becomes **one** Iceberg snapshot:

* only additions → ``fast_append`` (operation ``append``);
* anything removed → ``overwrite`` producer: delete the replaced data files, add the new ones.

On ``CommitFailedException`` the table is reloaded and, if every file we planned to remove is
still live, the commit is retried with exponential backoff (appends always retry). If a planned
file disappeared, someone else changed the table: :class:`ConcurrentModificationError`. When the
commit ultimately fails, files written by this operation are deleted (best effort).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from pyiceberg.exceptions import CommitFailedException
from pyiceberg.manifest import DataFile

from polaray.config import WriteSettings
from polaray.errors import PolarayError
from polaray.iceberg.writer import delete_files
from polaray.observability.logging import get_logger
from polaray.observability.metrics import record_commit

if TYPE_CHECKING:
    from pyiceberg.table import Table

log = get_logger(__name__)

MAIN_BRANCH = "main"


def _engine_version() -> str:
    try:
        return version("polaray")
    except PackageNotFoundError:  # pragma: no cover
        return "unknown"


class ConcurrentModificationError(PolarayError):
    """Files this operation planned to replace were changed by another commit."""


@dataclass(slots=True)
class CommitResult:
    operation: str
    snapshot_id: int | None
    added_files: int = 0
    deleted_files: int = 0
    added_records: int = 0
    deleted_records: int = 0
    retries: int = 0
    extra: dict[str, int] = field(default_factory=dict)

    @property
    def committed(self) -> bool:
        return self.snapshot_id is not None


def live_data_files(table: Table) -> list[DataFile]:
    """All data files of the table's current snapshot."""
    if table.current_snapshot() is None:
        return []
    return [t.file for t in table.scan().plan_files()]


def commit_files(
    load: Callable[[], Table],
    *,
    added: Sequence[DataFile],
    deleted: Sequence[DataFile] = (),
    operation: str,
    settings: WriteSettings,
    query_id: str,
    branch: str | None = None,
    properties: dict[str, str] | None = None,
) -> CommitResult:
    """Commit ``added``/``deleted`` data files as one snapshot (see module docs)."""
    result = CommitResult(
        operation=operation,
        snapshot_id=None,
        added_files=len(added),
        deleted_files=len(deleted),
        added_records=sum(f.record_count for f in added),
        deleted_records=sum(f.record_count for f in deleted),
    )
    if not added and not deleted:
        return result  # nothing to do: no empty snapshots
    summary = {
        "polaray.operation": operation,
        "polaray.query-id": query_id,
        "engine-name": "polaray",
        "engine-version": _engine_version(),
        **(properties or {}),
    }
    target = branch or MAIN_BRANCH
    table = load()
    try:
        for attempt in range(settings.commit_retries + 1):
            if deleted and attempt > 0:
                _check_still_live(table, deleted)
            tx = table.transaction()
            if deleted:
                with tx.update_snapshot(summary, branch=target).overwrite() as ow:
                    for f in deleted:
                        ow.delete_data_file(f)
                    for f in added:
                        ow.append_data_file(f)
            else:
                with tx.update_snapshot(summary, branch=target).fast_append() as app:
                    for f in added:
                        app.append_data_file(f)
            try:
                committed = tx.commit_transaction()
            except CommitFailedException as e:
                result.retries = attempt + 1
                if attempt == settings.commit_retries:
                    record_commit(operation, "failed", retries=result.retries)
                    raise
                delay = settings.commit_backoff_ms / 1000 * (2**attempt)
                log.warning(
                    "commit_conflict_retry", attempt=attempt + 1, delay_s=delay, error=str(e)
                )
                time.sleep(delay)
                table = load()
                continue
            snap = committed.snapshot_by_name(target)
            result.snapshot_id = snap.snapshot_id if snap is not None else None
            log.info("committed", **_log_fields(result))
            record_commit(
                operation, "ok", retries=result.retries, files=len(added),
                records=sum(f.record_count for f in added),
                bytes_=sum(f.file_size_in_bytes for f in added),
            )  # fmt: skip
            return result
    except BaseException:
        removed = delete_files(
            _io_props(table), table.metadata.location, [f.file_path for f in added]
        )
        log.warning("commit_failed_cleanup", files_deleted=removed, files_written=len(added))
        raise
    raise AssertionError("unreachable")  # pragma: no cover


def _check_still_live(table: Table, deleted: Sequence[DataFile]) -> None:
    live = {f.file_path for f in live_data_files(table)}
    missing = [f.file_path for f in deleted if f.file_path not in live]
    if missing:
        raise ConcurrentModificationError(
            f"{len(missing)} file(s) this operation replaces were changed concurrently "
            f"(e.g. {missing[0]}); re-run the operation"
        )


def _io_props(table: Table) -> dict[str, str]:
    props = dict(table.io.properties)
    props["py-io-impl"] = f"{type(table.io).__module__}.{type(table.io).__qualname__}"
    return props


def _log_fields(r: CommitResult) -> dict[str, object]:
    return {
        "operation": r.operation,
        "snapshot_id": r.snapshot_id,
        "added_files": r.added_files,
        "deleted_files": r.deleted_files,
        "added_records": r.added_records,
        "retries": r.retries,
    }
