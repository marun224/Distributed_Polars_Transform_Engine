"""Filesystem resolution for data files (S3/MinIO and local), cached per process.

Workers call :func:`filesystem_for` with plain :class:`~polaray.config.S3Settings`; they never
contact the catalog.
"""

from __future__ import annotations

import threading
from urllib.parse import urlparse

import pyarrow.fs as pafs

from polaray.config import S3Settings

_S3_SCHEMES = frozenset({"s3", "s3a", "s3n"})
_cache: dict[tuple[object, ...], pafs.FileSystem] = {}
_lock = threading.Lock()


def _settings_key(s3: S3Settings) -> tuple[object, ...]:
    kw = s3.pyarrow_kwargs()
    return tuple(sorted((k, str(v)) for k, v in kw.items()))


def s3_filesystem(s3: S3Settings) -> pafs.S3FileSystem:
    key = ("s3", *_settings_key(s3))
    with _lock:
        fs = _cache.get(key)
        if fs is None:
            fs = pafs.S3FileSystem(**s3.pyarrow_kwargs())
            _cache[key] = fs
    assert isinstance(fs, pafs.S3FileSystem)
    return fs


def filesystem_for(uri: str, s3: S3Settings) -> tuple[pafs.FileSystem, str]:
    """Return ``(filesystem, path)`` for a data/metadata file URI."""
    parsed = urlparse(uri)
    scheme = parsed.scheme.lower()
    if scheme in _S3_SCHEMES:
        return s3_filesystem(s3), f"{parsed.netloc}{parsed.path}"
    if scheme == "file":
        fs, path = pafs.FileSystem.from_uri(uri)
        return fs, path
    if scheme == "" or len(scheme) == 1:  # bare path, or Windows drive letter "C:\..."
        return pafs.LocalFileSystem(), uri
    raise ValueError(f"unsupported file scheme {scheme!r} in {uri!r}")
