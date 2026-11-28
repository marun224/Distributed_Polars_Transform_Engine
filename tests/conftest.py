from __future__ import annotations

import os
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Run in an empty directory with no POLARAY_* variables, so no .env/toml leaks in."""
    for key in list(os.environ):
        if key.startswith("POLARAY_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture(scope="session")
def live_config():  # type: ignore[no-untyped-def]
    """Config for integration tests, loaded from the project's .env / environment."""
    from polaray.config import load_config

    cwd = Path.cwd()
    os.chdir(PROJECT_ROOT)
    try:
        cfg = load_config()
    finally:
        os.chdir(cwd)
    if cfg.s3.endpoint is None:
        pytest.skip("integration config missing (create .env from .env.example)")
    return cfg
