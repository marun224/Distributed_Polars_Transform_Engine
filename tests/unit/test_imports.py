"""Guard: core third-party stack imports at supported major versions and the CLI loads."""

from __future__ import annotations

import importlib
from importlib.metadata import version

import pytest
from typer.testing import CliRunner

MIN_MAJOR = {"polars": 2, "pyarrow": 26, "ray": 2, "pyiceberg": 0, "sqlglot": 30}


@pytest.mark.parametrize("module", sorted(MIN_MAJOR))
def test_stack_imports(module: str) -> None:
    importlib.import_module(module)
    assert int(version(module).split(".")[0]) >= MIN_MAJOR[module]


def test_cli_version() -> None:
    import polaray
    from polaray.cli import app

    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == polaray.__version__
