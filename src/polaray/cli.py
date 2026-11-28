"""``polaray`` command-line interface."""

from __future__ import annotations

import json
from typing import Annotated

import typer

from polaray import __version__
from polaray.config import load_config

app = typer.Typer(help="polaray: distributed ETL on Polars + Ray + Iceberg", no_args_is_help=True)

ConfigOpt = Annotated[str | None, typer.Option("--config", "-c", help="Path to polaray.toml")]


@app.command()
def version() -> None:
    """Print the polaray version."""
    typer.echo(__version__)


@app.command("config")
def show_config(config: ConfigOpt = None) -> None:
    """Print the effective configuration (secrets masked)."""
    typer.echo(json.dumps(load_config(config).redacted(), indent=2))


@app.command("catalog-check")
def catalog_check(config: ConfigOpt = None) -> None:
    """Connect to the Iceberg REST catalog and list namespaces."""
    from polaray.iceberg.catalog import connect_catalog

    catalog = connect_catalog(load_config(config))
    for ns in catalog.list_namespaces():
        typer.echo(".".join(ns))


if __name__ == "__main__":  # pragma: no cover
    app()
