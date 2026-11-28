"""Iceberg REST catalog access.

Phase 0 provides connection only; table resolution helpers grow in Phase 1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyiceberg.catalog import Catalog, load_catalog

from polaray.config import PolarayConfig

if TYPE_CHECKING:
    from pyiceberg.table import Table


def connect_catalog(config: PolarayConfig) -> Catalog:
    """Create a pyiceberg catalog client from polaray configuration."""
    return load_catalog(config.catalog.name, **config.pyiceberg_catalog_properties())


def load_table(catalog: Catalog, identifier: str, config: PolarayConfig) -> Table:
    """Load a table and pin its FileIO to the client-side S3 settings.

    REST servers may return table-level FileIO config (e.g. an in-cluster S3 endpoint such as
    ``http://minio:9000``) that is unreachable from the client. Client-side S3 properties
    always win here so the same table works from a laptop, a container or a Ray worker.
    """
    table = catalog.load_table(identifier)
    s3_props = config.pyiceberg_s3_properties()
    if any(table.io.properties.get(k) != v for k, v in s3_props.items()):
        from pyiceberg.io import load_file_io

        merged = {**table.io.properties, **s3_props}
        table.io = load_file_io(properties=merged, location=table.metadata.location)
    return table
