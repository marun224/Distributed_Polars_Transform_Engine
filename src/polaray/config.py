"""Typed configuration for polaray.

Precedence (highest first):
    1. keyword overrides passed to :func:`load_config`
    2. environment variables ``POLARAY_<SECTION>__<FIELD>`` (e.g. ``POLARAY_S3__ENDPOINT``)
    3. ``.env`` file in the working directory
    4. TOML file (``polaray.toml`` or the path in ``POLARAY_CONFIG_FILE``)
    5. built-in defaults

Secrets are held as :class:`pydantic.SecretStr` and never rendered by ``repr``/logging.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

DEFAULT_CONFIG_FILE = "polaray.toml"
CONFIG_FILE_ENV = "POLARAY_CONFIG_FILE"

MiB = 1024 * 1024


class CatalogSettings(BaseModel):
    """Iceberg REST catalog connection."""

    name: str = "rest"
    uri: str = "http://localhost:8181"
    warehouse: str = "s3://warehouse/"
    token: SecretStr | None = None
    #: Extra raw pyiceberg catalog properties (merged last, override everything).
    properties: dict[str, str] = Field(default_factory=dict)


class S3Settings(BaseModel):
    """S3 / MinIO object storage access."""

    endpoint: str | None = None
    access_key_id: SecretStr | None = None
    secret_access_key: SecretStr | None = None
    session_token: SecretStr | None = None
    region: str = "us-east-1"
    path_style_access: bool = True

    @property
    def allow_http(self) -> bool:
        return bool(self.endpoint and self.endpoint.startswith("http://"))

    def pyarrow_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``pyarrow.fs.S3FileSystem``."""
        kwargs: dict[str, Any] = {"region": self.region}
        if self.endpoint:
            scheme, _, host = self.endpoint.partition("://")
            kwargs["endpoint_override"] = host or scheme
            kwargs["scheme"] = scheme if host else "https"
        if self.access_key_id is not None:
            kwargs["access_key"] = self.access_key_id.get_secret_value()
        if self.secret_access_key is not None:
            kwargs["secret_key"] = self.secret_access_key.get_secret_value()
        if self.session_token is not None:
            kwargs["session_token"] = self.session_token.get_secret_value()
        kwargs["force_virtual_addressing"] = not self.path_style_access
        return kwargs


class RaySettings(BaseModel):
    """How the session attaches to Ray."""

    #: ``None``/"local" → start an in-process local cluster; "auto" → existing cluster;
    #: "ray://host:10001" → Ray Client.
    address: str | None = None
    namespace: str = "polaray"
    num_cpus: int | None = None
    object_store_memory_bytes: int | None = None
    runtime_env: dict[str, Any] = Field(default_factory=dict)
    include_dashboard: bool = False
    #: local clusters only: directory for object-store spilling (Ray default: temp dir)
    spill_dir: str | None = None
    #: local clusters only: node memory fraction at which Ray's memory monitor kills tasks
    memory_usage_threshold: float | None = Field(default=None, gt=0, le=1)
    #: local clusters only: port of the Prometheus metrics endpoint (Ray default: random)
    metrics_export_port: int | None = Field(default=None, ge=1, le=65535)


class ExecutionSettings(BaseModel):
    #: "local" = in-process Polars (reference engine); "ray" = distributed on Ray
    engine: Literal["local", "ray"] = "local"
    #: CPUs reserved per Ray task (also POLARS_MAX_THREADS inside workers)
    task_cpus: int = Field(default=1, ge=1)
    #: partitions for in-memory sources on Ray (None → cluster CPU count)
    default_partitions: int | None = Field(default=None, ge=1)
    #: TESTING ONLY: "crash:<dir>" / "oserror:<dir>" makes the first task of the first stage
    #: fail once (marker file in <dir>) to exercise retries; "oom_rows:<n>" makes every task
    #: whose input has more than n rows raise MemoryError (exercises OOM split-and-retry)
    fault_injection: str | None = None
    target_split_bytes: int = 128 * MiB
    open_file_cost_bytes: int = 4 * MiB
    target_partition_bytes: int = 256 * MiB
    shuffle_partitions: int | Literal["auto"] = "auto"
    max_shuffle_partitions: int = 2000
    broadcast_threshold_bytes: int = 64 * MiB
    max_task_retries: int = 3
    max_collect_bytes: int = 2048 * MiB
    # ---- memory management (Phase 7)
    #: Polars engine inside tasks / the local pipeline: "auto" switches to streaming for inputs
    #: of at least streaming_threshold_bytes
    polars_engine: Literal["auto", "in-memory", "streaming"] = "auto"
    streaming_threshold_bytes: int = Field(default=512 * MiB, ge=1)
    #: "auto": each Ray task requests memory = estimated input x operator multiplier (clamped)
    task_memory: Literal["auto", "off"] = "auto"
    task_memory_min_bytes: int = Field(default=32 * MiB, ge=1)
    task_memory_max_fraction: float = Field(default=0.5, gt=0, le=1)
    #: max unfinished tasks per stage (None → 2 x cluster parallelism); bounds object-store use
    max_inflight_tasks: int | None = Field(default=None, ge=1)
    #: re-run a query that ran out of memory with half-size partitions, up to this many times
    oom_retries: int = Field(default=2, ge=0)

    @field_validator("shuffle_partitions")
    @classmethod
    def _positive_partitions(cls, v: int | str) -> int | str:
        if isinstance(v, int) and v <= 0:
            raise ValueError("shuffle_partitions must be > 0 or 'auto'")
        return v


class WriteSettings(BaseModel):
    target_file_size_bytes: int = 512 * MiB
    compression: Literal["zstd", "snappy", "gzip", "lz4", "uncompressed"] = "zstd"
    compression_level: int | None = None
    row_group_size_rows: int = 1_000_000
    commit_retries: int = 4
    commit_backoff_ms: int = 200


class ObservabilitySettings(BaseModel):
    log_format: Literal["json", "console"] = "console"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    metrics: bool = True
    tracing: bool = False
    #: profiles of the most recent queries kept on the session (``Session.history``)
    history_size: int = Field(default=50, ge=0)


class PolarayConfig(BaseSettings):
    """Root configuration object."""

    model_config = SettingsConfigDict(
        env_prefix="POLARAY_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        toml_file=DEFAULT_CONFIG_FILE,
    )

    catalog: CatalogSettings = Field(default_factory=CatalogSettings)
    s3: S3Settings = Field(default_factory=S3Settings)
    ray: RaySettings = Field(default_factory=RaySettings)
    execution: ExecutionSettings = Field(default_factory=ExecutionSettings)
    write: WriteSettings = Field(default_factory=WriteSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        toml_path = Path(os.environ.get(CONFIG_FILE_ENV, DEFAULT_CONFIG_FILE))
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls, toml_file=toml_path),
            file_secret_settings,
        )

    # ------------------------------------------------------------------ adapters
    def pyiceberg_catalog_properties(self) -> dict[str, str]:
        """Properties for ``pyiceberg.catalog.load_catalog(name, **props)``."""
        props: dict[str, str] = {
            "type": "rest",
            "uri": self.catalog.uri,
            "warehouse": self.catalog.warehouse,
            "py-io-impl": "pyiceberg.io.pyarrow.PyArrowFileIO",
        }
        if self.catalog.token is not None:
            props["token"] = self.catalog.token.get_secret_value()
        props.update(self.pyiceberg_s3_properties())
        props.update(self.catalog.properties)
        return props

    def pyiceberg_s3_properties(self) -> dict[str, str]:
        """S3 FileIO properties in pyiceberg's naming scheme."""
        s3 = self.s3
        props: dict[str, str] = {
            "s3.region": s3.region,
            "s3.path-style-access": str(s3.path_style_access).lower(),
        }
        if s3.endpoint:
            props["s3.endpoint"] = s3.endpoint
        if s3.access_key_id is not None:
            props["s3.access-key-id"] = s3.access_key_id.get_secret_value()
        if s3.secret_access_key is not None:
            props["s3.secret-access-key"] = s3.secret_access_key.get_secret_value()
        if s3.session_token is not None:
            props["s3.session-token"] = s3.session_token.get_secret_value()
        return props

    def polars_storage_options(self) -> dict[str, str]:
        """``storage_options`` for ``polars.scan_parquet`` / ``write_parquet`` on S3."""
        s3 = self.s3
        opts: dict[str, str] = {"aws_region": s3.region}
        if s3.endpoint:
            opts["aws_endpoint_url"] = s3.endpoint
        if s3.allow_http:
            opts["aws_allow_http"] = "true"
        if s3.path_style_access:
            opts["aws_virtual_hosted_style_request"] = "false"
        if s3.access_key_id is not None:
            opts["aws_access_key_id"] = s3.access_key_id.get_secret_value()
        if s3.secret_access_key is not None:
            opts["aws_secret_access_key"] = s3.secret_access_key.get_secret_value()
        if s3.session_token is not None:
            opts["aws_session_token"] = s3.session_token.get_secret_value()
        return opts

    def pyarrow_s3_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``pyarrow.fs.S3FileSystem``."""
        return self.s3.pyarrow_kwargs()

    def redacted(self) -> dict[str, Any]:
        """Config as a plain dict with secrets masked (safe to log/print)."""
        return self.model_dump(mode="json")


def load_config(
    config_file: str | os.PathLike[str] | None = None, **overrides: Any
) -> PolarayConfig:
    """Load configuration from defaults, TOML, ``.env``, environment and overrides."""
    if config_file is not None:
        previous = os.environ.get(CONFIG_FILE_ENV)
        os.environ[CONFIG_FILE_ENV] = os.fspath(config_file)
        try:
            return PolarayConfig(**overrides)
        finally:
            if previous is None:
                os.environ.pop(CONFIG_FILE_ENV, None)
            else:
                os.environ[CONFIG_FILE_ENV] = previous
    return PolarayConfig(**overrides)
