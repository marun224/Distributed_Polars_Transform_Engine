from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from polaray.config import PolarayConfig, load_config


def test_defaults(isolated_env: Path) -> None:
    cfg = load_config()
    assert cfg.catalog.uri == "http://localhost:8181"
    assert cfg.catalog.warehouse == "s3://warehouse/"
    assert cfg.s3.endpoint is None
    assert cfg.execution.shuffle_partitions == "auto"
    assert cfg.write.compression == "zstd"


def test_env_overrides(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLARAY_CATALOG__URI", "http://cat:9999")
    monkeypatch.setenv("POLARAY_S3__ENDPOINT", "http://minio:9000")
    monkeypatch.setenv("POLARAY_S3__ACCESS_KEY_ID", "ak")
    monkeypatch.setenv("POLARAY_EXECUTION__SHUFFLE_PARTITIONS", "64")
    cfg = load_config()
    assert cfg.catalog.uri == "http://cat:9999"
    assert cfg.s3.endpoint == "http://minio:9000"
    assert cfg.s3.access_key_id is not None
    assert cfg.s3.access_key_id.get_secret_value() == "ak"
    assert cfg.execution.shuffle_partitions == 64


def test_dotenv_file(isolated_env: Path) -> None:
    (isolated_env / ".env").write_text("POLARAY_S3__REGION=eu-west-1\n", encoding="utf-8")
    assert load_config().s3.region == "eu-west-1"


def test_toml_file_and_precedence(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    toml = isolated_env / "custom.toml"
    toml.write_text(
        '[catalog]\nuri = "http://from-toml:8181"\n[write]\ncommit_retries = 9\n',
        encoding="utf-8",
    )
    cfg = load_config(toml)
    assert cfg.catalog.uri == "http://from-toml:8181"
    assert cfg.write.commit_retries == 9

    monkeypatch.setenv("POLARAY_CATALOG__URI", "http://from-env:8181")
    assert load_config(toml).catalog.uri == "http://from-env:8181"  # env beats toml
    assert load_config(toml, catalog={"uri": "http://kw"}).catalog.uri == "http://kw"


def test_default_toml_in_cwd(isolated_env: Path) -> None:
    (isolated_env / "polaray.toml").write_text('[ray]\nnamespace = "x"\n', encoding="utf-8")
    assert load_config().ray.namespace == "x"


def test_invalid_shuffle_partitions(isolated_env: Path) -> None:
    with pytest.raises(ValidationError):
        PolarayConfig(execution={"shuffle_partitions": 0})


def _s3_cfg() -> PolarayConfig:
    return PolarayConfig(
        catalog={"uri": "http://cat:8181"},
        s3={
            "endpoint": "http://minio:9000",
            "access_key_id": "ak",
            "secret_access_key": "S3CR3T-VALUE",
            "region": "us-east-1",
        },
    )


def test_pyiceberg_properties(isolated_env: Path) -> None:
    props = _s3_cfg().pyiceberg_catalog_properties()
    assert props["type"] == "rest"
    assert props["uri"] == "http://cat:8181"
    assert props["s3.endpoint"] == "http://minio:9000"
    assert props["s3.access-key-id"] == "ak"
    assert props["s3.secret-access-key"] == "S3CR3T-VALUE"
    assert props["s3.path-style-access"] == "true"
    assert props["py-io-impl"].endswith("PyArrowFileIO")


def test_polars_storage_options(isolated_env: Path) -> None:
    opts = _s3_cfg().polars_storage_options()
    assert opts["aws_endpoint_url"] == "http://minio:9000"
    assert opts["aws_allow_http"] == "true"
    assert opts["aws_access_key_id"] == "ak"


def test_pyarrow_kwargs(isolated_env: Path) -> None:
    kw = _s3_cfg().pyarrow_s3_kwargs()
    assert kw["endpoint_override"] == "minio:9000"
    assert kw["scheme"] == "http"
    assert kw["force_virtual_addressing"] is False


def test_secrets_redacted(isolated_env: Path) -> None:
    cfg = _s3_cfg()
    assert "S3CR3T-VALUE" not in str(cfg.redacted()) + repr(cfg)
    assert cfg.redacted()["s3"]["secret_access_key"] == "**********"
