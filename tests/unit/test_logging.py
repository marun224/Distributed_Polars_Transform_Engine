from __future__ import annotations

import json

import pytest

from polaray.observability.logging import configure_logging, get_logger, log_context


def test_json_logging_includes_context(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json", force=True)
    log = get_logger("polaray.test", component="unit")
    with log_context(query_id="q-1", stage_id=3):
        log.info("stage_started", tasks=8)
    log.info("outside")

    lines = [json.loads(line) for line in capsys.readouterr().err.strip().splitlines()]
    first, second = lines[-2], lines[-1]
    assert first["event"] == "stage_started"
    assert first["query_id"] == "q-1"
    assert first["stage_id"] == 3
    assert first["tasks"] == 8
    assert first["component"] == "unit"
    assert first["level"] == "info"
    assert "query_id" not in second  # context is reset after the block


def test_level_filtering(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("WARNING", "json", force=True)
    get_logger("polaray.test").info("hidden")
    get_logger("polaray.test").warning("shown")
    err = capsys.readouterr().err
    assert "hidden" not in err
    assert "shown" in err
