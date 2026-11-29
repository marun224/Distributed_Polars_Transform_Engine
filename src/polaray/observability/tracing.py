"""Optional OpenTelemetry spans (``observability.tracing = true`` + ``pip install polaray[otel]``).

Off by default; without OpenTelemetry installed every call is a no-op. Spans use the globally
configured tracer provider — the application sets up exporters (OTLP, console, …) as usual.

* ``polaray.query`` — one span per query (engine, query id, rows, status);
* ``polaray.stage`` — one child span per distributed stage, timed from its first task start to
  its last task end (recorded after the query, with explicit timestamps).
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from typing import Any

_enabled = False


def configure(enabled: bool) -> None:
    global _enabled
    _enabled = enabled


def _tracer() -> Any | None:
    if not _enabled:
        return None
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    return trace.get_tracer("polaray")


@contextlib.contextmanager
def span(name: str, **attributes: Any) -> Generator[Any | None]:
    """A live span (``None`` when tracing is off); attributes with ``None`` values are dropped."""
    tracer = _tracer()
    if tracer is None:
        yield None
        return
    with tracer.start_as_current_span(name) as s:
        set_attributes(s, attributes)
        yield s


def set_attributes(s: Any | None, attributes: dict[str, Any]) -> None:
    if s is None:
        return
    for k, v in attributes.items():
        if v is None:
            continue
        s.set_attribute(k, v if isinstance(v, (bool, int, float, str)) else str(v))


def record_stages(profile: Any) -> None:
    """Child spans for a finished query's stages (inside the current query span)."""
    tracer = _tracer()
    if tracer is None:
        return
    for st in profile.stages:
        if not st.started:
            continue
        s = tracer.start_span("polaray.stage", start_time=int(st.started * 1e9))
        set_attributes(
            s,
            {
                "polaray.stage_id": st.stage_id,
                "polaray.stage": st.description,
                "polaray.tasks": st.tasks,
                "polaray.rows_out": st.rows_out,
                "polaray.bytes_out": st.bytes_out,
                "polaray.skew": round(st.skew, 3),
            },
        )
        s.end(end_time=int(max(st.ended, st.started) * 1e9))
