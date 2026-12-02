"""Tracing with OpenTelemetry. Spans go to a local JSON-lines file.

Azure Application Insights or the Foundry tracing view would take the same spans
through an exporter; that is the only part that changes.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

TRACE_FILE = Path("data/traces/trace.jsonl")
_ready = False


class JsonLinesExporter(SpanExporter):
    def __init__(self, path: Path):
        self.path = path

    def export(self, spans):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for s in spans:
                ctx = s.get_span_context()
                f.write(json.dumps({
                    "trace_id": format(ctx.trace_id, "032x"), "span_id": format(ctx.span_id, "016x"),
                    "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                    "name": s.name, "start_ns": s.start_time, "end_ns": s.end_time,
                    "ms": round((s.end_time - s.start_time) / 1e6, 1),
                    "status": s.status.status_code.name,
                    "attributes": {k: v for k, v in s.attributes.items()},
                }, default=str) + "\n")
        return SpanExportResult.SUCCESS


def setup(path: Path = TRACE_FILE) -> None:
    global _ready
    if _ready:
        return
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(JsonLinesExporter(path)))
    trace.set_tracer_provider(provider)
    _ready = True


@contextmanager
def span(name: str, **attributes):
    """Open a span. Only short, non-secret values should go in attributes."""
    with trace.get_tracer("complaint-copilot").start_as_current_span(name) as s:
        for key, value in attributes.items():
            if value is not None:
                s.set_attribute(key, value if isinstance(value, (bool, int, float)) else str(value))
        yield s


def current_trace_id() -> str:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else ""
