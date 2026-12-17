"""Tracing with OpenTelemetry. Spans always go to a local JSON-lines file.

If APPLICATIONINSIGHTS_CONNECTION_STRING is set, the same spans also go to Azure
Application Insights (the store behind Foundry tracing). Needs requirements-azure.txt.
If COPILOT_TRACE_GENAI=1, every model call also gets a gen_ai span (model name, tokens),
which is what the Foundry Traces view reads. Prompt text is not captured unless you set
OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true yourself.
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (BatchSpanProcessor, SimpleSpanProcessor,
                                            SpanExporter, SpanExportResult)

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
    # Read .env first, so the Application Insights connection string is visible here.
    from src.agents.llm import load_env
    load_env()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(JsonLinesExporter(path)))
    connection = os.environ.get("APPLICATIONINSIGHTS_CONNECTION_STRING")
    if connection:
        try:
            from azure.monitor.opentelemetry.exporter import AzureMonitorTraceExporter
            provider.add_span_processor(
                BatchSpanProcessor(AzureMonitorTraceExporter(connection_string=connection)))
        except ImportError:
            print("Application Insights export skipped: pip install -r requirements-azure.txt",
                  file=sys.stderr)
    trace.set_tracer_provider(provider)
    if os.environ.get("COPILOT_TRACE_GENAI") == "1":
        try:
            from opentelemetry.instrumentation.openai_v2 import OpenAIInstrumentor
            OpenAIInstrumentor().instrument()
        except ImportError:
            print("GenAI spans skipped: pip install -r requirements-azure.txt", file=sys.stderr)
    _ready = True


def flush() -> None:
    """Send any waiting spans now (the batch exporter otherwise sends them in the background)."""
    provider = trace.get_tracer_provider()
    if hasattr(provider, "force_flush"):
        provider.force_flush()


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