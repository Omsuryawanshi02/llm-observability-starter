"""OpenTelemetry tracing, metrics, logging, and PII redaction for the demo app."""

from __future__ import annotations

import atexit
import logging
import re

from opentelemetry import metrics
from opentelemetry.exporter.otlp.proto.grpc.log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.logs import SeverityNumber, set_logger_provider
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import SERVICE_NAME, Resource

from llm_obs import configure

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-\s]?)?\(?\d{3,4}\)?[-\s]?\d{3,4}[-\s]?\d{3,4}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")

meter = metrics.get_meter("customer-support-demo")

REQUEST_COUNT = meter.create_counter(
    "llm_requests",
    description="Total LLM endpoint requests",
)
REQUEST_DURATION_MS = meter.create_histogram(
    "llm_request_duration_ms",
    unit="ms",
    description="End-to-end request latency in ms",
)
TTFT_MS = meter.create_histogram(
    "llm_ttft_ms",
    unit="ms",
    description="Time to first token in ms",
)
TOKENS_TOTAL = meter.create_counter(
    "llm_tokens",
    description="Total tokens consumed",
)
COST_USD_TOTAL = meter.create_counter(
    "llm_cost_usd",
    unit="USD",
    description="Estimated LLM cost in USD",
)
SILENT_FAILURES_TOTAL = meter.create_counter(
    "llm_silent_failures",
    description="HTTP 200 empty or silent failures",
)
MCP_CALLS_TOTAL = meter.create_counter(
    "mcp_tool_calls",
    description="MCP tool invocations",
)
RETRIEVAL_DURATION_MS = meter.create_histogram(
    "rag_retrieval_duration_ms",
    unit="ms",
    description="RAG retrieval latency in ms",
)
RAG_TOP_SCORE = meter.create_histogram(
    "rag_top_score",
    description="Top cosine similarity score from RAG retrieval",
)
RAG_DOCS_RETRIEVED = meter.create_histogram(
    "rag_retrieved_docs",
    description="Number of documents retrieved per request",
)

logger = logging.getLogger("demo.app")


def redact_pii(text: str) -> str:
    """Redact emails, phone numbers, and PAN identifiers from text."""
    redacted = _EMAIL_RE.sub("[EMAIL]", text)
    redacted = _PAN_RE.sub("[PAN]", redacted)
    redacted = _PHONE_RE.sub("[PHONE]", redacted)
    return redacted


class _OTelLoggingHandler(logging.Handler):
    """Forward standard Python log records to an OpenTelemetry LoggerProvider."""

    def __init__(self, logger_provider: LoggerProvider, level: int = logging.INFO) -> None:
        super().__init__(level=level)
        self._otel_logger = logger_provider.get_logger("demo.app")

    def emit(self, record: logging.LogRecord) -> None:
        severity = (
            SeverityNumber.ERROR
            if record.levelno >= logging.ERROR
            else SeverityNumber.WARN
            if record.levelno >= logging.WARNING
            else SeverityNumber.INFO
        )
        self._otel_logger.emit(
            body=self.format(record),
            severity_number=severity,
            severity_text=record.levelname,
        )


def setup_telemetry(service_name: str, otlp_endpoint: str) -> None:
    """Configure OTel traces, metrics, and logs for the demo application."""
    configure(service_name=service_name, otlp_endpoint=otlp_endpoint)

    resource = Resource.create({SERVICE_NAME: service_name})

    if not isinstance(metrics.get_meter_provider(), MeterProvider):
        metric_reader = PeriodicExportingMetricReader(
            OTLPMetricExporter(endpoint=otlp_endpoint, insecure=True),
            export_interval_millis=5000,
        )
        meter_provider = MeterProvider(
            resource=resource,
            metric_readers=[metric_reader],
        )
        metrics.set_meter_provider(meter_provider)
        atexit.register(meter_provider.shutdown)

    logger_provider = LoggerProvider(resource=resource)
    logger_provider.add_log_record_processor(
        BatchLogRecordProcessor(
            OTLPLogExporter(endpoint=otlp_endpoint, insecure=True)
        )
    )
    set_logger_provider(logger_provider)
    atexit.register(logger_provider.shutdown)

    if not any(isinstance(h, _OTelLoggingHandler) for h in logger.handlers):
        handler = _OTelLoggingHandler(logger_provider=logger_provider, level=logging.INFO)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
