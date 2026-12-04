"""Zero-dependency Linux Prometheus exporter for Intel Arc (i915) discrete GPUs."""

from .collector import (
    ArcTelemetryCollector,
    ArcTelemetrySample,
    SingleGpuCollector,
    render_prometheus,
    write_textfile_atomic,
)
from .discovery import ExporterPaths, GpuDevice, discover_intel_gpus
from .http_server import PrometheusHttpExporter
from .parsers import (
    DEFAULT_CLIENT_RULES,
    ClientRule,
    GemObjectsStats,
    parse_client_rule,
    parse_client_vram_bytes,
    parse_engine_runtimes_ms,
    parse_gem_objects,
    parse_size_bytes,
    sanitize_label_value,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ArcTelemetryCollector",
    "ArcTelemetrySample",
    "ClientRule",
    "DEFAULT_CLIENT_RULES",
    "ExporterPaths",
    "GemObjectsStats",
    "GpuDevice",
    "PrometheusHttpExporter",
    "SingleGpuCollector",
    "discover_intel_gpus",
    "parse_client_rule",
    "parse_client_vram_bytes",
    "parse_engine_runtimes_ms",
    "parse_gem_objects",
    "parse_size_bytes",
    "render_prometheus",
    "sanitize_label_value",
    "write_textfile_atomic",
]
