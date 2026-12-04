"""Command-line entry point for intel-arc-ttm-exporter."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from typing import Optional, Sequence, Tuple

from . import __version__
from .collector import ArcTelemetryCollector, render_prometheus, write_textfile_atomic
from .discovery import ExporterPaths
from .http_server import PrometheusHttpExporter
from .parsers import DEFAULT_CLIENT_RULES, ClientRule, parse_client_rule


def parse_listen_address(raw: str) -> Tuple[str, int]:
    """Parse ``HOST:PORT`` or ``[IPV6]:PORT`` listen bindings."""
    value = raw.strip()
    if value.startswith("["):
        if "]:" not in value:
            raise ValueError(f"Invalid IPv6 listen address '{raw}'; expected [HOST]:PORT")
        host_part, port_str = value[1:].split("]:", 1)
    elif ":" in value:
        host_part, port_str = value.rsplit(":", 1)
    else:
        raise ValueError(f"Invalid listen address '{raw}'; expected HOST:PORT")

    host = host_part.strip() or "127.0.0.1"
    try:
        port = int(port_str)
    except ValueError as exc:
        raise ValueError(f"Invalid port in listen address '{raw}'") from exc
    if not (0 <= port <= 65535):
        raise ValueError(f"Listen port out of range: {port}")
    return host, port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="intel-arc-ttm-exporter",
        description=(
            "Zero-dependency Linux Prometheus exporter for Intel Arc (i915) discrete GPUs: "
            "kernel TTM local0 VRAM, PCIe BAR2 aperture residency, hardware engine busy %, "
            "RC6-adjusted clocks, continuous power, and per-client fdinfo VRAM."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Collect a single sample and exit (default when neither --daemon nor --listen is given)",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run continuous rolling-delta textfile loop",
    )
    parser.add_argument(
        "--listen",
        metavar="HOST:PORT",
        default=None,
        help="Expose Prometheus /metrics and /healthz over HTTP (e.g. 127.0.0.1:9835)",
    )
    parser.add_argument(
        "--textfile",
        metavar="PATH",
        default=None,
        help="Atomically write Prometheus textfile output (e.g. /var/lib/prometheus/node-exporter/intel_gpu.prom)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Rolling counter integration interval in seconds (default: 5.0)",
    )
    parser.add_argument(
        "--prime-delay",
        type=float,
        default=0.25,
        help="Initial baseline window in seconds before the first sample (default: 0.25)",
    )
    parser.add_argument(
        "--card",
        default=None,
        help="Monitor a specific DRM card index (e.g. 0 or card0); default auto-discovers discrete Intel GPUs",
    )
    parser.add_argument(
        "--include-integrated",
        action="store_true",
        help="Include integrated Intel i915 GPUs without local0 VRAM during auto-discovery",
    )
    parser.add_argument(
        "--client-mode",
        choices=("bucket", "process"),
        default="bucket",
        help="Attribute per-client VRAM by workload regex buckets or process comm name (default: bucket)",
    )
    parser.add_argument(
        "--client-rule",
        action="append",
        default=[],
        metavar="NAME=REGEX",
        help="Custom client VRAM classifier rule (repeatable; replaces default rules when supplied)",
    )
    parser.add_argument(
        "--emit-zero-buckets",
        action="store_true",
        help="Emit zero-byte client buckets in bucket mode even when idle",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit structured JSON output in --once mode",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress stdout output in --once mode (useful when writing only --textfile)",
    )
    parser.add_argument(
        "--sysfs-root",
        default="/sys",
        help="Override Linux sysfs root path (default: /sys)",
    )
    parser.add_argument(
        "--debugfs-root",
        default="/sys/kernel/debug",
        help="Override Linux debugfs root path (default: /sys/kernel/debug)",
    )
    parser.add_argument(
        "--procfs-root",
        default="/proc",
        help="Override Linux procfs root path (default: /proc)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.interval <= 0:
        parser.error("--interval must be greater than 0")
    if args.prime_delay < 0:
        parser.error("--prime-delay must be non-negative")

    try:
        rules: Sequence[ClientRule] = (
            [parse_client_rule(spec) for spec in args.client_rule]
            if args.client_rule
            else DEFAULT_CLIENT_RULES
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    paths = ExporterPaths(
        sysfs_root=args.sysfs_root,
        debugfs_root=args.debugfs_root,
        procfs_root=args.procfs_root,
    )

    try:
        collector = ArcTelemetryCollector(
            paths=paths,
            card_index=args.card,
            include_integrated=args.include_integrated,
            client_rules=rules,
            client_mode=args.client_mode,
            emit_zero_buckets=args.emit_zero_buckets,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # Mode 1: HTTP /metrics exporter (optionally mirroring to --textfile)
    if args.listen and not args.once:
        try:
            host, port = parse_listen_address(args.listen)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        exporter = PrometheusHttpExporter(
            collector=collector,
            host=host,
            port=port,
            interval=args.interval,
            prime_delay=args.prime_delay,
            textfile_path=args.textfile,
        )

        def _stop_http(_signum: int, _frame: object) -> None:
            exporter.request_stop()

        signal.signal(signal.SIGTERM, _stop_http)
        signal.signal(signal.SIGINT, _stop_http)

        exporter.start()
        bound_host, bound_port = exporter.server_address
        print(
            f"[intel-arc-ttm-exporter] listening on http://{bound_host}:{bound_port}/metrics "
            f"(gpus={len(collector.devices)}, interval={args.interval}s)",
            file=sys.stderr,
            flush=True,
        )
        try:
            exporter.serve_until_stopped()
        finally:
            exporter.stop()
        return 0

    # Mode 2: Continuous textfile daemon without opening a network socket
    if args.daemon and not args.once:
        if not args.textfile:
            print("error: --daemon requires --textfile PATH (or use --listen HOST:PORT)", file=sys.stderr)
            return 2

        stop_event = threading.Event()

        def _stop_daemon(_signum: int, _frame: object) -> None:
            stop_event.set()

        signal.signal(signal.SIGTERM, _stop_daemon)
        signal.signal(signal.SIGINT, _stop_daemon)

        collector.prime()
        if args.prime_delay > 0 and not stop_event.wait(args.prime_delay):
            try:
                payload = collector.sample_prometheus()
                write_textfile_atomic(args.textfile, payload)
            except Exception as exc:
                print(f"[intel-arc-ttm-exporter] sample error: {exc}", file=sys.stderr, flush=True)

        while not stop_event.wait(args.interval):
            try:
                payload = collector.sample_prometheus()
                write_textfile_atomic(args.textfile, payload)
            except Exception as exc:
                print(f"[intel-arc-ttm-exporter] sample error: {exc}", file=sys.stderr, flush=True)
        return 0

    # Mode 3: One-shot diagnostic / cron sample
    collector.prime()
    if args.prime_delay > 0:
        time.sleep(args.prime_delay)
    samples = collector.sample_all()
    prom_payload = render_prometheus(samples)

    if args.textfile:
        write_textfile_atomic(args.textfile, prom_payload)

    if not args.quiet:
        if args.as_json:
            sys.stdout.write(json.dumps([s.to_dict() for s in samples], indent=2) + "\n")
        else:
            sys.stdout.write(prom_payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
