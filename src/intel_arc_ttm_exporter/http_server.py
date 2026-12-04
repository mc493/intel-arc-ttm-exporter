"""Pure-stdlib Prometheus HTTP /metrics server backed by a rolling-delta collector thread."""

from __future__ import annotations

import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Tuple

from .collector import ArcTelemetryCollector, write_textfile_atomic


class _MetricsState:
    def __init__(self, gpu_count: int) -> None:
        self._lock = threading.Lock()
        self._payload = ""
        self._last_sample_monotonic: Optional[float] = None
        self._last_error: Optional[str] = None
        self._gpu_count = gpu_count

    def update(self, payload: str) -> None:
        with self._lock:
            self._payload = payload
            self._last_sample_monotonic = time.monotonic()
            self._last_error = None

    def record_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message

    def snapshot(self) -> Tuple[str, Optional[float], Optional[str], int]:
        with self._lock:
            age = (
                max(0.0, time.monotonic() - self._last_sample_monotonic)
                if self._last_sample_monotonic is not None
                else None
            )
            return self._payload, age, self._last_error, self._gpu_count


def _build_handler(state: _MetricsState) -> type[BaseHTTPRequestHandler]:
    class ExporterRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/metrics":
                payload, _, last_error, _ = state.snapshot()
                if not payload and last_error:
                    body = f"# exporter error: {last_error}\n".encode("utf-8")
                    self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                body = payload.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/healthz":
                _, age, last_error, gpu_count = state.snapshot()
                healthy = age is not None and last_error is None
                doc = {
                    "status": "ok" if healthy else "degraded",
                    "gpus": gpu_count,
                    "last_sample_age_s": round(age, 3) if age is not None else None,
                    "error": last_error,
                }
                body = (json.dumps(doc) + "\n").encode("utf-8")
                self.send_response(
                    HTTPStatus.OK if healthy else HTTPStatus.SERVICE_UNAVAILABLE
                )
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            body = b"Not Found\n"
            self.send_response(HTTPStatus.NOT_FOUND)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return ExporterRequestHandler


class PrometheusHttpExporter:
    """Runs a rolling-delta background collector alongside a stdlib HTTP /metrics server."""

    def __init__(
        self,
        collector: ArcTelemetryCollector,
        host: str = "127.0.0.1",
        port: int = 9835,
        interval: float = 5.0,
        prime_delay: float = 0.25,
        textfile_path: Optional[str] = None,
    ) -> None:
        self.collector = collector
        self.host = host
        self.port = port
        self.interval = max(0.2, interval)
        self.prime_delay = max(0.01, prime_delay)
        self.textfile_path = textfile_path

        self._state = _MetricsState(gpu_count=len(collector.devices))
        self._stop_event = threading.Event()
        self._server: Optional[ThreadingHTTPServer] = None
        self._http_thread: Optional[threading.Thread] = None
        self._poll_thread: Optional[threading.Thread] = None

    @property
    def server_address(self) -> Tuple[str, int]:
        if self._server is None:
            return (self.host, self.port)
        addr = self._server.server_address
        return (str(addr[0]), int(addr[1]))

    def _collect_once(self) -> None:
        payload = self.collector.sample_prometheus()
        self._state.update(payload)
        if self.textfile_path:
            write_textfile_atomic(self.textfile_path, payload)

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.interval):
            try:
                self._collect_once()
            except Exception as exc:
                self._state.record_error(str(exc))
                print(
                    f"[intel-arc-ttm-exporter] sample error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    def start(self) -> None:
        """Prime counters, collect an initial snapshot, and start HTTP + polling threads."""
        self.collector.prime()
        time.sleep(self.prime_delay)
        self._collect_once()

        handler_cls = _build_handler(self._state)
        self._server = ThreadingHTTPServer((self.host, self.port), handler_cls)
        self._server.daemon_threads = True

        self._http_thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="intel-arc-http",
            daemon=True,
        )
        self._poll_thread = threading.Thread(
            target=self._poll_loop,
            name="intel-arc-poller",
            daemon=True,
        )
        self._http_thread.start()
        self._poll_thread.start()

    def request_stop(self) -> None:
        """Signal the exporter loop to exit (safe to invoke from signal handlers)."""
        self._stop_event.set()

    def serve_until_stopped(self) -> None:
        """Block until ``request_stop()`` or ``stop()`` is called."""
        while not self._stop_event.wait(0.25):
            pass

    def stop(self) -> None:
        """Gracefully halt background polling and shut down the HTTP listener."""
        self._stop_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=3.0)
            self._http_thread = None
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=3.0)
            self._poll_thread = None
