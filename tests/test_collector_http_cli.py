"""Hermetic tests for rolling-delta collection, Prometheus rendering, HTTP server, CLI, and ops assets."""

from __future__ import annotations

import io
import json
import os
import re
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from intel_arc_ttm_exporter import cli  # noqa: E402
from intel_arc_ttm_exporter.collector import (  # noqa: E402
    ArcTelemetryCollector,
    render_prometheus,
    write_textfile_atomic,
)
from intel_arc_ttm_exporter.http_server import PrometheusHttpExporter  # noqa: E402
from tests.fixtures import (  # noqa: E402
    SAMPLE_GEM_REBAR,
    SAMPLE_GEM_SMALL_BAR,
    FakeKernelTree,
    make_engine_info,
)


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def __call__(self) -> float:
        return self.now


class TestCollectorAndRendering(unittest.TestCase):
    def test_rolling_delta_integration_rc6_power_and_multi_ccs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            clock = _FakeClock(start=1000.0)

            tree.add_card(
                index=0,
                temp_millic=56500,
                fan_rpm=1100,
                energy_uj=10_000_000_000,
                rc6_ms=100_000,
                gt_act_freq_mhz=2400,
                throttle_status=0,
                gem_objects=SAMPLE_GEM_SMALL_BAR,
                engine_info=make_engine_info(
                    {"rcs0": 1000, "ccs0": 2000, "ccs1": 3000, "bcs0": 500, "vcs0": 100}
                ),
            )

            collector = ArcTelemetryCollector(paths=tree.paths, clock=clock)
            collector.prime()

            # Advance 5.0 seconds:
            # - energy: +200 Joules -> 40.0 W
            # - RC6: +4500 ms -> 90.0% sleep, 10.0% awake -> 240 MHz effective clock
            # - rcs0: +500 ms (10%), ccs0: +4000 ms (80%), ccs1: +2000 ms (40%) -> compute avg 60%
            # - bcs0: +250 ms (5%), vcs0: +500 ms (10%)
            clock.advance(5.0)
            tree.update_counters(
                index=0,
                energy_uj=10_200_000_000,
                rc6_ms=104_500,
                engine_info=make_engine_info(
                    {"rcs0": 1500, "ccs0": 6000, "ccs1": 5000, "bcs0": 750, "vcs0": 600}
                ),
            )

            samples = collector.sample_all()
            self.assertEqual(len(samples), 1)
            s = samples[0]

            self.assertAlmostEqual(s.temperature_celsius, 56.5, places=1)
            self.assertEqual(s.fan_speed_rpm, 1100)
            self.assertAlmostEqual(s.power_watts, 40.0, places=2)
            self.assertAlmostEqual(s.energy_joules_total, 10200.0, places=3)
            self.assertAlmostEqual(s.rc6_sleep_percent, 90.0, places=2)
            self.assertAlmostEqual(s.gt_awake_percent, 10.0, places=2)
            self.assertEqual(s.requested_frequency_mhz, 2400)
            self.assertEqual(s.effective_frequency_mhz, 240)
            self.assertAlmostEqual(s.render_3d_busy_percent, 10.0, places=2)
            self.assertAlmostEqual(s.compute_busy_percent, 60.0, places=2)
            self.assertAlmostEqual(s.dma_copy_busy_percent, 5.0, places=2)
            self.assertAlmostEqual(s.media_busy_percent, 10.0, places=2)
            self.assertAlmostEqual(s.utilization_percent, 70.0, places=2)
            self.assertEqual(s.throttled, 0)
            self.assertTrue(s.debugfs_available)

            # Verify energy counter wraparound clamps safely to 0 W instead of negative power
            clock.advance(5.0)
            tree.update_counters(index=0, energy_uj=500_000, rc6_ms=109_500)
            wrapped = collector.sample_all()[0]
            self.assertEqual(wrapped.power_watts, 0.0)

    def test_power_average_and_rps_freq_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            clock = _FakeClock(start=50.0)
            tree.add_card(
                index=0,
                energy_uj=None,
                power_avg_uw=23_500_000,
                gt_act_freq_mhz=None,
                rps_act_freq_mhz=1800,
                rc6_ms=0,
                throttle_status=1,
                gem_objects=SAMPLE_GEM_SMALL_BAR,
            )
            collector = ArcTelemetryCollector(paths=tree.paths, clock=clock)
            collector.prime()
            clock.advance(2.0)
            sample = collector.sample_all()[0]
            self.assertAlmostEqual(sample.power_watts, 23.5, places=2)
            self.assertEqual(sample.requested_frequency_mhz, 1800)
            self.assertEqual(sample.effective_frequency_mhz, 1800)
            self.assertEqual(sample.throttled, 1)

    def test_multi_gpu_prometheus_exposition_has_unique_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            clock = _FakeClock(start=10.0)
            tree.add_card(index=0, pci_slot="0000:04:00.0", gem_objects=SAMPLE_GEM_SMALL_BAR)
            tree.add_card(index=1, pci_slot="0000:05:00.0", gem_objects=SAMPLE_GEM_REBAR)

            collector = ArcTelemetryCollector(paths=tree.paths, clock=clock)
            collector.prime()
            clock.advance(1.0)
            text = render_prometheus(collector.sample_all())

            self.assertTrue(text.endswith("\n"))
            help_names = [
                line.split()[2]
                for line in text.splitlines()
                if line.startswith("# HELP ")
            ]
            type_names = [
                line.split()[2]
                for line in text.splitlines()
                if line.startswith("# TYPE ")
            ]
            # Strict Prometheus 0.0.4: each family header appears exactly once across multi-GPU output
            self.assertEqual(len(help_names), len(set(help_names)))
            self.assertEqual(len(type_names), len(set(type_names)))
            self.assertEqual(help_names, type_names)
            self.assertIn('intel_gpu_vram_total_bytes{gpu="0"}', text)
            self.assertIn('intel_gpu_vram_total_bytes{gpu="1"}', text)

    def test_write_textfile_atomic_mode_and_no_tmp_leftover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "sub", "intel_gpu.prom")
            write_textfile_atomic(target, "intel_gpu_temperature{gpu=\"0\"} 50.0\n")
            write_textfile_atomic(target, "intel_gpu_temperature{gpu=\"0\"} 51.5\n")

            with open(target, "r", encoding="utf-8") as handle:
                self.assertEqual(handle.read(), 'intel_gpu_temperature{gpu="0"} 51.5\n')

            mode = stat.S_IMODE(os.stat(target).st_mode)
            self.assertEqual(mode, 0o644)
            self.assertEqual(os.listdir(os.path.dirname(target)), ["intel_gpu.prom"])


class TestHttpServerAndCli(unittest.TestCase):
    def test_http_server_metrics_healthz_404_and_textfile_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            tree.add_card(index=0, gem_objects=SAMPLE_GEM_SMALL_BAR)
            prom_file = os.path.join(tmp, "mirror.prom")

            collector = ArcTelemetryCollector(paths=tree.paths)
            server = PrometheusHttpExporter(
                collector=collector,
                host="127.0.0.1",
                port=0,
                interval=1.0,
                prime_delay=0.02,
                textfile_path=prom_file,
            )
            server.start()
            try:
                host, port = server.server_address
                conn = HTTPConnection(host, port, timeout=5)

                conn.request("GET", "/metrics")
                resp = conn.getresponse()
                body = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("text/plain", resp.getheader("Content-Type", ""))
                self.assertIn('intel_gpu_vram_total_bytes{gpu="0"} 8589934592', body)

                conn.request("GET", "/healthz")
                hresp = conn.getresponse()
                hbody = json.loads(hresp.read().decode("utf-8"))
                self.assertEqual(hresp.status, 200)
                self.assertEqual(hbody["status"], "ok")
                self.assertEqual(hbody["gpus"], 1)

                conn.request("GET", "/does-not-exist")
                nresp = conn.getresponse()
                nresp.read()
                self.assertEqual(nresp.status, 404)
                conn.close()

                self.assertTrue(os.path.isfile(prom_file))
            finally:
                server.stop()

    def test_cli_once_prom_json_and_error_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            tree.add_card(index=0, gem_objects=SAMPLE_GEM_SMALL_BAR)
            prom_out = os.path.join(tmp, "out.prom")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                rc = cli.main(
                    [
                        "--once",
                        "--prime-delay",
                        "0.01",
                        "--sysfs-root",
                        tree.sysfs,
                        "--debugfs-root",
                        tree.debugfs,
                        "--procfs-root",
                        tree.procfs,
                        "--textfile",
                        prom_out,
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn('intel_gpu_bar_total_bytes{gpu="0"} 268435456', stdout.getvalue())
            self.assertTrue(os.path.isfile(prom_out))

            json_out = io.StringIO()
            with redirect_stdout(json_out):
                rc_json = cli.main(
                    [
                        "--once",
                        "--json",
                        "--prime-delay",
                        "0.01",
                        "--sysfs-root",
                        tree.sysfs,
                        "--debugfs-root",
                        tree.debugfs,
                        "--procfs-root",
                        tree.procfs,
                    ]
                )
            self.assertEqual(rc_json, 0)
            parsed = json.loads(json_out.getvalue())
            self.assertEqual(len(parsed), 1)
            self.assertEqual(parsed[0]["vram_total_bytes"], 8192 * 1024**2)

            # --daemon without --textfile -> exit 2
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_bad = cli.main(
                    [
                        "--daemon",
                        "--sysfs-root",
                        tree.sysfs,
                        "--debugfs-root",
                        tree.debugfs,
                        "--procfs-root",
                        tree.procfs,
                    ]
                )
            self.assertEqual(rc_bad, 2)

            # Invalid client rule -> exit 2
            with redirect_stderr(io.StringIO()):
                rc_rule = cli.main(["--once", "--client-rule", "broken"])
            self.assertEqual(rc_rule, 2)

            # Missing GPU -> exit 1
            empty_sysfs = os.path.join(tmp, "empty_sys")
            os.makedirs(empty_sysfs, exist_ok=True)
            with redirect_stderr(io.StringIO()):
                rc_none = cli.main(["--once", "--sysfs-root", empty_sysfs])
            self.assertEqual(rc_none, 1)

    def test_parse_listen_address(self) -> None:
        self.assertEqual(cli.parse_listen_address("127.0.0.1:9835"), ("127.0.0.1", 9835))
        self.assertEqual(cli.parse_listen_address(":9835"), ("127.0.0.1", 9835))
        self.assertEqual(cli.parse_listen_address("[::1]:9835"), ("::1", 9835))
        with self.assertRaises(ValueError):
            cli.parse_listen_address("no-port")
        with self.assertRaises(ValueError):
            cli.parse_listen_address("127.0.0.1:99999")


class TestOperationalAssets(unittest.TestCase):
    def test_grafana_dashboard_json_matches_exported_metrics(self) -> None:
        dash_path = REPO_ROOT / "dashboards" / "intel-arc-ttm-grafana.json"
        doc = json.loads(dash_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["uid"], "intel-arc-ttm-telemetry")

        # Generate a live sample payload to extract canonical metric names
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            tree.add_card(index=0, gem_objects=SAMPLE_GEM_SMALL_BAR)
            col = ArcTelemetryCollector(paths=tree.paths)
            col.prime()
            prom = render_prometheus(col.sample_all())
            exported_metrics = {
                line.split()[2]
                for line in prom.splitlines()
                if line.startswith("# TYPE ")
            }

        referenced = set()
        for panel in doc["panels"]:
            for target in panel.get("targets", []):
                expr = target.get("expr", "")
                for match in re.findall(r"\bintel_gpu_[a-z0-9_]+\b", expr):
                    referenced.add(match)

        self.assertTrue(len(referenced) >= 10)
        self.assertTrue(
            referenced.issubset(exported_metrics),
            f"Dashboard references unknown metrics: {referenced - exported_metrics}",
        )

    def test_deploy_templates_exist(self) -> None:
        for rel in (
            "deploy/intel-arc-ttm-exporter.service",
            "deploy/intel-arc-ttm-exporter-http.service",
            "deploy/prometheus-alerts.yml",
            "examples/sample_metrics.prom",
        ):
            path = REPO_ROOT / rel
            self.assertTrue(path.is_file(), f"Missing asset: {rel}")


if __name__ == "__main__":
    unittest.main()
