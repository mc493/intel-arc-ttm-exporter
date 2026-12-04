"""Hermetic unit tests for GPU discovery and Linux i915 kernel parsers."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from intel_arc_ttm_exporter.discovery import discover_intel_gpus  # noqa: E402
from intel_arc_ttm_exporter.parsers import (  # noqa: E402
    parse_client_rule,
    parse_client_vram_bytes,
    parse_engine_runtimes_ms,
    parse_gem_objects,
    parse_size_bytes,
    sanitize_label_value,
)
from tests.fixtures import (  # noqa: E402
    SAMPLE_GEM_IGPU,
    SAMPLE_GEM_REBAR,
    SAMPLE_GEM_SMALL_BAR,
    FakeKernelTree,
    make_engine_info,
)


class TestDiscovery(unittest.TestCase):
    def test_prefers_discrete_arc_over_igpu_and_skips_other_vendors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            # card0: Intel integrated GPU (no local0)
            tree.add_card(index=0, vendor="0x8086", pci_slot="0000:00:02.0", gem_objects=SAMPLE_GEM_IGPU)
            # card1: Non-Intel discrete GPU
            tree.add_card(index=1, vendor="0x10de", pci_slot="0000:01:00.0", gem_objects=SAMPLE_GEM_SMALL_BAR)
            # card2: Intel Arc discrete GPU (local0 present)
            tree.add_card(
                index=2,
                vendor="0x8086",
                device_id="0x56a1",
                pci_slot="0000:04:00.0",
                gem_objects=SAMPLE_GEM_SMALL_BAR,
            )

            devices = discover_intel_gpus(paths=tree.paths)
            self.assertEqual(len(devices), 1)
            self.assertEqual(devices[0].gpu_index, "2")
            self.assertEqual(devices[0].pci_slot, "0000:04:00.0")
            self.assertEqual(devices[0].pci_device_id, "0x56a1")
            self.assertTrue(devices[0].has_local_memory)

            all_intel = discover_intel_gpus(paths=tree.paths, include_integrated=True)
            self.assertEqual([d.gpu_index for d in all_intel], ["0", "2"])

    def test_prefers_i915_hwmon_when_multiple_hwmons_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            card_dir = tree.add_card(
                index=0,
                hwmon_index=5,
                hwmon_name="i915",
                gem_objects=SAMPLE_GEM_SMALL_BAR,
            )
            # Create an earlier-sorting non-i915 hwmon directory
            other_hwmon = os.path.join(card_dir, "device", "hwmon", "hwmon1")
            os.makedirs(other_hwmon, exist_ok=True)
            with open(os.path.join(other_hwmon, "name"), "w", encoding="utf-8") as handle:
                handle.write("aux_sensor\n")

            devices = discover_intel_gpus(paths=tree.paths)
            self.assertEqual(len(devices), 1)
            self.assertIsNotNone(devices[0].hwmon_dir)
            self.assertTrue(devices[0].hwmon_dir.endswith("hwmon5"))  # type: ignore[union-attr]

    def test_sysfs_only_fallback_when_debugfs_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            tree.add_card(index=0, gem_objects=None)
            devices = discover_intel_gpus(paths=tree.paths)
            self.assertEqual(len(devices), 1)
            self.assertIsNone(devices[0].has_local_memory)

    def test_card_pinning_and_error_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            tree.add_card(index=0, gem_objects=SAMPLE_GEM_IGPU)
            tree.add_card(index=3, gem_objects=SAMPLE_GEM_SMALL_BAR)

            pinned = discover_intel_gpus(paths=tree.paths, card_index="card0")
            self.assertEqual([d.gpu_index for d in pinned], ["0"])

            with self.assertRaises(RuntimeError):
                discover_intel_gpus(paths=tree.paths, card_index="9")

            with self.assertRaises(ValueError):
                discover_intel_gpus(paths=tree.paths, card_index="bad-card")


class TestParsers(unittest.TestCase):
    def test_parse_size_bytes(self) -> None:
        self.assertEqual(parse_size_bytes("2869047296"), 2869047296)
        self.assertEqual(parse_size_bytes("256MiB"), 256 * 1024 * 1024)
        self.assertEqual(parse_size_bytes("2639996 KiB"), 2639996 * 1024)
        self.assertEqual(parse_size_bytes("16GiB"), 16 * 1024**3)
        self.assertEqual(parse_size_bytes("0x1000"), 4096)
        self.assertEqual(parse_size_bytes("not-a-number"), 0)

    def test_parse_gem_objects_small_bar_and_rebar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            tree.add_card(index=0, gem_objects=SAMPLE_GEM_SMALL_BAR)
            tree.add_card(index=1, gem_objects=SAMPLE_GEM_REBAR)

            sb = parse_gem_objects(os.path.join(tree.debugfs, "dri", "0"))
            self.assertTrue(sb.debugfs_available)
            self.assertEqual(sb.dma_staging_bytes, 524288000)
            self.assertEqual(sb.vram_total_bytes, 8192 * 1024**2)
            self.assertEqual(sb.vram_used_bytes, 3221225472)
            self.assertEqual(sb.vram_free_bytes, 5120 * 1024**2)
            self.assertEqual(sb.bar_total_bytes, 256 * 1024**2)
            self.assertEqual(sb.bar_avail_bytes, 180 * 1024**2)
            self.assertEqual(sb.bar_used_bytes, 76 * 1024**2)

            rb = parse_gem_objects(os.path.join(tree.debugfs, "dri", "1"))
            self.assertEqual(rb.vram_total_bytes, 16 * 1024**3)
            self.assertEqual(rb.bar_total_bytes, 16 * 1024**3)
            self.assertEqual(rb.bar_used_bytes, 4 * 1024**3)

    def test_parse_gem_objects_page_fallback_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            minimal_gem = "local0: use_type: 1\n  size: 1048576\n  usage: 1073741824\nreserved:\n"
            tree = FakeKernelTree(tmp)
            tree.add_card(index=0, gem_objects=minimal_gem)

            stats = parse_gem_objects(os.path.join(tree.debugfs, "dri", "0"))
            self.assertEqual(stats.vram_total_bytes, 1048576 * 4096)
            self.assertEqual(stats.vram_free_bytes, (1048576 * 4096) - 1073741824)

            missing = parse_gem_objects(os.path.join(tree.debugfs, "dri", "99"))
            self.assertFalse(missing.debugfs_available)
            self.assertEqual(missing.vram_total_bytes, 0)

    def test_parse_engine_runtimes_multi_ccs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            eng_txt = make_engine_info(
                {
                    "rcs0": 12000,
                    "bcs0": 450,
                    "ccs0": 8000,
                    "ccs1": 9000,
                    "ccs2": 1000,
                    "ccs3": 500,
                    "vcs0": 300,
                    "vecs0": 150,
                }
            )
            tree.add_card(index=0, engine_info=eng_txt)
            parsed = parse_engine_runtimes_ms(os.path.join(tree.debugfs, "dri", "0"))
            self.assertEqual(parsed["rcs0"], 12000)
            self.assertEqual(parsed["ccs3"], 500)
            self.assertEqual(parsed["vecs0"], 150)

    def test_parse_client_vram_dedup_pdev_filter_and_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = FakeKernelTree(tmp)
            clients = (
                "             command  tgid dev master a   uid      magic name id\n"
                "              ollama  1001 128   n    n   995          0 <unset> 10\n"
                "             python3  1002 128   n    n  1000          0 <unset> 11\n"
                "              ffmpeg  1003 128   n    n  1000          0 <unset> 12\n"
            )
            tree.add_card(index=0, pci_slot="0000:04:00.0", clients_txt=clients)

            # Process 1001 (ollama): two FDs pointing to same drm-client-id (must NOT double count)
            # plus a third FD on a DIFFERENT PCI GPU (must be ignored for card0).
            fd_ollama_dup = (
                "drm-driver:\ti915\n"
                "drm-client-id:\t42\n"
                "drm-pdev:\t0000:04:00.0\n"
                "drm-resident-local0:\t2048 MiB\n"
            )
            fd_ollama_other_gpu = (
                "drm-driver:\ti915\n"
                "drm-client-id:\t99\n"
                "drm-pdev:\t0000:05:00.0\n"
                "drm-resident-local0:\t4096 MiB\n"
            )
            tree.add_process(
                1001,
                "/usr/local/bin/ollama runner --model demo",
                "ollama",
                {10: fd_ollama_dup, 11: fd_ollama_dup, 12: fd_ollama_other_gpu},
            )
            # Process 1002 (openvino python service)
            tree.add_process(
                1002,
                "/usr/bin/python3 /opt/service/openvino_worker.py",
                "python3",
                {
                    5: (
                        "drm-driver:\ti915\n"
                        "drm-client-id:\t77\n"
                        "drm-pdev:\t0000:04:00.0\n"
                        "drm-resident-local0:\t262144 KiB\n"
                    )
                },
            )
            # Process 1003 (ffmpeg transcoding)
            tree.add_process(
                1003,
                "/usr/bin/ffmpeg -hwaccel vaapi -i in.mp4 out.mp4",
                "ffmpeg",
                {
                    7: (
                        "drm-driver:\ti915\n"
                        "drm-client-id:\t88\n"
                        "drm-pdev:\t0000:04:00.0\n"
                        "drm-resident-local0:\t128 MiB\n"
                    )
                },
            )

            debug_dir = os.path.join(tree.debugfs, "dri", "0")
            buckets = parse_client_vram_bytes(
                debug_dir=debug_dir,
                procfs_root=tree.procfs,
                pci_slot="0000:04:00.0",
            )
            self.assertEqual(buckets["ollama"], 2048 * 1024**2)
            self.assertEqual(buckets["openvino"], 262144 * 1024)
            self.assertEqual(buckets["media"], 128 * 1024**2)

            # Custom rule mode
            custom_rules = [parse_client_rule("inference=ollama|openvino")]
            custom = parse_client_vram_bytes(
                debug_dir=debug_dir,
                procfs_root=tree.procfs,
                pci_slot="0000:04:00.0",
                rules=custom_rules,
                emit_zero_buckets=True,
            )
            self.assertEqual(custom["inference"], (2048 * 1024**2) + (262144 * 1024))
            self.assertEqual(custom["other"], 128 * 1024**2)

            # Process comm mode
            by_proc = parse_client_vram_bytes(
                debug_dir=debug_dir,
                procfs_root=tree.procfs,
                pci_slot="0000:04:00.0",
                mode="process",
            )
            self.assertEqual(by_proc["ollama"], 2048 * 1024**2)
            self.assertEqual(by_proc["python3"], 262144 * 1024)
            self.assertEqual(by_proc["ffmpeg"], 128 * 1024**2)

    def test_client_rule_validation_and_label_escaping(self) -> None:
        with self.assertRaises(ValueError):
            parse_client_rule("missing_equals")
        with self.assertRaises(ValueError):
            parse_client_rule("bad name!=ollama")
        self.assertEqual(sanitize_label_value('a"b\\c\nd'), 'a\\"b\\\\c\\nd')


if __name__ == "__main__":
    unittest.main()
