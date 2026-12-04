"""Synthetic Linux sysfs, debugfs, and procfs filesystem builders for hermetic tests."""

from __future__ import annotations

import os
from typing import Dict, Optional

from intel_arc_ttm_exporter.discovery import ExporterPaths


def _write(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


def _write_bytes(path: str, content: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(content)


class FakeKernelTree:
    """Creates realistic synthetic Linux i915 sysfs, debugfs, and procfs trees in a temp dir."""

    def __init__(self, root: str) -> None:
        self.root = root
        self.sysfs = os.path.join(root, "sys")
        self.debugfs = os.path.join(root, "debug")
        self.procfs = os.path.join(root, "proc")
        os.makedirs(os.path.join(self.sysfs, "class", "drm"), exist_ok=True)
        os.makedirs(os.path.join(self.debugfs, "dri"), exist_ok=True)
        os.makedirs(self.procfs, exist_ok=True)

    @property
    def paths(self) -> ExporterPaths:
        return ExporterPaths(
            sysfs_root=self.sysfs,
            debugfs_root=self.debugfs,
            procfs_root=self.procfs,
        )

    def add_card(
        self,
        index: int = 0,
        vendor: str = "0x8086",
        device_id: str = "0x56a0",
        pci_slot: str = "0000:04:00.0",
        hwmon_index: int = 3,
        hwmon_name: str = "i915",
        temp_millic: int = 54000,
        fan_rpm: int = 920,
        energy_uj: Optional[int] = 1_000_000_000,
        power_avg_uw: Optional[int] = None,
        rc6_ms: int = 50_000,
        gt_act_freq_mhz: Optional[int] = 2400,
        rps_act_freq_mhz: int = 2400,
        throttle_status: Optional[int] = 0,
        gem_objects: Optional[str] = None,
        engine_info: Optional[str] = None,
        clients_txt: Optional[str] = None,
        include_connector: bool = True,
    ) -> str:
        card_dir = os.path.join(self.sysfs, "class", "drm", f"card{index}")
        dev_dir = os.path.join(card_dir, "device")
        gt_dir = os.path.join(card_dir, "gt", "gt0")
        os.makedirs(gt_dir, exist_ok=True)

        _write(os.path.join(dev_dir, "vendor"), f"{vendor}\n")
        _write(os.path.join(dev_dir, "device"), f"{device_id}\n")
        _write(os.path.join(dev_dir, "uevent"), f"DRIVER=i915\nPCI_SLOT_NAME={pci_slot}\n")

        if include_connector:
            os.makedirs(os.path.join(self.sysfs, "class", "drm", f"card{index}-DP-1"), exist_ok=True)

        if hwmon_index >= 0:
            hwmon_dir = os.path.join(dev_dir, "hwmon", f"hwmon{hwmon_index}")
            _write(os.path.join(hwmon_dir, "name"), f"{hwmon_name}\n")
            _write(os.path.join(hwmon_dir, "temp1_input"), f"{temp_millic}\n")
            _write(os.path.join(hwmon_dir, "fan1_input"), f"{fan_rpm}\n")
            if energy_uj is not None:
                _write(os.path.join(hwmon_dir, "energy1_input"), f"{energy_uj}\n")
            if power_avg_uw is not None:
                _write(os.path.join(hwmon_dir, "power1_average"), f"{power_avg_uw}\n")

        _write(os.path.join(gt_dir, "rc6_residency_ms"), f"{rc6_ms}\n")
        _write(os.path.join(gt_dir, "rps_act_freq_mhz"), f"{rps_act_freq_mhz}\n")
        if gt_act_freq_mhz is not None:
            _write(os.path.join(card_dir, "gt_act_freq_mhz"), f"{gt_act_freq_mhz}\n")
        if throttle_status is not None:
            _write(os.path.join(gt_dir, "throttle_reason_status"), f"{throttle_status}\n")

        debug_dir = os.path.join(self.debugfs, "dri", str(index))
        if gem_objects is not None:
            _write(os.path.join(debug_dir, "i915_gem_objects"), gem_objects)
        if engine_info is not None:
            _write(os.path.join(debug_dir, "i915_engine_info"), engine_info)
        if clients_txt is not None:
            _write(os.path.join(debug_dir, "clients"), clients_txt)

        return card_dir

    def update_counters(
        self,
        index: int = 0,
        hwmon_index: int = 3,
        energy_uj: Optional[int] = None,
        rc6_ms: Optional[int] = None,
        engine_info: Optional[str] = None,
    ) -> None:
        card_dir = os.path.join(self.sysfs, "class", "drm", f"card{index}")
        if energy_uj is not None:
            _write(
                os.path.join(card_dir, "device", "hwmon", f"hwmon{hwmon_index}", "energy1_input"),
                f"{energy_uj}\n",
            )
        if rc6_ms is not None:
            _write(os.path.join(card_dir, "gt", "gt0", "rc6_residency_ms"), f"{rc6_ms}\n")
        if engine_info is not None:
            _write(os.path.join(self.debugfs, "dri", str(index), "i915_engine_info"), engine_info)

    def add_process(
        self,
        tgid: int,
        cmdline: str,
        comm: str,
        fdinfos: Dict[int, str],
    ) -> None:
        pdir = os.path.join(self.procfs, str(tgid))
        _write_bytes(os.path.join(pdir, "cmdline"), cmdline.replace(" ", "\x00").encode("utf-8"))
        _write(os.path.join(pdir, "comm"), f"{comm}\n")
        for fd, content in fdinfos.items():
            _write(os.path.join(pdir, "fdinfo", str(fd)), content)


SAMPLE_GEM_SMALL_BAR = """14 shrinkable [0 free] objects, 524288000 bytes
system-ttm: total:0x0000000faf36f000 bytes
local0:   use_type: 1
  use_tt: 0
  size: 2097152
  usage: 3221225472
default_page_size: 64KiB
visible_avail: 180MiB
visible_size: 256MiB
visible_reserved: 0MiB
chunk_size: 4KiB, total: 8192MiB, free: 5120MiB, clear_free: 0MiB
reserved:
stolen-local: total:0x0000000001800000 bytes
"""

SAMPLE_GEM_REBAR = """2 shrinkable [0 free] objects, 67108864 bytes
system-ttm: total:0x0000000faf36f000 bytes
local0:   use_type: 1
  use_tt: 0
  size: 4194304
  usage: 4294967296
default_page_size: 64KiB
visible_avail: 12GiB
visible_size: 16GiB
visible_reserved: 0MiB
chunk_size: 4KiB, total: 16GiB, free: 12GiB, clear_free: 0MiB
reserved:
"""

SAMPLE_GEM_IGPU = """8 shrinkable [0 free] objects, 134217728 bytes
system: total:0x00000003f0000000 bytes
stolen-system: total:0x0000000004000000 bytes
"""


def make_engine_info(runtimes: Dict[str, int]) -> str:
    blocks = ["GT awake? yes [1], 100000ms", "CS timestamp frequency: 19200000 Hz, 52 ns"]
    for engine, ms in runtimes.items():
        blocks.append(f"{engine}\n\tAwake? 1\n\tLatency: 0us\n\tRuntime: {ms}ms\n\tReset count: 0 (global 0)")
    return "\n".join(blocks) + "\n"
