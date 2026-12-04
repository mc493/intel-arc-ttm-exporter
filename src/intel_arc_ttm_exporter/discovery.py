"""Dynamic discovery of Intel i915 GPUs across Linux sysfs, hwmon, and debugfs."""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from typing import List, Optional

INTEL_PCI_VENDOR_ID = "0x8086"
_PCI_SLOT_RE = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$")
_CARD_RE = re.compile(r"^card(\d+)$")


@dataclass(frozen=True)
class ExporterPaths:
    """Configurable kernel filesystem roots (supports container host mounts and tests)."""

    sysfs_root: str = "/sys"
    debugfs_root: str = "/sys/kernel/debug"
    procfs_root: str = "/proc"


DEFAULT_PATHS = ExporterPaths()


@dataclass(frozen=True)
class GpuDevice:
    """Resolved kernel sysfs, hwmon, debugfs, and PCI identity for one Intel GPU."""

    gpu_index: str
    card_name: str
    card_dir: str
    hwmon_dir: Optional[str]
    debug_dir: str
    pci_slot: Optional[str] = None
    pci_device_id: Optional[str] = None
    has_local_memory: Optional[bool] = None


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            return handle.read().strip()
    except OSError:
        return None


def _resolve_hwmon_dir(card_dir: str) -> Optional[str]:
    hwmons = sorted(glob.glob(os.path.join(card_dir, "device", "hwmon", "hwmon*")))
    if not hwmons:
        return None
    for candidate in hwmons:
        name = _read_text(os.path.join(candidate, "name"))
        if name and name.lower() == "i915":
            return candidate
    return hwmons[0]


def _resolve_pci_slot(card_dir: str) -> Optional[str]:
    uevent_text = _read_text(os.path.join(card_dir, "device", "uevent"))
    if uevent_text:
        for line in uevent_text.splitlines():
            if line.startswith("PCI_SLOT_NAME="):
                slot = line.split("=", 1)[1].strip()
                if _PCI_SLOT_RE.match(slot):
                    return slot.lower()

    dev_path = os.path.join(card_dir, "device")
    try:
        real_base = os.path.basename(os.path.realpath(dev_path))
        if _PCI_SLOT_RE.match(real_base):
            return real_base.lower()
    except OSError:
        pass
    return None


def _detect_local_memory(card_dir: str, debug_dir: str) -> Optional[bool]:
    """Detect whether a card exposes discrete TTM local0 VRAM.

    Returns True when discrete local memory is confirmed, False when confirmed absent
    (integrated GPU), or None when debugfs is inaccessible and sysfs is inconclusive.
    """
    gem_path = os.path.join(debug_dir, "i915_gem_objects")
    gem_text = _read_text(gem_path)
    if gem_text is not None:
        for line in gem_text.splitlines():
            if line.strip().startswith("local0:"):
                return True
        return False

    lmem_sysfs = os.path.join(card_dir, "lmem_total_bytes")
    lmem_text = _read_text(lmem_sysfs)
    if lmem_text is not None:
        try:
            return int(lmem_text) > 0
        except ValueError:
            return None

    return None


def _normalize_card_index(card_index: str) -> str:
    raw = card_index.strip()
    if raw.startswith("card"):
        raw = raw[4:]
    if not raw.isdigit():
        raise ValueError(f"Invalid card index '{card_index}'; expected integer index or 'card<N>'")
    return raw


def discover_intel_gpus(
    paths: ExporterPaths = DEFAULT_PATHS,
    card_index: Optional[str] = None,
    include_integrated: bool = False,
) -> List[GpuDevice]:
    """Discover Intel i915 GPUs from sysfs and pair them with hwmon and debugfs roots.

    When both an integrated Intel GPU and a discrete Intel Arc GPU exist on the same host,
    discrete cards (exposing ``local0`` TTM memory) are preferred automatically unless
    ``include_integrated=True`` or a specific ``card_index`` is requested.
    """
    drm_glob = os.path.join(paths.sysfs_root, "class", "drm", "card[0-9]*")
    target_idx = _normalize_card_index(card_index) if card_index is not None else None

    discovered: List[GpuDevice] = []
    for card_path in sorted(glob.glob(drm_glob)):
        base = os.path.basename(card_path)
        match = _CARD_RE.match(base)
        if not match:
            continue
        idx = match.group(1)
        if target_idx is not None and idx != target_idx:
            continue

        vendor = _read_text(os.path.join(card_path, "device", "vendor"))
        if not vendor or vendor.lower() != INTEL_PCI_VENDOR_ID:
            continue

        gt_dir = os.path.join(card_path, "gt", "gt0")
        legacy_freq = os.path.join(card_path, "gt_act_freq_mhz")
        if not (os.path.isdir(gt_dir) or os.path.isfile(legacy_freq)):
            continue

        hwmon_dir = _resolve_hwmon_dir(card_path)
        debug_dir = os.path.join(paths.debugfs_root, "dri", idx)
        pci_slot = _resolve_pci_slot(card_path)
        pci_device_id = _read_text(os.path.join(card_path, "device", "device"))
        if pci_device_id:
            pci_device_id = pci_device_id.lower()
        has_local_mem = _detect_local_memory(card_path, debug_dir)

        discovered.append(
            GpuDevice(
                gpu_index=idx,
                card_name=base,
                card_dir=card_path,
                hwmon_dir=hwmon_dir,
                debug_dir=debug_dir,
                pci_slot=pci_slot,
                pci_device_id=pci_device_id,
                has_local_memory=has_local_mem,
            )
        )

    discovered.sort(key=lambda dev: int(dev.gpu_index))

    if not discovered:
        if target_idx is not None:
            raise RuntimeError(
                f"Intel i915 GPU card{target_idx} was not found under {paths.sysfs_root}/class/drm"
            )
        raise RuntimeError(f"No Intel i915 GPU found under {paths.sysfs_root}/class/drm")

    if target_idx is not None or include_integrated:
        return discovered

    discrete = [dev for dev in discovered if dev.has_local_memory is True]
    if discrete:
        return discrete

    # If debugfs was unreadable (has_local_memory is None), fall back to all Intel cards
    # so sysfs-only deployments continue reporting power, thermals, clocks, and RC6.
    unknown = [dev for dev in discovered if dev.has_local_memory is None]
    if unknown:
        return unknown

    return discovered
