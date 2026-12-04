"""Parsers for Linux i915 debugfs (TTM GEM objects, engine runtimes, clients) and procfs fdinfo."""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

_SIZE_TOKEN_RE = re.compile(r"^(0x[0-9a-fA-F]+|\d+)\s*([a-zA-Z]*)$")
_ENGINE_NAME_RE = re.compile(r"^(rcs|ccs|bcs|vcs|vecs)\d+$")
_RUNTIME_MS_RE = re.compile(r"Runtime:\s*(\d+)\s*ms")
_SHRINKABLE_RE = re.compile(r"shrinkable.*?,\s*(\d+\s*(?:[a-zA-Z]+)?|0x[0-9a-fA-F]+)\s*(?:bytes)?", re.IGNORECASE)
_TOTAL_RE = re.compile(r"total:\s*(\d+\s*[a-zA-Z]*|0x[0-9a-fA-F]+)")
_FREE_RE = re.compile(r"free:\s*(\d+\s*[a-zA-Z]*|0x[0-9a-fA-F]+)")
_SAFE_BUCKET_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

_UNIT_MULTIPLIERS: Dict[str, int] = {
    "": 1,
    "b": 1,
    "byte": 1,
    "bytes": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}


@dataclass(frozen=True)
class GemObjectsStats:
    """Structured kernel TTM memory telemetry parsed from i915_gem_objects."""

    vram_total_bytes: int = 0
    vram_used_bytes: int = 0
    vram_free_bytes: int = 0
    bar_total_bytes: int = 0
    bar_avail_bytes: int = 0
    bar_used_bytes: int = 0
    dma_staging_bytes: int = 0
    debugfs_available: bool = False


@dataclass(frozen=True)
class ClientRule:
    """Regex classifier mapping a process command line to a Prometheus client label."""

    name: str
    pattern: re.Pattern[str]


DEFAULT_CLIENT_RULES: Tuple[ClientRule, ...] = (
    ClientRule("ollama", re.compile(r"\bollama\b", re.IGNORECASE)),
    ClientRule("llama_cpp", re.compile(r"llama[-_](?:server|cli|bench|run)|llama\.cpp", re.IGNORECASE)),
    ClientRule("vllm", re.compile(r"\bvllm\b", re.IGNORECASE)),
    ClientRule("comfyui", re.compile(r"comfyui", re.IGNORECASE)),
    ClientRule("openvino", re.compile(r"openvino", re.IGNORECASE)),
    ClientRule(
        "media",
        re.compile(r"\b(?:ffmpeg|jellyfin|plex|frigate|handbrake|transcoder)\b", re.IGNORECASE),
    ),
)


def parse_client_rule(spec: str) -> ClientRule:
    """Parse a CLI ``NAME=REGEX`` client classification rule."""
    if "=" not in spec:
        raise ValueError(f"Invalid client rule '{spec}'; expected format NAME=REGEX")
    name, expr = spec.split("=", 1)
    name = name.strip()
    expr = expr.strip()
    if not _SAFE_BUCKET_RE.match(name):
        raise ValueError(
            f"Invalid client bucket name '{name}'; must match {_SAFE_BUCKET_RE.pattern}"
        )
    if not expr:
        raise ValueError(f"Empty regex in client rule '{spec}'")
    return ClientRule(name=name, pattern=re.compile(expr, re.IGNORECASE))


def sanitize_label_value(raw: str) -> str:
    """Escape a value for safe inclusion inside double-quoted Prometheus labels."""
    return raw.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _sanitize_process_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", raw.strip()).strip("_")
    return cleaned[:48] if cleaned else "other"


def parse_size_bytes(raw: str) -> int:
    """Parse an integer or kernel unit-suffixed byte string (e.g. ``256MiB``, ``2639996 KiB``)."""
    cleaned = raw.strip()
    if not cleaned:
        return 0
    match = _SIZE_TOKEN_RE.match(cleaned)
    if not match:
        return 0
    num_str, unit = match.groups()
    value = int(num_str, 16) if num_str.lower().startswith("0x") else int(num_str)
    mult = _UNIT_MULTIPLIERS.get(unit.lower(), 1)
    return max(0, value * mult)


def parse_gem_objects(debug_dir: str) -> GemObjectsStats:
    """Parse ``i915_gem_objects`` for local0 GDDR6, PCIe BAR2 aperture, and system0 DMA staging."""
    path = os.path.join(debug_dir, "i915_gem_objects")
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            txt = handle.read()
    except OSError:
        return GemObjectsStats(debugfs_available=False)

    dma_staging = 0
    m_shrink = _SHRINKABLE_RE.search(txt)
    if m_shrink:
        dma_staging = parse_size_bytes(m_shrink.group(1))

    vram_total = 0
    vram_used = 0
    vram_free = 0
    bar_total = 0
    bar_avail = 0
    local0_pages = 0

    in_local0 = False
    for line in txt.splitlines():
        stripped = line.strip()
        if stripped.startswith("local0:"):
            in_local0 = True
            continue
        if not in_local0:
            continue

        if stripped.startswith(("reserved:", "stolen", "system-ttm:")):
            break

        if stripped.startswith("size:"):
            local0_pages = parse_size_bytes(stripped.split(":", 1)[1])
        elif stripped.startswith("usage:"):
            vram_used = parse_size_bytes(stripped.split(":", 1)[1])
        elif stripped.startswith("visible_avail:"):
            bar_avail = parse_size_bytes(stripped.split(":", 1)[1])
        elif stripped.startswith("visible_size:"):
            bar_total = parse_size_bytes(stripped.split(":", 1)[1])
        elif "total:" in stripped and "free:" in stripped:
            m_tot = _TOTAL_RE.search(stripped)
            m_free = _FREE_RE.search(stripped)
            if m_tot:
                vram_total = parse_size_bytes(m_tot.group(1))
            if m_free:
                vram_free = parse_size_bytes(m_free.group(1))

    if vram_total == 0 and local0_pages > 0:
        vram_total = local0_pages * 4096

    if vram_free == 0 and vram_total > vram_used:
        vram_free = vram_total - vram_used

    bar_used = max(0, bar_total - bar_avail) if bar_total > 0 else 0

    return GemObjectsStats(
        vram_total_bytes=vram_total,
        vram_used_bytes=vram_used,
        vram_free_bytes=vram_free,
        bar_total_bytes=bar_total,
        bar_avail_bytes=bar_avail,
        bar_used_bytes=bar_used,
        dma_staging_bytes=dma_staging,
        debugfs_available=True,
    )


def parse_engine_runtimes_ms(debug_dir: str) -> Dict[str, int]:
    """Read hardware-global monotonic engine ``Runtime`` counters (ms) from ``i915_engine_info``."""
    runtimes: Dict[str, int] = {}
    path = os.path.join(debug_dir, "i915_engine_info")
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            txt = handle.read()
    except OSError:
        return runtimes

    current_engine: Optional[str] = None
    for line in txt.splitlines():
        if line and not line[0].isspace():
            header = line.strip()
            current_engine = header if _ENGINE_NAME_RE.match(header) else None
            if current_engine is not None and current_engine not in runtimes:
                runtimes[current_engine] = 0
        elif current_engine and line.strip().startswith("Runtime:"):
            match = _RUNTIME_MS_RE.search(line)
            if match:
                runtimes[current_engine] = int(match.group(1))
            current_engine = None
    return runtimes


def _classify_process(
    tgid: str,
    procfs_root: str,
    rules: Sequence[ClientRule],
    mode: str,
) -> Optional[str]:
    proc_dir = os.path.join(procfs_root, tgid)
    if mode == "process":
        comm_path = os.path.join(proc_dir, "comm")
        try:
            with open(comm_path, "r", encoding="utf-8", errors="ignore") as handle:
                return _sanitize_process_name(handle.read())
        except OSError:
            pass

    cmdline_path = os.path.join(proc_dir, "cmdline")
    try:
        with open(cmdline_path, "rb") as handle:
            raw = handle.read()
    except OSError:
        return None

    cmdline = raw.replace(b"\x00", b" ").decode("utf-8", "ignore").strip()
    if mode == "process":
        first = cmdline.split(" ", 1)[0] if cmdline else ""
        return _sanitize_process_name(os.path.basename(first))

    for rule in rules:
        if rule.pattern.search(cmdline):
            return rule.name
    return "other"


def parse_client_vram_bytes(
    debug_dir: str,
    procfs_root: str = "/proc",
    pci_slot: Optional[str] = None,
    rules: Sequence[ClientRule] = DEFAULT_CLIENT_RULES,
    mode: str = "bucket",
    emit_zero_buckets: bool = False,
) -> Dict[str, int]:
    """Attribute resident ``local0`` GDDR6 VRAM to workloads via ``clients`` and ``/proc/<tgid>/fdinfo``.

    Deduplicates DRM file descriptors by ``(drm-pdev, drm-client-id)`` and restricts
    attribution to the matching ``pci_slot`` on multi-GPU hosts.
    """
    buckets: Dict[str, int] = {}
    if mode == "bucket" and emit_zero_buckets:
        for rule in rules:
            buckets[rule.name] = 0
        buckets.setdefault("other", 0)

    clients_path = os.path.join(debug_dir, "clients")
    tgids = set()
    try:
        with open(clients_path, "r", encoding="utf-8", errors="ignore") as handle:
            lines = handle.read().splitlines()
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                tgids.add(parts[1])
    except OSError:
        if not buckets:
            buckets["other"] = 0
        return buckets

    expected_pdev = pci_slot.lower() if pci_slot else None
    seen_clients = set()

    for tgid in sorted(tgids, key=int):
        label = _classify_process(tgid, procfs_root, rules, mode)
        if label is None:
            continue

        fdinfo_glob = os.path.join(procfs_root, tgid, "fdinfo", "*")
        for fdinfo_path in sorted(glob.glob(fdinfo_glob)):
            try:
                with open(fdinfo_path, "r", encoding="utf-8", errors="ignore") as handle:
                    txt = handle.read()
            except OSError:
                continue

            is_i915 = False
            client_id: Optional[str] = None
            fd_pdev: Optional[str] = None
            res_bytes = 0

            for line in txt.splitlines():
                if line.startswith("drm-driver:"):
                    if line.split(":", 1)[1].strip() == "i915":
                        is_i915 = True
                elif line.startswith("drm-client-id:"):
                    client_id = line.split(":", 1)[1].strip()
                elif line.startswith("drm-pdev:"):
                    fd_pdev = line.split(":", 1)[1].strip().lower()
                elif line.startswith("drm-resident-local0:"):
                    res_bytes = parse_size_bytes(line.split(":", 1)[1])

            if not is_i915 or not client_id or res_bytes <= 0:
                continue
            if expected_pdev and fd_pdev and fd_pdev != expected_pdev:
                continue

            dedup_key = (fd_pdev or expected_pdev or "", client_id)
            if dedup_key in seen_clients:
                continue
            seen_clients.add(dedup_key)
            buckets[label] = buckets.get(label, 0) + res_bytes

    if not buckets:
        buckets["other"] = 0
    return buckets
