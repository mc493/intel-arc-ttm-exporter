"""Monotonic counter integration, Prometheus 0.0.4 rendering, and atomic textfile output."""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .discovery import DEFAULT_PATHS, ExporterPaths, GpuDevice, discover_intel_gpus
from .parsers import (
    DEFAULT_CLIENT_RULES,
    ClientRule,
    parse_client_vram_bytes,
    parse_engine_runtimes_ms,
    parse_gem_objects,
    sanitize_label_value,
)


def _read_int(path: str, default: int = 0) -> int:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            return int(handle.read().strip())
    except (OSError, ValueError):
        return default


def _read_optional_int(path: str) -> Optional[int]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            return int(handle.read().strip())
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class ArcTelemetrySample:
    """Single rolling-delta telemetry snapshot for one Intel Arc GPU."""

    gpu_index: str
    card_name: str
    pci_slot: Optional[str]
    pci_device_id: Optional[str]
    temperature_celsius: float
    effective_frequency_mhz: int
    requested_frequency_mhz: int
    fan_speed_rpm: int
    power_watts: float
    energy_joules_total: float
    utilization_percent: float
    render_3d_busy_percent: float
    compute_busy_percent: float
    dma_copy_busy_percent: float
    media_busy_percent: float
    rc6_sleep_percent: float
    gt_awake_percent: float
    vram_total_bytes: int
    vram_used_bytes: int
    vram_free_bytes: int
    vram_utilization_percent: float
    bar_total_bytes: int
    bar_used_bytes: int
    bar_utilization_percent: float
    dma_staging_bytes: int
    client_vram_bytes: Dict[str, int]
    throttled: Optional[int]
    debugfs_available: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialize the telemetry sample to a JSON-compatible dictionary."""
        return asdict(self)


def _aggregate_engine_busy(
    engines_ms: Dict[str, int],
    prev_engines_ms: Dict[str, int],
    dt_ms: float,
) -> Tuple[float, float, float, float, float]:
    """Compute per-class busy percentages across all dynamically discovered i915 streamers."""
    per_engine: Dict[str, float] = {}
    for name, val_ms in engines_ms.items():
        prev_val = prev_engines_ms.get(name, val_ms)
        delta_ms = max(0, val_ms - prev_val)
        per_engine[name] = min(100.0, max(0.0, (delta_ms / dt_ms) * 100.0))

    def _class_avg(prefix: str) -> float:
        vals = [v for k, v in per_engine.items() if k.startswith(prefix)]
        if not vals:
            return 0.0
        return min(100.0, sum(vals) / len(vals))

    render_pct = _class_avg("rcs")
    compute_pct = _class_avg("ccs")
    copy_pct = _class_avg("bcs")
    media_vals = [v for k, v in per_engine.items() if k.startswith(("vcs", "vecs"))]
    media_pct = min(100.0, sum(media_vals))
    overall_pct = min(100.0, max(render_pct + compute_pct, media_pct, copy_pct))
    return render_pct, compute_pct, copy_pct, media_pct, overall_pct


class SingleGpuCollector:
    """Stateful rolling-delta collector for a single Intel i915 GPU."""

    def __init__(
        self,
        device: GpuDevice,
        paths: ExporterPaths = DEFAULT_PATHS,
        client_rules: Sequence[ClientRule] = DEFAULT_CLIENT_RULES,
        client_mode: str = "bucket",
        emit_zero_buckets: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.device = device
        self.paths = paths
        self.client_rules = tuple(client_rules)
        self.client_mode = client_mode
        self.emit_zero_buckets = emit_zero_buckets
        self._clock = clock

        self.prev_ts: Optional[float] = None
        self.prev_energy_uj: Optional[int] = None
        self.prev_rc6_ms: Optional[int] = None
        self.prev_engines_ms: Dict[str, int] = {}

    def _read_energy_uj(self) -> Optional[int]:
        if not self.device.hwmon_dir:
            return None
        return _read_optional_int(os.path.join(self.device.hwmon_dir, "energy1_input"))

    def _read_instant_power_watts(self) -> float:
        if not self.device.hwmon_dir:
            return 0.0
        for filename in ("power1_average", "power1_input"):
            uw = _read_optional_int(os.path.join(self.device.hwmon_dir, filename))
            if uw is not None:
                return max(0.0, uw / 1_000_000.0)
        return 0.0

    def _read_rc6_ms(self) -> Optional[int]:
        return _read_optional_int(
            os.path.join(self.device.card_dir, "gt", "gt0", "rc6_residency_ms")
        )

    def _read_latched_freq_mhz(self) -> int:
        val = _read_optional_int(os.path.join(self.device.card_dir, "gt_act_freq_mhz"))
        if val is not None:
            return val
        return _read_int(os.path.join(self.device.card_dir, "gt", "gt0", "rps_act_freq_mhz"), 0)

    def _snapshot_counters(self) -> Tuple[float, Optional[int], Optional[int], Dict[str, int]]:
        ts = self._clock()
        energy_uj = self._read_energy_uj()
        rc6_ms = self._read_rc6_ms()
        engines_ms = parse_engine_runtimes_ms(self.device.debug_dir)
        return ts, energy_uj, rc6_ms, engines_ms

    def prime(self) -> None:
        """Capture baseline monotonic counters prior to the first rolling delta."""
        (
            self.prev_ts,
            self.prev_energy_uj,
            self.prev_rc6_ms,
            self.prev_engines_ms,
        ) = self._snapshot_counters()

    def sample(self) -> ArcTelemetrySample:
        """Integrate counters since the previous sample and return a full telemetry snapshot."""
        if self.prev_ts is None:
            self.prime()

        ts, energy_uj, rc6_ms, engines_ms = self._snapshot_counters()
        dt = max(ts - (self.prev_ts if self.prev_ts is not None else ts), 1e-3)
        dt_ms = dt * 1000.0

        # 1. Board Power (monotonic microjoule integration with hwmon power fallback)
        if energy_uj is not None and self.prev_energy_uj is not None:
            delta_uj = energy_uj - self.prev_energy_uj
            if delta_uj < 0:
                delta_uj = 0
            power_watts = (delta_uj / dt) / 1_000_000.0
            energy_joules = energy_uj / 1_000_000.0
        else:
            power_watts = self._read_instant_power_watts()
            energy_joules = (energy_uj / 1_000_000.0) if energy_uj is not None else 0.0

        # 2. RC6 Deep Power-Gate Residency & Silicon Awake %
        if rc6_ms is not None and self.prev_rc6_ms is not None:
            delta_rc6 = max(0, rc6_ms - self.prev_rc6_ms)
            rc6_sleep_pct = min(100.0, max(0.0, (delta_rc6 / dt_ms) * 100.0))
            gt_awake_pct = 100.0 - rc6_sleep_pct
        else:
            rc6_sleep_pct = 0.0
            gt_awake_pct = 100.0

        # 3. Hardware Command Streamer Busy %
        render_pct, compute_pct, copy_pct, media_pct, overall_pct = _aggregate_engine_busy(
            engines_ms, self.prev_engines_ms, dt_ms
        )

        # Advance monotonic baseline
        self.prev_ts = ts
        self.prev_energy_uj = energy_uj
        self.prev_rc6_ms = rc6_ms
        self.prev_engines_ms = engines_ms

        # 4. Instantaneous Thermal, Fan, Clock, and Throttle Telemetry
        temp_c = (
            _read_int(os.path.join(self.device.hwmon_dir, "temp1_input"), 0) / 1000.0
            if self.device.hwmon_dir
            else 0.0
        )
        fan_rpm = (
            _read_int(os.path.join(self.device.hwmon_dir, "fan1_input"), 0)
            if self.device.hwmon_dir
            else 0
        )
        latched_freq_mhz = self._read_latched_freq_mhz()
        effective_freq_mhz = int(round(latched_freq_mhz * (gt_awake_pct / 100.0)))
        throttled = _read_optional_int(
            os.path.join(self.device.card_dir, "gt", "gt0", "throttle_reason_status")
        )

        # 5. Kernel TTM GDDR6 (local0), PCIe BAR2 Aperture, and Per-Client VRAM
        gem = parse_gem_objects(self.device.debug_dir)
        vram_util_pct = (
            (gem.vram_used_bytes / gem.vram_total_bytes) * 100.0
            if gem.vram_total_bytes > 0
            else 0.0
        )
        bar_util_pct = (
            (gem.bar_used_bytes / gem.bar_total_bytes) * 100.0
            if gem.bar_total_bytes > 0
            else 0.0
        )

        clients = parse_client_vram_bytes(
            debug_dir=self.device.debug_dir,
            procfs_root=self.paths.procfs_root,
            pci_slot=self.device.pci_slot,
            rules=self.client_rules,
            mode=self.client_mode,
            emit_zero_buckets=self.emit_zero_buckets,
        )

        return ArcTelemetrySample(
            gpu_index=self.device.gpu_index,
            card_name=self.device.card_name,
            pci_slot=self.device.pci_slot,
            pci_device_id=self.device.pci_device_id,
            temperature_celsius=temp_c,
            effective_frequency_mhz=effective_freq_mhz,
            requested_frequency_mhz=latched_freq_mhz,
            fan_speed_rpm=fan_rpm,
            power_watts=power_watts,
            energy_joules_total=energy_joules,
            utilization_percent=overall_pct,
            render_3d_busy_percent=render_pct,
            compute_busy_percent=compute_pct,
            dma_copy_busy_percent=copy_pct,
            media_busy_percent=media_pct,
            rc6_sleep_percent=rc6_sleep_pct,
            gt_awake_percent=gt_awake_pct,
            vram_total_bytes=gem.vram_total_bytes,
            vram_used_bytes=gem.vram_used_bytes,
            vram_free_bytes=gem.vram_free_bytes,
            vram_utilization_percent=vram_util_pct,
            bar_total_bytes=gem.bar_total_bytes,
            bar_used_bytes=gem.bar_used_bytes,
            bar_utilization_percent=bar_util_pct,
            dma_staging_bytes=gem.dma_staging_bytes,
            client_vram_bytes=clients,
            throttled=throttled,
            debugfs_available=gem.debugfs_available,
        )


class ArcTelemetryCollector:
    """Multi-GPU collector orchestrating all discovered Intel Arc devices."""

    def __init__(
        self,
        paths: ExporterPaths = DEFAULT_PATHS,
        card_index: Optional[str] = None,
        include_integrated: bool = False,
        client_rules: Sequence[ClientRule] = DEFAULT_CLIENT_RULES,
        client_mode: str = "bucket",
        emit_zero_buckets: bool = False,
        clock: Callable[[], float] = time.monotonic,
        devices: Optional[Sequence[GpuDevice]] = None,
    ) -> None:
        self.paths = paths
        resolved_devices = (
            list(devices)
            if devices is not None
            else discover_intel_gpus(
                paths=paths,
                card_index=card_index,
                include_integrated=include_integrated,
            )
        )
        self.devices: List[GpuDevice] = resolved_devices
        self.collectors: List[SingleGpuCollector] = [
            SingleGpuCollector(
                device=dev,
                paths=paths,
                client_rules=client_rules,
                client_mode=client_mode,
                emit_zero_buckets=emit_zero_buckets,
                clock=clock,
            )
            for dev in self.devices
        ]

    def prime(self) -> None:
        """Prime monotonic baselines across all discovered GPUs."""
        for col in self.collectors:
            col.prime()

    def sample_all(self) -> List[ArcTelemetrySample]:
        """Collect fresh rolling-delta telemetry snapshots across all GPUs."""
        return [col.sample() for col in self.collectors]

    def sample_prometheus(self) -> str:
        """Collect fresh telemetry and format as Prometheus text exposition 0.0.4."""
        return render_prometheus(self.sample_all())


def _emit_family(
    lines: List[str],
    name: str,
    help_text: str,
    metric_type: str,
    series: Sequence[str],
) -> None:
    if not series:
        return
    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} {metric_type}")
    lines.extend(series)


def render_prometheus(samples: Sequence[ArcTelemetrySample]) -> str:
    """Render one or more GPU samples in valid Prometheus text exposition 0.0.4 format."""
    lines: List[str] = []

    def _gpu_label(sample: ArcTelemetrySample) -> str:
        return sanitize_label_value(sample.gpu_index)

    _emit_family(
        lines,
        "intel_gpu_temperature",
        "GPU die temperature in degrees Celsius",
        "gauge",
        [f'intel_gpu_temperature{{gpu="{_gpu_label(s)}"}} {s.temperature_celsius:.1f}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_frequency_mhz",
        "RC6-adjusted effective GPU clock frequency in MHz",
        "gauge",
        [f'intel_gpu_frequency_mhz{{gpu="{_gpu_label(s)}"}} {s.effective_frequency_mhz}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_requested_frequency_mhz",
        "GuC SLPC latched P-state clock frequency in MHz",
        "gauge",
        [f'intel_gpu_requested_frequency_mhz{{gpu="{_gpu_label(s)}"}} {s.requested_frequency_mhz}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_fan_speed_rpm",
        "GPU cooling fan speed in RPM",
        "gauge",
        [f'intel_gpu_fan_speed_rpm{{gpu="{_gpu_label(s)}"}} {s.fan_speed_rpm}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_power_watts",
        "Continuous rolling average GPU board power in Watts",
        "gauge",
        [f'intel_gpu_power_watts{{gpu="{_gpu_label(s)}"}} {s.power_watts:.2f}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_energy_joules_total",
        "Monotonic GPU energy counter in Joules",
        "counter",
        [f'intel_gpu_energy_joules_total{{gpu="{_gpu_label(s)}"}} {s.energy_joules_total:.3f}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_utilization_percent",
        "Overall GPU compute and render engine busy percentage",
        "gauge",
        [f'intel_gpu_utilization_percent{{gpu="{_gpu_label(s)}"}} {s.utilization_percent:.2f}' for s in samples],
    )

    engine_series: List[str] = []
    for s in samples:
        g = _gpu_label(s)
        engine_series.extend(
            [
                f'intel_gpu_engine_busy_percent{{gpu="{g}",engine="render_3d"}} {s.render_3d_busy_percent:.2f}',
                f'intel_gpu_engine_busy_percent{{gpu="{g}",engine="compute"}} {s.compute_busy_percent:.2f}',
                f'intel_gpu_engine_busy_percent{{gpu="{g}",engine="dma_copy"}} {s.dma_copy_busy_percent:.2f}',
                f'intel_gpu_engine_busy_percent{{gpu="{g}",engine="media"}} {s.media_busy_percent:.2f}',
            ]
        )
    _emit_family(
        lines,
        "intel_gpu_engine_busy_percent",
        "Per-engine hardware command streamer busy percentage",
        "gauge",
        engine_series,
    )

    _emit_family(
        lines,
        "intel_gpu_rc6_sleep_percent",
        "Hardware RC6 deep power-gate residency percentage",
        "gauge",
        [f'intel_gpu_rc6_sleep_percent{{gpu="{_gpu_label(s)}"}} {s.rc6_sleep_percent:.2f}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_gt_awake_percent",
        "Active silicon awake percentage (100 - RC6)",
        "gauge",
        [f'intel_gpu_gt_awake_percent{{gpu="{_gpu_label(s)}"}} {s.gt_awake_percent:.2f}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_vram_total_bytes",
        "Total DEVICE_LOCAL GDDR6 memory (local0) in bytes",
        "gauge",
        [f'intel_gpu_vram_total_bytes{{gpu="{_gpu_label(s)}"}} {s.vram_total_bytes}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_vram_used_bytes",
        "Active DEVICE_LOCAL GDDR6 memory (local0) used in bytes",
        "gauge",
        [f'intel_gpu_vram_used_bytes{{gpu="{_gpu_label(s)}"}} {s.vram_used_bytes}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_vram_free_bytes",
        "Free DEVICE_LOCAL GDDR6 memory (local0) in bytes",
        "gauge",
        [f'intel_gpu_vram_free_bytes{{gpu="{_gpu_label(s)}"}} {s.vram_free_bytes}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_vram_utilization_percent",
        "Percentage of local0 discrete VRAM currently allocated",
        "gauge",
        [
            f'intel_gpu_vram_utilization_percent{{gpu="{_gpu_label(s)}"}} {s.vram_utilization_percent:.2f}'
            for s in samples
        ],
    )
    _emit_family(
        lines,
        "intel_gpu_bar_total_bytes",
        "Total PCIe BAR2 CPU-visible aperture size in bytes",
        "gauge",
        [f'intel_gpu_bar_total_bytes{{gpu="{_gpu_label(s)}"}} {s.bar_total_bytes}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_bar_used_bytes",
        "Used PCIe BAR2 CPU-visible aperture in bytes",
        "gauge",
        [f'intel_gpu_bar_used_bytes{{gpu="{_gpu_label(s)}"}} {s.bar_used_bytes}' for s in samples],
    )
    _emit_family(
        lines,
        "intel_gpu_bar_utilization_percent",
        "Percentage of PCIe BAR2 CPU-visible aperture used",
        "gauge",
        [
            f'intel_gpu_bar_utilization_percent{{gpu="{_gpu_label(s)}"}} {s.bar_utilization_percent:.2f}'
            for s in samples
        ],
    )
    _emit_family(
        lines,
        "intel_gpu_dma_staging_bytes",
        "Host TTM system0 shrinkable DMA staging pool in bytes",
        "gauge",
        [f'intel_gpu_dma_staging_bytes{{gpu="{_gpu_label(s)}"}} {s.dma_staging_bytes}' for s in samples],
    )

    client_series: List[str] = []
    for s in samples:
        g = _gpu_label(s)
        for client_name, vram_bytes in sorted(s.client_vram_bytes.items()):
            escaped_client = sanitize_label_value(client_name)
            client_series.append(
                f'intel_gpu_client_vram_bytes{{gpu="{g}",client="{escaped_client}"}} {vram_bytes}'
            )
    _emit_family(
        lines,
        "intel_gpu_client_vram_bytes",
        "Per-workload resident local0 VRAM in bytes",
        "gauge",
        client_series,
    )

    throttle_series = [
        f'intel_gpu_throttled{{gpu="{_gpu_label(s)}"}} {1 if s.throttled else 0}'
        for s in samples
        if s.throttled is not None
    ]
    _emit_family(
        lines,
        "intel_gpu_throttled",
        "Hardware GT throttle status bit (1 when power or thermal throttling is active)",
        "gauge",
        throttle_series,
    )

    _emit_family(
        lines,
        "intel_gpu_debugfs_available",
        "Whether i915 debugfs telemetry was readable during this scrape (1=yes, 0=no)",
        "gauge",
        [
            f'intel_gpu_debugfs_available{{gpu="{_gpu_label(s)}"}} {1 if s.debugfs_available else 0}'
            for s in samples
        ],
    )

    lines.append("")
    return "\n".join(lines)


def write_textfile_atomic(target_path: str, payload: str) -> None:
    """Atomically write Prometheus textfile metrics without exposing partial files."""
    abs_target = os.path.abspath(target_path)
    parent = os.path.dirname(abs_target)
    os.makedirs(parent, exist_ok=True)
    base = os.path.basename(abs_target)

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{base}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, abs_target)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
