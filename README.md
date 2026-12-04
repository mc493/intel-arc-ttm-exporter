# intel-arc-ttm-exporter

### Zero-Dependency Linux Prometheus Exporter for Intel Arc (`i915`) Discrete GPUs: Kernel TTM `local0` VRAM, PCIe Small-BAR / ReBAR Aperture Residency, Per-Engine Busy %, RC6-Adjusted Clocks, Continuous Power, and Per-Client `fdinfo` Attribution

[![CI](https://github.com/mc493/intel-arc-ttm-exporter/actions/workflows/ci.yml/badge.svg)](https://github.com/mc493/intel-arc-ttm-exporter/actions)
[![Release](https://img.shields.io/github/v/tag/mc493/intel-arc-ttm-exporter?color=blue&label=Release)](https://github.com/mc493/intel-arc-ttm-exporter/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Dependencies: Zero](https://img.shields.io/badge/Dependencies-Zero%20(Stdlib%20Only)-brightgreen.svg)](#architecture)
[![Prometheus 0.0.4](https://img.shields.io/badge/Prometheus-0.0.4%20Textfile%20%2B%20HTTP-orange.svg)](#metrics-reference)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

**`intel-arc-ttm-exporter`** exposes deep Linux DRM `i915` kernel TTM and hardware telemetry for discrete Intel Arc (Alchemist / DG2) GPUs using **only the Python 3.10+ standard library**.

Standard Linux GPU dashboards and `hwmon`-only scripts miss critical failure modes on discrete Intel Arc cards running local LLM inference (Ollama, `llama.cpp`, vLLM, OpenVINO) or media transcoding:

1. **Small-BAR vs. `local0` GDDR6 Blindness:** On hosts without BIOS Resizable BAR (256 MiB CPU-visible PCIe BAR2 aperture), `hwmon` reveals zero memory telemetry. Without reading `i915_gem_objects`, operators cannot distinguish full `DEVICE_LOCAL` (`local0`) VRAM exhaustion from 256 MiB BAR2 aperture exhaustion or `system0` DMA staging spill.
2. **Latched Idle Clock Illusion:** GuC SLPC leaves `gt_act_freq_mhz` latched at its last active P-state (e.g., 2400 MHz) while the GT die is 99.9% power-gated in RC6 sleep. Multiplying by `(1 - rc6_residency_ratio)` reveals the true effective silicon frequency.
3. **Aliased Cron Sampling:** One-shot `intel_gpu_top` polling misses bursty token-generation spikes and inflates CPU overhead. Integrating hardware monotonic counters (`energy1_input`, `rc6_residency_ms`, `i915_engine_info` `Runtime`) across every rolling interval captures **100% duty-cycle** energy and compute utilization with negligible overhead.
4. **No Per-Workload VRAM Breakdown:** Cross-referencing `debugfs` DRM `clients` against `/proc/<tgid>/fdinfo/*` (`drm-resident-local0`, deduplicated by `(drm-pdev, drm-client-id)`) attributes resident GDDR6 bytes to `ollama`, `llama_cpp`, `vllm`, `comfyui`, `openvino`, `media`, or custom regex rules.

---

## Architecture

```mermaid
flowchart TD
    A["Linux sysfs + hwmon"] --> D["SingleGpuCollector"]
    B["i915 debugfs TTM + Engines"] --> D
    C["procfs DRM fdinfo"] --> D
    D --> E["Monotonic Delta Engine"]
    E --> F["Prometheus 0.0.4 Renderer"]
    F --> G["Atomic Node Exporter Textfile"]
    F --> H["Stdlib HTTP /metrics Server"]
```

### Core Capabilities

- **Zero External Runtime Dependencies:** Pure Python 3.10+ standard library; no C extensions, no `prometheus_client`, and no external binaries.
- **Smart Multi-GPU Auto-Discovery:** Scans `/sys/class/drm/card[0-9]*` (`vendor == 0x8086`), automatically prefers discrete GPUs exposing TTM `local0` VRAM over co-resident integrated GPUs, resolves matching `hwmon` (`name == i915`) and PCI slots (`drm-pdev`), and supports `--card N` pinning or `--include-integrated`.
- **Dual Export Modes:**
  - **Node Exporter Textfile Collector (`--daemon --textfile ...`):** Zero open network sockets; writes via same-directory `NamedTemporaryFile` + `fsync` + `os.replace` so `node_exporter` never observes partial files.
  - **Built-In HTTP Server (`--listen 127.0.0.1:9835`):** Pure stdlib `ThreadingHTTPServer` serving `/metrics` and `/healthz` from a rolling background collector thread.
  - **One-Shot Diagnostic Mode (`--once`, optional `--json`):** Instant CLI inspection of TTM VRAM, BAR2 usage, clocks, power, and per-client allocations.
- **Container & Kubernetes Ready:** Override mount roots with `--sysfs-root`, `--debugfs-root`, and `--procfs-root` when running inside privileged or host-mounted DaemonSets.
- **Drop-In Ops Assets:** Includes a multi-GPU sanitized Grafana dashboard (`dashboards/intel-arc-ttm-grafana.json`), hardened `systemd` units (`deploy/`), and Prometheus alert rules (`deploy/prometheus-alerts.yml`).

---

## Quickstart

### Install

```bash
git clone https://github.com/mc493/intel-arc-ttm-exporter.git
cd intel-arc-ttm-exporter
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

### 1. One-Shot Live Check

```bash
# Prometheus 0.0.4 exposition output
sudo intel-arc-ttm-exporter --once

# Structured JSON output for scripting
sudo intel-arc-ttm-exporter --once --json
```

### 2. Node Exporter Textfile Mode (Recommended — Zero Open Ports)

```bash
sudo intel-arc-ttm-exporter \
  --daemon \
  --interval 5.0 \
  --textfile /var/lib/prometheus/node-exporter/intel_gpu.prom
```

Ensure `node_exporter` is launched with `--collector.textfile.directory=/var/lib/prometheus/node-exporter`. A hardened unit template is provided at [deploy/intel-arc-ttm-exporter.service](deploy/intel-arc-ttm-exporter.service).

### 3. Standalone HTTP `/metrics` Mode

```bash
sudo intel-arc-ttm-exporter --listen 127.0.0.1:9835 --interval 5.0
```

Verify endpoints:

```bash
curl -s http://127.0.0.1:9835/healthz
curl -s http://127.0.0.1:9835/metrics | head -n 20
```

A hardened HTTP service template is provided at [deploy/intel-arc-ttm-exporter-http.service](deploy/intel-arc-ttm-exporter-http.service).

### 4. Custom Workload Attribution Rules

```bash
# Group per-client local0 VRAM using custom regex buckets
sudo intel-arc-ttm-exporter --once \
  --client-rule "llm=ollama|llama-server|vllm" \
  --client-rule "vision=openvino|frigate"

# Or attribute directly by Linux /proc/<pid>/comm process name
sudo intel-arc-ttm-exporter --once --client-mode process
```

---

## Diagnosing Small-BAR vs. Resizable BAR on Local LLM Hosts

On older motherboards or server chipsets that cap PCIe BAR2 to **256 MiB**, Vulkan backends (`llama.cpp` / Ollama `OLLAMA_VULKAN=1`) can exhaust `visible_avail` long before discrete GDDR6 (`local0`) is full, triggering allocation failures or silent host-RAM fallback.

Inspect two metrics side by side:
- `intel_gpu_vram_used_bytes` / `intel_gpu_vram_total_bytes` (`local0` `DEVICE_LOCAL` GDDR6)
- `intel_gpu_bar_used_bytes` / `intel_gpu_bar_total_bytes` (CPU-visible PCIe BAR2 aperture)

When `intel_gpu_bar_total_bytes == 268435456` (256 MiB) and BAR utilization spikes toward 100% during model loading on Vulkan backends, forcing DMA staging into `DEVICE_LOCAL` memory resolves BAR pressure:

```bash
OLLAMA_VULKAN=1
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
# Optional on Mesa ANV if FP16 subgroup accumulators produce NaN/garbled tokens:
GGML_VK_DISABLE_F16=1
```

Healthy Small-BAR DMA streaming shows multi-gigabyte `intel_gpu_vram_used_bytes` while `intel_gpu_bar_used_bytes` stays comfortably below 100 MiB.

---

## Metrics Reference

| Metric | Type | Labels | Kernel Source |
| :--- | :--- | :--- | :--- |
| `intel_gpu_temperature` | gauge | `gpu` | `hwmon*/temp1_input` (`/ 1000`) |
| `intel_gpu_frequency_mhz` | gauge | `gpu` | `gt_act_freq_mhz * (1 - rc6_ratio)` |
| `intel_gpu_requested_frequency_mhz` | gauge | `gpu` | `gt_act_freq_mhz` or `gt/gt0/rps_act_freq_mhz` |
| `intel_gpu_fan_speed_rpm` | gauge | `gpu` | `hwmon*/fan1_input` |
| `intel_gpu_power_watts` | gauge | `gpu` | Rolling `delta(energy1_input) / dt` (fallback `power1_average`) |
| `intel_gpu_energy_joules_total` | counter | `gpu` | `hwmon*/energy1_input` (`/ 1e6`) |
| `intel_gpu_utilization_percent` | gauge | `gpu` | `max(render_3d + compute, media, dma_copy)` |
| `intel_gpu_engine_busy_percent` | gauge | `gpu`, `engine` | `i915_engine_info` (`rcs*`, `ccs*`, `bcs*`, `vcs*`, `vecs*`) |
| `intel_gpu_rc6_sleep_percent` | gauge | `gpu` | Rolling `delta(gt/gt0/rc6_residency_ms) / dt_ms` |
| `intel_gpu_gt_awake_percent` | gauge | `gpu` | `100 - intel_gpu_rc6_sleep_percent` |
| `intel_gpu_vram_total_bytes` | gauge | `gpu` | `i915_gem_objects` `local0` `total` |
| `intel_gpu_vram_used_bytes` | gauge | `gpu` | `i915_gem_objects` `local0` `usage` |
| `intel_gpu_vram_free_bytes` | gauge | `gpu` | `i915_gem_objects` `local0` `free` |
| `intel_gpu_vram_utilization_percent` | gauge | `gpu` | `100 * vram_used / vram_total` |
| `intel_gpu_bar_total_bytes` | gauge | `gpu` | `i915_gem_objects` `visible_size` |
| `intel_gpu_bar_used_bytes` | gauge | `gpu` | `visible_size - visible_avail` |
| `intel_gpu_bar_utilization_percent` | gauge | `gpu` | `100 * bar_used / bar_total` |
| `intel_gpu_dma_staging_bytes` | gauge | `gpu` | `i915_gem_objects` `shrinkable` host DMA staging bytes |
| `intel_gpu_client_vram_bytes` | gauge | `gpu`, `client` | `debugfs` `clients` + `/proc/<tgid>/fdinfo/*` (`drm-resident-local0`) |
| `intel_gpu_throttled` | gauge | `gpu` | `gt/gt0/throttle_reason_status` (`0` or `1`) |
| `intel_gpu_debugfs_available` | gauge | `gpu` | `1` when `i915_gem_objects` was readable, `0` otherwise |

See [examples/sample_metrics.prom](examples/sample_metrics.prom) for a complete sample payload.

---

## Grafana Dashboard & Alerting

1. Import [dashboards/intel-arc-ttm-grafana.json](dashboards/intel-arc-ttm-grafana.json) in Grafana (**Dashboards -> New -> Import**).
2. Select the Prometheus datasource, target host (`$instance`), and GPU index (`$gpu`).
3. Load [deploy/prometheus-alerts.yml](deploy/prometheus-alerts.yml) into Prometheus to alert on Small-BAR saturation, `local0` VRAM pressure, die thermals, GT throttling, or lost `debugfs` permissions.

---

## Security & Privilege Model

- **Why elevated read access is required:** Linux `debugfs` (`/sys/kernel/debug/dri/<idx>/i915_*`) and cross-UID `/proc/<tgid>/fdinfo/*` files are restricted by the kernel to root or processes holding `CAP_DAC_READ_SEARCH` + `CAP_SYS_PTRACE`. When `debugfs` is unreadable, the exporter degrades gracefully (`intel_gpu_debugfs_available{gpu="0"} 0`) while continuing to report `sysfs`/`hwmon` thermals, clocks, power, and RC6 residency.
- **Symlink-safe atomic textfiles:** Textfile updates write to a randomized temporary file inside the target directory via `tempfile.NamedTemporaryFile`, call `os.fsync()`, enforce mode `0644`, and swap into place via `os.replace()`.
- **Loopback-by-default HTTP listener:** The optional HTTP server defaults to `127.0.0.1:9835` and exposes only read-only `/metrics` and `/healthz` routes.
- **Label sanitization:** All dynamic Prometheus label values are escaped against quote, backslash, and newline injection.

---

## Testing

All tests are hermetic and execute against synthetic `sysfs`, `debugfs`, and `procfs` trees — no physical GPU hardware is required:

```bash
pip install -e ".[dev]"
ruff check src tests
python3 -m unittest discover -s tests -v
pytest
```

---

## Kernel Compatibility Notes

- **Target driver:** Linux `i915` DRM driver (tested across Linux 6.1 through 7.0+ kernels on discrete Intel Arc Alchemist / DG2 cards).
- **Xe driver note:** Hosts booted with the newer `xe` kernel driver expose a different `debugfs` / `sysfs` layout (`tile0/gt0`, `xe` `fdinfo`) than `i915`; contributions adding an optional `xe` backend are welcome via [CONTRIBUTING.md](CONTRIBUTING.md).
