# Contributing to intel-arc-ttm-exporter

Contributions that improve Linux DRM `i915` kernel parser compatibility, multi-GPU discovery, Prometheus alert rules, or Grafana visualizations are welcome.

## Development Setup

```bash
git clone https://github.com/mc493/intel-arc-ttm-exporter.git
cd intel-arc-ttm-exporter
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Verification Before Opening a Pull Request

Every pull request must pass hermetic tests and static linting with zero errors (no physical GPU hardware is required):

```bash
pytest
python3 -m unittest discover -s tests -v
ruff check src tests
```

## Pull Request Guidelines

- Follow **Conventional Commits** (`feat(parser): ...`, `fix(discovery): ...`, `test(fdinfo): ...`, `docs(readme): ...`).
- Preserve **zero third-party runtime dependencies** (Python standard library only) so the daemon deploys cleanly onto minimal Linux hosts and containers.
- Every kernel parsing fix or new metric must include a hermetic synthetic `sysfs`/`debugfs`/`procfs` regression test in `tests/`.
