# Security Policy

## Supported Versions

The latest state is actively maintained on the `main` branch:

| Version / Branch | Supported |
| :--------------- | :-------- |
| `main`           | Yes       |
| Older tags       | No        |

## Reporting a Vulnerability

Because this exporter reads Linux kernel `sysfs`, `debugfs`, and `/proc/<pid>/fdinfo` interfaces (often under a dedicated service account or elevated read capabilities), security issues such as symlink traversal during atomic textfile writes, Prometheus label injection, or HTTP handler flaws are treated with high priority:

1. **Do NOT open a public GitHub issue.**
2. Submit a private report through **GitHub Private Vulnerability Reporting** (Security tab -> "Report a vulnerability").
3. Alternatively, email the maintainers directly at `nemospecialis@gmail.com`.

### Recommended Report Contents

- Clear description of the vulnerability and affected module (`discovery`, `parsers`, `collector`, `http_server`, or `cli`).
- Minimal reproduction using synthetic `sysfs`/`debugfs`/`procfs` fixtures.
- Suggested remediation or regression test if available.

### Response Policy

- Receipt of reports is acknowledged within **48 hours**.
- Confirmed vulnerabilities receive a regression test and patch prior to public disclosure.
- Reporters are credited in release notes unless anonymity is requested.
