# Security Policy

## Supported Versions

Quorix is currently in pre-release active development on the `main` branch. Security fixes are applied directly to `main`.

| Branch / Version | Supported |
| --- | --- |
| `main` (pre-release) | Yes |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, pull requests, or discussions.**

Instead, please report them privately using **GitHub Private Vulnerability Reporting** (under the repository's **Security → Advisories → Report a vulnerability** page) or by emailing **emresimsek2013@gmail.com** so the maintainers can triage, verify, and coordinate remediation privately.

When submitting a report, please include:
- A clear description of the vulnerability and its potential impact.
- Minimal reproduction steps or affected endpoints/modules.
- Any relevant configuration flags (with secrets and credentials redacted).

We aim to acknowledge new reports promptly and keep you updated as a fix is prepared.

---

## Security Architecture Highlights

- **Memory Safety:** `#![deny(unsafe_code)]` is enforced across the workspace by default, with audited exceptions restricted to low-level storage, SIMD, and JIT modules.
- **Fail-Closed Access Control:** Segment reader APIs require `&SecurityContext` so document-level (DLS), field-level (FLS), and masking rules are enforced at the storage boundary.
- **Hardened Parsers & Outbound Controls:** YAML decoding applies strict nesting, alias-expansion, and output-size caps to defeat billion-laughs DoS attacks; remote `_reindex` requires explicit `host:port` entries in `reindex.remote.whitelist` and redacts credentials in diagnostics.
- **Supply Chain Hygiene:** Dependencies are continuously checked against RustSec advisories and permissive license rules via [`deny.toml`](deny.toml).
