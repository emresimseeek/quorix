# Contributing to Quorix

Thank you for your interest in contributing to Quorix. Every contribution — bug reports, tests, benchmarks, documentation, and code — is welcome.

---

## Finding and Claiming Work

Planned work is tracked in [issues](https://github.com/emresimseeek/quorix/issues). An issue with an assignee is taken;
[issues without one](https://github.com/emresimseeek/quorix/issues?q=is%3Aopen+no%3Aassignee) are free, and
[`good first issue`](https://github.com/emresimseeek/quorix/labels/good%20first%20issue) marks small, self-contained ones.

1. Comment `/claim` on a free issue. It is assigned to you automatically.
2. For larger issues, describe your approach in a comment before writing much code.
3. Open a pull request with `Closes #<issue>` in its description. A draft is fine.
4. Comment `/unclaim` if you cannot continue. A claim without news for 14 days may be given to someone else.

Found something that has no issue yet? Open one first, except for typos and other tiny fixes.

---

## Prerequisites

- **Rust `1.100.1` (Edition `2024`)**: automatically selected via [`rust-toolchain.toml`](rust-toolchain.toml) when using `rustup`.
- **Nightly toolchain**: required locally for Miri checks (`rustup toolchain install nightly-2026-12-07 --component miri,rust-src`).
- **Developer tools**: [`cargo-nextest`](https://nexte.st/) and [`cargo-deny`](https://embarkstudios.github.io/cargo-deny/).

---

## Engineering Invariants

Before submitting changes, review [`ARCHITECTURE.md`](ARCHITECTURE.md) for the workspace layout and engineering invariants. The core principles are:

- **Memory Safety:** `#![deny(unsafe_code)]` and `clippy::undocumented_unsafe_blocks = "deny"` apply workspace-wide. `#![allow(unsafe_code)]` is restricted to audited low-level modules and requires `// SAFETY:` comments plus Miri coverage.
- **Zero Hot-Path JSON DOM:** Do not allocate `sonic_rs::Value` or `serde_json::Value` on hot ingestion or query paths; use streaming `sonic-rs` SAX parsing or typed DTOs.
- **Fail-Closed Security:** Never expose raw unscoped segment readers. All data accessors must accept `&SecurityContext`.
- **Acyclic 19-Crate DAG:** Zero dependency cycles are allowed, and `quorix-agg -> quorix-query` remains strictly one-way (`cargo xtask check-dag`).
- **Permissive Licenses Only:** Dependencies must comply with [`deny.toml`](deny.toml) (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unlicense`, `BSL-1.0`, `Unicode-3.0`, `Zlib`). Copyleft and `MPL-2.0` crates are forbidden.

---

## Verification Checklist

Run all checks locally before opening a pull request:

```bash
cargo fmt --all -- --check
cargo xtask check-dag
cargo clippy --workspace --all-targets -- -D warnings
cargo nextest run --workspace
cargo deny check
MIRIFLAGS=-Zmiri-disable-isolation cargo +nightly-2026-12-07 miri nextest run -p quorix-common -p quorix-storage
cargo xtask ci   # runs check-dag, fmt, clippy, nextest, deny
```

---

## Questions & Discussions

For questions, design discussions, or help getting started, use [GitHub Discussions](https://github.com/emresimseeek/quorix/discussions).

---

## Pull Requests & Commits

- Keep pull requests focused on a single feature, fix, or refactor.
- Include unit or integration tests demonstrating the behavior change.
- Commit messages and pull request titles follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):
  `type(scope): description`, in lower case and without a full stop (e.g., `fix(query): handle the boundary of the fuzzy
  edit distance`). Types: `feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `build`, `ci`, `style`, `chore`, `revert`.
  A breaking change gets `!` before the colon and a `BREAKING CHANGE:` footer.
- Do not commit local scratch files, credentials, or large binary fixtures.

---

## License

By contributing to Quorix, you agree that your contributions will be licensed under the [Apache License, Version 2.0](LICENSE-APACHE).
