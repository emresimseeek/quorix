## Summary

<!-- Briefly describe what this pull request changes and why. -->

## Related Issues

<!-- e.g., Closes #123 -->

## Verification Checklist

Run the developer gates documented in [`CONTRIBUTING.md`](../CONTRIBUTING.md) (`cargo xtask ci`):

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo xtask check-dag`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo nextest run --workspace`
- [ ] `cargo deny check`

If modifying foundational, storage, parsing, or low-level code:

- [ ] `MIRIFLAGS=-Zmiri-disable-isolation cargo +nightly-2026-12-07 miri nextest run -p quorix-common -p quorix-storage`

## Notes for Reviewers

<!-- Call out any invariants touched (unsafe blocks, SecurityContext, hot-path JSON, DAG edges, licenses). -->
