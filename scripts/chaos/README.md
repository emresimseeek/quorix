# Quorix Chaos Burn-In & DST Soak Operations

Operational runners for the soak gates:

- **Tier-1 (deterministic, no root):** unified multi-subsystem DST soak across OpenRaft
  5-node consensus, primary failover + WAL recovery + S3 `412` zombie fencing, virtual bucket
  scheduler duplicate-firing checks, and a steady-state RSS monitor.
- **Tier-2 (Linux kernel, root):** 72-hour continuous chaos burn-in combining `dm-flakey`
  write errors / `corrupt_bio_byte`, `tc netem` loss/reorder/latency, `SIGKILL`, rolling
  upgrades, heavy force-merge, k-NN vector updates, continuous RSS sampling, and 100%
  post-soak XXH3 + acknowledged-write ledger verification.

The permanent PR CI regression seed bank lives in
`crates/quorix-conformance/src/dst_soak.rs` (`REGRESSION_SEEDS`) and is executed by
`cargo nextest run -p quorix-conformance --test it dst_soak::`.

## Tier-1 100K-Seed Release Soak

Fast smoke / CI-sized run:

```bash
cargo nextest run -p quorix-conformance --test it dst_soak::
```

Full sharded 100,000-seed-per-subsystem release soak:

```bash
scripts/chaos/run-tier1-100k-soak.sh \
  --seeds 100000 \
  --shards "$(nproc)" \
  --batch-size 500 \
  --out-dir target/soak/tier1-100k
```

The script builds the release test binary once, splits the seed range across
parallel shard processes, writes per-shard logs under `<out-dir>/shards/`, and merges results
into:

- `<out-dir>/tier1-soak-report.json` — structured counters, invariant violations, exact
  failing seed records, RSS stats, and elapsed time.
- `<out-dir>/tier1-soak-report.md` — operator Markdown summary.

Tunables: `--start-seed`, `--seeds`, `--shards`, `--batch-size`, `--out-dir` (or the matching
`QUORIX_SOAK_*` environment variables). A failing seed can be reproduced deterministically with
`QUORIX_SOAK_SEEDS=1 QUORIX_SOAK_START_SEED=<seed> cargo test --release -p quorix-conformance --test it dst_soak::tier1_full_release_soak_from_env -- --ignored --nocapture`.

## Tier-2 72-Hour Linux Kernel Burn-In

Prerequisites on the dedicated Linux burn-in host:

- Linux, root, `tc`, `dmsetup`, `blockdev`, `curl`, `python3`.
- A block device (or loop device) for `dm-flakey` passed via `--dm-device`.
- Quorix node PIDs via `--node-pids 101,102,103` or `--pid-file`.
- `--restart-cmd 'systemctl restart quorix@{node}'` (or equivalent) for `SIGKILL` recovery and
  rolling upgrades.
- An XXH3-capable CLI: `xxh3sum`, `xxhsum`, or Python `xxhash`.
- Node data directories to checksum post-soak via `--data-dirs`.

Preview the planned schedule without changing kernel state:

```bash
scripts/chaos/run-tier2-72h-burnin.sh --dry-run
```

Run the full 72-hour burn-in:

```bash
sudo scripts/chaos/run-tier2-72h-burnin.sh \
  --hours 72 \
  --seed 42 \
  --endpoints http://127.0.0.1:19201,http://127.0.0.1:19202,http://127.0.0.1:19203 \
  --iface eth0 \
  --dm-device /dev/loop10 \
  --dm-name quorix-flakey \
  --pid-file /run/quorix/node-pids \
  --restart-cmd 'systemctl restart quorix@{node}' \
  --data-dirs /var/lib/quorix/node1,/var/lib/quorix/node2,/var/lib/quorix/node3 \
  --artifact-dir /var/log/quorix/tier2-72h-$(date -u +%Y%m%dT%H%M%SZ)
```

Artifacts written to `--artifact-dir`:

- `acknowledged_ledger.jsonl` — every HTTP `200`/`201` acknowledged write with its XXH3 digest.
- `rss_samples.csv` and `rss_slope.json` — continuous RSS samples and least-squares slope check.
- `post_soak_checksums.txt` — XXH3 manifest of `.qwal`/`.qmeta`/`.qseg` files; pass
  `QUORIX_EXPECTED_CHECKSUMS=<manifest>` to enforce an exact diff against a baseline.
- `fault_trace.log`, `commands.log`, `node-restarts.log`, `burnin_summary.txt` — audit trail.

The runner exits non-zero if any acknowledged write is missing/corrupted, storage checksums
mismatch, or the RSS slope exceeds `MAX_RSS_SLOPE_BYTES_PER_HOUR` (default 1 MiB/hour).

## Verification Gates

```bash
cargo fmt --all -- --check
cargo xtask check-dag
cargo clippy -p quorix-conformance --all-targets -- -D warnings
cargo nextest run -p quorix-conformance --test it dst_soak::
```
