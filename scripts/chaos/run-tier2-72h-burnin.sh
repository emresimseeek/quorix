#!/usr/bin/env bash
# Reproducible 72-hour Tier-2 Linux real-kernel chaos burn-in runner.
#
# Combines dm-flakey (write errors / corrupt_bio), tc netem (loss/reorder/latency),
# SIGKILL node crashes, rolling upgrades, heavy force-merge, k-NN vector updates,
# continuous RSS sampling, and a final 100% post-soak XXH3 + acknowledged-ledger check.
#
# Requires a dedicated Linux host (root) with `tc`, `dmsetup`, `curl`, `python3`, an
# XXH3-capable CLI (`xxh3sum` or `xxhsum`), cluster node PIDs, and a restart command
# template (`QUORIX_NODE_RESTART_CMD`, using `{node}` placeholder).
set -euo pipefail

HOURS="${DURATION_HOURS:-72}"
SEED="${CHAOS_SEED:-42}"
CYCLES_PER_HOUR="${CYCLES_PER_HOUR:-6}"
CYCLE_SLEEP_S="${CYCLE_SLEEP_S:-600}"
RSS_INTERVAL_S="${RSS_INTERVAL_S:-60}"
MAX_RSS_SLOPE_BYTES_PER_HOUR="${MAX_RSS_SLOPE_BYTES_PER_HOUR:-1048576}"
ENDPOINTS="${QUORIX_ENDPOINTS:-http://127.0.0.1:19201,http://127.0.0.1:19202,http://127.0.0.1:19203}"
IFACE="${QUORIX_NET_IFACE:-eth0}"
BACKING_DEV="${QUORIX_DM_BACKING_DEV:-}"
DM_NAME="${QUORIX_DM_NAME:-quorix-flakey}"
INDEX="${QUORIX_CHAOS_INDEX:-quorix-tier2-burnin}"
VECTOR_INDEX="${QUORIX_VECTOR_INDEX:-quorix-tier2-knn}"
NODE_PIDS="${QUORIX_NODE_PIDS:-}"
NODE_PID_FILE="${QUORIX_NODE_PID_FILE:-}"
NODE_RESTART_CMD="${QUORIX_NODE_RESTART_CMD:-}"
DATA_DIRS="${QUORIX_DATA_DIRS:-}"
EXPECTED_CHECKSUMS="${QUORIX_EXPECTED_CHECKSUMS:-}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
ARTIFACT_DIR="${CHAOS_ARTIFACT_DIR:-${PWD}/tier2-burnin-${STAMP}}"
DRY_RUN=0
DM_SECTORS=0

usage() {
  cat <<'EOF'
Usage: scripts/chaos/run-tier2-72h-burnin.sh [options]

Options:
  --hours <N>             Burn-in duration in hours (default: 72)
  --seed <N>              Deterministic schedule seed (default: 42)
  --endpoints <CSV>       Cluster HTTP endpoints (default: local 19201..19203)
  --iface <IFACE>         Host network interface for tc netem (default: eth0)
  --dm-device <DEV>       Backing block device for dm-flakey (required unless --dry-run)
  --dm-name <NAME>        device-mapper name (default: quorix-flakey)
  --node-pids <CSV>       PIDs of Quorix node processes (or QUORIX_NODE_PID_FILE)
  --pid-file <FILE>       File containing one node PID per line
  --restart-cmd <CMD>     Restart command template using {node}, e.g. 'systemctl restart quorix@{node}'
  --data-dirs <CSV>       Node data directories to checksum post-soak
  --artifact-dir <DIR>    Artifact/log/ledger output directory
  --dry-run               Print the planned schedule without touching kernel state
  -h, --help              Show this help

Environment overrides:
  DURATION_HOURS, CHAOS_SEED, CYCLES_PER_HOUR, CYCLE_SLEEP_S, RSS_INTERVAL_S,
  MAX_RSS_SLOPE_BYTES_PER_HOUR, QUORIX_ENDPOINTS, QUORIX_NET_IFACE,
  QUORIX_DM_BACKING_DEV, QUORIX_DM_NAME, QUORIX_NODE_PIDS, QUORIX_NODE_PID_FILE,
  QUORIX_NODE_RESTART_CMD, QUORIX_DATA_DIRS, QUORIX_EXPECTED_CHECKSUMS, CHAOS_ARTIFACT_DIR
EOF
}

die() { echo "error: $*" >&2; exit 1; }
log() { echo "[tier2-72h] $*"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hours) HOURS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --endpoints) ENDPOINTS="$2"; shift 2 ;;
    --iface) IFACE="$2"; shift 2 ;;
    --dm-device) BACKING_DEV="$2"; shift 2 ;;
    --dm-name) DM_NAME="$2"; shift 2 ;;
    --node-pids) NODE_PIDS="$2"; shift 2 ;;
    --pid-file) NODE_PID_FILE="$2"; shift 2 ;;
    --restart-cmd) NODE_RESTART_CMD="$2"; shift 2 ;;
    --data-dirs) DATA_DIRS="$2"; shift 2 ;;
    --artifact-dir) ARTIFACT_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

IFS=',' read -r -a ENDPOINTS_ARR <<< "$ENDPOINTS"
[[ ${#ENDPOINTS_ARR[@]} -gt 0 ]] || die "at least one endpoint is required"

if [[ -n "$NODE_PID_FILE" && -f "$NODE_PID_FILE" ]]; then
  mapfile -t PIDS_ARR < <(grep -oE '[0-9]+' "$NODE_PID_FILE" | head -n "${#ENDPOINTS_ARR[@]}")
else
  IFS=',' read -r -a PIDS_ARR <<< "$NODE_PIDS"
fi

run_cmd() {
  if (( DRY_RUN == 1 )); then
    printf '+ %s\n' "$*"
  else
    printf '+ %s\n' "$*" >> "${ARTIFACT_DIR}/commands.log"
    "$@"
  fi
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"
}

xxh3_capable() {
  command -v xxh3sum >/dev/null 2>&1 \
    || command -v xxhsum >/dev/null 2>&1 \
    || python3 -c 'import xxhash' >/dev/null 2>&1
}

xxh3_file() {
  local path="$1"
  if command -v xxh3sum >/dev/null 2>&1; then
    xxh3sum "$path" | awk '{print $1}'
  elif command -v xxhsum >/dev/null 2>&1; then
    xxhsum -H3 "$path" | awk '{print $1}'
  else
    python3 - "$path" <<'PY'
import sys, xxhash
with open(sys.argv[1], "rb") as fh:
    data = fh.read()
if hasattr(xxhash, "xxh3_128"):
    print(xxhash.xxh3_128(data).hexdigest())
else:
    print(xxhash.xxh3_64(data).hexdigest())
PY
  fi
}

xxh3_string() {
  local tmp="${ARTIFACT_DIR}/.hash.tmp"
  printf '%s' "$1" > "$tmp"
  local digest
  digest="$(xxh3_file "$tmp")"
  rm -f "$tmp"
  printf '%s' "$digest"
}

if (( DRY_RUN == 1 )); then
  log "DRY RUN: hours=${HOURS} seed=${SEED} cycles/hour=${CYCLES_PER_HOUR} endpoints=${#ENDPOINTS_ARR[@]}"
  log "fault classes: dm-flakey(error_writes + corrupt_bio_byte), tc netem(loss/reorder/delay/jitter), SIGKILL"
  log "workloads: rolling upgrade (every 8h), heavy force-merge (every 6h), k-NN vector updates (every 2h)"
  log "rss sample interval=${RSS_INTERVAL_S}s, slope budget=${MAX_RSS_SLOPE_BYTES_PER_HOUR} B/h"
  log "post-soak: 100% acknowledged-ledger XXH3 verification + storage checksum manifest"
  log "planned cycles: $(( HOURS * CYCLES_PER_HOUR )), cycle interval: ${CYCLE_SLEEP_S}s"
  exit 0
fi

[[ "$(uname -s)" == "Linux" ]] || die "Tier-2 real-kernel chaos requires Linux"
(( EUID == 0 )) || die "Tier-2 real-kernel chaos requires root (tc/dmsetup/SIGKILL)"
[[ "$HOURS" =~ ^[0-9]+$ ]] && (( HOURS > 0 )) || die "--hours must be positive"
[[ "$SEED" =~ ^[0-9]+$ ]] || die "--seed must be numeric"
[[ -n "$BACKING_DEV" ]] || die "--dm-device (QUORIX_DM_BACKING_DEV) is required for dm-flakey"
[[ -b "$BACKING_DEV" ]] || die "backing device does not exist: $BACKING_DEV"
[[ ${#PIDS_ARR[@]} -gt 0 ]] || die "--node-pids or --pid-file is required for SIGKILL/RSS sampling"
[[ -n "$NODE_RESTART_CMD" ]] || die "--restart-cmd is required for SIGKILL recovery/rolling upgrade"
require_cmd tc
require_cmd dmsetup
require_cmd curl
require_cmd python3
require_cmd blockdev
xxh3_capable || die "XXH3 tooling required (xxh3sum, xxhsum, or python3 xxhash)"

mkdir -p "$ARTIFACT_DIR"
LEDGER="${ARTIFACT_DIR}/acknowledged_ledger.jsonl"
RSS_LOG="${ARTIFACT_DIR}/rss_samples.csv"
SUMMARY="${ARTIFACT_DIR}/burnin_summary.txt"
: > "$LEDGER"
: > "$RSS_LOG"
log "artifacts: ${ARTIFACT_DIR}"

DM_SECTORS="$(blockdev --getsz "$BACKING_DEV")"
[[ "$DM_SECTORS" =~ ^[0-9]+$ ]] && (( DM_SECTORS > 0 )) || die "could not determine sectors for $BACKING_DEV"

RSS_PID=""
cleanup() {
  if [[ -n "$RSS_PID" ]]; then
    kill "$RSS_PID" >/dev/null 2>&1 || true
    wait "$RSS_PID" >/dev/null 2>&1 || true
  fi
  tc qdisc del dev "$IFACE" root >/dev/null 2>&1 || true
  dmsetup load "$DM_NAME" --table "0 ${DM_SECTORS} flakey ${BACKING_DEV} 0 300 0 error_writes" >/dev/null 2>&1 || true
  dmsetup resume "$DM_NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

restart_node() {
  local node_idx="$1"
  local cmd="${NODE_RESTART_CMD//\{node\}/$node_idx}"
  log "restart node ${node_idx}: ${cmd}"
  bash -c "$cmd" >> "${ARTIFACT_DIR}/node-restarts.log" 2>&1
}

wait_for_healthy() {
  local tries=0
  while (( tries < 120 )); do
    local endpoint="${ENDPOINTS_ARR[$((tries % ${#ENDPOINTS_ARR[@]}))]}"
    if curl -fsS --max-time 5 "${endpoint}/_cluster/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
    tries=$(( tries + 1 ))
  done
  return 1
}

rss_sample_loop() {
  while true; do
    local ts
    ts="$(date +%s)"
    local i pid rss_kb rss_bytes node_idx
    for i in "${!PIDS_ARR[@]}"; do
      pid="${PIDS_ARR[$i]}"
      node_idx=$(( i + 1 ))
      rss_kb="$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
      if [[ -z "$rss_kb" ]]; then
        rss_kb=0
      fi
      rss_bytes=$(( rss_kb * 1024 ))
      printf '%s,%s,%s,%s\n' "$ts" "$node_idx" "$pid" "$rss_bytes" >> "$RSS_LOG"
    done
    sleep "$RSS_INTERVAL_S"
  done
}

set_dm_table() {
  local table="$1"
  dmsetup suspend "$DM_NAME" >/dev/null
  dmsetup load "$DM_NAME" --table "$table"
  dmsetup resume "$DM_NAME" >/dev/null
  printf 'dmsetup table %s: %s\n' "$DM_NAME" "$table" >> "${ARTIFACT_DIR}/commands.log"
}

heal_all() {
  tc qdisc del dev "$IFACE" root >/dev/null 2>&1 || true
  set_dm_table "0 ${DM_SECTORS} flakey ${BACKING_DEV} 0 300 0 error_writes" || true
}

apply_fault() {
  local kind="$1" node_idx="$2" cycle="$3"
  local endpoint="${ENDPOINTS_ARR[$(( node_idx % ${#ENDPOINTS_ARR[@]} ))]}"
  case "$kind" in
    0)
      local pid="${PIDS_ARR[$(( node_idx % ${#PIDS_ARR[@]} ))]:-}"
      if [[ -n "$pid" ]] && kill -0 "$pid" >/dev/null 2>&1; then
        log "[cycle ${cycle}] SIGKILL node ${node_idx} pid=${pid}"
        kill -9 "$pid" >/dev/null 2>&1 || true
        nohup bash -c "sleep 1; ${NODE_RESTART_CMD//\{node\}/$node_idx}" \
          >> "${ARTIFACT_DIR}/node-restarts.log" 2>&1 &
        wait_for_healthy || log "warning: health wait timed out after SIGKILL"
      fi
      ;;
    1)
      local loss=$(( 5 + (cycle * 7 + SEED) % 20 ))
      local reorder=$(( 10 + (cycle * 11 + SEED) % 30 ))
      local delay=$(( 20 + (cycle * 13 + SEED) % 180 ))
      local jitter=$(( 5 + (cycle * 17 + SEED) % 45 ))
      log "[cycle ${cycle}] tc netem ${IFACE}: loss=${loss}% reorder=${reorder}% delay=${delay}ms jitter=${jitter}ms"
      tc qdisc replace dev "$IFACE" root netem \
        loss "${loss}%" reorder "${reorder}%" delay "${delay}ms" "${jitter}ms" \
        >> "${ARTIFACT_DIR}/commands.log" 2>&1
      ;;
    2)
      local down=$(( 1 + (cycle + SEED) % 5 ))
      log "[cycle ${cycle}] dm-flakey ${DM_NAME}: error_writes down=${down}s"
      set_dm_table "0 ${DM_SECTORS} flakey ${BACKING_DEV} 0 300 ${down} error_writes"
      ;;
    3)
      local value=$(( 1 + (cycle + SEED) % 255 ))
      local offset=$(( 64 + (cycle * 37 + SEED) % 3968 ))
      log "[cycle ${cycle}] dm-flakey ${DM_NAME}: corrupt_bio_byte value=${value} offset=${offset}"
      set_dm_table "0 ${DM_SECTORS} flakey ${BACKING_DEV} 0 300 2 corrupt_bio_byte 1 w ${value} 0 ${offset}"
      ;;
  esac
  printf 'fault cycle=%s kind=%s node=%s endpoint=%s\n' "$cycle" "$kind" "$node_idx" "$endpoint" \
    >> "${ARTIFACT_DIR}/fault_trace.log"
}

write_acknowledged_doc() {
  local cycle="$1"
  local endpoint="${ENDPOINTS_ARR[$(( cycle % ${#ENDPOINTS_ARR[@]} ))]}"
  local doc_id="burnin-doc-${cycle}"
  local payload="tier2-72h-seed-${SEED}-cycle-${cycle}-actions-$((${cycle} % 4))"
  local hash
  hash="$(xxh3_string "$payload")"
  local body
  body="$(python3 -c 'import json,sys; print(json.dumps({"cycle":int(sys.argv[1]),"seed":int(sys.argv[2]),"payload":sys.argv[3]}))' "$cycle" "$SEED" "$payload")"
  local status
  status="$(curl -sS --max-time 10 -o "${ARTIFACT_DIR}/last_write.json" -w '%{http_code}' \
    -X PUT -H 'content-type: application/json' --data "$body" \
    "${endpoint}/${INDEX}/_doc/${doc_id}")"
  if [[ "$status" == "200" || "$status" == "201" ]]; then
    python3 - "$LEDGER" "$INDEX" "$doc_id" "$payload" "$hash" "$cycle" <<'PY'
import json, sys, time
path, index, doc_id, payload, digest, cycle = sys.argv[1:]
with open(path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({
        "index": index,
        "doc_id": doc_id,
        "payload": payload,
        "payload_xxh3": digest,
        "cycle": int(cycle),
        "recorded_at_unix_s": int(time.time()),
    }) + "\n")
PY
  else
    die "write cycle ${cycle} failed with HTTP ${status}: $(cat "${ARTIFACT_DIR}/last_write.json")"
  fi
}

rolling_upgrade() {
  local hour="$1"
  log "[hour ${hour}] rolling upgrade N -> N+1 across ${#PIDS_ARR[@]} nodes"
  local i
  for i in "${!PIDS_ARR[@]}"; do
    restart_node $(( i + 1 ))
    wait_for_healthy || die "rolling upgrade health wait failed on node $(( i + 1 ))"
    sleep 2
  done
  printf 'workload hour=%s kind=rolling_upgrade\n' "$hour" >> "${ARTIFACT_DIR}/fault_trace.log"
}

heavy_merge() {
  local hour="$1"
  local endpoint="${ENDPOINTS_ARR[$(( hour % ${#ENDPOINTS_ARR[@]} ))]}"
  log "[hour ${hour}] heavy force-merge ${INDEX}"
  curl -fsS --max-time 300 -X POST "${endpoint}/${INDEX}/_forcemerge?max_num_segments=1" \
    -o /dev/null >> "${ARTIFACT_DIR}/commands.log" 2>&1 || die "forcemerge failed"
  printf 'workload hour=%s kind=heavy_merge\n' "$hour" >> "${ARTIFACT_DIR}/fault_trace.log"
}

knn_vector_updates() {
  local hour="$1"
  local endpoint="${ENDPOINTS_ARR[$(( hour % ${#ENDPOINTS_ARR[@]} ))]}"
  log "[hour ${hour}] k-NN vector updates ${VECTOR_INDEX} (16 x 768D)"
  local n
  for n in $(seq 0 15); do
    local id=$(( hour * 100 + n ))
    local body
    body="$(python3 -c 'import json,sys; print(json.dumps({"id":int(sys.argv[1]),"vector":[((i+int(sys.argv[1]))%127)/127.0 for i in range(768)],"hour":int(sys.argv[2])}))' "$id" "$hour")"
    curl -fsS --max-time 30 -X PUT -H 'content-type: application/json' --data "$body" \
      "${endpoint}/${VECTOR_INDEX}/_doc/vec-${id}" -o /dev/null \
      >> "${ARTIFACT_DIR}/commands.log" 2>&1 || die "k-NN vector update failed for id=${id}"
  done
  printf 'workload hour=%s kind=knn_vector_updates count=16\n' "$hour" >> "${ARTIFACT_DIR}/fault_trace.log"
}

post_soak_verify() {
  log "post-soak: verifying 100% acknowledged ledger with XXH3 checksums"
  local checked=0 passed=0 failed=0
  local tmp_tsv="${ARTIFACT_DIR}/ledger.tsv"
  python3 - "$LEDGER" "$tmp_tsv" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as src, open(sys.argv[2], "w", encoding="utf-8") as dst:
    for line in src:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        dst.write("\t".join([
            rec["index"], rec["doc_id"], rec["payload"], rec["payload_xxh3"],
        ]) + "\n")
PY

  while IFS=$'\t' read -r index doc_id payload expected_hash; do
    [[ -n "$doc_id" ]] || continue
    checked=$(( checked + 1 ))
    local endpoint="${ENDPOINTS_ARR[$(( checked % ${#ENDPOINTS_ARR[@]} ))]}"
    local status
    status="$(curl -sS --max-time 15 -o "${ARTIFACT_DIR}/verify_doc.json" -w '%{http_code}' \
      "${endpoint}/${index}/_doc/${doc_id}" || true)"
    if [[ "$status" != "200" ]]; then
      echo "MISSING ${index}/${doc_id} HTTP ${status}" >&2
      failed=$(( failed + 1 ))
      continue
    fi
    local actual_payload
    actual_payload="$(python3 - "${ARTIFACT_DIR}/verify_doc.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    data = json.load(fh)
if not data.get("found", True):
    sys.exit(3)
src = data.get("_source") or {}
sys.stdout.write(str(src.get("payload", "")))
PY
)" || { failed=$(( failed + 1 )); continue; }
    local actual_hash
    actual_hash="$(xxh3_string "$actual_payload")"
    if [[ "$actual_payload" == "$payload" && "$actual_hash" == "$expected_hash" ]]; then
      passed=$(( passed + 1 ))
    else
      echo "MISMATCH ${index}/${doc_id} expected=${expected_hash} actual=${actual_hash}" >&2
      failed=$(( failed + 1 ))
    fi
  done < "$tmp_tsv"

  local manifest="${ARTIFACT_DIR}/post_soak_checksums.txt"
  : > "$manifest"
  if [[ -n "$DATA_DIRS" ]]; then
    IFS=',' read -r -a DATA_DIRS_ARR <<< "$DATA_DIRS"
    local dir
    for dir in "${DATA_DIRS_ARR[@]}"; do
      [[ -d "$dir" ]] || continue
      while IFS= read -r file; do
        local digest
        digest="$(xxh3_file "$file")"
        printf '%s  %s\n' "$digest" "$file" >> "$manifest"
      done < <(find "$dir" -type f \( -name '*.qwal' -o -name '*.qmeta' -o -name '*.qseg' \) | sort)
    done
  fi
  local checksum_status="skipped"
  if [[ -n "$EXPECTED_CHECKSUMS" ]]; then
    [[ -f "$EXPECTED_CHECKSUMS" ]] || die "expected checksum manifest missing: $EXPECTED_CHECKSUMS"
    if diff -u "$EXPECTED_CHECKSUMS" "$manifest" > "${ARTIFACT_DIR}/checksum_diff.txt"; then
      checksum_status="ok"
    else
      checksum_status="mismatch"
    fi
  elif [[ -s "$manifest" ]]; then
    checksum_status="recorded"
  fi

  log "post-soak: ledger checked=${checked} passed=${passed} failed=${failed}, checksum=${checksum_status}"
  {
    echo "ledger_checked=${checked}"
    echo "ledger_passed=${passed}"
    echo "ledger_failed=${failed}"
    echo "checksum_status=${checksum_status}"
  } >> "$SUMMARY"

  if (( failed > 0 )); then
    return 1
  fi
  if [[ "$checksum_status" == "mismatch" ]]; then
    return 1
  fi
  return 0
}

check_rss_slope() {
  log "post-soak: evaluating steady-state RSS slope"
  python3 - "$RSS_LOG" "$MAX_RSS_SLOPE_BYTES_PER_HOUR" "$ARTIFACT_DIR/rss_slope.json" <<'PY'
import json, sys
path, limit = sys.argv[1], int(sys.argv[2])
samples = []
with open(path, encoding="utf-8") as fh:
    for line in fh:
        parts = line.strip().split(",")
        if len(parts) != 4:
            continue
        ts, node, _pid, rss = parts
        samples.append((int(ts), rss))

if len(samples) < 2:
    raise SystemExit("error: insufficient RSS samples for slope check")

# Per-node aggregation uses the maximum RSS at each sample timestamp.
by_ts = {}
for ts, rss in samples:
    by_ts[ts] = max(by_ts.get(ts, 0), rss)
points = sorted(by_ts.items())
x0 = points[0][0]
n = len(points)
xs = [(t - x0) / 3600.0 for t, _ in points]
ys = [float(v) for _, v in points]
mean_x = sum(xs) / n
mean_y = sum(ys) / n
denom = sum((x - mean_x) ** 2 for x in xs)
slope = 0.0 if denom == 0 else sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
drift = points[-1][1] - points[0][1]
result = {
    "samples": n,
    "duration_hours": (points[-1][0] - x0) / 3600.0,
    "slope_bytes_per_hour": round(slope, 2),
    "drift_bytes": drift,
    "max_allowed_slope_bytes_per_hour": limit,
    "steady_state": slope <= limit,
}
open(sys.argv[3], "w", encoding="utf-8").write(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
if not result["steady_state"]:
    raise SystemExit(1)
PY
}

log "initializing indexes ${INDEX} and ${VECTOR_INDEX}"
for idx in "$INDEX" "$VECTOR_INDEX"; do
  status="$(curl -sS --max-time 15 -o /dev/null -w '%{http_code}' -X PUT \
    -H 'content-type: application/json' \
    --data '{"settings":{"number_of_shards":1,"number_of_replicas":0}}' \
    "${ENDPOINTS_ARR[0]}/${idx}" || true)"
  [[ "$status" == "200" || "$status" == "201" || "$status" == "400" ]] \
    || die "failed to create index ${idx}: HTTP ${status}"
done

log "setting up dm-flakey mapper ${DM_NAME} on ${BACKING_DEV}"
dmsetup remove -f "$DM_NAME" >/dev/null 2>&1 || true
dmsetup create "$DM_NAME" --table "0 ${DM_SECTORS} flakey ${BACKING_DEV} 0 300 0 error_writes"
trap cleanup EXIT INT TERM

rss_sample_loop &
RSS_PID="$!"

START_EPOCH="$(date +%s)"
cycle=0
for (( hour = 0; hour < HOURS; hour++ )); do
  log "=== burn-in hour ${hour}/${HOURS} ==="
  for (( c = 0; c < CYCLES_PER_HOUR; c++ )); do
    write_acknowledged_doc "$cycle"
    node_idx=$(( (cycle + SEED) % ${#ENDPOINTS_ARR[@]} ))
    primary_slot=$(( (cycle + SEED) % 4 ))
    apply_fault "$primary_slot" "$node_idx" "$cycle"
    if (( cycle % 3 == 2 )); then
      secondary_slot=$(( (primary_slot + 1) % 4 ))
      secondary_node=$(( (node_idx + 1) % ${#ENDPOINTS_ARR[@]} ))
      apply_fault "$secondary_slot" "$secondary_node" "$cycle"
    fi
    heal_all
    cycle=$(( cycle + 1 ))
    sleep "$CYCLE_SLEEP_S"
  done

  if (( hour % 8 == 7 )); then rolling_upgrade "$hour"; fi
  if (( hour % 6 == 5 )); then heavy_merge "$hour"; fi
  if (( hour % 2 == 1 )); then knn_vector_updates "$hour"; fi
done

kill "$RSS_PID" >/dev/null 2>&1 || true
wait "$RSS_PID" >/dev/null 2>&1 || true
RSS_PID=""

VERIFY_STATUS=0
post_soak_verify || VERIFY_STATUS=1
RSS_STATUS=0
check_rss_slope || RSS_STATUS=1

END_EPOCH="$(date +%s)"
{
  echo "hours=${HOURS}"
  echo "cycles=${cycle}"
  echo "seed=${SEED}"
  echo "duration_s=$(( END_EPOCH - START_EPOCH ))"
  echo "rss_status=${RSS_STATUS}"
  echo "verify_status=${VERIFY_STATUS}"
} >> "$SUMMARY"

if (( VERIFY_STATUS != 0 || RSS_STATUS != 0 )); then
  log "burn-in FAILED (verify=${VERIFY_STATUS}, rss=${RSS_STATUS})"
  exit 1
fi
log "burn-in PASSED: ${cycle} cycles over ${HOURS}h; artifacts in ${ARTIFACT_DIR}"
