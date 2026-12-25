"""Rolling-upgrade and failover trial for a four-node Quorix cluster.

Writers keep a strict per-writer ledger (acked, seq, term, maybe) while nodes are upgraded one by
one from --old-image to --new-image. Before the upgrade, multi-shard indices are created alongside
the original single-shard indices. Once all nodes run a split-capable image and the cluster raises
its placement version, new split indices are created (with primaries verified on different nodes)
and one pre-upgrade multi-shard index is converted in place while writes continue. Writers send
index, update, delete, and multi-shard _bulk requests (with and without routing) through every
fault round, node 4 joining, and full kill-and-restart. Every round verifies every copy on every
node, shard uniqueness, equal primary/replica counts, _count, search, and aggregations.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from common import http_call, wait_until

BASE_INDICES = (("ta", 1, 2), ("tb", 1, 1), ("tc", 1, 2))
PRE_MULTI_INDICES = (("old3", 3, 1), ("old5", 5, 2))
POST_SPLIT_INDICES = (("s3", 3, 1), ("s5", 5, 1))
CONVERT_INDEX = "old3"
KEEP_WHOLE_INDEX = "old5"
INDICES = tuple(name for name, _, _ in BASE_INDICES)
SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$")

INDEX_MAPPINGS: dict[str, Any] = {
    "properties": {
        "g": {"type": "geo_shape"},
        "t": {"type": "text", "index_phrases": True},
        "w": {"type": "integer"},
        "n": {"type": "long"},
        "u": {"type": "boolean"},
    }
}


def shape(value: int) -> dict[str, Any]:
    x = value % 90
    return {"type": "polygon", "coordinates": [[[x, 0], [x + 2, 0], [x, 2], [x, 0]]]}


def parse_image_version(image_ref: str) -> tuple[int, int, int] | None:
    ref = image_ref.split("@", 1)[0]
    last_slash = ref.rfind("/")
    last_colon = ref.rfind(":")
    if last_colon <= last_slash:
        return None
    tag = ref[last_colon + 1 :]
    match = SEMVER_RE.match(tag)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def image_version_at_least(image_ref: str, minimum: tuple[int, int, int]) -> bool:
    version = parse_image_version(image_ref)
    return version is not None and version >= minimum


def key_and_routing(wid: int, slot: int) -> tuple[str, str | None]:
    # Keep routing deterministic per key so conversion never splits one id across two shards.
    key = f"w{wid}-{slot}"
    routing = f"rt-{slot % 11}" if slot % 2 == 0 else None
    return key, routing


def routing_query(routing: str | None) -> str:
    if routing is None:
        return ""
    return f"?routing={urllib.parse.quote(routing, safe='')}"


def error_reason(body: Any) -> str:
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("reason") or err)
        if err is not None:
            return str(err)
    return str(body)


def is_whole_layout(shard_map: dict[str, list[dict[str, Any]]]) -> bool:
    if not shard_map:
        return False
    primaries: set[Any] = set()
    node_sets: set[tuple[Any, ...]] = set()
    for copies in shard_map.values():
        pri = [c.get("node") for c in copies if c.get("primary")]
        nodes = tuple(sorted(str(c.get("node")) for c in copies))
        if len(pri) != 1 or pri[0] is None or not nodes:
            return False
        primaries.add(pri[0])
        node_sets.add(nodes)
    return len(primaries) == 1 and len(node_sets) == 1


def primary_nodes_of(shard_map: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        shard: next((c.get("node") for c in copies if c.get("primary")), None)
        for shard, copies in sorted(shard_map.items(), key=lambda kv: int(kv[0]))
    }


def format_layout(shard_map: dict[str, list[dict[str, Any]]], id_to_label: dict[str, str]) -> str:
    parts = []
    for shard, copies in sorted(shard_map.items(), key=lambda kv: int(kv[0])):
        pri = [id_to_label.get(str(c.get("node")), str(c.get("node"))) for c in copies if c.get("primary")]
        reps = sorted(
            id_to_label.get(str(c.get("node")), str(c.get("node"))) for c in copies if not c.get("primary")
        )
        parts.append(f"{shard}:p={','.join(pri)} r=[{','.join(reps)}]")
    return " ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Quorix rolling-upgrade and failover trial.")
    parser.add_argument("--seed", type=int, required=True, help="Deterministic fault schedule seed")
    parser.add_argument("--rounds", type=int, default=8, help="Fault rounds after upgrade (default: 8)")
    parser.add_argument("--old-image", required=True, help="Previous release container image")
    parser.add_argument("--new-image", required=True, help="Candidate release container image")
    parser.add_argument(
        "--compose-file",
        default=str(Path(__file__).with_name("compose.cluster.yml")),
        help="Path to four-node compose file",
    )
    parser.add_argument("--project", default="quorix-trial", help="Docker Compose project name")
    parser.add_argument("--base-port", type=int, default=39200, help="Host HTTP port of node 1")
    parser.add_argument("--writers", type=int, default=6, help="Concurrent writer threads")
    parser.add_argument("--wait-limit", type=float, default=300.0, help="Max wait seconds for state convergence")
    parser.add_argument("--log-dir", default=None, help="Optional directory for stats and summary output")
    parser.add_argument("--keep-on-fail", action="store_true", help="Leave containers up if the trial fails")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.rounds < 0 or args.writers < 1:
        print("rounds must be >= 0 and writers must be >= 1", file=sys.stderr)
        return 2

    rnd = random.Random(args.seed)
    env = os.environ.copy()
    for j in (1, 2, 3):
        env[f"IMG{j}"] = args.old_image
    env["IMG4"] = args.new_image
    for j in (1, 2, 3, 4):
        env[f"PORT_{j}"] = str(args.base_port + j - 1)

    dc_base = ["docker", "compose", "-p", args.project, "-f", args.compose_file]
    network = f"{args.project}_default"

    def dc(*cmd: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(dc_base + list(cmd), env=env, capture_output=True, text=True)

    def container_name(idx: int) -> str:
        return f"{args.project}-quorix-{idx}-1"

    def node_cmd(idx: int, *cmd: str) -> subprocess.CompletedProcess[str]:
        res = subprocess.run(["docker", cmd[0], *cmd[1:], container_name(idx)], capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  docker {' '.join(cmd)} node {idx} failed ({res.returncode}): {res.stderr.strip()[:240]}", flush=True)
        return res

    def is_running(idx: int) -> bool:
        cmd = ["docker", "inspect", "-f", "{{.State.Running}}", container_name(idx)]
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() != "false"

    def print_states() -> None:
        for idx in (1, 2, 3, 4):
            cmd = ["docker", "inspect", "-f", "{{json .State}}", container_name(idx)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            state = json.loads(res.stdout) if res.returncode == 0 else {"Error": res.stderr.strip()}
            state.pop("Health", None)
            print(f"  state of node {idx}: {json.dumps(state)}", flush=True)

    def check_images(nodes: tuple[int, ...], expected_ref: str) -> int:
        img_res = subprocess.run(
            ["docker", "image", "inspect", "-f", "{{.Id}}", expected_ref],
            capture_output=True,
            text=True,
        )
        expected_id = img_res.stdout.strip()
        if img_res.returncode != 0 or not expected_id:
            print(f"  cannot resolve image id for {expected_ref}: {img_res.stderr.strip()[:240]}", flush=True)
            return 1
        mismatches = 0
        for idx in nodes:
            cname = container_name(idx)
            c_res = subprocess.run(
                ["docker", "inspect", "-f", "{{.Image}}", cname],
                capture_output=True,
                text=True,
            )
            actual_id = c_res.stdout.strip()
            if c_res.returncode != 0 or actual_id != expected_id:
                print(
                    f"  image mismatch on node {idx} ({cname}): running {actual_id or '<unknown>'}, "
                    f"expected {expected_id} ({expected_ref})",
                    flush=True,
                )
                mismatches += 1
        if mismatches == 0:
            print(f"  verified nodes {list(nodes)} run image {expected_id}", flush=True)
        return mismatches

    def call(idx: int, method: str, path: str, body: Any = None, timeout: float = 15.0) -> tuple[int, Any]:
        return http_call(f"http://127.0.0.1:{args.base_port + idx - 1}", method, path, body, timeout=timeout)

    def is_green(idx: int, require_idle: bool = False) -> bool:
        code, body = call(idx, "GET", "/_cluster/health")
        if code != 200 or not isinstance(body, dict) or body.get("status") != "green":
            return False
        if require_idle:
            return (
                body.get("relocating_shards", 0) == 0
                and body.get("initializing_shards", 0) == 0
                and body.get("unassigned_shards", 0) == 0
            )
        return True

    def create_index(name: str, shards: int, replicas: int) -> bool:
        code, body = call(
            1,
            "PUT",
            f"/{name}",
            {
                "settings": {"number_of_shards": shards, "number_of_replicas": replicas},
                "mappings": INDEX_MAPPINGS,
            },
        )
        print(f"create {name} ({shards}p/{replicas}r): {code} {str(body)[:200]}", flush=True)
        return code == 200

    def node_maps(via: int) -> tuple[dict[str, int], dict[int, str], dict[str, str]]:
        # Use _cluster/state/nodes because _cat/nodes truncates node ids to 4 chars.
        code, body = call(via, "GET", "/_cluster/state/nodes")
        nodes_obj = body.get("nodes") if code == 200 and isinstance(body, dict) else None
        if not isinstance(nodes_obj, dict):
            return {}, {}, {}
        id_to_idx: dict[str, int] = {}
        idx_to_id: dict[int, str] = {}
        id_to_label: dict[str, str] = {}
        for nid, info in nodes_obj.items():
            name = str(info.get("name", "")) if isinstance(info, dict) else ""
            id_to_label[nid] = name or nid
            if name.startswith("quorix-"):
                try:
                    nidx = int(name.split("-", 1)[1])
                except ValueError:
                    continue
                id_to_idx[nid] = nidx
                idx_to_id[nidx] = nid
        return id_to_idx, idx_to_id, id_to_label

    def routing_table(via: int, names: list[str]) -> dict[str, dict[str, list[dict[str, Any]]]] | None:
        code, body = call(via, "GET", f"/_cluster/state/routing_table/{','.join(names)}")
        if code != 200 or not isinstance(body, dict):
            print(f"  routing_table failed ({code}): {str(body)[:200]}", flush=True)
            return None
        indices_obj = body.get("routing_table", {}).get("indices")
        if not isinstance(indices_obj, dict):
            print(f"  routing_table missing indices: {str(body)[:200]}", flush=True)
            return None
        out: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for name in names:
            shards = indices_obj.get(name, {}).get("shards")
            if not isinstance(shards, dict):
                print(f"  routing_table missing shards for {name}", flush=True)
                return None
            out[name] = shards
        return out

    def cat_shards(via: int, name: str) -> list[dict[str, Any]] | None:
        code, rows = call(via, "GET", f"/_cat/shards/{name}?format=json&h=index,shard,prirep,state,node")
        if code != 200 or not isinstance(rows, list):
            print(f"  _cat/shards/{name} failed ({code}): {str(rows)[:200]}", flush=True)
            return None
        return rows

    def probe_convert_support(via: int) -> tuple[str, str]:
        # `ta` has one shard, so _convert_shards validates placement version without changing `ta`.
        code, body = call(via, "POST", "/ta/_convert_shards?wait_for_completion=true", timeout=15.0)
        reason = error_reason(body)
        lower = reason.lower()
        if code == 400 and "requires placement version" in lower:
            return "waiting", reason
        if code == 400 and ("only [1] shard" in lower or "nothing to convert" in lower):
            return "ready", reason
        if code in (404, 405) or (code == 400 and "disabled" in lower):
            return "unsupported", f"{code}: {reason}"
        return "waiting", f"{code}: {reason}"

    def is_index_already_split(via: int, name: str) -> bool | None:
        code, body = call(via, "POST", f"/{name}/_convert_shards?wait_for_completion=true", timeout=15.0)
        reason = error_reason(body).lower()
        if code == 400 and "already split" in reason:
            return True
        print(f"  expected {name} to be split, got {code}: {error_reason(body)[:240]}", flush=True)
        return False

    up: set[int] = {1, 2, 3}
    active_indices: list[str] = [name for name, _, _ in BASE_INDICES] + [name for name, _, _ in PRE_MULTI_INDICES]
    split_indices: set[str] = set()
    index_acks: dict[str, int] = {}
    stop = threading.Event()
    pause_req = False
    in_flight = 0
    lock = threading.Lock()
    cond = threading.Condition(lock)

    ledgers: list[dict[tuple[str, str], dict[str, Any]]] = [{} for _ in range(args.writers)]
    back: list[tuple[str, Any, str, int, int, int, int, Any, Any]] = []
    late: set[tuple[str, str]] = set()
    stats: dict[str, int] = {}
    new_supports_split = False

    def note(key: str) -> None:
        with lock:
            stats[key] = stats.get(key, 0) + 1

    def pause_writers() -> None:
        nonlocal pause_req
        with cond:
            pause_req = True
            while in_flight > 0:
                cond.wait(timeout=1.0)

    def resume_writers() -> None:
        nonlocal pause_req
        with cond:
            pause_req = False
            cond.notify_all()

    def stop_writers(threads: list[threading.Thread]) -> None:
        stop.set()
        with cond:
            cond.notify_all()
        for t in threads:
            t.join(timeout=30)

    def doc_payload(val: int, wid: int, updated: bool) -> dict[str, Any]:
        return {"n": val, "w": wid, "t": f"text number {val}", "g": shape(val), "u": updated}

    def writer(wid: int) -> None:
        nonlocal in_flight
        r = random.Random(args.seed * 100 + wid)
        seq_counter = 0
        while True:
            with cond:
                while pause_req and not stop.is_set():
                    cond.wait(timeout=0.5)
                if stop.is_set():
                    return
                in_flight += 1
                live = tuple(up)
                indices = tuple(active_indices)
            try:
                seq_counter += 1
                node_idx = r.choice(live)
                roll = r.random()
                ops: list[tuple[str, str, str | None, str, int | None]] = []
                if roll < 0.45:
                    # Multi-shard, multi-index bulk mixing index, update, and delete with and without routing.
                    seen_keys: set[tuple[str, str]] = set()
                    count = r.randint(12, 20)
                    for _ in range(count):
                        idx = r.choice(indices)
                        key, routing = key_and_routing(wid, r.randrange(250))
                        if (idx, key) in seen_keys:
                            continue
                        seen_keys.add((idx, key))
                        op_roll = r.random()
                        if op_roll < 0.12:
                            ops.append((idx, key, routing, "delete", None))
                        elif op_roll < 0.37:
                            ops.append((idx, key, routing, "update", seq_counter))
                        else:
                            ops.append((idx, key, routing, "index", seq_counter))
                    lines: list[str] = []
                    for idx, key, routing, op, val in ops:
                        meta: dict[str, Any] = {"_index": idx, "_id": key}
                        if routing is not None:
                            meta["routing"] = routing
                        lines.append(json.dumps({op: meta}))
                        if op == "index" and val is not None:
                            lines.append(json.dumps(doc_payload(val, wid, False)))
                        elif op == "update" and val is not None:
                            lines.append(json.dumps({"doc": doc_payload(val, wid, True), "doc_as_upsert": True}))
                    status, body = call(node_idx, "POST", "/_bulk", ("\n".join(lines) + "\n").encode())
                    if status == 200 and isinstance(body, dict) and len(body.get("items", [])) == len(ops):
                        items = [list(x.values())[0] for x in body.get("items", [])]
                    else:
                        items = [{"status": status}] * len(ops)
                else:
                    idx = r.choice(indices)
                    key, routing = key_and_routing(wid, r.randrange(250))
                    rq = routing_query(routing)
                    if roll < 0.55:
                        op = "delete"
                        val = None
                        status, body = call(node_idx, "DELETE", f"/{idx}/_doc/{key}{rq}")
                    elif roll < 0.75:
                        op = "update"
                        val = seq_counter
                        status, body = call(
                            node_idx,
                            "POST",
                            f"/{idx}/_update/{key}{rq}",
                            {"doc": doc_payload(val, wid, True), "doc_as_upsert": True},
                        )
                    else:
                        op = "index"
                        val = seq_counter
                        status, body = call(
                            node_idx,
                            "PUT",
                            f"/{idx}/_doc/{key}{rq}",
                            doc_payload(val, wid, False),
                        )
                    ops.append((idx, key, routing, op, val))
                    item_body = body if isinstance(body, dict) else {"raw": str(body)}
                    items = [dict(item_body, status=status)]

                statuses = [x.get("status", 0) for x in items]
                for item in items:
                    st = item.get("status", 0)
                    if st not in (200, 201, 404):
                        err = item.get("error") or (body.get("error") if isinstance(body, dict) else None)
                        client_err = body.get("client") if isinstance(body, dict) else None
                        note("why: " + json.dumps(err or client_err or "")[-90:])
                if 500 in statuses:
                    with lock:
                        stats["shown"] = stats.get("shown", 0) + 1
                        shown = stats["shown"]
                    if shown <= 12:
                        sample = (
                            body
                            if status != 200 or not isinstance(body, dict)
                            else [x for x in body.get("items", []) if list(x.values())[0].get("status") == 500][:1]
                        )
                        print("  500:", json.dumps(sample)[:500], flush=True)

                for (idx, key, routing, op, val), item in zip(ops, items):
                    st = item.get("status", 0)
                    ok = "_seq_no" in item and "error" not in item and (st in (200, 201) or (val is None and st == 404))
                    note(f"ack:{op}" if ok else f"refused:{op}:{st}")
                    if ok:
                        note("ack")
                    else:
                        note(f"refused {st}")
                    # An answer that never came leaves the write open: it may be applied later, even after
                    # a newer acknowledged write. Sequence numbers distinguish ordering.
                    entry = ledgers[wid].setdefault(
                        (idx, key),
                        {"acked": "never", "seq": -1, "term": -1, "routing": routing, "maybe": []},
                    )
                    if ok:
                        seq_no = int(item["_seq_no"])
                        term = int(item["_primary_term"]) if "_primary_term" in item else -1
                        if (
                            seq_no < entry["seq"]
                            or (seq_no == entry["seq"] and st != 404)
                            or (term >= 0 and entry["term"] >= 0 and term < entry["term"])
                        ):
                            with lock:
                                back.append(
                                    (idx, item.get("_shard", "?"), key, entry["term"], entry["seq"], term, seq_no, entry["acked"], val)
                                )
                        entry["acked"] = val
                        entry["seq"] = max(entry["seq"], seq_no)
                        if term >= 0:
                            entry["term"] = max(entry["term"], term)
                        with lock:
                            index_acks[idx] = index_acks.get(idx, 0) + 1
                    else:
                        entry["maybe"].append(val)

                if any(st not in (200, 201, 404) for st in statuses):
                    time.sleep(0.05)
            finally:
                with cond:
                    in_flight -= 1
                    if in_flight == 0:
                        cond.notify_all()

    def scan_copy(node_idx: int, idx: str, unit: str, is_split: bool) -> tuple[dict[str, list[tuple[Any, Any, int, int]]], int, bool]:
        if is_split:
            pref = f"_shards:{unit}|_only_local"
        elif new_supports_split:
            pref = "_only_local"
        else:
            pref = "_local"
        entries: dict[str, list[tuple[Any, Any, int, int]]] = {}
        raw_count = 0
        expected_total: int | None = None
        after: Any = None
        while True:
            query: dict[str, Any] = {
                "size": 1000,
                "sort": [{"_id": "asc"}],
                "seq_no_primary_term": True,
                "version": True,
                "track_total_hits": True,
            }
            if after is not None:
                query["search_after"] = after
            code, body = call(
                node_idx,
                "POST",
                f"/{idx}/_search?preference={urllib.parse.quote(pref, safe=':|')}",
                query,
                timeout=60.0,
            )
            if code != 200 or not isinstance(body, dict):
                print(
                    f"SEARCH-FAIL index={idx} shard={unit} node={node_idx} pref={pref} code={code} body={str(body)[:240]}",
                    flush=True,
                )
                return entries, raw_count, False
            shards_info = body.get("_shards", {})
            if shards_info.get("failed", 0) or (is_split and shards_info.get("successful") != 1):
                print(
                    f"SHARD-SEARCH-BAD index={idx} shard={unit} node={node_idx} _shards={shards_info}",
                    flush=True,
                )
                return entries, raw_count, False
            total_obj = body.get("hits", {}).get("total")
            if expected_total is None and isinstance(total_obj, dict):
                expected_total = total_obj.get("value")
            hits = body.get("hits", {}).get("hits", [])
            if not hits:
                break
            for hit in hits:
                raw_count += 1
                doc_id = str(hit["_id"])
                val = (
                    hit["_source"]["n"],
                    hit["_version"],
                    int(hit["_seq_no"]),
                    int(hit.get("_primary_term", -1)),
                )
                entries.setdefault(doc_id, []).append(val)
            after = hits[-1]["sort"]
        if expected_total is not None and raw_count != expected_total:
            print(
                f"SCAN-COUNT-MISMATCH index={idx} shard={unit} node={node_idx} scanned={raw_count} reported_total={expected_total}",
                flush=True,
            )
            return entries, raw_count, False
        return entries, raw_count, True

    def check(nodes: list[int], label: str) -> int:
        bad = 0
        print(f"check ({label}) on nodes {nodes}", flush=True)
        with lock:
            indices_to_check = list(active_indices)
            split_snapshot = set(split_indices)

        id_to_idx, idx_to_id, id_to_label = node_maps(nodes[0])
        if not id_to_idx:
            print(f"  failed to read _cat/nodes on node {nodes[0]}", flush=True)
            return 1

        rt = routing_table(nodes[0], indices_to_check)
        if rt is None:
            return 1

        def checkpoints_aligned(idx: str, shard_map: dict[str, list[dict[str, Any]]], is_split: bool) -> bool:
            if is_split:
                sc, sbody = call(nodes[0], "GET", f"/{idx}/_stats?level=shards", timeout=30.0)
                if sc != 200 or not isinstance(sbody, dict):
                    return False
                shards_obj = sbody.get("indices", {}).get(idx, {}).get("shards", {})
                for unit, copies in shard_map.items():
                    expected = [id_to_idx[str(c.get("node"))] for c in copies if str(c.get("node")) in id_to_idx]
                    raw_copies = shards_obj.get(unit, [])
                    by_node: dict[int, dict[str, Any]] = {}
                    for copy in raw_copies:
                        nid = str(copy.get("routing", {}).get("node", ""))
                        if nid in id_to_idx:
                            by_node[id_to_idx[nid]] = copy
                    if len(by_node) < len(expected):
                        return False
                    vals = set()
                    for nidx in expected:
                        seq = by_node.get(nidx, {}).get("seq_no")
                        if not isinstance(seq, dict):
                            return False
                        mx, lc = seq.get("max_seq_no"), seq.get("local_checkpoint")
                        if mx is None or lc is None or mx != lc:
                            return False
                        vals.add((mx, lc))
                    if len(vals) != 1:
                        return False
                return True
            vals = set()
            for nidx in [id_to_idx[str(c.get("node"))] for c in shard_map.get("0", []) if str(c.get("node")) in id_to_idx]:
                sc, sbody = call(nidx, "GET", f"/{idx}/_stats?level=shards", timeout=30.0)
                try:
                    seq = sbody["indices"][idx]["shards"]["0"][0]["seq_no"]
                    mx, lc = seq["max_seq_no"], seq["local_checkpoint"]
                except (KeyError, IndexError, TypeError):
                    return False
                if mx != lc:
                    return False
                vals.add((mx, lc))
            return len(vals) == 1

        for idx in indices_to_check:
            is_split_now = idx in split_snapshot
            if not checkpoints_aligned(idx, rt[idx], is_split_now):
                wait_until(
                    f"checkpoints aligned ({idx})",
                    lambda name=idx, sm=rt[idx], sp=is_split_now: checkpoints_aligned(name, sm, sp),
                    limit=15,
                )
            for i in nodes:
                rc, rbody = call(i, "POST", f"/{idx}/_refresh")
                if rc != 200 or (isinstance(rbody, dict) and rbody.get("_shards", {}).get("failed", 0)):
                    bad += 1
                    print(f"REFRESH-FAIL index={idx} node={i} code={rc} body={str(rbody)[:200]}", flush=True)

            shard_map = rt[idx]
            rows = cat_shards(nodes[0], idx)
            if rows is None:
                bad += 1
                continue

            # Cross-check _cluster/state routing_table with _cat/shards.
            rt_tuples: set[tuple[str, bool, str, str]] = set()
            for shard_str, copies in shard_map.items():
                for c in copies:
                    nid = str(c.get("node"))
                    rt_tuples.add((shard_str, bool(c.get("primary")), str(c.get("state")), id_to_label.get(nid, nid)))
            cat_tuples = {
                (str(r.get("shard")), r.get("prirep") == "p", str(r.get("state")), str(r.get("node")))
                for r in rows
            }
            if rt_tuples != cat_tuples:
                bad += 1
                print(
                    f"LAYOUT-MISMATCH index={idx} state_only={sorted(rt_tuples - cat_tuples)} cat_only={sorted(cat_tuples - rt_tuples)}",
                    flush=True,
                )

            is_split = idx in split_snapshot
            if is_split:
                units = sorted(shard_map.keys(), key=int)
            else:
                if not is_whole_layout(shard_map):
                    bad += 1
                    print(f"UNEXPECTED-LAYOUT index={idx} expected whole, got {format_layout(shard_map, id_to_label)}", flush=True)
                units = ["0"]

            unit_copies: dict[str, list[tuple[int, bool]]] = {}
            unit_primary: dict[str, int] = {}
            for unit in units:
                copies = shard_map.get(unit, [])
                seen_nodes: set[int] = set()
                parsed: list[tuple[int, bool]] = []
                for c in copies:
                    nid = str(c.get("node"))
                    state = str(c.get("state"))
                    primary = bool(c.get("primary"))
                    if state != "STARTED" or nid not in id_to_idx:
                        bad += 1
                        print(f"COPY-NOT-STARTED index={idx} shard={unit} node={id_to_label.get(nid, nid)} state={state} primary={primary}", flush=True)
                        continue
                    nidx = id_to_idx[nid]
                    if nidx in seen_nodes:
                        bad += 1
                        print(f"DOUBLED-COPY index={idx} shard={unit} node={nidx}", flush=True)
                        continue
                    seen_nodes.add(nidx)
                    parsed.append((nidx, primary))
                    if primary:
                        unit_primary[unit] = nidx
                if unit not in unit_primary:
                    bad += 1
                    print(f"NO-PRIMARY index={idx} shard={unit} copies={copies}", flush=True)
                unit_copies[unit] = parsed

            copy_docs: dict[tuple[str, int], dict[str, list[tuple[Any, Any, int, int]]]] = {}
            copy_counts: dict[tuple[str, int], int] = {}
            scan_failed = False
            for unit in units:
                for nidx, _ in unit_copies[unit]:
                    docs_map, raw_count, ok = scan_copy(nidx, idx, unit, is_split)
                    if not ok:
                        bad += 1
                        scan_failed = True
                    copy_docs[(unit, nidx)] = docs_map
                    copy_counts[(unit, nidx)] = raw_count
                    for doc_id, vals in docs_map.items():
                        if len(vals) > 1:
                            bad += 1
                            print(
                                f"DOUBLED index={idx} shard={unit} id={doc_id} node={nidx} copies={vals}",
                                flush=True,
                            )
            if scan_failed:
                continue

            # Verify no document exists in two shards (check primary copies and all copies).
            doc_locations: dict[str, dict[str, list[tuple[int, tuple[Any, Any, int, int]]]]] = {}
            for unit in units:
                for nidx, _ in unit_copies[unit]:
                    for doc_id, vals in copy_docs[(unit, nidx)].items():
                        doc_locations.setdefault(doc_id, {}).setdefault(unit, []).append((nidx, vals[0]))
            for doc_id, by_unit in doc_locations.items():
                if len(by_unit) > 1:
                    bad += 1
                    details = {u: [(n, {"n": v[0], "ver": v[1], "seq": v[2], "term": v[3]}) for n, v in locs] for u, locs in by_unit.items()}
                    print(f"DOUBLED index={idx} shards={sorted(by_unit.keys())} id={doc_id} locations={details}", flush=True)

            # Verify primary and replica counts and exact doc (n, version, seq, term) per shard.
            for unit in units:
                pri_node = unit_primary.get(unit)
                if pri_node is None:
                    continue
                pri_docs = copy_docs[(unit, pri_node)]
                pri_count = copy_counts[(unit, pri_node)]
                for nidx, is_pri in unit_copies[unit]:
                    if is_pri:
                        continue
                    rep_docs = copy_docs[(unit, nidx)]
                    rep_count = copy_counts[(unit, nidx)]
                    if rep_count != pri_count:
                        bad += 1
                        print(
                            f"COUNT-DIFF index={idx} shard={unit} primary_node={pri_node} primary_count={pri_count} "
                            f"replica_node={nidx} replica_count={rep_count}",
                            flush=True,
                        )
                    diff_ids = [k for k in set(pri_docs) | set(rep_docs) if pri_docs.get(k) != rep_docs.get(k)]
                    if diff_ids:
                        bad += 1
                        for k in diff_ids[:5]:
                            print(
                                f"COPY-DIFF index={idx} shard={unit} id={k} "
                                f"primary_node={pri_node} primary={pri_docs.get(k)} "
                                f"replica_node={nidx} replica={rep_docs.get(k)}",
                                flush=True,
                            )

            # Verify every ledger entry for this index against every copy.
            for ledger in ledgers:
                for (entry_idx, key), entry in ledger.items():
                    if entry_idx != idx:
                        continue
                    acked = None if entry["acked"] == "never" else entry["acked"]
                    found_units = sorted(doc_locations.get(key, {}).keys())
                    if len(found_units) > 1:
                        # Already flagged as DOUBLED across shards above.
                        continue
                    target_units = found_units if found_units else (["0"] if not is_split else [])
                    if not target_units:
                        if acked is not None and None not in entry["maybe"]:
                            bad += 1
                            tag = "LOST" if bad < 30 else "."
                            print(
                                f"{tag} index={idx} shard=? id={key} node=all routing={entry['routing']} "
                                f"actual=None acked=(n={entry['acked']},seq={entry['seq']},term={entry['term']}) "
                                f"open={entry['maybe'][-5:]}",
                                flush=True,
                            )
                        continue
                    for unit in target_units:
                        for nidx, _ in unit_copies[unit]:
                            vals = copy_docs[(unit, nidx)].get(key)
                            doc = vals[0] if vals else None
                            if doc is None:
                                ok = acked is None or None in entry["maybe"]
                            else:
                                exact = (
                                    doc[0] == acked
                                    and doc[2] == entry["seq"]
                                    and (entry["term"] < 0 or doc[3] < 0 or doc[3] == entry["term"])
                                )
                                later_maybe = doc[2] > entry["seq"] and doc[0] in entry["maybe"]
                                ok = exact or later_maybe
                                if ok and doc[2] > entry["seq"] >= 0:
                                    late.add((idx, key))
                            if not ok:
                                bad += 1
                                if doc is None:
                                    kind = "LOST"
                                elif doc[2] < entry["seq"] or (acked is None and doc[2] <= entry["seq"]):
                                    kind = "OLD"
                                else:
                                    kind = "MISMATCH"
                                tag = kind if bad < 30 else "."
                                actual_str = (
                                    "None"
                                    if doc is None
                                    else f"(n={doc[0]},ver={doc[1]},seq={doc[2]},term={doc[3]})"
                                )
                                print(
                                    f"{tag} index={idx} shard={unit} id={key} node={nidx} routing={entry['routing']} "
                                    f"actual={actual_str} acked=(n={entry['acked']},seq={entry['seq']},term={entry['term']}) "
                                    f"open={entry['maybe'][-5:]}",
                                    flush=True,
                                )

            # Check _stats?level=shards counts and checkpoints per copy.
            if is_split:
                sc, sbody = call(nodes[0], "GET", f"/{idx}/_stats?level=shards", timeout=60.0)
                if sc != 200 or not isinstance(sbody, dict):
                    bad += 1
                    print(f"STATS-FAIL index={idx} node={nodes[0]} code={sc} body={str(sbody)[:200]}", flush=True)
                else:
                    shards_obj = sbody.get("indices", {}).get(idx, {}).get("shards", {})
                    for unit in units:
                        raw_copies = shards_obj.get(unit, [])
                        by_node: dict[int, dict[str, Any]] = {}
                        for copy in raw_copies:
                            nid = str(copy.get("routing", {}).get("node", ""))
                            if nid in id_to_idx:
                                by_node[id_to_idx[nid]] = copy
                        if len(raw_copies) != len(unit_copies[unit]):
                            bad += 1
                            print(
                                f"STATS-EXTRA-COPIES index={idx} shard={unit} stats_copies={len(raw_copies)} expected={len(unit_copies[unit])}",
                                flush=True,
                            )
                        checkpoints = []
                        for nidx, is_pri in unit_copies[unit]:
                            copy = by_node.get(nidx)
                            if copy is None:
                                bad += 1
                                print(f"STATS-MISSING index={idx} shard={unit} node={nidx} primary={is_pri}", flush=True)
                                continue
                            s_docs = copy.get("docs", {}).get("count")
                            if s_docs != copy_counts[(unit, nidx)]:
                                bad += 1
                                print(
                                    f"STATS-COUNT-DIFF index={idx} shard={unit} node={nidx} stats_docs={s_docs} scanned={copy_counts[(unit, nidx)]}",
                                    flush=True,
                                )
                            seq = copy.get("seq_no", {})
                            max_s = seq.get("max_seq_no")
                            loc_s = seq.get("local_checkpoint")
                            glob_s = seq.get("global_checkpoint")
                            checkpoints.append((nidx, max_s, loc_s, glob_s))
                        if len({c[1:3] for c in checkpoints}) > 1 or any(m != l for _, m, l, _ in checkpoints):
                            bad += 1
                            print(f"CHECKPOINT-DIFF index={idx} shard={unit} (node,max,local,global)={checkpoints}", flush=True)
            else:
                checkpoints = []
                cp_ok = True
                for nidx, _ in unit_copies["0"]:
                    sc, sbody = call(nidx, "GET", f"/{idx}/_stats?level=shards", timeout=60.0)
                    try:
                        copy = sbody["indices"][idx]["shards"]["0"][0]
                        s_docs = copy["docs"]["count"]
                        if s_docs != copy_counts[("0", nidx)]:
                            bad += 1
                            print(
                                f"STATS-COUNT-DIFF index={idx} shard=0 node={nidx} stats_docs={s_docs} scanned={copy_counts[('0', nidx)]}",
                                flush=True,
                            )
                        seq = copy["seq_no"]
                        checkpoints.append((nidx, seq["max_seq_no"], seq["local_checkpoint"], seq["global_checkpoint"]))
                    except (KeyError, IndexError, TypeError):
                        cp_ok = False
                        print(f"STATS-MISSING index={idx} shard=0 node={nidx} code={sc} body={str(sbody)[:200]}", flush=True)
                if not cp_ok or not checkpoints:
                    bad += 1
                elif (
                    len({c[1:3] for c in checkpoints}) > 1
                    or any(max_s != loc for _, max_s, loc, _ in checkpoints)
                    or max(c[3] for c in checkpoints) != checkpoints[0][1]
                ):
                    bad += 1
                    print(f"CHECKPOINT-DIFF index={idx} shard=0 (node,max,local,global)={checkpoints}", flush=True)

            # Index-wide _count, _search, aggregation, geo_shape, and phrase checks from every node.
            expected_total = sum(copy_counts[(u, unit_primary[u])] for u in units if u in unit_primary)
            for i in nodes:
                cc, cbody = call(i, "GET", f"/{idx}/_count", timeout=60.0)
                cval = cbody.get("count") if cc == 200 and isinstance(cbody, dict) else None
                if cval != expected_total:
                    bad += 1
                    print(f"INDEX-COUNT-DIFF index={idx} node={i} _count={cval} expected={expected_total}", flush=True)

                ac, abody = call(
                    i,
                    "POST",
                    f"/{idx}/_search",
                    {
                        "size": 0,
                        "track_total_hits": True,
                        "aggs": {
                            "by_writer": {"terms": {"field": "w", "size": 100}},
                            "total_docs": {"value_count": {"field": "n"}},
                        },
                    },
                    timeout=60.0,
                )
                if ac != 200 or not isinstance(abody, dict):
                    bad += 1
                    print(f"AGG-FAIL index={idx} node={i} code={ac} body={str(abody)[:200]}", flush=True)
                else:
                    total_obj = abody.get("hits", {}).get("total", {})
                    h_total = total_obj.get("value")
                    h_rel = total_obj.get("relation")
                    aggs = abody.get("aggregations", {})
                    v_count = aggs.get("total_docs", {}).get("value")
                    buckets = aggs.get("by_writer", {}).get("buckets", [])
                    b_sum = sum(int(b.get("doc_count", 0)) for b in buckets)
                    if h_total != expected_total or h_rel != "eq" or v_count != expected_total or b_sum != expected_total:
                        bad += 1
                        print(
                            f"AGG-DIFF index={idx} node={i} hits_total={h_total}({h_rel}) "
                            f"value_count={v_count} terms_sum={b_sum} expected={expected_total}",
                            flush=True,
                        )

                for qlabel, q in (
                    ("shapes", {"geo_shape": {"g": {"shape": {"type": "envelope", "coordinates": [[-1, 3], [93, -1]]}}}}),
                    ("phrases", {"match_phrase": {"t": "text number"}}),
                ):
                    qc, qbody = call(
                        i,
                        "POST",
                        f"/{idx}/_search",
                        {"size": 0, "track_total_hits": True, "query": q},
                        timeout=60.0,
                    )
                    qval = qbody.get("hits", {}).get("total", {}).get("value") if qc == 200 and isinstance(qbody, dict) else None
                    if qval != expected_total:
                        bad += 1
                        print(f"QUERY-DIFF index={idx} node={i} query={qlabel} found={qval} expected={expected_total}", flush=True)

            per_shard = ", ".join(f"s{u}={copy_counts.get((u, unit_primary[u]), '?')}" for u in units if u in unit_primary)
            print(f"  {idx} (split={is_split}): {expected_total} docs [{per_shard}]", flush=True)
        return bad

    def leader() -> str:
        code, nodes = call(1, "GET", "/_cat/nodes?format=json&h=name,cluster_manager")
        if code != 200 or not isinstance(nodes, list):
            return ""
        return next((n["name"] for n in nodes if n.get("cluster_manager") == "*"), "")

    def settled(old_nodes: list[int]) -> bool:
        """Green, or every copy that is missing belongs on a node that still runs the old version."""
        old_names = {f"quorix-{j}" for j in old_nodes}
        for k in (1, 2, 3):
            code, health = call(k, "GET", "/_cluster/health")
            if code != 200 or not isinstance(health, dict):
                return False
            status = health.get("status")
            if status == "green":
                continue
            sc, rows = call(k, "GET", "/_cat/shards?format=json&h=index,prirep,state,node")
            if sc != 200 or not isinstance(rows, list):
                return False
            not_started = [x for x in rows if x.get("state") != "STARTED"]
            if (
                status != "yellow"
                or not old_nodes
                or not not_started
                or any(x.get("prirep") != "r" or x.get("node") not in old_names for x in not_started)
            ):
                return False
        return True

    def finish(bad: int, threads: list[threading.Thread]) -> int:
        if threads:
            stop_writers(threads)
        if back:
            bad += 1
            print(
                "SEQUENCE-OR-TERM-BACK (index, shard, id, old_term, old_seq, new_term, new_seq, old_val, new_val):",
                back[:10],
                flush=True,
            )
        summary_lines = [
            f"unanswered writes applied after a later acknowledged one or standing alone: {len(late)}",
            json.dumps(stats, indent=1),
        ]
        mem_res = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.MemUsage}}"],
            capture_output=True,
            text=True,
        )
        if mem_res.returncode == 0:
            mem_lines = [line for line in mem_res.stdout.splitlines() if args.project in line]
            if mem_lines:
                summary_lines.append("\n".join(mem_lines))
        verdict = f"seed {args.seed} OK" if not bad else f"seed {args.seed} {bad} PROBLEMS"
        summary_lines.append(verdict)
        report = "\n".join(summary_lines)
        print(report, flush=True)
        if args.log_dir:
            out_dir = Path(args.log_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"summary-seed-{args.seed}.txt").write_text(report + "\n")
            for idx in (1, 2, 3, 4):
                logs = subprocess.run(["docker", "logs", container_name(idx)], capture_output=True, text=True)
                if logs.returncode == 0:
                    (out_dir / f"seed-{args.seed}-quorix-{idx}.log").write_text(logs.stdout + logs.stderr)
        if not bad or not args.keep_on_fail:
            dc("down", "-v")
        return 1 if bad else 0

    dc("down", "-v")
    up_res = dc("up", "-d", "--wait", "quorix-1", "quorix-2", "quorix-3")
    print("up", up_res.returncode, up_res.stderr[-300:] if up_res.returncode else "", flush=True)
    bad = 0 if up_res.returncode == 0 else 1
    threads: list[threading.Thread] = []

    if bad == 0:
        for name, shards, replicas in BASE_INDICES + PRE_MULTI_INDICES:
            if not create_index(name, shards, replicas):
                bad += 1

    if bad == 0 and not wait_until("initial green", lambda: is_green(1), limit=args.wait_limit):
        bad += 1
    if bad != 0:
        return finish(bad, threads)

    _, _, id_to_label = node_maps(1)
    init_rt = routing_table(1, [name for name, _, _ in PRE_MULTI_INDICES])
    if init_rt is None:
        return finish(1, threads)

    old_tag_is_106_plus = image_version_at_least(args.old_image, (1, 0, 6))
    old_observed_split = any(not is_whole_layout(init_rt[name]) for name, _, _ in PRE_MULTI_INDICES)
    old_is_split = old_tag_is_106_plus or old_observed_split
    for name, _, _ in PRE_MULTI_INDICES:
        print(f"initial layout {name}: {format_layout(init_rt[name], id_to_label)}", flush=True)
        if old_is_split and (old_tag_is_106_plus or not is_whole_layout(init_rt[name])):
            split_indices.add(name)
    print(f"old_image={args.old_image} old_is_split={old_is_split} (tag_106_plus={old_tag_is_106_plus}, observed_split={old_observed_split})", flush=True)

    threads = [threading.Thread(target=writer, args=(w,), daemon=True) for w in range(args.writers)]
    for t in threads:
        t.start()
    time.sleep(5)

    if args.new_image != args.old_image:
        wait_until("cluster manager", lambda: bool(leader()), limit=args.wait_limit)
        first = leader()
        order = sorted((1, 2, 3), key=lambda j: f"quorix-{j}" == first)
        print("cluster manager", first, "upgrade order", order, flush=True)
        for pos, j in enumerate(order):
            env[f"IMG{j}"] = args.new_image
            res = dc("up", "-d", "--no-deps", "--wait", f"quorix-{j}")
            print(f"upgraded node {j} rc={res.returncode}", flush=True)
            if res.returncode != 0:
                bad += 1
                print(res.stderr[-400:], flush=True)
                break
            if not wait_until("settled after upgrade", lambda rem=order[pos + 1 :]: settled(rem), limit=args.wait_limit):
                bad += 1
                break
            time.sleep(4)
            if pos == 0:
                k = order[1]
                node_cmd(k, "kill", "-s", "KILL")
                time.sleep(8)
                node_cmd(k, "start")
                print(f"old node {k} killed and started beside new node", flush=True)
                if not wait_until("settled with old and new nodes", lambda rem=order[1:]: settled(rem), limit=args.wait_limit):
                    bad += 1
                    break
                time.sleep(5)
                node_cmd(k, "kill", "-s", "KILL")
                time.sleep(3)
                node_cmd(k, "start")
                if not wait_until("settled after second crash of old node", lambda rem=order[1:]: settled(rem), limit=args.wait_limit):
                    bad += 1
                    break
                sc, rows = call(1, "GET", "/_cat/shards?format=json&h=index,prirep,state,node")
                if sc == 200 and isinstance(rows, list):
                    print("  not started:", [x for x in rows if x.get("state") != "STARTED"], flush=True)
        vc, vnodes = call(1, "GET", "/_cat/nodes?format=json&h=name,version")
        if vc == 200 and isinstance(vnodes, list):
            print("versions", [(n.get("name"), n.get("version")) for n in vnodes], flush=True)
        if bad == 0:
            bad += check_images((1, 2, 3), args.new_image)
        if bad != 0:
            return finish(bad, threads)

    # Check that pre-upgrade indices on an old image without split shards stayed whole after upgrade.
    _, _, id_to_label = node_maps(1)
    post_rt = routing_table(1, [name for name, _, _ in PRE_MULTI_INDICES])
    if post_rt is None:
        return finish(1, threads)
    if not old_is_split:
        for name, _, _ in PRE_MULTI_INDICES:
            print(f"post-upgrade layout {name}: {format_layout(post_rt[name], id_to_label)}", flush=True)
            if not is_whole_layout(post_rt[name]):
                bad += 1
                print(f"PRE-UPGRADE-SPLIT index={name} should stay whole after upgrade", flush=True)
        if bad != 0:
            return finish(bad, threads)

    # Wait until the cluster raises its placement version to support split shards (unless image predates it).
    probe_state = {"status": "waiting", "reason": ""}

    def placement_ready() -> bool:
        st, reason = probe_convert_support(1)
        probe_state["status"] = st
        probe_state["reason"] = reason
        return st in ("ready", "unsupported")

    if not wait_until("placement version ready", placement_ready, limit=args.wait_limit):
        print(f"  last placement probe: {probe_state}", flush=True)
        return finish(1, threads)
    print(f"placement probe: {probe_state['status']} ({probe_state['reason']})", flush=True)
    new_supports_split = probe_state["status"] == "ready"

    if new_supports_split:
        for name, shards, replicas in POST_SPLIT_INDICES:
            if not create_index(name, shards, replicas):
                return finish(1, threads)
            split_indices.add(name)
        if not wait_until("split indices green", lambda: all(is_green(j) for j in (1, 2, 3)), limit=args.wait_limit):
            return finish(1, threads)
        split_names = [name for name, _, _ in POST_SPLIT_INDICES]
        s_rt = routing_table(1, split_names)
        _, _, id_to_label = node_maps(1)
        if s_rt is None:
            return finish(1, threads)
        for name in split_names:
            primaries = primary_nodes_of(s_rt[name])
            distinct_nodes = {id_to_label.get(str(n), str(n)) for n in primaries.values() if n is not None}
            print(f"split layout {name}: {format_layout(s_rt[name], id_to_label)}", flush=True)
            if len(distinct_nodes) < 2:
                print(
                    f"PRIMARIES-NOT-SPREAD index={name} primaries={primaries}",
                    flush=True,
                )
                return finish(1, threads)
            if not is_index_already_split(1, name):
                return finish(1, threads)
        with lock:
            active_indices.extend(split_names)

        if not old_is_split:
            # Ensure writers are actively writing into CONVERT_INDEX before converting it in place.
            with lock:
                before_acks = index_acks.get(CONVERT_INDEX, 0)
            if not wait_until(
                f"writes into {CONVERT_INDEX} before conversion",
                lambda: index_acks.get(CONVERT_INDEX, 0) >= before_acks + 20,
                limit=args.wait_limit,
            ):
                return finish(1, threads)
            print(f"converting {CONVERT_INDEX} while writers are active", flush=True)
            cc, cbody = call(1, "POST", f"/{CONVERT_INDEX}/_convert_shards?wait_for_completion=true", timeout=180.0)
            print(f"convert {CONVERT_INDEX}: {cc} {json.dumps(cbody)[:300]}", flush=True)
            if (
                cc != 200
                or not isinstance(cbody, dict)
                or cbody.get("acknowledged") is not True
                or cbody.get("index") != CONVERT_INDEX
            ):
                return finish(1, threads)
            if not wait_until(f"{CONVERT_INDEX} green after convert", lambda: all(is_green(j) for j in (1, 2, 3)), limit=args.wait_limit):
                return finish(1, threads)
            if not is_index_already_split(1, CONVERT_INDEX):
                return finish(1, threads)
            split_indices.add(CONVERT_INDEX)
            conv_rt = routing_table(1, [CONVERT_INDEX, KEEP_WHOLE_INDEX])
            _, _, id_to_label = node_maps(1)
            if conv_rt is None:
                return finish(1, threads)
            print(f"converted layout {CONVERT_INDEX}: {format_layout(conv_rt[CONVERT_INDEX], id_to_label)}", flush=True)
            print(f"kept-whole layout {KEEP_WHOLE_INDEX}: {format_layout(conv_rt[KEEP_WHOLE_INDEX], id_to_label)}", flush=True)
            if not is_whole_layout(conv_rt[KEEP_WHOLE_INDEX]):
                print(f"UNEXPECTED-SPLIT index={KEEP_WHOLE_INDEX} must stay whole", flush=True)
                return finish(1, threads)

    for round_no in range(args.rounds):
        i = rnd.choice([1, 2, 3])
        action = rnd.choice(["kill", "kill", "pause", "stop", "net"])
        print(f"round {round_no}: {action} node {i}", flush=True)
        if action in ("kill", "stop"):
            node_cmd(i, "kill", "-s", "KILL") if action == "kill" else node_cmd(i, "stop")
            time.sleep(rnd.choice([1, 4, 12]))
            node_cmd(i, "start")
        elif action == "pause":
            node_cmd(i, "pause")
            time.sleep(rnd.choice([2, 8, 15]))
            node_cmd(i, "unpause")
        else:
            cname = container_name(i)
            disc = subprocess.run(["docker", "network", "disconnect", network, cname], capture_output=True, text=True)
            if disc.returncode != 0:
                print(f"  network disconnect failed: {disc.stderr.strip()[:240]}", flush=True)
            time.sleep(rnd.choice([3, 10]))
            conn = subprocess.run(
                ["docker", "network", "connect", "--alias", f"quorix-{i}", network, cname],
                capture_output=True,
                text=True,
            )
            if conn.returncode != 0:
                print(f"  network connect failed: {conn.stderr.strip()[:240]}", flush=True)
        if not wait_until("green again", lambda: all(is_green(j, require_idle=True) for j in (1, 2, 3)), limit=args.wait_limit):
            bad += 1
            return finish(bad, threads)
        pause_writers()
        if not wait_until("green at rest", lambda: all(is_green(j, require_idle=True) for j in (1, 2, 3)), limit=args.wait_limit):
            bad += 1
            return finish(bad, threads)
        bad += check([1, 2, 3], f"round {round_no}")
        if bad != 0 or back:
            return finish(bad, threads)
        resume_writers()

    print("add node 4", flush=True)
    add_res = dc("up", "-d", "--wait", "quorix-4")
    print("node 4 rc=", add_res.returncode, add_res.stderr[-300:] if add_res.returncode else "", flush=True)
    if add_res.returncode != 0:
        return finish(1, threads)
    bad += check_images((4,), args.new_image)
    if bad != 0:
        return finish(bad, threads)
    with lock:
        up.add(4)
    for idx in INDICES:
        call(1, "PUT", f"/{idx}/_settings", {"index": {"number_of_replicas": 3}})
    if not wait_until(
        "green with four nodes",
        lambda: (
            lambda res: res[0] == 200
            and isinstance(res[1], dict)
            and res[1].get("status") == "green"
            and res[1].get("number_of_nodes") == 4
        )(call(4, "GET", "/_cluster/health")),
        limit=args.wait_limit,
    ):
        return finish(1, threads)

    time.sleep(3)
    pause_writers()
    if not wait_until("green at rest", lambda: all(is_green(j, require_idle=True) for j in (1, 2, 3, 4)), limit=args.wait_limit):
        return finish(1, threads)
    bad += check([1, 2, 3, 4], "after node 4")
    if bad != 0 or back:
        return finish(bad, threads)

    # Resume writes through the full kill-and-restart so in-flight writes face a full crash.
    print("restart everything", flush=True)
    resume_writers()
    time.sleep(1)
    kill_res = dc("kill", "-s", "KILL")
    if kill_res.returncode != 0:
        print("full kill reported:", kill_res.stderr[-300:], flush=True)
    # `up` skips a container that is still listed as running, so every node has to be down first.
    if not wait_until("all nodes down", lambda: not any(is_running(j) for j in (1, 2, 3, 4)), limit=60):
        print_states()
        return finish(bad + 1, threads)
    restart_res = dc("up", "-d", "--wait")
    if restart_res.returncode != 0:
        bad += 1
        print("full restart failed:", restart_res.stderr[-1500:], flush=True)
        print_states()
    if not wait_until("green after full crash", lambda: all(is_green(j, require_idle=True) for j in (1, 2, 3, 4)), limit=args.wait_limit):
        bad += 1
    if bad == 0:
        time.sleep(2)
    stop_writers(threads)
    threads = []
    if bad == 0 and not wait_until(
        "green at rest after full crash",
        lambda: all(is_green(j, require_idle=True) for j in (1, 2, 3, 4)),
        limit=args.wait_limit,
    ):
        bad += 1
    if bad == 0:
        bad += check([1, 2, 3, 4], "after full restart")
    return finish(bad, threads)


if __name__ == "__main__":
    raise SystemExit(main())
