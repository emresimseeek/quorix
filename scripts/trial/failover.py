"""Rolling-upgrade and failover trial for a four-node Quorix cluster.

Writers keep a strict per-writer ledger (acked, seq, maybe) while nodes are upgraded one by one
from --old-image to --new-image, then killed, paused, stopped, disconnected, joined by a fourth
node, and killed and restarted together. Every node must hold the last acknowledged state.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from common import http_call, wait_until

INDICES = ("ta", "tb", "tc")


def shape(value: int) -> dict[str, Any]:
    x = value % 90
    return {"type": "polygon", "coordinates": [[[x, 0], [x + 2, 0], [x, 2], [x, 0]]]}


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

    def is_green(idx: int) -> bool:
        code, body = call(idx, "GET", "/_cluster/health")
        return code == 200 and isinstance(body, dict) and body.get("status") == "green"

    up: set[int] = {1, 2, 3}
    stop = threading.Event()
    ledgers: list[dict[tuple[str, str], dict[str, Any]]] = [{} for _ in range(args.writers)]
    back: list[tuple[str, str, Any, int, Any, int]] = []
    late: set[tuple[str, str]] = set()
    stats: dict[str, int] = {}
    lock = threading.Lock()

    def note(key: str) -> None:
        with lock:
            stats[key] = stats.get(key, 0) + 1

    def writer(wid: int) -> None:
        r = random.Random(args.seed * 100 + wid)
        seq_counter = 0
        while not stop.is_set():
            seq_counter += 1
            with lock:
                live = tuple(up)
            node_idx = r.choice(live)
            idx = r.choice(INDICES)
            bulk = r.random() < 0.4
            ops: list[tuple[str, int | None]] = []
            for _ in range(20 if bulk else 1):
                key = f"w{wid}-{r.randrange(400)}"
                if any(o[0] == key for o in ops):
                    continue
                ops.append((key, None if r.random() < 0.1 else seq_counter))
            if bulk:
                lines = []
                for key, val in ops:
                    lines.append(json.dumps({"delete" if val is None else "index": {"_index": idx, "_id": key}}))
                    if val is not None:
                        lines.append(json.dumps({"n": val, "w": wid, "t": f"text number {val}", "g": shape(val)}))
                status, body = call(node_idx, "POST", "/_bulk", ("\n".join(lines) + "\n").encode())
                if status == 200 and isinstance(body, dict):
                    items = [list(x.values())[0] for x in body.get("items", [])]
                else:
                    items = [{"status": status}] * len(ops)
            else:
                key, val = ops[0]
                if val is None:
                    status, body = call(node_idx, "DELETE", f"/{idx}/_doc/{key}")
                else:
                    status, body = call(
                        node_idx,
                        "PUT",
                        f"/{idx}/_doc/{key}",
                        {"n": val, "w": wid, "t": f"text number {val}", "g": shape(val)},
                    )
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

            for (key, val), item in zip(ops, items):
                st = item.get("status", 0)
                ok = "_seq_no" in item and "error" not in item and (st in (200, 201) or (val is None and st == 404))
                note("ack" if ok else f"refused {st}")
                # An answer that never came leaves the write open: it may be applied at any later time,
                # also after a newer write that was acknowledged. The sequence number tells which is last.
                entry = ledgers[wid].setdefault((idx, key), {"acked": "never", "seq": -1, "maybe": []})
                if ok:
                    # A delete that finds nothing is no operation: it reports the highest number of the shard.
                    if item["_seq_no"] < entry["seq"] or (item["_seq_no"] == entry["seq"] and st != 404):
                        back.append((idx, key, entry["acked"], entry["seq"], val, item["_seq_no"]))
                    entry["acked"] = val
                    entry["seq"] = max(entry["seq"], item["_seq_no"])
                else:
                    entry["maybe"].append(val)

            if any(st not in (200, 201, 404) for st in statuses):
                time.sleep(0.05)

    def check(nodes: list[int]) -> int:
        bad = 0
        for idx in INDICES:
            for i in nodes:
                call(i, "POST", f"/{idx}/_refresh")
            docs: list[dict[str, tuple[Any, Any, Any]]] = []
            for i in nodes:
                found: dict[str, tuple[Any, Any, Any]] = {}
                after = None
                while True:
                    query: dict[str, Any] = {
                        "size": 1000,
                        "sort": [{"_id": "asc"}],
                        "seq_no_primary_term": True,
                        "version": True,
                    }
                    if after is not None:
                        query["search_after"] = after
                    code, body = call(i, "POST", f"/{idx}/_search?preference=_local", query, timeout=60.0)
                    if code != 200 or not isinstance(body, dict):
                        print(f"search failed node {i} {idx}: {code} {str(body)[:200]}", flush=True)
                        bad += 1
                        break
                    hits = body.get("hits", {}).get("hits", [])
                    if not hits:
                        break
                    for hit in hits:
                        found[hit["_id"]] = (hit["_source"]["n"], hit["_version"], hit["_seq_no"])
                    after = hits[-1]["sort"]
                docs.append(found)

            for i, node_docs in zip(nodes[1:], docs[1:]):
                diff_ids = [k for k in set(node_docs) | set(docs[0]) if node_docs.get(k) != docs[0].get(k)]
                if diff_ids:
                    bad += 1
                    sample = [(k, docs[0].get(k), node_docs.get(k)) for k in diff_ids[:3]]
                    print(f"{idx}: nodes {nodes[0]} and {i} differ in {len(diff_ids)}: {sample}", flush=True)

            for i, node_docs in zip(nodes, docs):
                for ledger in ledgers:
                    for (entry_idx, key), entry in ledger.items():
                        if entry_idx != idx:
                            continue
                        doc = node_docs.get(key)
                        acked = None if entry["acked"] == "never" else entry["acked"]
                        if doc is None:
                            ok = acked is None or None in entry["maybe"]
                        else:
                            ok = (doc[0] == acked and doc[2] == entry["seq"]) or (
                                doc[2] > entry["seq"] and doc[0] in entry["maybe"]
                            )
                        if ok and doc is not None and doc[2] > entry["seq"] >= 0:
                            late.add((idx, key))
                        if not ok:
                            bad += 1
                            tag = "LOST" if bad < 20 else "."
                            print(
                                f"{tag} node {i} {idx} {key} has (n, version, seq) {doc} "
                                f"acknowledged {entry['acked']} seq {entry['seq']} open {entry['maybe'][-5:]}",
                                flush=True,
                            )

            for label, q in (
                ("shapes", {"geo_shape": {"g": {"shape": {"type": "envelope", "coordinates": [[-1, 3], [93, -1]]}}}}),
                ("phrases", {"match_phrase": {"t": "text number"}}),
            ):
                counts = []
                for i in nodes:
                    code, body = call(
                        i,
                        "POST",
                        f"/{idx}/_search?preference=_local",
                        {"size": 0, "track_total_hits": True, "query": q},
                        timeout=60.0,
                    )
                    val = body.get("hits", {}).get("total", {}).get("value") if code == 200 and isinstance(body, dict) else None
                    counts.append(val)
                if any(val != len(docs[0]) for val in counts):
                    bad += 1
                    print(f"{idx}: {label} found on nodes {counts}, expected {len(docs[0])}", flush=True)

            checkpoints = []
            cp_ok = True
            for i in nodes:
                code, body = call(i, "GET", f"/{idx}/_stats?level=shards")
                try:
                    seq = body["indices"][idx]["shards"]["0"][0]["seq_no"]
                    checkpoints.append((i, seq["max_seq_no"], seq["local_checkpoint"], seq["global_checkpoint"]))
                except (KeyError, IndexError, TypeError):
                    cp_ok = False
                    print(f"{idx}: missing shard stats on node {i}: {code} {str(body)[:200]}", flush=True)
            if not cp_ok or not checkpoints:
                bad += 1
            elif (
                len({c[1:3] for c in checkpoints}) > 1
                or any(max_s != loc for _, max_s, loc, _ in checkpoints)
                or max(c[3] for c in checkpoints) != checkpoints[0][1]
            ):
                bad += 1
                print(f"{idx}: checkpoints behind (node, max, local, global): {checkpoints}", flush=True)
            print(f"  {idx}: {len(docs[0])} documents on nodes {nodes}", flush=True)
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

    dc("down", "-v")
    up_res = dc("up", "-d", "--wait", "quorix-1", "quorix-2", "quorix-3")
    print("up", up_res.returncode, up_res.stderr[-300:] if up_res.returncode else "", flush=True)
    bad = 0 if up_res.returncode == 0 else 1

    if bad == 0:
        for idx, rep in (("ta", 2), ("tb", 1), ("tc", 2)):
            code, body = call(
                1,
                "PUT",
                f"/{idx}",
                {
                    "settings": {"number_of_replicas": rep},
                    "mappings": {"properties": {"g": {"type": "geo_shape"}, "t": {"type": "text", "index_phrases": True}}},
                },
            )
            print(idx, code, str(body)[:200], flush=True)
            if code != 200:
                bad += 1

    if not wait_until("initial green", lambda: is_green(1), limit=args.wait_limit):
        bad += 1

    threads = [threading.Thread(target=writer, args=(w,), daemon=True) for w in range(args.writers)]
    for t in threads:
        t.start()
    time.sleep(5)

    if bad == 0 and args.new_image != args.old_image:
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
        if not wait_until("green again", lambda: all(is_green(j) for j in (1, 2, 3)), limit=args.wait_limit):
            bad += 1
            break

    print("add node 4", flush=True)
    add_res = dc("up", "-d", "--wait", "quorix-4")
    print("node 4 rc=", add_res.returncode, add_res.stderr[-300:] if add_res.returncode else "", flush=True)
    if add_res.returncode != 0:
        bad += 1
    else:
        bad += check_images((4,), args.new_image)
        with lock:
            up.add(4)
        for idx in INDICES:
            call(1, "PUT", f"/{idx}/_settings", {"index": {"number_of_replicas": 3}})
        if not wait_until(
            "green with four copies",
            lambda: (
                lambda res: res[0] == 200
                and isinstance(res[1], dict)
                and res[1].get("status") == "green"
                and res[1].get("number_of_nodes") == 4
            )(call(4, "GET", "/_cluster/health")),
            limit=args.wait_limit,
        ):
            bad += 1

    time.sleep(3)
    stop.set()
    for t in threads:
        t.join(timeout=30)

    if not wait_until("green at rest", lambda: is_green(1), limit=args.wait_limit):
        bad += 1
    bad += check([1, 2, 3, 4])

    print("restart everything", flush=True)
    dc("kill", "-s", "KILL")
    restart_res = dc("up", "-d", "--wait")
    if restart_res.returncode != 0:
        bad += 1
        print("full restart failed:", restart_res.stderr[-300:], flush=True)
    if not wait_until("green after full crash", lambda: all(is_green(j) for j in (1, 2, 3, 4)), limit=args.wait_limit):
        bad += 1
    bad += check([1, 2, 3, 4])

    if back:
        bad += 1
        print("sequence number went back for acknowledged writes", back[:5], flush=True)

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

    if not bad or not args.keep_on_fail:
        dc("down", "-v")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
