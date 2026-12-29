#!/usr/bin/env python3
"""Measure _update_by_query, _reindex, and _delete_by_query on a 1-node container.

Runs OpenSearch and Quorix in turn (`os`, `qx`, `os`, `qx`, ...) and writes
raw measurements to `<out-dir>/byquery.json`.
"""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

http.client._MAXHEADERS = 100000

CONTAINER_NAME = "quorix-compare-byq"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def req(
    base: str,
    method: str,
    path: str,
    body: Any = None,
    content_type: str = "application/json",
    timeout: int = 180,
) -> Any:
    data = None
    headers: Dict[str, str] = {}
    if body is not None:
        data = body if isinstance(body, (bytes, bytearray)) else body.encode("utf-8")
        headers["Content-Type"] = content_type
    r = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {path} -> HTTP {e.code}: {raw[:500]}")


def wait_up(base: str, timeout: int = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            st, body = req(base, "GET", "/_cluster/health", timeout=5)
            if st == 200 and body.get("number_of_nodes") == 1:
                return
        except Exception:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"1-node cluster did not become ready at {base}")


def seed(base: str, index: str, total: int) -> None:
    st, _ = req(
        base,
        "PUT",
        f"/{index}",
        json.dumps({"settings": {"number_of_shards": 1, "number_of_replicas": 0}}),
    )
    assert st == 200
    batch = 5000
    for start in range(0, total, batch):
        end = min(start + batch, total)
        parts: List[str] = []
        for i in range(start, end):
            parts.append(f'{{"index":{{"_index":"{index}","_id":"{i}"}}}}')
            parts.append(f'{{"n":1,"k":"v{i & 1023}"}}')
        payload = ("\n".join(parts) + "\n").encode("utf-8")
        st, body = req(base, "POST", "/_bulk", payload, "application/x-ndjson")
        assert st == 200 and not body.get("errors"), f"seed errors at {start}"
    st, _ = req(base, "POST", f"/{index}/_refresh")
    assert st == 200
    st, body = req(base, "GET", f"/{index}/_count")
    assert st == 200 and body["count"] == total, f"count mismatch: {body}"


def measure_once(
    product: str,
    image: str,
    total: int,
    cpus: int,
    mem: str,
    os_heap: str,
) -> Dict[str, Any]:
    http_port = free_port()
    base = f"http://127.0.0.1:{http_port}"
    subprocess.run(["docker", "rm", "-fv", CONTAINER_NAME], capture_output=True)
    env_args = (
        [
            "-e", "discovery.type=single-node",
            "-e", "DISABLE_SECURITY_PLUGIN=true",
            "-e", "DISABLE_INSTALL_DEMO_CONFIG=true",
            "-e", f"OPENSEARCH_JAVA_OPTS=-Xms{os_heap} -Xmx{os_heap}",
        ]
        if product == "os"
        else [
            "-e", "cluster.name=bq-bench",
            "-e", "node.name=n1",
            "-e", "cluster.initial_cluster_manager_nodes=n1",
        ]
    )
    r = subprocess.run(
        [
            "docker", "run", "-d",
            "--name", CONTAINER_NAME,
            "--hostname", "n1",
            "-m", mem,
            "--cpus", str(cpus),
            "-p", f"127.0.0.1:{http_port}:9200",
            *env_args,
            image,
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"docker run failed for {product}: {r.stderr}")
    try:
        wait_up(base)
        t0 = time.perf_counter()
        seed(base, "src", total)
        seed_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        st, ubq = req(
            base,
            "POST",
            "/src/_update_by_query?refresh=true",
            json.dumps({"script": {"source": "ctx._source.n += 1", "lang": "painless"}}),
        )
        ubq_wall_ms = (time.perf_counter() - t0) * 1000.0
        assert st == 200 and ubq["updated"] == total and not ubq["failures"], ubq

        st, _ = req(
            base,
            "PUT",
            "/dst",
            json.dumps({"settings": {"number_of_shards": 1, "number_of_replicas": 0}}),
        )
        assert st == 200
        t0 = time.perf_counter()
        st, ri = req(
            base,
            "POST",
            "/_reindex?refresh=true",
            json.dumps({"source": {"index": "src"}, "dest": {"index": "dst"}}),
        )
        ri_wall_ms = (time.perf_counter() - t0) * 1000.0
        assert st == 200 and ri["created"] == total and not ri["failures"], ri

        t0 = time.perf_counter()
        st, dbq = req(
            base,
            "POST",
            "/dst/_delete_by_query?refresh=true",
            json.dumps({"query": {"match_all": {}}}),
        )
        dbq_wall_ms = (time.perf_counter() - t0) * 1000.0
        assert st == 200 and dbq["deleted"] == total and not dbq["failures"], dbq

        return {
            "label": product,
            "docs": total,
            "seed_ms": round(seed_ms, 1),
            "ubq_wall_ms": round(ubq_wall_ms, 1),
            "ubq_took_ms": ubq["took"],
            "ri_wall_ms": round(ri_wall_ms, 1),
            "ri_took_ms": ri["took"],
            "dbq_wall_ms": round(dbq_wall_ms, 1),
            "dbq_took_ms": dbq["took"],
        }
    finally:
        subprocess.run(["docker", "rm", "-fv", CONTAINER_NAME], capture_output=True)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="By-query benchmark: OpenSearch vs Quorix")
    p.add_argument("--os-image", default="opensearchproject/opensearch:3.10.1")
    p.add_argument("--quorix-image", default="ghcr.io/emresimseeek/quorix:1.2.1")
    p.add_argument("--docs", type=int, default=200_000)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cpus", type=int, default=4)
    p.add_argument("--mem", default="2g")
    p.add_argument("--os-heap", default="1g")
    p.add_argument("--out-dir", default=str(root / "results"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = {"os": args.os_image, "qx": args.quorix_image}
    runs: Dict[str, List[Dict[str, Any]]] = {"os": [], "qx": []}

    for i in range(args.runs):
        for who in ("os", "qx"):
            print(f"[byquery] run {i + 1}/{args.runs} {who} ({args.docs} docs)...", flush=True)
            res = measure_once(who, images[who], args.docs, args.cpus, args.mem, args.os_heap)
            runs[who].append(res)
            print(json.dumps(res), flush=True)

    out_path = out_dir / "byquery.json"
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(runs, indent=2))
    tmp.replace(out_path)
    print(f"[byquery] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
