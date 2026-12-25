"""Seed data with an older Quorix image and verify the candidate binary opens and updates it.

Covers indices, mappings, settings, and templates written by the previous release that new
validation rules reject on fresh create or template PUT requests.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from common import http_call, wait_until

LEGACY_ANALYSIS = {
    "analysis": {
        "char_filter": {"m": {"type": "mapping", "mappings": ["a => b", "a => c"]}},
        "filter": {"sy": {"type": "synonym", "synonyms": ["a => b => c"]}},
        "analyzer": {
            "an": {"tokenizer": "standard", "char_filter": ["m"], "filter": ["lowercase", "sy"]}
        },
    }
}

SEED_DEFINITIONS: list[tuple[str, str, dict[str, Any]]] = [
    (
        "PUT",
        "/a",
        {
            "settings": {
                "refresh_interval": "5",
                "codec": "foo",
                "priority": -1,
                "translog": {"sync_interval": "50ms", "flush_threshold_size": "x"},
                "store": {"type": "foo"},
                "analysis": {
                    "normalizer": {"nz": {"tokenizer": "standard", "filter": ["lowercase"]}}
                },
            },
            "mappings": {
                "properties": {
                    "n": {"type": "integer", "null_value": "x"},
                    "k": {"type": "keyword", "normalizer": "nz"},
                }
            },
        },
    ),
    (
        "PUT",
        "/b",
        {
            "mappings": {
                "properties": {
                    "k": {"type": "keyword", "normalizer": "nope"},
                    "b": {"type": "byte", "null_value": 300},
                    "al": {"type": "alias", "path": "k", "doc_values": False},
                    "t": {"type": "text", "relations": {"a": "b"}},
                    "m": {"type": "text", "fields": {"r": {"type": "keyword", "copy_to": "k"}}},
                }
            }
        },
    ),
    (
        "PUT",
        "/c",
        {
            "settings": {
                "auto_expand_replicas": "2-1",
                "search.slowlog.threshold.query.warn": "x",
            },
            "mappings": {"_source": {"foo": 1}, "properties": {"_id2": {"type": "keyword"}}},
        },
    ),
    (
        "PUT",
        "/_index_template/t",
        {
            "index_patterns": ["log-*"],
            "template": {
                "settings": {"refresh_interval": "5", "codec": "foo", "number_of_replicas": 0},
                "mappings": {
                    "properties": {
                        "n": {"type": "integer", "null_value": "x"},
                        "k": {"type": "keyword", "normalizer": "nope"},
                    }
                },
            },
        },
    ),
    (
        "PUT",
        "/_template/old",
        {
            "index_patterns": ["old-*"],
            "settings": {"priority": -1, "refresh_interval": "1"},
            "mappings": {"properties": {"n": {"type": "byte", "null_value": 300}}},
        },
    ),
    (
        "PUT",
        "/d",
        {
            "settings": LEGACY_ANALYSIS,
            "mappings": {
                "properties": {
                    "t": {"type": "text", "analyzer": "an"},
                    "dt": {"type": "date", "format": "yyyy"},
                }
            },
        },
    ),
    (
        "PUT",
        "/_index_template/t2",
        {
            "index_patterns": ["ana-*"],
            "template": {
                "settings": LEGACY_ANALYSIS,
                "mappings": {"properties": {"t": {"type": "text", "analyzer": "an"}}},
            },
        },
    ),
    (
        "PUT",
        "/_template/old2",
        {
            "index_patterns": ["oana-*"],
            "settings": LEGACY_ANALYSIS,
            "mappings": {"properties": {"t": {"type": "text", "analyzer": "an"}}},
        },
    ),
    (
        "PUT",
        "/_template/old3",
        {"index_patterns": ["shx-*"], "settings": {"number_of_shards": "x"}},
    ),
    (
        "PUT",
        "/_index_template/t3",
        {
            "index_patterns": ["shy-*"],
            "template": {
                "settings": {"number_of_shards": "x"},
                "mappings": {"properties": {"t": {"type": "text", "analyzer": "nope"}}},
            },
        },
    ),
    (
        "PUT",
        "/_index_template/t4",
        {"index_patterns": ["ali-*"], "template": {"aliases": {"A b": {}}}},
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify candidate binary opens data written by an older image.")
    parser.add_argument("--old-image", required=True, help="Older Quorix image tag")
    parser.add_argument("--new-binary", required=True, help="Path to candidate quorix binary")
    parser.add_argument("--work-dir", default=None, help="Directory for extracted data and server logs")
    parser.add_argument("--port", type=int, default=19363, help="HTTP port for both servers (sequential)")
    parser.add_argument("--wait-limit", type=float, default=120.0, help="Max wait seconds for startup")
    return parser.parse_args()


def hits_total(body: Any) -> int | None:
    if not isinstance(body, dict):
        return None
    total = body.get("hits", {}).get("total")
    if isinstance(total, dict) and isinstance(total.get("value"), int):
        return total["value"]
    return None


def main() -> int:
    args = parse_args()
    url = f"http://127.0.0.1:{args.port}"
    probe_status, _ = http_call(url, "GET", "/", timeout=2.0)
    if probe_status != 0:
        print(f"port {args.port} is already in use (HTTP {probe_status})", file=sys.stderr)
        return 2

    cleanup_work = args.work_dir is None
    work_dir = Path(args.work_dir or tempfile.mkdtemp(prefix="quorix-old-data-"))
    data_dir = work_dir / "data"
    old_log = work_dir / "old-server.log"
    new_log = work_dir / "new-server.log"
    work_dir.mkdir(parents=True, exist_ok=True)
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True)

    pid = os.getpid()
    container = f"quorix-old-data-{pid}"
    volume = f"quorix-old-data-{pid}"
    failures: list[str] = []

    def check_req(
        label: str,
        method: str,
        path: str,
        expected_status: int,
        body: Any = None,
        expected_hits: int | None = None,
    ) -> None:
        status, resp = http_call(url, method, path, body, timeout=20.0)
        detail = ""
        ok = status == expected_status
        if expected_hits is not None:
            got_hits = hits_total(resp)
            if got_hits != expected_hits:
                ok = False
            detail = f" hits={got_hits} (expected {expected_hits})"
        tag = "OK  " if ok else "FAIL"
        print(f"  {tag} {label}: {method} {path} -> {status} (expected {expected_status}){detail}", flush=True)
        if not ok:
            failures.append(f"{label}: got status {status}{detail}, body={str(resp)[:240]}")

    try:
        # Phase 1: seed data using the older container image.
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
        subprocess.run(["docker", "volume", "rm", volume], capture_output=True)
        run = subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                container,
                "-p",
                f"127.0.0.1:{args.port}:9200",
                "-v",
                f"{volume}:/var/lib/quorix/data",
                args.old_image,
            ],
            capture_output=True,
            text=True,
        )
        if run.returncode != 0:
            print(f"failed to start old image {args.old_image}: {run.stderr.strip()}", file=sys.stderr)
            return 1

        if not wait_until("old server ready", lambda: http_call(url, "GET", "/", timeout=2.0)[0] == 200, limit=args.wait_limit):
            logs = subprocess.run(["docker", "logs", container], capture_output=True, text=True)
            old_log.write_text(logs.stdout + logs.stderr)
            return 1

        print("Seeding data on old image:", args.old_image, flush=True)
        stored = set()
        for method, path, body in SEED_DEFINITIONS:
            st, resp = http_call(url, method, path, body, timeout=20.0)
            if st == 200:
                stored.add(path)
            print(f"  seed {method} {path} -> {st} {str(resp)[:140]}", flush=True)

        for idx in ("d", "ana-1", "oana-1"):
            st, resp = http_call(url, "PUT", f"/{idx}/_doc/1?refresh=true", {"t": "a x"}, timeout=20.0)
            print(f"  seed doc {idx}/1 -> {st} {str(resp)[:140]}", flush=True)
            if st not in (200, 201):
                failures.append(f"seed {idx}/1 failed on old image with status {st}: {str(resp)[:200]}")

        for idx in ("shx-1", "shy-1", "ali-1"):
            st, resp = http_call(url, "PUT", f"/{idx}/_doc/1?refresh=true", {"t": "a x"}, timeout=20.0)
            print(f"  seed doc {idx}/1 -> {st} {str(resp)[:140]}", flush=True)

        for idx in ("a", "b", "c", "log-1", "old-1"):
            st, resp = http_call(
                url,
                "PUT",
                f"/{idx}/_doc/1?refresh=true",
                {"n": 1, "k": "Abc", "t": "x y"},
                timeout=20.0,
            )
            print(f"  seed doc {idx}/1 -> {st} {str(resp)[:140]}", flush=True)
            if st not in (200, 201):
                failures.append(f"seed {idx}/1 failed on old image with status {st}: {str(resp)[:200]}")

        logs = subprocess.run(["docker", "logs", container], capture_output=True, text=True)
        old_log.write_text(logs.stdout + logs.stderr)

        stop_res = subprocess.run(["docker", "stop", container], capture_output=True, text=True)
        if stop_res.returncode != 0:
            failures.append(f"docker stop failed: {stop_res.stderr.strip()}")
        cp_res = subprocess.run(
            ["docker", "cp", f"{container}:/var/lib/quorix/data/.", str(data_dir)],
            capture_output=True,
            text=True,
        )
        if cp_res.returncode != 0:
            print(f"docker cp failed: {cp_res.stderr.strip()}", file=sys.stderr)
            return 1
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
        subprocess.run(["docker", "volume", "rm", volume], capture_output=True)

    if failures:
        print("Aborting before new binary start due to seed failures:", flush=True)
        for line in failures:
            print(" ", line, flush=True)
        return 1

    # Phase 2: open the copied data directory with the candidate binary.
    print("Starting candidate binary on seeded data:", args.new_binary, flush=True)
    with new_log.open("w") as log_file:
        proc = subprocess.Popen(
            [
                args.new_binary,
                "-E",
                "network.host=127.0.0.1",
                "-E",
                f"http.port={args.port}",
                "-E",
                f"transport.port={args.port + 10}",
                "-E",
                f"transport.control_port={args.port + 11}",
                "-E",
                f"path.data={data_dir}",
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            def new_ready() -> bool:
                if proc.poll() is not None:
                    return True
                return http_call(url, "GET", "/", timeout=2.0)[0] == 200

            if not wait_until("new server ready", new_ready, limit=args.wait_limit) or proc.poll() is not None:
                print("Candidate binary failed to start; log tail:", flush=True)
                print(new_log.read_text(errors="replace")[-2000:], flush=True)
                return 1

            check_req("cat indices", "GET", "/_cat/indices?h=index,health,docs.count&s=index&format=json", 200)

            for idx in ("a", "b", "c", "log-1", "old-1"):
                check_req(f"{idx} search initial", "GET", f"/{idx}/_search?size=0", 200, expected_hits=1)
                check_req(
                    f"{idx} index doc 2",
                    "PUT",
                    f"/{idx}/_doc/2?refresh=true",
                    201,
                    body={"n": 2, "k": "Def", "t": "z"},
                )
                check_req(f"{idx} search updated", "GET", f"/{idx}/_search?size=0", 200, expected_hits=2)

            for idx in ("d", "ana-1", "oana-1"):
                check_req(f"{idx} search initial", "GET", f"/{idx}/_search?q=t:a", 200, expected_hits=1)
                check_req(
                    f"{idx} index doc 2",
                    "PUT",
                    f"/{idx}/_doc/2?refresh=true",
                    201,
                    body={"t": "a z"},
                )
                check_req(f"{idx} search updated", "GET", f"/{idx}/_search?q=t:a", 200, expected_hits=2)

            check_req("ana-2 from template", "PUT", "/ana-2/_doc/1?refresh=true", 201, body={"t": "a x"})
            check_req("ana-2 search", "GET", "/ana-2/_search?q=t:a", 200, expected_hits=1)
            check_req("oana-2 from legacy template", "PUT", "/oana-2/_doc/1?refresh=true", 201, body={"t": "a x"})
            check_req("oana-2 search", "GET", "/oana-2/_search?q=t:a", 200, expected_hits=1)
            check_req("shx-2 from legacy template", "PUT", "/shx-2/_doc/1?refresh=true", 201, body={"t": "a x"})
            check_req("shx-2 search", "GET", "/shx-2/_search?size=0", 200, expected_hits=1)
            # Releases from 1.0.3 on do not store this template, so nothing is left to refuse.
            shy = 400 if "/_index_template/t3" in stored else 201
            check_req("shy-2 missing analyzer", "PUT", "/shy-2/_doc/1?refresh=true", shy, body={"t": "a x"})
            # The older release created indices from this template, so an upgrade must not stop the writes.
            check_req("ali-2 from template", "PUT", "/ali-2/_doc/1?refresh=true", 201, body={"t": "a x"})
            check_req("log-2 from template", "PUT", "/log-2/_doc/1?refresh=true", 201, body={"n": 1, "k": "A"})
            check_req("log-2 search", "GET", "/log-2/_search?size=0", 200, expected_hits=1)
            check_req("old-2 from legacy template", "PUT", "/old-2/_doc/1?refresh=true", 201, body={"n": 1})
            check_req("old-2 search", "GET", "/old-2/_search?size=0", 200, expected_hits=1)

            check_req("block write on d", "PUT", "/d/_settings", 200, body={"index.blocks.write": True})
            check_req("clone d to d2", "PUT", "/d/_clone/d2", 200, body={})
            check_req("d2 search", "GET", "/d2/_search?q=t:a", 200, expected_hits=2)
            check_req("update mapping on b", "PUT", "/b/_mapping", 200, body={"properties": {"neu": {"type": "keyword"}}})
            check_req("update settings on a", "PUT", "/a/_settings", 200, body={"index.max_result_window": 20000})
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    log_text = new_log.read_text(errors="replace")
    interesting = [
        line[:250]
        for line in log_text.splitlines()
        if any(tok in line.lower() for tok in ("error", "panic", "warn"))
    ]
    if interesting:
        print("New server log notices:", flush=True)
        for line in interesting[:12]:
            print(" ", line, flush=True)
    if any("panic" in line.lower() for line in log_text.splitlines()):
        failures.append("candidate binary logged a panic")

    if cleanup_work and not failures:
        shutil.rmtree(work_dir, ignore_errors=True)

    if failures:
        print(f"old-data FAILED ({len(failures)} problems):", flush=True)
        for line in failures:
            print(" ", line, flush=True)
        return 1
    print("old-data OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
