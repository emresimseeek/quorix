#!/usr/bin/env python3
"""Real-data comparison harness: OpenSearch 3.10.1 vs Quorix.

Data sources:
  - synthetic web server logs (half of --total-gb uncompressed JSON; generated
    deterministically in parallel with Zipf clients/URLs, realistic status codes,
    long-tail sizes, 30-day diurnal timestamps, plus a held-out file for daily
    writes; stored compressed as .json.zst)
  - pmc (CC-BY 2.0 long English academic papers from
    opensearch-project/opensearch-benchmark-workloads, half of --total-gb
    uncompressed JSON streamed from a compressed HTTP Range prefix)

Runs ONE product at a time inside Docker with strict cgroup CPU/memory limits
and dedicated `quorix-compare-*` container and volume names. Never touches any other
container or Docker setting.
"""

from __future__ import annotations

import argparse
import bz2
import concurrent.futures as cf
import datetime as dt
import hashlib
import http.client
import json
import math
import multiprocessing as mp
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

PMC_URL = "https://dbyiw3u3rf9yr.cloudfront.net/corpora/pmc/documents.json.bz2"
PMC_FULL_TOTAL_BYTES = 5_931_724_449
PMC_BZ2_RATIO_CONSERVATIVE = 3.6  # measured 3.86x on prefix, 3.92x full
PMC_TRIAL_PREFIX_BYTES = 15_000_000  # ~58 MB raw
MAX_DATA_BYTES = 8 * 1024 ** 3  # keep compressed data on disk below 8 GiB

SYNTH_N_CLIENTS = 100_000
SYNTH_N_URLS = 50_000
SYNTH_TS_BASE = 1_764_547_200  # 2025-12-01T00:00:00Z
SYNTH_DAYS = 30
SYNTH_PARTS = 6  # fixed: the parts have their own seeds, so their number decides what the data is
SYNTH_DAILY_DOCS_FULL = 1_000_000
SYNTH_DAILY_DOCS_TRIAL = 25_000
SYNTH_MANIFEST_VERSION = 2
SAMPLES_VERSION = 3


HELPER_IMAGE = "alpine:3.25"

CONTAINER_NAMES = {"os": "quorix-compare-os", "qx": "quorix-compare-qx"}
VOLUME_NAMES = {"os": "quorix-compare-os-data", "qx": "quorix-compare-qx-data"}
DATA_PATHS = {"os": "/usr/share/opensearch/data", "qx": "/var/lib/quorix/data"}
CG_HELPER = "quorix-compare-cg"
DU_HELPER = "quorix-compare-du"

LOGS_INDEX_TEMPLATE = {
    "index_patterns": ["logs"],
    "data_stream": {},
    "priority": 500,
    "template": {
        "settings": {
            "index.number_of_shards": 3,
            "index.number_of_replicas": 0,
            "index.refresh_interval": "30s",
            "index.queries.cache.enabled": False,
            "index.requests.cache.enable": False,
        },
        "mappings": {
            "dynamic": "strict",
            "_source": {"enabled": True},
            "properties": {
                "@timestamp": {
                    "format": "strict_date_optional_time||epoch_second",
                    "type": "date",
                },
                "message": {"type": "keyword", "index": False, "doc_values": False},
                "clientip": {"type": "ip"},
                "request": {
                    "type": "text",
                    "fields": {"raw": {"ignore_above": 256, "type": "keyword"}},
                },
                "status": {"type": "integer"},
                "size": {"type": "integer"},
                "geoip": {
                    "properties": {
                        "country_name": {"type": "keyword"},
                        "city_name": {"type": "keyword"},
                        "location": {"type": "geo_point"},
                    }
                },
            },
        },
    },
}

TEXTS_INDEX_BODY = {
    "settings": {
        "index.number_of_shards": 1,
        "index.number_of_replicas": 0,
        "index.refresh_interval": "30s",
        "index.queries.cache.enabled": False,
        "index.requests.cache.enable": False,
    },
    "mappings": {
        "_source": {"enabled": True},
        "dynamic": "strict",
        "properties": {
            "name": {"type": "keyword"},
            "journal": {"type": "text"},
            "date": {"type": "text"},
            "volume": {"type": "text"},
            "issue": {"type": "text"},
            "accession": {"type": "keyword"},
            "timestamp": {"type": "date", "format": "yyyy-MM-dd HH:mm:ss"},
            "pmid": {"type": "integer"},
            "body": {"type": "text"},
        },
    },
}

SEARCH_TYPES = [
    "full_text_hl",
    "phrase",
    "log_range_sort",
    "log_terms_histo",
    "log_status_count",
    "get_text_by_id",
    "get_log_by_id",
]

ALL_STEPS = [
    "prepare",
    "load",
    "rest",
    "daily",
    "forcemerge",
    "correctness",
]


def resolve_caps_mb(args: argparse.Namespace) -> Tuple[float, float]:
    half_mb = (args.total_gb * 1000.0) / 2.0
    logs_mb = args.logs_max_mb if args.logs_max_mb is not None else half_mb
    texts_mb = args.texts_max_mb if args.texts_max_mb is not None else half_mb
    return logs_mb, texts_mb


def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sh(cmd: List[str], check: bool = True, timeout: Optional[int] = None) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(
            f"command failed ({r.returncode}): {' '.join(cmd)}\n"
            f"stdout: {r.stdout[-1500:]}\nstderr: {r.stderr[-1500:]}"
        )
    return r.stdout.strip()


def fmt_bytes(n: float) -> str:
    for u in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or u == "TiB":
            return f"{n:.2f} {u}"
        n /= 1024.0
    return f"{n:.2f} TiB"


def pct(sorted_vals: List[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(len(sorted_vals) * q)))
    return round(sorted_vals[idx], 2)


def mean_opt(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


def fmt_opt(val: Any, suffix: str = "") -> str:
    if val is None or val == "":
        return "not measured"
    return f"{val}{suffix}"


def iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def schedule_hash(sched: List[Tuple[str, str, str, Optional[bytes]]]) -> str:
    h = hashlib.sha256()
    for kind, method, path, body in sched:
        h.update(kind.encode("utf-8"))
        h.update(b"\x00")
        h.update(method.encode("utf-8"))
        h.update(b"\x00")
        h.update(path.encode("utf-8"))
        h.update(b"\x00")
        if body is not None:
            h.update(body)
        h.update(b"\n")
    return h.hexdigest()


def extract_storage_backend(product: str, container_name: str) -> str:
    if product == "os":
        return "lucene_default"
    # Quorix emits structured startup logs to stderr, which sh() ignores.
    logs = _container_logs_tail(container_name, 400)
    # Use the latest startup line in case the container was restarted.
    backend = None
    fallback_reason = None
    for line in logs.splitlines():
        if "event=storage_initialized " in line and "backend=" in line:
            for tok in line.split():
                if tok.startswith("backend="):
                    backend = tok.split("=", 1)[1]
        if "event=io_uring_fallback " in line:
            fallback_reason = "io_uring_fallback"
    if backend:
        if fallback_reason and backend != "io_uring":
            return f"{backend} ({fallback_reason})"
        return backend
    return "unknown"


def free_disk_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


def check_docker_free_disk_gb() -> Optional[float]:
    try:
        out = sh(
            [
                "docker", "run", "--rm", HELPER_IMAGE,
                "sh", "-c", "df -k / | awk 'NR==2{print $4}'",
            ],
            timeout=30,
        )
        return int(out.strip()) / (1024 ** 2)
    except Exception:
        return None


def http_req(
    port: int,
    method: str,
    path: str,
    body: Optional[bytes | str | dict] = None,
    content_type: str = "application/json",
    timeout: float = 120.0,
) -> Tuple[int, bytes]:
    data: Optional[bytes]
    if body is None:
        data = None
    elif isinstance(body, (bytes, bytearray)):
        data = bytes(body)
    elif isinstance(body, str):
        data = body.encode("utf-8")
    else:
        data = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Content-Type": content_type} if data is not None else {}
        conn.request(method, path, data, headers)
        resp = conn.getresponse()
        payload = resp.read()
        return resp.status, payload
    finally:
        conn.close()


def http_json(
    port: int,
    method: str,
    path: str,
    body: Optional[dict | str | bytes] = None,
    timeout: float = 120.0,
) -> Any:
    st, raw = http_req(port, method, path, body=body, timeout=timeout)
    if st >= 400:
        raise RuntimeError(f"HTTP {st} {method} {path}: {raw[:500].decode('utf-8', 'replace')}")
    return json.loads(raw) if raw else None


class KeepAliveClient:
    """Thread-local HTTP/1.1 keep-alive connection wrapper."""

    def __init__(self, port: int, timeout: float = 120.0):
        self.port = port
        self.timeout = timeout
        self._tl = threading.local()

    def request(
        self,
        method: str,
        path: str,
        body: Optional[bytes] = None,
        content_type: str = "application/json",
    ) -> Tuple[int, bytes, float]:
        headers = {"Content-Type": content_type} if body is not None else {}
        for att in (0, 1):
            conn = getattr(self._tl, "conn", None)
            if conn is None:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
                self._tl.conn = conn
            try:
                t0 = time.perf_counter()
                conn.request(method, path, body, headers)
                resp = conn.getresponse()
                data = resp.read()
                ms = (time.perf_counter() - t0) * 1000.0
                return resp.status, data, ms
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                self._tl.conn = None
                if att:
                    raise
        raise RuntimeError("unreachable")


def _parse_mem_events(raw: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for tok in raw.split(","):
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        try:
            out[k.strip()] = int(v.strip())
        except ValueError:
            pass
    return out


def _empty_cgroup_summary() -> Dict[str, Any]:
    return {
        "samples": 0,
        "observed": False,
        "missing_ticks": 0,
        "anon_peak_mib": None,
        "file_peak_mib": None,
        "total_peak_mib": None,
        "cgroup_peak_mib": None,
        "anon_end_mib": None,
        "file_end_mib": None,
        "cpu_start_s": None,
        "cpu_end_s": None,
        "cpu_delta_s": None,
        "restarts_seen": 0,
        "oom": None,
        "oom_kill": None,
        "oom_group_kill": None,
        "mem_high_events_delta": None,
        "mem_max_events_delta": None,
        "memory_events_start": None,
        "memory_events_end": None,
        "last_sample": None,
    }


def _summarize_cgroup_samples(
    samples: List[Dict[str, Any]], missing_ticks: int = 0
) -> Dict[str, Any]:
    if not samples:
        res = _empty_cgroup_summary()
        res["missing_ticks"] = missing_ticks
        return res
    cpu_delta = 0.0
    restarts_seen = 0
    max_delta = 0
    high_delta = 0
    prev = samples[0]
    for cur in samples[1:]:
        dc = cur["cpu_s"] - prev["cpu_s"]
        if dc >= 0:
            cpu_delta += dc
        else:
            # Container restart reset cgroup counters; credit the new counter from zero.
            restarts_seen += 1
            cpu_delta += cur["cpu_s"]
        dm = cur["mem_max_events"] - prev["mem_max_events"]
        max_delta += dm if dm >= 0 else cur["mem_max_events"]
        dh = cur["mem_high_events"] - prev["mem_high_events"]
        high_delta += dh if dh >= 0 else cur["mem_high_events"]
        prev = cur
    ev_start = samples[0].get("memory_events", {})
    ev_end = samples[-1].get("memory_events", {})
    last = samples[-1]
    return {
        "samples": len(samples),
        "observed": True,
        "missing_ticks": missing_ticks,
        "anon_peak_mib": round(max(x["anon_mib"] for x in samples), 1),
        "file_peak_mib": round(max(x["file_mib"] for x in samples), 1),
        "total_peak_mib": round(max(x["total_mib"] for x in samples), 1),
        "cgroup_peak_mib": round(max(x["peak_mib"] for x in samples), 1),
        "anon_end_mib": round(last["anon_mib"], 1),
        "file_end_mib": round(last["file_mib"], 1),
        "cpu_start_s": round(samples[0]["cpu_s"], 2),
        "cpu_end_s": round(last["cpu_s"], 2),
        "cpu_delta_s": round(cpu_delta, 2),
        "restarts_seen": restarts_seen,
        "oom": int(max(x["oom"] for x in samples)),
        "oom_kill": int(max(x["oom_kill"] for x in samples)),
        "oom_group_kill": int(max(x["oom_group_kill"] for x in samples)),
        "mem_high_events_delta": int(high_delta),
        "mem_max_events_delta": int(max_delta),
        "memory_events_start": ev_start,
        "memory_events_end": ev_end,
        "last_sample": {
            "t": round(last["t"], 3),
            "anon_mib": round(last["anon_mib"], 1),
            "file_mib": round(last["file_mib"], 1),
            "total_mib": round(last["total_mib"], 1),
            "peak_mib": round(last["peak_mib"], 1),
            "cpu_s": round(last["cpu_s"], 2),
            "memory_events": ev_end,
        },
    }


class CgroupMonitor:
    """Samples cgroup v2 memory.stat, memory.peak, cpu.stat, memory.events."""

    def __init__(self, container_name: str, interval: float = 0.5):
        self.container = container_name
        self.interval = interval
        self.cid = sh(["docker", "inspect", "-f", "{{.Id}}", container_name], check=False)
        self._proc: Optional[subprocess.Popen[str]] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.samples: List[Dict[str, Any]] = []
        self.missing_ticks = 0
        self.marks: List[Tuple[str, float, int]] = []
        self._latest: Optional[Dict[str, Any]] = None
        self._stopped = False

    def _build_record(self, parts: List[str]) -> Optional[Dict[str, Any]]:
        if len(parts) < 5 or parts[0] != "OK":
            return None
        try:
            anon = int(parts[1])
            file_b = int(parts[2])
            peak = int(parts[3])
            cpu_us = int(parts[4])
        except ValueError:
            return None
        ev = _parse_mem_events(parts[5]) if len(parts) >= 6 else {}
        return {
            "t": time.time(),
            "anon_mib": anon / (1024 ** 2),
            "file_mib": file_b / (1024 ** 2),
            "total_mib": (anon + file_b) / (1024 ** 2),
            "peak_mib": peak / (1024 ** 2),
            "cpu_s": cpu_us / 1e6,
            "oom": ev.get("oom", 0),
            "oom_kill": ev.get("oom_kill", 0),
            "oom_group_kill": ev.get("oom_group_kill", 0),
            "mem_high_events": ev.get("high", 0),
            "mem_max_events": ev.get("max", 0),
            "memory_events": ev,
        }

    def read_once(self) -> Optional[Dict[str, Any]]:
        if not self.cid:
            return None
        script = (
            f"d=$(find /h -maxdepth 5 -type d -name '*{self.cid}*' 2>/dev/null | head -1); "
            f"[ -n \"$d\" ] && [ -r \"$d/memory.stat\" ] || {{ echo MISSING; exit 0; }}; "
            f"anon=$(awk '/^anon /{{print $2}}' \"$d/memory.stat\" 2>/dev/null); "
            f"file=$(awk '/^file /{{print $2}}' \"$d/memory.stat\" 2>/dev/null); "
            f"peak=$(cat \"$d/memory.peak\" 2>/dev/null || echo 0); "
            f"cpu=$(awk '/^usage_usec/{{print $2}}' \"$d/cpu.stat\" 2>/dev/null); "
            f"ev=$(awk '{{printf \"%s=%s,\", $1, $2}}' \"$d/memory.events\" 2>/dev/null); "
            f"echo \"OK $anon $file $peak $cpu $ev\""
        )
        try:
            out = sh(
                [
                    "docker", "run", "--rm", "--cgroupns=host",
                    "-v", "/sys/fs/cgroup:/h:ro", HELPER_IMAGE, "sh", "-c", script,
                ],
                check=False,
                timeout=30,
            )
        except Exception:
            return None
        for line in out.splitlines():
            rec = self._build_record(line.split())
            if rec is not None:
                return rec
        return None

    def start(self, wait_timeout: float = 20.0) -> bool:
        if not self.cid:
            self.cid = sh(["docker", "inspect", "-f", "{{.Id}}", self.container], check=False)
        if not self.cid:
            log(f"  [cgroup] warning: no container id for {self.container}")
            return False
        sh(["docker", "rm", "-f", CG_HELPER], check=False)
        # Re-resolve the cgroup path whenever it disappears so monitoring spans restarts and deaths.
        script = (
            f"d=''; "
            f"while :; do "
            f"if [ -z \"$d\" ] || [ ! -d \"$d\" ]; then "
            f"d=$(find /h -maxdepth 5 -type d -name '*{self.cid}*' 2>/dev/null | head -1); "
            f"fi; "
            f"if [ -n \"$d\" ] && [ -r \"$d/memory.stat\" ]; then "
            f"anon=$(awk '/^anon /{{print $2}}' \"$d/memory.stat\" 2>/dev/null); "
            f"file=$(awk '/^file /{{print $2}}' \"$d/memory.stat\" 2>/dev/null); "
            f"peak=$(cat \"$d/memory.peak\" 2>/dev/null || echo 0); "
            f"cpu=$(awk '/^usage_usec/{{print $2}}' \"$d/cpu.stat\" 2>/dev/null); "
            f"ev=$(awk '{{printf \"%s=%s,\", $1, $2}}' \"$d/memory.events\" 2>/dev/null); "
            f"if [ -n \"$anon\" ] && [ -n \"$file\" ] && [ -n \"$cpu\" ]; then "
            f"echo \"OK $anon $file $peak $cpu $ev\"; "
            f"else d=''; echo MISSING; fi; "
            f"else d=''; echo MISSING; fi; "
            f"sleep {self.interval}; done"
        )
        self._proc = subprocess.Popen(
            [
                "docker", "run", "--rm", "--name", CG_HELPER, "--cgroupns=host",
                "-v", "/sys/fs/cgroup:/h:ro", HELPER_IMAGE, "sh", "-c", script,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )

        def reader() -> None:
            assert self._proc and self._proc.stdout
            for line in self._proc.stdout:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == "MISSING":
                    with self._lock:
                        self.missing_ticks += 1
                    continue
                rec = self._build_record(parts)
                if rec is None:
                    continue
                with self._lock:
                    self._latest = rec
                    self.samples.append(rec)

        self._thread = threading.Thread(target=reader, daemon=True)
        self._thread.start()
        t0 = time.time()
        while time.time() - t0 < wait_timeout:
            if self.latest() is not None:
                return True
            if self._proc.poll() is not None:
                log(f"  [cgroup] warning: helper exited early for {self.container}")
                return False
            h = container_health(self.container)
            if h["status"] in ("exited", "dead", "removing") or h["oom_killed"]:
                log(
                    f"  [cgroup] container {self.container} died before first sample "
                    f"(exit={h['exit_code']} oom={h['oom_killed']})"
                )
                return False
            time.sleep(0.1)
        log(f"  [cgroup] warning: no sample within {wait_timeout:.0f}s for {self.container}")
        return False

    def mark(self, label: str) -> int:
        with self._lock:
            idx = len(self.samples)
            self.marks.append((label, time.time(), idx))
            return idx

    def slice_summary(self, start_idx: int, end_idx: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            if end_idx is None:
                s = list(self.samples[start_idx:])
            else:
                s = list(self.samples[start_idx:end_idx])
            if not s and end_idx is not None and start_idx < len(self.samples):
                s = [self.samples[start_idx]]
            elif not s and self._latest is not None and start_idx >= len(self.samples) - 1:
                s = [self._latest]
        return _summarize_cgroup_samples(s)

    def latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._latest) if self._latest else None

    def stop(self) -> Dict[str, Any]:
        if self._stopped:
            with self._lock:
                return _summarize_cgroup_samples(list(self.samples), self.missing_ticks)
        self._stopped = True
        sh(["docker", "rm", "-f", CG_HELPER], check=False)
        if self._proc:
            try:
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=5)
        with self._lock:
            s = list(self.samples)
            mt = self.missing_ticks
        return _summarize_cgroup_samples(s, mt)


def measure_volume_disk(product: str) -> Dict[str, Any]:
    """Measure whole volume du, every regular file count, and extension breakdown."""
    vol = VOLUME_NAMES[product]
    if product == "os":
        group_script = (
            "idx=$(find . -type d -name index -exec du -sk {} + 2>/dev/null | awk '{s+=$1} END{print s+0}'); "
            "tlog=$(find . -type d -name translog -exec du -sk {} + 2>/dev/null | awk '{s+=$1} END{print s+0}'); "
            "derived=$(find . -type f ! -path '*/index/*' ! -path '*/translog/*' "
            "-exec du -k {} + 2>/dev/null | awk '{s+=$1; c++} END{print c+0, s+0}'); "
        )
    else:
        group_script = (
            "tlog=$(find . -type f \\( -name '*.qwal' -o -name '*.wal' -o -path '*/wal/*' -o -path '*/translog/*' \\) "
            "-exec du -sk {} + 2>/dev/null | awk '{s+=$1} END{print s+0}'); "
            "idx=$(find . -type f \\( -name '*.qseg' -o -name '*.qmeta' \\) "
            "-exec du -sk {} + 2>/dev/null | awk '{s+=$1} END{print s+0}'); "
            "derived=$(find . -type f ! -name '*.qseg' ! -name '*.qmeta' ! -name '*.qwal' ! -name '*.wal' "
            "! -path '*/wal/*' ! -path '*/translog/*' ! -path '*/_state/*' "
            "-exec du -k {} + 2>/dev/null | awk '{s+=$1; c++} END{print c+0, s+0}'); "
        )
    script = (
        "cd /d || exit 1; "
        "total=$(du -sk . | awk '{print $1}'); "
        "fcount=$(find . -type f | wc -l | tr -d ' '); "
        + group_script +
        "echo \"SUM $total $fcount $idx $tlog $derived\"; "
        "find . -type f -exec du -k {} + 2>/dev/null | awk '{"
        "kb=$1; sub(/^[0-9]+[ \\t]+/, \"\"); name=$0; sub(/.*\\//, \"\", name); "
        "if (name ~ /^\\.[^.]+$/) { ext=\"dot:\" name } "
        "else if (name ~ /\\.[^.]+$/) { ext=name; sub(/.*\\./, \".\", ext); ext=tolower(ext) } "
        "else { ext=\"(no_ext)\" } "
        "cnt[ext]++; sum[ext]+=kb"
        "} END { for (e in cnt) printf \"EXT %s %d %d\\n\", e, cnt[e], sum[e] }'"
    )
    out = sh(
        ["docker", "run", "--rm", "--name", DU_HELPER, "-v", f"{vol}:/d:ro", HELPER_IMAGE, "sh", "-c", script],
        timeout=120,
    )
    total_kb = fcount = idx_kb = tlog_kb = drv_count = drv_kb = None
    by_ext: Dict[str, Dict[str, Any]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 7 and parts[0] == "SUM":
            total_kb, fcount, idx_kb, tlog_kb, drv_count, drv_kb = [int(x) for x in parts[1:]]
        elif len(parts) == 4 and parts[0] == "EXT":
            ext = parts[1]
            by_ext[ext] = {"files": int(parts[2]), "mib": round(int(parts[3]) / 1024.0, 2), "kb": int(parts[3])}
    if total_kb is None or fcount is None or idx_kb is None or tlog_kb is None:
        raise RuntimeError(f"Unexpected disk measurement output for {product}: {out[:400]}")
    by_ext_sorted = dict(sorted(by_ext.items(), key=lambda kv: (-kv[1]["kb"], kv[0])))
    return {
        "total_mib": round(total_kb / 1024.0, 2),
        "file_count": fcount,
        "index_mib": round(idx_kb / 1024.0, 2),
        "translog_mib": round(tlog_kb / 1024.0, 2),
        "other_mib": round(max(0, total_kb - idx_kb - tlog_kb) / 1024.0, 2),
        "derived_files": drv_count,
        "derived_mib": round((drv_kb or 0) / 1024.0, 2),
        "by_ext": by_ext_sorted,
    }


def compute_disk_delta(before: Optional[Dict[str, Any]], after: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not before or not after:
        return None
    exts = sorted(set(before.get("by_ext", {}).keys()) | set(after.get("by_ext", {}).keys()))
    ext_delta: Dict[str, Dict[str, Any]] = {}
    for e in exts:
        b = before.get("by_ext", {}).get(e, {"files": 0, "mib": 0.0, "kb": 0})
        a = after.get("by_ext", {}).get(e, {"files": 0, "mib": 0.0, "kb": 0})
        df = a["files"] - b["files"]
        dk = a["kb"] - b["kb"]
        if df != 0 or dk != 0:
            ext_delta[e] = {"files": df, "mib": round(dk / 1024.0, 2)}
    return {
        "total_mib": round(after["total_mib"] - before["total_mib"], 2),
        "file_count": after["file_count"] - before["file_count"],
        "index_mib": round(after["index_mib"] - before["index_mib"], 2),
        "translog_mib": round(after["translog_mib"] - before["translog_mib"], 2),
        "other_mib": round(after["other_mib"] - before["other_mib"], 2),
        "derived_files": (after.get("derived_files", 0) - before.get("derived_files", 0)),
        "derived_mib": round(after.get("derived_mib", 0.0) - before.get("derived_mib", 0.0), 2),
        "by_ext_delta": ext_delta,
    }


def head_content_length(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        cl = r.headers.get("Content-Length")
        return int(cl) if cl else -1


def download_file(url: str, dest: Path, max_bytes: Optional[int] = None) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    remote_size = head_content_length(url)
    target_size = min(remote_size, max_bytes) if (max_bytes and remote_size > 0) else (max_bytes or remote_size)
    if dest.exists() and target_size > 0 and dest.stat().st_size == target_size:
        log(f"  already downloaded: {dest.name} ({fmt_bytes(dest.stat().st_size)})")
        return dest.stat().st_size
    log(
        f"  downloading {dest.name}: target {fmt_bytes(target_size)} "
        f"(remote full size {fmt_bytes(remote_size)})"
    )
    tmp = dest.with_suffix(dest.suffix + ".part")
    cmd = ["curl", "-sfL", "--retry", "3", "--retry-delay", "2"]
    if max_bytes is not None:
        cmd += ["-r", f"0-{max_bytes - 1}"]
    cmd += [url, "-o", str(tmp)]
    t0 = time.time()
    sh(cmd, timeout=3600)
    tmp.replace(dest)
    actual = dest.stat().st_size
    dt_s = max(0.001, time.time() - t0)
    log(f"  done {dest.name}: {fmt_bytes(actual)} in {dt_s:.1f}s ({actual / 1e6 / dt_s:.1f} MB/s)")
    return actual


def _build_synth_tables(base_seed: int) -> Tuple[List[str], List[str], List[int], List[str], List[str], List[int]]:
    """Build deterministic shared lookup tables for synthetic web logs."""
    rng = random.Random(base_seed)

    # 100,000 realistic public IPv4 addresses (skip 0, 10, 127, 172.16-31, 192.168, 224+)
    first_octets = [
        o for o in range(1, 224) if o not in (10, 127)
    ]
    ips_set = set()
    ips: List[str] = []
    while len(ips) < SYNTH_N_CLIENTS:
        a = rng.choice(first_octets)
        b = rng.randrange(0, 256)
        if (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168):
            continue
        ip = f"{a}.{b}.{rng.randrange(0, 256)}.{rng.randrange(1, 255)}"
        if ip not in ips_set:
            ips_set.add(ip)
            ips.append(ip)

    # 50,000 realistic HTTP requests with varied methods, sections, and HTTP versions
    sections = (
        "/api/v1/items/",
        "/api/v1/orders/",
        "/api/v1/users/",
        "/api/v2/search?q=term-",
        "/products/",
        "/articles/",
        "/docs/guide/",
        "/images/thumb-",
        "/assets/app-",
        "/static/bundle-",
    )
    exts = ("", "", "", "", ".html", ".json", ".jpg", ".png", ".js", ".css")
    methods = (["GET"] * 90) + (["POST"] * 6) + (["HEAD"] * 3) + (["PUT"] * 1)
    protos = ("HTTP/1.1", "HTTP/1.1", "HTTP/1.1", "HTTP/2.0")
    reqs: List[str] = []
    for i in range(SYNTH_N_URLS):
        m = methods[i % len(methods)]
        sec = sections[i % len(sections)]
        ext = exts[(i // 7) % len(exts)]
        pr = protos[i % len(protos)]
        reqs.append(f"{m} {sec}{i}{ext} {pr}")
    rng.shuffle(reqs)

    # Status code pool (exact shares over 1000)
    status_counts = (
        (200, 820), (304, 70), (301, 20), (302, 10),
        (404, 40), (400, 10), (401, 5), (403, 8),
        (429, 3), (500, 8), (502, 3), (503, 3),
    )
    statuses: List[int] = []
    for code, cnt in status_counts:
        statuses.extend([code] * cnt)
    rng.shuffle(statuses)

    # Precomputed long-tail size strings for 200 responses (median ~3.6 KB, tail up to 25 MB)
    sizes_200: List[str] = []
    for _ in range(4096):
        val = int(math.exp(rng.gauss(8.2, 1.65)))
        val = max(64, min(25_000_000, val))
        sizes_200.append(str(val))
    sizes_err = [str(rng.randint(150, 1500)) for _ in range(512)]

    # 30-day diurnal hour table (weighted: day/night sinusoid * weekday/weekend)
    hour_pool: List[int] = []
    for h_idx in range(SYNTH_DAYS * 24):
        hour = h_idx % 24
        dow = (h_idx // 24) % 7  # 2025-12-01 is Monday (0)
        diurnal = 1.0 + 0.75 * math.cos((hour - 14) * math.pi / 12.0)  # peak 14:00, low 02:00
        wknd = 0.75 if dow >= 5 else 1.0
        w = max(1, int(round(diurnal * wknd * 10)))
        hour_pool.extend([SYNTH_TS_BASE + h_idx * 3600] * w)

    return ips, reqs, statuses, sizes_200, sizes_err, hour_pool


def _gen_logs_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Generate one compressed synthetic web log part via zstd -1."""
    out_path = Path(task["out_path"])
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    seed = int(task["seed"])
    base_seed = int(task["base_seed"])
    target_bytes = int(task["target_bytes"])
    target_docs = int(task["target_docs"])

    ips, reqs, statuses, sizes_200, sizes_err, hour_pool = _build_synth_tables(base_seed)
    n_ips = len(ips)
    n_reqs = len(reqs)
    n_st = len(statuses)
    n_s200 = len(sizes_200)
    n_serr = len(sizes_err)
    n_hr = len(hour_pool)  # sorted by time, an hour appears as often as its share of the traffic
    lo, hi, live_from = float(task["lo"]), float(task["hi"]), int(task["live_from"])
    # (first position, positions) of each hour in the pool, to spread its lines over the hour
    span: Dict[int, Tuple[int, int]] = {}
    for k, h in enumerate(hour_pool):
        a, n = span.get(h, (k, 0))
        span[h] = (a, n + 1)
    log_ips = math.log(n_ips + 1)
    log_reqs = math.log(n_reqs + 1)

    rng = random.Random(seed)
    rf = rng.random
    ri = rng.randrange
    exp = math.exp

    proc = subprocess.Popen(
        ["zstd", "-1", "-q", "-T1", "-f", "-o", str(tmp_path)],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    docs = 0
    raw_bytes = 0
    chunk: List[str] = []
    chunk_len = 0
    append = chunk.append
    BATCH = 10_000
    t0 = time.perf_counter()

    try:
        while True:
            if target_docs > 0 and docs >= target_docs:
                break
            if target_bytes > 0 and raw_bytes >= target_bytes:
                break
            ip_i = int(exp(rf() * log_ips)) - 1
            if ip_i >= n_ips:
                ip_i = n_ips - 1
            elif ip_i < 0:
                ip_i = 0
            rq_i = int(exp(rf() * log_reqs)) - 1
            if rq_i >= n_reqs:
                rq_i = n_reqs - 1
            elif rq_i < 0:
                rq_i = 0
            req = reqs[rq_i]
            st = statuses[ri(n_st)]
            if st == 304 or st == 401 or req[0] == "H":
                sz = "0"
            elif st == 200:
                sz = sizes_200[ri(n_s200)]
            elif st == 301 or st == 302:
                sz = "256"
            else:
                sz = sizes_err[ri(n_serr)]
            # Lines come in the order of time, like from real servers, up to 15 s late.
            if live_from:
                ts = live_from + docs // 500 - ri(16)
            else:
                pos = min(n_hr - 1e-6, (lo + (hi - lo) * raw_bytes / target_bytes) * n_hr)
                h = hour_pool[int(pos)]
                a, n = span[h]
                ts = h + int((pos - a) / n * 3600) - ri(16)
            line = f'{{"@timestamp":{ts},"clientip":"{ips[ip_i]}","request":"{req}","status":{st},"size":{sz}}}\n'
            append(line)
            chunk_len += len(line)
            raw_bytes += len(line)
            docs += 1
            if len(chunk) >= BATCH:
                proc.stdin.write("".join(chunk).encode("ascii"))
                chunk.clear()
                chunk_len = 0
        if chunk:
            proc.stdin.write("".join(chunk).encode("ascii"))
            chunk.clear()
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        rc = proc.wait(timeout=600)
        if rc != 0:
            raise RuntimeError(f"zstd failed ({rc}) for {out_path.name}: {stderr}")
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    tmp_path.replace(out_path)
    comp_bytes = out_path.stat().st_size
    return {
        "name": out_path.name,
        "role": task["role"],
        "docs": docs,
        "uncompressed_bytes": raw_bytes,
        "compressed_bytes": comp_bytes,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def generate_synthetic_logs(args: argparse.Namespace) -> Dict[str, Any]:
    """Generate deterministic compressed synthetic web log parts using 2/3 of cores."""
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    logs_mb, _ = resolve_caps_mb(args)
    target_total_bytes = int(logs_mb * 1_000_000)
    daily_docs = SYNTH_DAILY_DOCS_TRIAL if args.mode == "trial" else SYNTH_DAILY_DOCS_FULL
    manifest_path = data_dir / "logs-manifest.json"

    ncpu = os.cpu_count() or 2
    workers = max(1, (ncpu * 2) // 3)
    n_parts = 1 if args.mode == "trial" else SYNTH_PARTS

    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text())
            all_exist = all((data_dir / f["name"]).exists() for f in m.get("parts", []))
            daily_ok = m.get("daily") and (data_dir / m["daily"]["name"]).exists()
            if (
                m.get("version") == SYNTH_MANIFEST_VERSION
                and m.get("seed") == args.seed
                and m.get("mode") == args.mode
                and abs(m.get("logs_max_mb", -1) - logs_mb) < 0.01
                and m.get("daily_docs") == daily_docs
                and all_exist
                and daily_ok
            ):
                log(
                    f"  synthetic logs already prepared: {len(m['parts'])} parts, "
                    f"{m['total_docs']:,} docs, {fmt_bytes(m['total_compressed_bytes'])} compressed"
                )
                return m
        except Exception:
            pass

    # Clean old synthetic parts if parameters changed
    for old in data_dir.glob("logs-part-*.json.zst"):
        old.unlink()
    old_daily = data_dir / "logs-daily.json.zst"
    if old_daily.exists():
        old_daily.unlink()

    log(
        f"  generating synthetic logs: target {logs_mb:.0f} MB raw across {n_parts} parts "
        f"+ {daily_docs:,} held-out daily docs ({workers}/{ncpu} cores, seed={args.seed})..."
    )
    per_part_bytes = target_total_bytes // n_parts
    tasks = []
    for i in range(n_parts):
        tb = per_part_bytes if i < n_parts - 1 else target_total_bytes - per_part_bytes * (n_parts - 1)
        tasks.append({
            "out_path": str(data_dir / f"logs-part-{i:02d}.json.zst"),
            "role": "logs",
            "seed": args.seed + 1000 + i,
            "base_seed": args.seed,
            "target_bytes": tb,
            "target_docs": 0,
            "lo": i / n_parts,
            "hi": (i + 1) / n_parts,
            "live_from": 0,
        })
    tasks.append({
        "out_path": str(data_dir / "logs-daily.json.zst"),
        "role": "daily",
        "seed": args.seed + 9000,
        "base_seed": args.seed,
        "target_bytes": 0,
        "target_docs": daily_docs,
        "lo": 0,
        "hi": 1,
        "live_from": SYNTH_TS_BASE + SYNTH_DAYS * 86400,
    })

    t0 = time.perf_counter()
    with mp.Pool(processes=workers) as pool:
        results = pool.map(_gen_logs_worker, tasks)
    wall = max(0.001, time.perf_counter() - t0)

    parts = sorted([r for r in results if r["role"] == "logs"], key=lambda x: x["name"])
    daily = next(r for r in results if r["role"] == "daily")
    total_docs = sum(r["docs"] for r in parts)
    total_raw = sum(r["uncompressed_bytes"] for r in parts)
    total_comp = sum(r["compressed_bytes"] for r in results)

    manifest = {
        "version": SYNTH_MANIFEST_VERSION,
        "seed": args.seed,
        "mode": args.mode,
        "logs_max_mb": logs_mb,
        "daily_docs": daily_docs,
        "n_clients": SYNTH_N_CLIENTS,
        "n_urls": SYNTH_N_URLS,
        "ts_base": SYNTH_TS_BASE,
        "days": SYNTH_DAYS,
        "workers": workers,
        "wall_s": round(wall, 2),
        "total_docs": total_docs,
        "total_uncompressed_bytes": total_raw,
        "total_compressed_bytes": total_comp,
        "parts": parts,
        "daily": daily,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log(
        f"  synthetic logs done in {wall:.1f}s: {total_docs:,} docs, "
        f"{fmt_bytes(total_raw)} raw -> {fmt_bytes(total_comp)} compressed "
        f"({total_raw / 1e6 / wall:.1f} MB/s raw)"
    )
    return manifest


def step_prepare(args: argparse.Namespace) -> Dict[str, Any]:
    """Download PMC prefix and generate synthetic logs without starting any container."""
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    info: Dict[str, Any] = {"files": []}

    free_gb = free_disk_gb(data_dir)
    log(f"Host free disk: {free_gb:.1f} GiB (min required: {args.min_free_gb:.1f} GiB)")
    if free_gb < args.min_free_gb:
        raise RuntimeError(f"Insufficient free disk: {free_gb:.1f} GiB < {args.min_free_gb:.1f} GiB")

    # 1. Generate synthetic web server logs (compressed .json.zst parts + held-out daily)
    synth = generate_synthetic_logs(args)
    for p in synth["parts"]:
        info["files"].append({
            "name": p["name"],
            "compressed_bytes": p["compressed_bytes"],
            "uncompressed_bytes": p["uncompressed_bytes"],
            "docs": p["docs"],
            "role": "logs",
        })
    info["files"].append({
        "name": synth["daily"]["name"],
        "compressed_bytes": synth["daily"]["compressed_bytes"],
        "uncompressed_bytes": synth["daily"]["uncompressed_bytes"],
        "docs": synth["daily"]["docs"],
        "role": "daily",
    })
    logs_comp = synth["total_compressed_bytes"]

    # 2. Download PMC CC-BY prefix
    if args.mode == "trial":
        pmc_dest = data_dir / "pmc-trial.json.bz2"
        pmc_size = download_file(PMC_URL, pmc_dest, max_bytes=PMC_TRIAL_PREFIX_BYTES)
    else:
        _, texts_mb = resolve_caps_mb(args)
        pmc_prefix = int((texts_mb * 1e6) / PMC_BZ2_RATIO_CONSERVATIVE)
        pmc_prefix = min(PMC_FULL_TOTAL_BYTES, max(PMC_TRIAL_PREFIX_BYTES, pmc_prefix))
        if logs_comp + pmc_prefix > MAX_DATA_BYTES:
            pmc_prefix = max(0, MAX_DATA_BYTES - logs_comp)
            log(f"  clamped pmc prefix to {fmt_bytes(pmc_prefix)} to stay under 8 GiB total")
        pmc_dest = data_dir / "pmc-prefix.json.bz2"
        pmc_size = download_file(PMC_URL, pmc_dest, max_bytes=pmc_prefix)
    info["files"].append({"name": pmc_dest.name, "compressed_bytes": pmc_size, "role": "texts"})

    total_comp = sum(f["compressed_bytes"] for f in info["files"])
    info["total_compressed_bytes"] = total_comp
    info["synth_manifest"] = synth
    log(f"Total compressed data in {data_dir}: {fmt_bytes(total_comp)}")
    if total_comp > MAX_DATA_BYTES:
        raise RuntimeError(f"Prepared data exceeds 8 GiB limit: {fmt_bytes(total_comp)}")

    # 3. Build engine-independent query samples (always refresh on prepare)
    build_samples(args, force=True)
    return info


def iter_zst_lines(paths: List[Path], skip_bytes: int = 0) -> Iterator[bytes]:
    """Stream lines from one or more .json.zst files via zstd -dc."""
    skipped = 0
    for p in paths:
        proc = subprocess.Popen(
            ["zstd", "-dc", str(p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                if skipped < skip_bytes:
                    skipped += len(line)
                    continue
                if line.strip():
                    yield line.rstrip(b"\r\n")
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)


def iter_multistream_bz2_lines(path: Path) -> Iterator[bytes]:
    """Stream complete JSON lines from a (possibly Range-truncated) multi-stream .bz2 file."""
    buf = b""
    pending = b""
    with open(path, "rb") as f:
        eof_file = False
        while True:
            dec = bz2.BZ2Decompressor()
            while not dec.eof:
                if not pending:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        eof_file = True
                        break
                    pending = chunk
                try:
                    out = dec.decompress(pending)
                    pending = dec.unused_data
                except (EOFError, OSError):
                    eof_file = True
                    pending = b""
                    break
                if out:
                    buf += out
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if line.strip():
                            yield line.rstrip(b"\r\n")
            if eof_file:
                break
            if not pending and not dec.eof:
                break
    # Note: intentionally drop trailing incomplete `buf` if file was Range-truncated.
    if buf.strip():
        try:
            json.loads(buf)
            yield buf.rstrip(b"\r\n")
        except Exception:
            pass


def data_paths_for(args: argparse.Namespace) -> Tuple[List[Path], List[Path], Path, int]:
    """Returns (logs_files, daily_files, pmc_file, daily_skip_bytes)."""
    d = Path(args.data_dir)
    logs = sorted(d.glob("logs-part-*.json.zst"))
    daily = [d / "logs-daily.json.zst"]
    pmc = d / ("pmc-trial.json.bz2" if args.mode == "trial" else "pmc-prefix.json.bz2")
    return logs, daily, pmc, 0


def _sample_log_part(
    path: Path,
    start_seq: int,
    expected_docs: int,
    ts_target: int,
    id_target: int,
) -> Dict[str, Any]:
    """Evenly sample timestamps, statuses, and IDs across one full log part."""
    stride_ts = max(1, (expected_docs - 1) // max(1, ts_target - 1)) if expected_docs > 1 and ts_target > 1 else 1
    stride_id = max(1, (expected_docs - 1) // max(1, id_target - 1)) if expected_docs > 1 and id_target > 1 else 1
    timestamps: List[int] = []
    statuses: set[int] = set()
    log_ids: List[str] = []
    docs_seen = 0
    bytes_seen = 0
    last_raw: Optional[bytes] = None
    last_idx = -1
    part_ts_min: Optional[int] = None
    part_ts_max: Optional[int] = None
    id_min_seq: Optional[int] = None
    id_max_seq: Optional[int] = None

    for idx, raw in enumerate(iter_zst_lines([path])):
        docs_seen += 1
        bytes_seen += len(raw) + 1
        last_raw = raw
        last_idx = idx
        want_ts = (idx % stride_ts == 0)
        want_id = (idx % stride_id == 0)
        if want_ts or want_id:
            try:
                doc = json.loads(raw)
                ts = doc.get("@timestamp")
                st = doc.get("status")
                if want_ts and isinstance(ts, int):
                    timestamps.append(ts)
                    part_ts_min = ts if part_ts_min is None else min(part_ts_min, ts)
                    part_ts_max = ts if part_ts_max is None else max(part_ts_max, ts)
                if isinstance(st, int):
                    statuses.add(st)
                if want_id:
                    gseq = start_seq + idx
                    log_ids.append(f"l-{gseq}")
                    id_min_seq = gseq if id_min_seq is None else min(id_min_seq, gseq)
                    id_max_seq = gseq if id_max_seq is None else max(id_max_seq, gseq)
            except Exception:
                pass

    # Always include the final line of the part so tail timestamps and IDs are represented.
    if last_raw is not None and last_idx >= 0 and (last_idx % stride_ts != 0 or last_idx % stride_id != 0):
        try:
            doc = json.loads(last_raw)
            ts = doc.get("@timestamp")
            st = doc.get("status")
            if isinstance(ts, int):
                timestamps.append(ts)
                part_ts_min = ts if part_ts_min is None else min(part_ts_min, ts)
                part_ts_max = ts if part_ts_max is None else max(part_ts_max, ts)
            if isinstance(st, int):
                statuses.add(st)
            gseq = start_seq + last_idx
            last_id = f"l-{gseq}"
            if not log_ids or log_ids[-1] != last_id:
                log_ids.append(last_id)
                id_min_seq = gseq if id_min_seq is None else min(id_min_seq, gseq)
                id_max_seq = gseq if id_max_seq is None else max(id_max_seq, gseq)
        except Exception:
            pass

    return {
        "name": path.name,
        "docs_seen": docs_seen,
        "expected_docs": expected_docs,
        "bytes_seen": bytes_seen,
        "start_seq": start_seq,
        "end_seq": start_seq + max(0, docs_seen - 1),
        "ts_min": part_ts_min,
        "ts_max": part_ts_max,
        "id_min_seq": id_min_seq,
        "id_max_seq": id_max_seq,
        "timestamps": timestamps,
        "statuses": sorted(statuses),
        "log_ids": log_ids,
    }


def _sample_daily_timestamps(daily_files: List[Path]) -> Dict[str, Any]:
    existing = [p for p in daily_files if p.exists()]
    if not existing:
        return {"docs_seen": 0, "ts_min": None, "ts_max": None}
    ts_min: Optional[int] = None
    ts_max: Optional[int] = None
    docs_seen = 0
    for idx, raw in enumerate(iter_zst_lines(existing)):
        docs_seen += 1
        if idx < 32 or idx % 500 == 0:
            try:
                ts = json.loads(raw).get("@timestamp")
                if isinstance(ts, int):
                    ts_min = ts if ts_min is None else min(ts_min, ts)
                    ts_max = ts if ts_max is None else max(ts_max, ts)
            except Exception:
                pass
        last_raw = raw
    if docs_seen > 0:
        try:
            ts = json.loads(last_raw).get("@timestamp")
            if isinstance(ts, int):
                ts_min = ts if ts_min is None else min(ts_min, ts)
                ts_max = ts if ts_max is None else max(ts_max, ts)
        except Exception:
            pass
    return {"docs_seen": docs_seen, "ts_min": ts_min, "ts_max": ts_max}


def _evenly_subsample(items: List[Any], limit: int) -> List[Any]:
    if len(items) <= limit or limit <= 0:
        return items
    if limit == 1:
        return [items[0]]
    return [items[round(i * (len(items) - 1) / (limit - 1))] for i in range(limit)]


def build_samples(args: argparse.Namespace, force: bool = False) -> Dict[str, Any]:
    """Build engine-independent query samples spanning the entire corpus and daily frontier."""
    out_path = Path(args.out_dir) / "samples.json"
    logs_mb, texts_mb = resolve_caps_mb(args)
    if out_path.exists() and not force:
        existing = json.loads(out_path.read_text())
        if existing.get("version") == SAMPLES_VERSION:
            return existing
        log(
            f"Existing {out_path.name} has version={existing.get('version')} "
            f"(expected {SAMPLES_VERSION}): rebuilding samples across whole corpus..."
        )

    log("Building engine-independent query sample set across all parts...")
    logs_files, daily_files, pmc_file, _ = data_paths_for(args)
    rng = random.Random(args.seed)

    # Sample texts across the whole loaded PMC corpus using reservoir sampling
    # so JSON parsing stays bounded while IDs, words, and phrases cover the full span.
    t_bytes = 0
    t_cap = int(texts_mb * 1024 * 1024)
    text_id_cap = 1500
    text_doc_cap = 600
    text_ids_res: List[Tuple[int, str]] = []
    text_docs_res: List[Tuple[int, bytes]] = []
    texts_seen = 0
    t_seq_max = -1
    for seq, raw in enumerate(iter_multistream_bz2_lines(pmc_file)):
        if t_cap > 0 and t_bytes + len(raw) + 1 > t_cap:
            break
        t_bytes += len(raw) + 1
        texts_seen += 1
        t_seq_max = seq
        if len(text_ids_res) < text_id_cap:
            text_ids_res.append((seq, f"t-{seq}"))
        else:
            j = rng.randrange(texts_seen)
            if j < text_id_cap:
                text_ids_res[j] = (seq, f"t-{seq}")
        if len(text_docs_res) < text_doc_cap:
            text_docs_res.append((seq, raw))
        else:
            j = rng.randrange(texts_seen)
            if j < text_doc_cap:
                text_docs_res[j] = (seq, raw)

    text_ids_res.sort(key=lambda x: x[0])
    text_docs_res.sort(key=lambda x: x[0])
    text_ids = [tid for _, tid in text_ids_res]
    words_set: List[str] = []
    phrases: List[str] = []
    for _, raw in text_docs_res:
        try:
            doc = json.loads(raw)
            body = doc.get("body", "")
            toks = [w.strip(".,;:()[]{}\"'") for w in body.split()[:400]]
            toks = [w for w in toks if len(w) >= 4 and w.isalpha() and w.isascii()]
            if len(toks) >= 20:
                words_set.extend(toks[:30])
                if len(phrases) < 400:
                    idx = rng.randrange(0, len(toks) - 3)
                    phrases.append(" ".join(toks[idx : idx + 2]))
        except Exception:
            pass
    uniq_words = sorted(set(w.lower() for w in words_set))
    rng.shuffle(uniq_words)
    uniq_words = uniq_words[:1000]

    # Sample logs across ALL parts (parallel per part when manifest matches the full load).
    l_cap = int(logs_mb * 1024 * 1024)
    manifest_path = Path(args.data_dir) / "logs-manifest.json"
    manifest_parts: Optional[List[Dict[str, Any]]] = None
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text())
            parts = sorted(m.get("parts", []), key=lambda x: x["name"])
            if [p["name"] for p in parts] == [f.name for f in logs_files]:
                total_m_bytes = sum(int(p.get("uncompressed_bytes", 0)) for p in parts)
                if l_cap <= 0 or l_cap >= total_m_bytes:
                    manifest_parts = parts
        except Exception:
            manifest_parts = None

    timestamps: List[int] = []
    log_ids: List[str] = []
    statuses: set[int] = set()
    part_reports: List[Dict[str, Any]] = []
    logs_seen = 0
    if manifest_parts is not None and logs_files:
        n_parts = len(logs_files)
        ts_per_part = max(2, math.ceil(4000 / n_parts))
        id_per_part = max(2, math.ceil(1500 / n_parts))
        tasks = []
        cursor = 0
        for pfile, pmeta in zip(logs_files, manifest_parts):
            pdocs = int(pmeta["docs"])
            tasks.append((pfile, cursor, pdocs, ts_per_part, id_per_part))
            cursor += pdocs
        with cf.ThreadPoolExecutor(max_workers=min(n_parts, max(1, os.cpu_count() or 2))) as ex:
            results = list(ex.map(lambda t: _sample_log_part(*t), tasks))
        expected_cursor = 0
        for res in results:
            if res["docs_seen"] != res["expected_docs"]:
                raise RuntimeError(
                    f"Manifest mismatch for {res['name']}: saw {res['docs_seen']} docs, "
                    f"manifest expected {res['expected_docs']}"
                )
            expected_cursor += res["docs_seen"]
            logs_seen += res["docs_seen"]
            timestamps.extend(res["timestamps"])
            statuses.update(res["statuses"])
            log_ids.extend(res["log_ids"])
            part_reports.append({
                "name": res["name"],
                "docs_seen": res["docs_seen"],
                "start_seq": res["start_seq"],
                "end_seq": res["end_seq"],
                "ts_min": res["ts_min"],
                "ts_max": res["ts_max"],
                "ts_samples": len(res["timestamps"]),
                "id_samples": len(res["log_ids"]),
                "id_min_seq": res["id_min_seq"],
                "id_max_seq": res["id_max_seq"],
            })
        timestamps = _evenly_subsample(timestamps, 4000)
        log_ids = _evenly_subsample(log_ids, 1500)
    else:
        # Single-pass reservoir fallback for partial caps or missing manifests.
        l_bytes = 0
        ts_cap = 4000
        id_cap = 1500
        ts_res: List[Tuple[int, int]] = []
        id_res: List[Tuple[int, str]] = []
        min_seen: Optional[int] = None
        max_seen: Optional[int] = None
        for seq, raw in enumerate(iter_zst_lines(logs_files)):
            if l_cap > 0 and l_bytes + len(raw) + 1 > l_cap:
                break
            l_bytes += len(raw) + 1
            logs_seen += 1
            # Keep reservoir updates cheap by checking JSON only when a slot is chosen.
            if len(ts_res) < ts_cap:
                pos_ts = len(ts_res)
                replace_ts = True
            else:
                pos_ts = rng.randrange(logs_seen)
                replace_ts = pos_ts < ts_cap
            if len(id_res) < id_cap:
                pos_id = len(id_res)
                replace_id = True
            else:
                pos_id = rng.randrange(logs_seen)
                replace_id = pos_id < id_cap
            if replace_ts or replace_id:
                try:
                    doc = json.loads(raw)
                    ts = doc.get("@timestamp")
                    st = doc.get("status")
                    if isinstance(ts, int):
                        min_seen = ts if min_seen is None else min(min_seen, ts)
                        max_seen = ts if max_seen is None else max(max_seen, ts)
                    if isinstance(st, int):
                        statuses.add(st)
                    if replace_ts and isinstance(ts, int):
                        if pos_ts == len(ts_res):
                            ts_res.append((seq, ts))
                        else:
                            ts_res[pos_ts] = (seq, ts)
                    if replace_id:
                        item = (seq, f"l-{seq}")
                        if pos_id == len(id_res):
                            id_res.append(item)
                        else:
                            id_res[pos_id] = item
                except Exception:
                    pass
        ts_res.sort(key=lambda x: x[0])
        id_res.sort(key=lambda x: x[0])
        timestamps = [ts for _, ts in ts_res]
        log_ids = [lid for _, lid in id_res]
        if min_seen is not None:
            timestamps.append(min_seen)
        if max_seen is not None:
            timestamps.append(max_seen)
        part_reports.append({
            "name": "sequential_reservoir",
            "docs_seen": logs_seen,
            "start_seq": 0,
            "end_seq": max(0, logs_seen - 1),
            "ts_min": min(timestamps) if timestamps else None,
            "ts_max": max(timestamps) if timestamps else None,
            "ts_samples": len(timestamps),
            "id_samples": len(log_ids),
            "id_min_seq": id_res[0][0] if id_res else None,
            "id_max_seq": id_res[-1][0] if id_res else None,
        })

    daily_info = _sample_daily_timestamps(daily_files)
    ts_min = min(timestamps) if timestamps else SYNTH_TS_BASE
    ts_max = max(timestamps) if timestamps else SYNTH_TS_BASE + SYNTH_DAYS * 86400
    daily_ts_min = daily_info["ts_min"]
    daily_ts_max = daily_info["ts_max"]
    daily_ordered = bool(
        daily_ts_min is not None and daily_ts_max is not None and daily_ts_min >= ts_max - 3600
    )

    samples = {
        "version": SAMPLES_VERSION,
        "seed": args.seed,
        "mode": args.mode,
        "data_dir": str(args.data_dir),
        "logs_max_mb": logs_mb,
        "texts_max_mb": texts_mb,
        "text_ids": text_ids[:1500],
        "log_ids": log_ids[:1500],
        "words": uniq_words,
        "phrases": phrases[:400],
        "ts_min": ts_min,
        "ts_max": ts_max,
        "ts_span_days": round((ts_max - ts_min) / 86400.0, 2),
        "daily_ts_min": daily_ts_min,
        "daily_ts_max": daily_ts_max,
        "daily_ordered": daily_ordered,
        "statuses": sorted(statuses) if statuses else [200, 304, 404],
        "logs_coverage": {
            "total_docs_seen": logs_seen,
            "id_first": log_ids[0] if log_ids else None,
            "id_last": log_ids[-1] if log_ids else None,
            "daily_docs_seen": daily_info["docs_seen"],
            "parts": part_reports,
        },
        "texts_coverage": {
            "total_docs_seen": texts_seen,
            "id_min_seq": text_ids_res[0][0] if text_ids_res else None,
            "id_max_seq": text_ids_res[-1][0] if text_ids_res else None,
            "max_doc_seq_seen": t_seq_max if t_seq_max >= 0 else None,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(samples, indent=1))
    tmp.replace(out_path)
    log(
        f"Saved samples v{SAMPLES_VERSION}: {len(samples['text_ids'])} text_ids "
        f"(max seq {samples['texts_coverage']['max_doc_seq_seen']}), "
        f"{len(samples['log_ids'])} log_ids ({samples['logs_coverage']['id_first']}..{samples['logs_coverage']['id_last']}), "
        f"{len(samples['words'])} words, {len(samples['phrases'])} phrases, "
        f"ts=[{ts_min}, {ts_max}] ({samples['ts_span_days']}d), "
        f"daily=[{daily_ts_min}, {daily_ts_max}] ordered={daily_ordered}"
    )
    return samples


def generate_query_sequence(
    samples: Dict[str, Any],
    seed: int,
    count_per_type: int,
    frontier_share: float = 0.30,
) -> Dict[str, List[Tuple[str, str, Optional[bytes]]]]:
    """Generate deterministic (method, path, body_bytes) lists per search type."""
    rng = random.Random(seed)
    words = samples["words"] or ["study", "results", "cell", "patient"]
    phrases = samples["phrases"] or ["control group"]
    text_ids = samples["text_ids"] or ["t-0"]
    log_ids = samples["log_ids"] or ["l-0"]
    ts_min = int(samples["ts_min"])
    ts_max = max(ts_min + 3600, int(samples["ts_max"]))
    span = ts_max - ts_min
    daily_ts_min = samples.get("daily_ts_min")
    daily_ts_max = samples.get("daily_ts_max")
    daily_ordered = bool(samples.get("daily_ordered", False))
    statuses = samples["statuses"]
    clamped_share = max(0.0, min(1.0, float(frontier_share)))
    n_frontier = int(round(count_per_type * clamped_share))

    def make_frontier_flags() -> List[bool]:
        flags = [True] * n_frontier + [False] * (count_per_type - n_frontier)
        rng.shuffle(flags)
        return flags

    def ts_window(frontier: bool) -> Tuple[int, int]:
        if frontier:
            lookback = max(600, int(span * rng.uniform(0.005, 0.05)))
            lo_start = max(ts_min, ts_max - lookback)
            if daily_ordered and daily_ts_min is not None and daily_ts_max is not None:
                hi_start = max(lo_start, int(daily_ts_min))
                start = rng.randint(lo_start, hi_start)
                end = max(start + 600, int(daily_ts_max))
                return start, end
            start = rng.randint(lo_start, ts_max)
            end = max(start + 600, ts_max, int(daily_ts_max) if daily_ts_max is not None else ts_max)
            return start, end
        win = max(600, int(span * rng.uniform(0.05, 0.45)))
        start = rng.randint(ts_min, max(ts_min, ts_max - win))
        return start, start + win

    def q_full_text_hl(_frontier: bool) -> Tuple[str, str, bytes]:
        w1, w2 = rng.choice(words), rng.choice(words)
        body = {
            "size": 10,
            "_source": ["name", "journal", "accession"],
            "query": {"match": {"body": f"{w1} {w2}"}},
            "highlight": {"fields": {"body": {"fragment_size": 150, "number_of_fragments": 2}}},
        }
        return "POST", "/texts/_search?request_cache=false", json.dumps(body).encode()

    def q_phrase(_frontier: bool) -> Tuple[str, str, bytes]:
        ph = rng.choice(phrases)
        body = {
            "size": 10,
            "_source": ["name", "journal", "accession"],
            "query": {"match_phrase": {"body": ph}},
        }
        return "POST", "/texts/_search?request_cache=false", json.dumps(body).encode()

    def q_log_range_sort(frontier: bool) -> Tuple[str, str, bytes]:
        a, b = ts_window(frontier)
        st = rng.choice(statuses)
        order = rng.choice(["asc", "desc"])
        body = {
            "size": 20,
            "query": {
                "bool": {
                    "filter": [
                        {"range": {"@timestamp": {"gte": a, "lte": b}}},
                        {"term": {"status": st}},
                    ]
                }
            },
            "sort": [{"@timestamp": {"order": order}}],
        }
        return "POST", "/logs/_search?request_cache=false", json.dumps(body).encode()

    def q_log_terms_histo(frontier: bool) -> Tuple[str, str, bytes]:
        a, b = ts_window(frontier)
        interval = rng.choice(["1h", "6h", "1d"])
        body = {
            "size": 0,
            "query": {"range": {"@timestamp": {"gte": a, "lte": b}}},
            "aggs": {
                "by_status": {"terms": {"field": "status", "size": 10}},
                "over_time": {
                    "date_histogram": {
                        "field": "@timestamp",
                        "fixed_interval": interval,
                    }
                },
            },
        }
        return "POST", "/logs/_search?request_cache=false", json.dumps(body).encode()

    def q_log_status_count(frontier: bool) -> Tuple[str, str, bytes]:
        a, b = ts_window(frontier)
        body = {
            "size": 0,
            "query": {"range": {"@timestamp": {"gte": a, "lte": b}}},
            "aggs": {"statuses": {"terms": {"field": "status", "size": 20}}},
        }
        return "POST", "/logs/_search?request_cache=false", json.dumps(body).encode()

    def q_get_text_by_id(_frontier: bool) -> Tuple[str, str, Optional[bytes]]:
        return "GET", f"/texts/_doc/{rng.choice(text_ids)}", None

    def q_get_log_by_id(_frontier: bool) -> Tuple[str, str, bytes]:
        # Data streams return 404 on GET /logs/_doc/<id> in OpenSearch 3.10.1;
        # query via ids filter instead.
        body = {"size": 1, "query": {"ids": {"values": [rng.choice(log_ids)]}}}
        return "POST", "/logs/_search?request_cache=false", json.dumps(body).encode()

    builders = {
        "full_text_hl": (q_full_text_hl, False),
        "phrase": (q_phrase, False),
        "log_range_sort": (q_log_range_sort, True),
        "log_terms_histo": (q_log_terms_histo, True),
        "log_status_count": (q_log_status_count, True),
        "get_text_by_id": (q_get_text_by_id, False),
        "get_log_by_id": (q_get_log_by_id, False),
    }
    out: Dict[str, List[Tuple[str, str, Optional[bytes]]]] = {}
    for k, (fn, uses_range) in builders.items():
        if uses_range:
            flags = make_frontier_flags()
            out[k] = [fn(fl) for fl in flags]
        else:
            out[k] = [fn(False) for _ in range(count_per_type)]
    return out


def product_port(args: argparse.Namespace, product: str) -> int:
    return args.os_port if product == "os" else args.qx_port


def product_image(args: argparse.Namespace, product: str) -> str:
    return args.os_image if product == "os" else args.quorix_image


def stop_other_product(product: str) -> None:
    other = "qx" if product == "os" else "os"
    sh(["docker", "stop", "-t", "60", CONTAINER_NAMES[other]], check=False)


def ensure_volume(product: str) -> str:
    vol = VOLUME_NAMES[product]
    sh(["docker", "volume", "create", vol])
    return vol


def remove_container_keep_volume(product: str) -> None:
    sh(["docker", "rm", "-f", CONTAINER_NAMES[product]], check=False)


def start_container_only(
    args: argparse.Namespace,
    product: str,
    cpus: Optional[int] = None,
    mem: Optional[str] = None,
    os_heap: Optional[str] = None,
    recreate: bool = False,
) -> None:
    stop_other_product(product)
    name = CONTAINER_NAMES[product]
    port = product_port(args, product)
    vol = ensure_volume(product)
    img = product_image(args, product)
    cpu_val = cpus if cpus is not None else args.cpus
    mem_val = mem or args.mem
    heap_val = os_heap or args.os_heap

    exists = bool(sh(["docker", "ps", "-a", "-q", "-f", f"name=^{name}$"], check=False))
    if exists and recreate:
        sh(["docker", "rm", "-f", name], check=False)
        exists = False

    if not exists:
        lim = [
            "--cpus", str(cpu_val),
            "--memory", mem_val,
            "--memory-swap", mem_val,
            "--ulimit", "memlock=-1:-1",
            "--ulimit", "nofile=65536:65536",
        ]
        if product == "os":
            cmd = [
                "docker", "run", "-d", "--name", name,
                "-p", f"127.0.0.1:{port}:9200",
                "-v", f"{vol}:{DATA_PATHS['os']}",
                *lim,
                "-e", "discovery.type=single-node",
                "-e", "DISABLE_INSTALL_DEMO_CONFIG=true",
                "-e", "DISABLE_SECURITY_PLUGIN=true",
                "-e", f"OPENSEARCH_JAVA_OPTS=-Xms{heap_val} -Xmx{heap_val}",
                img,
            ]
        else:
            cmd = [
                "docker", "run", "-d", "--name", name,
                "-p", f"127.0.0.1:{port}:9200",
                "-v", f"{vol}:{DATA_PATHS['qx']}",
                *lim,
                img,
            ]
        sh(cmd)
    else:
        sh(["docker", "start", name])


def start_product(
    args: argparse.Namespace,
    product: str,
    cpus: Optional[int] = None,
    mem: Optional[str] = None,
    os_heap: Optional[str] = None,
    recreate: bool = False,
    timeout: float = 240.0,
) -> float:
    start_container_only(args, product, cpus=cpus, mem=mem, os_heap=os_heap, recreate=recreate)
    return wait_ready(product_port(args, product), CONTAINER_NAMES[product], timeout=timeout)


def _container_logs_tail(container: str, lines: int = 200) -> str:
    r = subprocess.run(
        ["docker", "logs", "--tail", str(lines), container],
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = r.stdout
    if r.stderr:
        combined = f"{combined}\n{r.stderr}" if combined else r.stderr
    return "\n".join(combined.splitlines()[-lines:])


def container_health(container: str) -> Dict[str, Any]:
    out = sh(
        [
            "docker", "inspect", "-f",
            "{{.State.Status}}|{{.State.OOMKilled}}|{{.RestartCount}}|{{.State.ExitCode}}|{{.State.StartedAt}}|{{.State.FinishedAt}}|{{.State.Error}}",
            container,
        ],
        check=False,
    )
    parts = out.split("|", 6)
    if len(parts) < 4:
        return {
            "status": "unknown",
            "oom_killed": False,
            "restarts": 0,
            "exit_code": -1,
            "started_at": None,
            "finished_at": None,
            "inspect_error": None,
        }
    return {
        "status": parts[0],
        "oom_killed": parts[1].lower() == "true",
        "restarts": int(parts[2]) if parts[2].isdigit() else 0,
        "exit_code": int(parts[3]) if parts[3].lstrip("-").isdigit() else -1,
        "started_at": parts[4] if len(parts) > 4 else None,
        "finished_at": parts[5] if len(parts) > 5 else None,
        "inspect_error": parts[6] if len(parts) > 6 and parts[6] else None,
    }


def is_container_dead(
    health: Dict[str, Any],
    base_restarts: int = 0,
    base_oom_kill: int = 0,
    cg_latest: Optional[Dict[str, Any]] = None,
) -> bool:
    if health.get("status") in ("exited", "dead", "removing", "missing"):
        return True
    if health.get("oom_killed"):
        return True
    if int(health.get("restarts", 0)) > base_restarts:
        return True
    if cg_latest and int(cg_latest.get("oom_kill", 0)) > base_oom_kill:
        return True
    return False


def capture_death_info(
    container: str,
    step_name: str,
    mon: Optional[CgroupMonitor] = None,
    health: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    h = health or container_health(container)
    cg_last = mon.latest() if mon else None
    mem_events = cg_last.get("memory_events") if cg_last else None
    if cg_last is None and mon is not None:
        cg_sum = mon.slice_summary(0)
        cg_last = cg_sum.get("last_sample")
        mem_events = cg_sum.get("memory_events_end")
    try:
        logs_tail = _container_logs_tail(container, 200)
    except Exception as e:
        logs_tail = f"<failed to read logs: {e!r}>"
    return {
        "step": step_name,
        "at": iso_now(),
        "status": h.get("status"),
        "exit_code": h.get("exit_code"),
        "oom_killed": h.get("oom_killed"),
        "restarts": h.get("restarts"),
        "inspect_error": h.get("inspect_error"),
        "started_at": h.get("started_at"),
        "finished_at": h.get("finished_at"),
        "memory_events": mem_events,
        "last_cgroup": (
            {
                "anon_mib": round(cg_last["anon_mib"], 1),
                "file_mib": round(cg_last["file_mib"], 1),
                "total_mib": round(cg_last["total_mib"], 1),
                "peak_mib": round(cg_last["peak_mib"], 1),
                "cpu_s": round(cg_last["cpu_s"], 2),
            }
            if cg_last
            else None
        ),
        "logs_tail_lines": len(logs_tail.splitlines()) if logs_tail else 0,
        "logs_tail": logs_tail,
    }


def wait_ready(port: int, container: str, timeout: float = 240.0) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = container_health(container)
        if h["status"] in ("exited", "dead") or h["oom_killed"]:
            tail = _container_logs_tail(container, 200)
            raise RuntimeError(
                f"Container {container} exited (status={h['status']} oom={h['oom_killed']} exit={h['exit_code']}):\n{tail[-2000:]}"
            )
        try:
            st, _ = http_req(port, "GET", "/_cluster/health?wait_for_status=yellow&timeout=5s", timeout=10.0)
            if st == 200:
                return round(time.time() - t0, 2)
        except Exception:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Container {container} not ready within {timeout}s")


def wait_search_ready(port: int, container: str, timeout: float = 240.0) -> float:
    """Measure seconds from restart until an actual _search returns HTTP 200."""
    t0 = time.time()
    payload = json.dumps({"size": 1, "query": {"match_all": {}}}).encode()
    while time.time() - t0 < timeout:
        h = container_health(container)
        if h["status"] in ("exited", "dead") or h["oom_killed"]:
            raise RuntimeError(
                f"Container {container} exited during restart "
                f"(status={h['status']} oom={h['oom_killed']} exit={h['exit_code']})"
            )
        try:
            st, _ = http_req(port, "POST", "/logs,texts/_search?request_cache=false", body=payload, timeout=10.0)
            if st == 200:
                return round(time.time() - t0, 2)
        except Exception:
            pass
        time.sleep(0.15)
    raise RuntimeError(f"Search did not answer within {timeout}s")


def _norm_setting(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val).strip().lower()


def _flatten_index_settings(section: Dict[str, Any], prefix: str = "index") -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for k, v in section.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(_flatten_index_settings(v, full))
        else:
            flat[full] = v
    return flat


def apply_and_verify_settings(
    port: int,
    index_name: str,
    updates: Optional[Dict[str, Any]],
    expected_required: Dict[str, Any],
    expected_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply optional index settings and read them back; fail loudly on mismatch."""
    if updates is not None:
        st, raw = http_req(port, "PUT", f"/{index_name}/_settings", body={"index": updates}, timeout=60.0)
        if st >= 300:
            raise RuntimeError(
                f"Failed setting {updates} on {index_name} (HTTP {st}): {raw[:500].decode('utf-8', 'replace')}"
            )

    st, raw = http_req(port, "GET", f"/{index_name}/_settings?include_defaults=true", timeout=60.0)
    if st >= 300:
        st, raw = http_req(port, "GET", f"/{index_name}/_settings", timeout=60.0)
    if st >= 300:
        raise RuntimeError(
            f"Failed reading settings for {index_name} (HTTP {st}): {raw[:500].decode('utf-8', 'replace')}"
        )
    data = json.loads(raw) if raw else {}
    if not isinstance(data, dict) or not data:
        raise RuntimeError(f"Empty settings response for {index_name}: {raw[:300].decode('utf-8', 'replace')}")

    verified: Dict[str, Any] = {}
    for backing_idx, entry in sorted(data.items()):
        if not isinstance(entry, dict):
            continue
        raw_settings = entry.get("settings", {}) if isinstance(entry.get("settings"), dict) else {}
        raw_defaults = entry.get("defaults", {}) if isinstance(entry.get("defaults"), dict) else {}
        flat_eff: Dict[str, Any] = {}
        if isinstance(raw_defaults.get("index"), dict):
            flat_eff.update(_flatten_index_settings(raw_defaults["index"], "index"))
        for k, v in raw_defaults.items():
            if k.startswith("index.") and not isinstance(v, dict):
                flat_eff[k] = v
        if isinstance(raw_settings.get("index"), dict):
            flat_eff.update(_flatten_index_settings(raw_settings["index"], "index"))
        for k, v in raw_settings.items():
            if k.startswith("index.") and not isinstance(v, dict):
                flat_eff[k] = v

        checked: Dict[str, Any] = {}
        for key, exp_val in expected_required.items():
            if key not in flat_eff:
                raise RuntimeError(
                    f"Settings verification failed for {index_name} (backing={backing_idx}): "
                    f"missing {key} (expected {exp_val!r}); returned keys={sorted(flat_eff.keys())[:30]}"
                )
            actual = flat_eff[key]
            if _norm_setting(actual) != _norm_setting(exp_val):
                raise RuntimeError(
                    f"Settings verification failed for {index_name} (backing={backing_idx}): "
                    f"{key}={actual!r}, expected {exp_val!r}"
                )
            checked[key] = actual

        if expected_cache:
            for key, exp_val in expected_cache.items():
                if key not in flat_eff:
                    checked[key] = "not_returned"
                    continue
                actual = flat_eff[key]
                if _norm_setting(actual) != _norm_setting(exp_val):
                    raise RuntimeError(
                        f"Cache settings verification failed for {index_name} (backing={backing_idx}): "
                        f"{key}={actual!r}, expected {exp_val!r}"
                    )
                checked[key] = actual

        verified[backing_idx] = checked
    return verified


def _extract_cache_block(total: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    rc = total.get("request_cache") or {}
    qc = total.get("query_cache") or {}
    return {
        "request_cache": {
            "hit_count": int(rc.get("hit_count", 0)),
            "miss_count": int(rc.get("miss_count", 0)),
            "memory_size_in_bytes": int(rc.get("memory_size_in_bytes", 0)),
            "evictions": int(rc.get("evictions", 0)),
        },
        "query_cache": {
            "hit_count": int(qc.get("hit_count", 0)),
            "miss_count": int(qc.get("miss_count", 0)),
            "memory_size_in_bytes": int(qc.get("memory_size_in_bytes", 0)),
            "total_count": int(qc.get("total_count", 0)),
            "cache_count": int(qc.get("cache_count", 0)),
            "evictions": int(qc.get("evictions", 0)),
        },
    }


def read_cache_stats(port: int, product: str) -> Dict[str, Any]:
    """Read request_cache and query_cache stats from indices or node stats."""
    for ep in ("/logs,texts/_stats/request_cache,query_cache", "/_stats/request_cache,query_cache"):
        try:
            st, raw = http_req(port, "GET", ep, timeout=30.0)
            if st == 200 and raw:
                d = json.loads(raw)
                total = d.get("_all", {}).get("total")
                if not isinstance(total, dict):
                    agg_rc = {"hit_count": 0, "miss_count": 0, "memory_size_in_bytes": 0, "evictions": 0}
                    agg_qc = {"hit_count": 0, "miss_count": 0, "memory_size_in_bytes": 0, "total_count": 0, "cache_count": 0, "evictions": 0}
                    indices = d.get("indices", {})
                    if indices:
                        for iv in indices.values():
                            b = _extract_cache_block(iv.get("total", {}))
                            for k in agg_rc:
                                agg_rc[k] += b["request_cache"][k]
                            for k in agg_qc:
                                agg_qc[k] += b["query_cache"][k]
                        total = {"request_cache": agg_rc, "query_cache": agg_qc}
                if isinstance(total, dict) and ("request_cache" in total or "query_cache" in total):
                    block = _extract_cache_block(total)
                    return {
                        "endpoint": ep,
                        "request_cache": block["request_cache"],
                        "query_cache": block["query_cache"],
                        "query_cache_note": (
                            "reported_by_stats" if product == "os"
                            else "quorix_stats_may_report_zero_for_internal_filter_cache"
                        ),
                    }
        except Exception:
            pass
    try:
        ep = "/_nodes/stats/indices/request_cache,query_cache"
        st, raw = http_req(port, "GET", ep, timeout=30.0)
        if st == 200 and raw:
            d = json.loads(raw)
            nodes = d.get("nodes", {})
            agg_rc = {"hit_count": 0, "miss_count": 0, "memory_size_in_bytes": 0, "evictions": 0}
            agg_qc = {"hit_count": 0, "miss_count": 0, "memory_size_in_bytes": 0, "total_count": 0, "cache_count": 0, "evictions": 0}
            for n in nodes.values():
                b = _extract_cache_block(n.get("indices", {}))
                for k in agg_rc:
                    agg_rc[k] += b["request_cache"][k]
                for k in agg_qc:
                    agg_qc[k] += b["query_cache"][k]
            return {
                "endpoint": ep,
                "request_cache": agg_rc,
                "query_cache": agg_qc,
                "query_cache_note": (
                    "reported_by_stats" if product == "os"
                    else "quorix_stats_may_report_zero_for_internal_filter_cache"
                ),
            }
    except Exception:
        pass
    return {"endpoint": None, "request_cache": None, "query_cache": None}


def compute_cache_delta(
    before: Optional[Dict[str, Any]], after: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    if not before or not after:
        return {"available": False}
    out: Dict[str, Any] = {"available": True, "endpoint": after.get("endpoint") or before.get("endpoint")}
    for kind in ("request_cache", "query_cache"):
        b = before.get(kind)
        a = after.get(kind)
        if b is None or a is None:
            out[kind] = None
            continue
        out[kind] = {
            "hit_count_delta": a["hit_count"] - b["hit_count"],
            "miss_count_delta": a["miss_count"] - b["miss_count"],
            "memory_size_after_bytes": a["memory_size_in_bytes"],
            "evictions_delta": a["evictions"] - b["evictions"],
        }
    return out


def assert_no_request_cache_hits(product: str, context: str, delta: Dict[str, Any]) -> None:
    rc = delta.get("request_cache") if isinstance(delta, dict) else None
    if rc is None:
        log(f"[{product}] warning: request_cache stats unavailable around {context}")
        return
    hits = rc.get("hit_count_delta", 0)
    if hits > 0:
        raise RuntimeError(
            f"[{product}] request_cache served {hits} hit(s) during {context} "
            f"(misses={rc.get('miss_count_delta')}, bytes={rc.get('memory_size_after_bytes')})"
        )


def stop_product(product: str) -> None:
    sh(["docker", "stop", "-t", "60", CONTAINER_NAMES[product]], check=False)


def reset_indices(port: int) -> Dict[str, Any]:
    """Delete old indices/data streams and recreate `logs` data stream + `texts` index."""
    notes: Dict[str, Any] = {}
    for path in ("/_data_stream/logs", "/logs", "/texts", "/_index_template/quorix-compare-logs-template"):
        try:
            http_req(port, "DELETE", path, timeout=60.0)
        except Exception:
            pass
    # Put template for logs data stream
    st, raw = http_req(port, "PUT", "/_index_template/quorix-compare-logs-template", body=LOGS_INDEX_TEMPLATE, timeout=60.0)
    notes["template_status"] = st
    if st >= 400:
        raise RuntimeError(f"Failed creating logs index template ({st}): {raw[:500].decode('utf-8','replace')}")
    st_ds, raw_ds = http_req(port, "PUT", "/_data_stream/logs", timeout=60.0)
    notes["data_stream_create_status"] = st_ds
    if st_ds >= 400:
        notes["data_stream_create_note"] = raw_ds[:300].decode("utf-8", "replace")
    st_tx, raw_tx = http_req(port, "PUT", "/texts", body=TEXTS_INDEX_BODY, timeout=60.0)
    notes["texts_create_status"] = st_tx
    if st_tx >= 400:
        raise RuntimeError(f"Failed creating texts index ({st_tx}): {raw_tx[:500].decode('utf-8','replace')}")
    return notes


def bulk_load_stream(
    port: int,
    label: str,
    lines_iter: Iterator[bytes],
    index_name: str,
    op_type: str,
    id_prefix: str,
    batch_docs: int,
    max_bytes: int,
    clients: int,
    sanitize_pmc: bool = False,
) -> Dict[str, Any]:
    """Stream NDJSON lines through N parallel keep-alive HTTP clients into /_bulk."""
    q: queue.Queue[Optional[Tuple[bytes, int, int]]] = queue.Queue(maxsize=clients * 3)
    stats_lock = threading.Lock()
    stats = {
        "docs_sent": 0,
        "docs_ok": 0,
        "docs_failed": 0,
        "uncompressed_bytes": 0,
        "http_errors": 0,
        "bulk_requests": 0,
        "refused_429": 0,
        "sample_errors": [],
    }
    client = KeepAliveClient(port, timeout=180.0)

    def worker() -> None:
        while True:
            item = q.get()
            if item is None:
                return
            payload, n_docs, raw_bytes = item
            try:
                # A node that is short of memory refuses a whole request with 429 before it writes anything. Clients wait and
                # send it again; the time counts, and the number of refused requests is a row of the table.
                for attempt in range(1, 31):
                    st, raw, _ = client.request(
                        "POST", "/_bulk", body=payload, content_type="application/x-ndjson"
                    )
                    if st != 429:
                        break
                    with stats_lock:
                        stats["refused_429"] += 1
                    time.sleep(min(2.0, 0.1 * attempt))
            except Exception as e:
                with stats_lock:
                    stats["http_errors"] += 1
                    stats["docs_failed"] += n_docs
                    if len(stats["sample_errors"]) < 5:
                        stats["sample_errors"].append(repr(e)[:300])
                continue
            failed = 0
            err_msg = None
            if st != 200:
                failed = n_docs
                err_msg = f"HTTP {st}: {raw[:300].decode('utf-8', 'replace')}"
                with stats_lock:
                    stats["http_errors"] += 1
            else:
                try:
                    resp = json.loads(raw)
                    if resp.get("errors"):
                        for it in resp.get("items", []):
                            act = next(iter(it.values()), {})
                            if act.get("status", 200) >= 300 or "error" in act:
                                failed += 1
                                if err_msg is None:
                                    err_msg = json.dumps(act)[:400]
                except Exception as e:
                    failed = n_docs
                    err_msg = f"bad bulk JSON: {e!r}"
            with stats_lock:
                stats["bulk_requests"] += 1
                stats["docs_sent"] += n_docs
                stats["docs_ok"] += n_docs - failed
                stats["docs_failed"] += failed
                stats["uncompressed_bytes"] += raw_bytes
                if err_msg and len(stats["sample_errors"]) < 5:
                    stats["sample_errors"].append(err_msg)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(clients)]
    for t in threads:
        t.start()

    buf: List[bytes] = []
    n_batch = 0
    raw_batch = 0
    total_raw = 0
    seq = 0
    last_log = time.perf_counter()

    for raw in lines_iter:
        if max_bytes > 0 and total_raw + len(raw) + 1 > max_bytes:
            break
        if sanitize_pmc and b'"pmid": ""' in raw:
            # Keep raw doc as-is first so trial reveals exact engine behavior!
            pass
        header = f'{{"{op_type}":{{"_index":"{index_name}","_id":"{id_prefix}{seq}"}}}}\n'.encode()
        buf.append(header)
        buf.append(raw)
        buf.append(b"\n")
        seq += 1
        n_batch += 1
        raw_batch += len(raw) + 1
        total_raw += len(raw) + 1
        if n_batch >= batch_docs:
            q.put((b"".join(buf), n_batch, raw_batch))
            buf.clear()
            n_batch = 0
            raw_batch = 0
            now = time.perf_counter()
            if now - last_log >= 15.0:
                elapsed = now - t0
                with stats_lock:
                    log(
                        f"  [{label}] {stats['docs_ok']:,} ok, {stats['docs_failed']:,} fail | "
                        f"{stats['docs_ok'] / elapsed:,.0f} docs/s | "
                        f"{stats['uncompressed_bytes'] / 1e6 / elapsed:.1f} MB/s"
                    )
                last_log = now

    if buf:
        q.put((b"".join(buf), n_batch, raw_batch))
    for _ in threads:
        q.put(None)
    for t in threads:
        t.join()

    wall = max(0.001, time.perf_counter() - t0)
    stats["wall_s"] = round(wall, 2)
    stats["docs_per_s"] = round(stats["docs_ok"] / wall, 1)
    stats["mb_per_s"] = round(stats["uncompressed_bytes"] / 1e6 / wall, 2)
    return stats


def get_merges_stats(port: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for idx in ("logs", "texts"):
        try:
            st, raw = http_req(port, "GET", f"/{idx}/_stats/merge", timeout=30.0)
            if st == 200 and raw:
                d = json.loads(raw)
                m = d.get("_all", {}).get("total", {}).get("merges", {})
                out[idx] = {
                    "current": m.get("current"),
                    "total": m.get("total"),
                    "total_time_ms": m.get("total_time_in_millis"),
                }
        except Exception as e:
            out[idx] = {"error": repr(e)[:120]}
    return out


def step_load(args: argparse.Namespace, product: str) -> Dict[str, Any]:
    free_gb = free_disk_gb(Path(args.data_dir))
    dk_free = check_docker_free_disk_gb()
    log(f"[{product}] Free disk: host={free_gb:.1f} GiB, docker={dk_free if dk_free is not None else 'n/a'} GiB")
    if free_gb < args.min_free_gb:
        raise RuntimeError(f"Host free disk {free_gb:.1f} GiB < {args.min_free_gb:.1f} GiB")

    name = CONTAINER_NAMES[product]
    remove_container_keep_volume(product)
    # Start fresh volume for load
    stop_other_product(product)
    sh(["docker", "volume", "rm", VOLUME_NAMES[product]], check=False)
    start_s = start_product(args, product, recreate=True)
    port = product_port(args, product)
    storage_backend = extract_storage_backend(product, name)
    log(f"[{product}] Started on port {port} in {start_s:.2f}s (storage_backend={storage_backend})")

    setup_notes = reset_indices(port)
    cache_expected = {
        "index.queries.cache.enabled": False,
        "index.requests.cache.enable": False,
    }
    verified_load = {
        "logs": apply_and_verify_settings(
            port, "logs", None,
            {"index.number_of_shards": 3, "index.number_of_replicas": 0, "index.refresh_interval": "30s"},
            cache_expected,
        ),
        "texts": apply_and_verify_settings(
            port, "texts", None,
            {"index.number_of_shards": 1, "index.number_of_replicas": 0, "index.refresh_interval": "30s"},
            cache_expected,
        ),
    }
    log(f"[{product}] Verified initial index settings (30s refresh, shards 3/1, replicas 0).")

    logs_files, _, pmc_file, _ = data_paths_for(args)
    logs_mb, texts_mb = resolve_caps_mb(args)
    logs_cap = int(logs_mb * 1024 * 1024)
    texts_cap = int(texts_mb * 1024 * 1024)

    mon = CgroupMonitor(name, interval=0.5)
    mon.start()
    idx_start = mon.mark("load_start")
    t_total = time.perf_counter()
    death: Optional[Dict[str, Any]] = None
    merges_after_logs: Dict[str, Any] = {}
    merges_after_texts: Dict[str, Any] = {}
    merges_after_refresh: Dict[str, Any] = {}
    verified_post_load: Dict[str, Any] = {}
    merge_wait: Dict[str, Any] = {"waited_s": None, "method": "not_run"}
    idx_load_end = idx_start
    idx_drain_end = idx_start
    load_wall = None
    drain_wall = None
    logs_res: Dict[str, Any] = {}
    texts_res: Dict[str, Any] = {}
    counts: Dict[str, Any] = {}
    try:
        log(f"[{product}] Loading `logs` data stream (cap {logs_mb:.0f} MB uncompressed, {args.load_clients} clients)...")
        logs_res = bulk_load_stream(
            port, f"{product}:logs",
            iter_zst_lines(logs_files),
            index_name="logs", op_type="create", id_prefix="l-",
            batch_docs=args.bulk_logs, max_bytes=logs_cap, clients=args.load_clients,
        )
        log(f"[{product}] `logs` done: {logs_res['docs_ok']:,} ok, {logs_res['docs_failed']:,} fail, {logs_res['mb_per_s']} MB/s")
        merges_after_logs = get_merges_stats(port)
        h = container_health(name)
        if is_container_dead(h, cg_latest=mon.latest()):
            death = capture_death_info(name, "load_logs", mon=mon, health=h)
            log(f"[{product}] DIED during load_logs: exit={death['exit_code']} oom={death['oom_killed']}")
        else:
            log(f"[{product}] Loading `texts` index (cap {texts_mb:.0f} MB uncompressed, {args.load_clients} clients)...")
            texts_res = bulk_load_stream(
                port, f"{product}:texts",
                iter_multistream_bz2_lines(pmc_file),
                index_name="texts", op_type="index", id_prefix="t-",
                batch_docs=args.bulk_texts, max_bytes=texts_cap, clients=args.load_clients,
                sanitize_pmc=True,
            )
            log(f"[{product}] `texts` done: {texts_res['docs_ok']:,} ok, {texts_res['docs_failed']:,} fail, {texts_res['mb_per_s']} MB/s")
            merges_after_texts = get_merges_stats(port)
            h = container_health(name)
            if is_container_dead(h, cg_latest=mon.latest()):
                death = capture_death_info(name, "load_texts", mon=mon, health=h)
                log(f"[{product}] DIED during load_texts: exit={death['exit_code']} oom={death['oom_killed']}")
            else:
                verified_post_load = {
                    "logs": apply_and_verify_settings(
                        port, "logs", {"refresh_interval": "1s"},
                        {"index.number_of_shards": 3, "index.number_of_replicas": 0, "index.refresh_interval": "1s"},
                        cache_expected,
                    ),
                    "texts": apply_and_verify_settings(
                        port, "texts", {"refresh_interval": "1s"},
                        {"index.number_of_shards": 1, "index.number_of_replicas": 0, "index.refresh_interval": "1s"},
                        cache_expected,
                    ),
                }
                log(f"[{product}] Restored and verified refresh_interval=1s on logs and texts.")
                st_ref, raw_ref = http_req(port, "POST", "/logs,texts/_refresh", timeout=300.0)
                if st_ref >= 300:
                    raise RuntimeError(
                        f"[{product}] _refresh failed (HTTP {st_ref}): {raw_ref[:400].decode('utf-8', 'replace')}"
                    )
                merges_after_refresh = get_merges_stats(port)
                counts = get_counts(port)

        idx_load_end = mon.mark("load_done")
        load_wall = round(max(0.001, time.perf_counter() - t_total), 2)

        if death is None:
            log(f"[{product}] Waiting for post-load background merges to drain (monitor stays active)...")
            t_drain = time.perf_counter()
            merge_wait = wait_merges_quiet(
                port,
                timeout=float(args.merge_wait_timeout_secs),
                container_name=name,
                mon=mon,
            )
            drain_wall = round(max(0.001, time.perf_counter() - t_drain), 2)
            if merge_wait.get("death"):
                death = merge_wait["death"]
                log(f"[{product}] DIED during post-load drain: exit={death['exit_code']} oom={death['oom_killed']}")
            else:
                log(f"[{product}] Post-load merges drained in {drain_wall:.2f}s via {merge_wait['method']}")
        idx_drain_end = mon.mark("drain_done")
    finally:
        # Share the boundary sample across consecutive phases so phase CPU sums match the total.
        load_cg = mon.slice_summary(idx_start, idx_load_end)
        drain_start_idx = max(idx_start, idx_load_end - 1) if idx_load_end > idx_start else idx_load_end
        drain_cg = (
            mon.slice_summary(drain_start_idx, idx_drain_end)
            if death is None or idx_drain_end > idx_load_end
            else _empty_cgroup_summary()
        )
        total_cg = mon.stop()

    total_wall = round(max(0.001, time.perf_counter() - t_total), 2)
    disk_after_drain = None
    try:
        disk_after_drain = measure_volume_disk(product)
    except Exception as e:
        log(f"[{product}] warning: disk measurement after load drain failed: {e!r}")

    logs_ok = logs_res.get("docs_ok", 0)
    texts_ok = texts_res.get("docs_ok", 0)
    logs_fail = logs_res.get("docs_failed", 0)
    texts_fail = texts_res.get("docs_failed", 0)
    total_docs = logs_ok + texts_ok
    total_bytes = logs_res.get("uncompressed_bytes", 0) + texts_res.get("uncompressed_bytes", 0)
    total_failed = logs_fail + texts_fail
    eff_load_wall = load_wall or total_wall
    return {
        "startup_s": start_s,
        "storage_backend": storage_backend,
        "setup_notes": setup_notes,
        "verified_settings_load": verified_load,
        "verified_settings_post_load": verified_post_load,
        "logs": logs_res,
        "texts": texts_res,
        "total_wall_s": eff_load_wall,
        "drain_wall_s": drain_wall,
        "load_plus_drain_wall_s": total_wall,
        "total_docs_ok": total_docs,
        "total_docs_failed": total_failed,
        "total_uncompressed_mb": round(total_bytes / 1e6, 2),
        "overall_docs_per_s": round(total_docs / eff_load_wall, 1),
        "overall_mb_per_s": round(total_bytes / 1e6 / eff_load_wall, 2),
        "counts_after_refresh": counts,
        "merges_after_logs": merges_after_logs,
        "merges_after_texts": merges_after_texts,
        "merges_after_refresh": merges_after_refresh,
        "merge_wait": merge_wait,
        "cgroup": load_cg,
        "drain_cgroup": drain_cg,
        "load_plus_drain_cgroup": total_cg,
        "disk_after_drain": disk_after_drain,
        "death": death,
        "_completed": True,
        "_finished_at": iso_now(),
    }


def get_counts(port: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for idx in ("logs", "texts"):
        try:
            r = http_json(port, "GET", f"/{idx}/_count", timeout=60.0)
            out[idx] = r.get("count")
        except Exception as e:
            out[idx] = f"ERR: {e!r}"
    return out


def get_segments_summary(port: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for idx in ("logs", "texts"):
        try:
            segs = http_json(port, "GET", f"/_cat/segments/{idx}?format=json", timeout=60.0)
            out[idx] = len(segs) if isinstance(segs, list) else -1
        except Exception as e:
            out[idx] = f"ERR: {e!r}"
    return out


def wait_merges_quiet(
    port: int,
    timeout: float = 1800.0,
    container_name: Optional[str] = None,
    mon: Optional[CgroupMonitor] = None,
    step_name: str = "drain",
    base_restarts: int = 0,
    base_oom_kill: int = 0,
) -> Dict[str, Any]:
    """Wait until product reports zero active merges, aborting immediately on container death."""
    t0 = time.time()
    prev_key = None
    stable_polls = 0
    method_used = "nodes_stats_merges"

    while time.time() - t0 < timeout:
        if container_name:
            h = container_health(container_name)
            if is_container_dead(h, base_restarts, base_oom_kill, mon.latest() if mon else None):
                return {
                    "waited_s": round(time.time() - t0, 2),
                    "method": method_used,
                    "death": capture_death_info(container_name, step_name, mon=mon, health=h),
                }
        cur = None
        total = None
        try:
            st, raw = http_req(port, "GET", "/_nodes/stats/indices/merges", timeout=30.0)
            if st == 200:
                d = json.loads(raw)
                nodes = d.get("nodes", {})
                cur = sum(n.get("indices", {}).get("merges", {}).get("current", 0) for n in nodes.values())
                total = sum(n.get("indices", {}).get("merges", {}).get("total", 0) for n in nodes.values())
            else:
                method_used = f"fallback_stats_{st}"
        except Exception:
            method_used = "fallback_stats_err"

        if cur is None:
            try:
                st, raw = http_req(port, "GET", "/logs,texts/_stats/merge", timeout=30.0)
                if st == 200:
                    d = json.loads(raw)
                    m = d.get("_all", {}).get("total", {}).get("merges", {})
                    cur = m.get("current", 0)
                    total = m.get("total", 0)
                    method_used = "indices_stats_merge"
            except Exception:
                pass

        if cur is None:
            segs = get_segments_summary(port)
            key = json.dumps(segs, sort_keys=True)
            method_used = "segments_stability_fallback"
            if key == prev_key:
                stable_polls += 1
            else:
                stable_polls = 0
                prev_key = key
            if stable_polls >= 3:
                return {"waited_s": round(time.time() - t0, 2), "method": method_used, "segments": segs}
        else:
            key = (cur, total)
            if cur == 0 and key == prev_key:
                stable_polls += 1
            else:
                stable_polls = 0
                prev_key = key
            if cur == 0 and stable_polls >= 2:
                return {"waited_s": round(time.time() - t0, 2), "method": method_used, "total_merges": total}
        time.sleep(2.0)

    return {"waited_s": round(time.time() - t0, 2), "method": method_used, "timed_out": True}


def step_rest(
    args: argparse.Namespace,
    product: str,
    mem: Optional[str] = None,
    os_heap: Optional[str] = None,
    recreate: bool = False,
) -> Dict[str, Any]:
    name = CONTAINER_NAMES[product]
    port = product_port(args, product)
    start_product(args, product, mem=mem, os_heap=os_heap, recreate=recreate)
    storage_backend = extract_storage_backend(product, name)

    mon = CgroupMonitor(name, interval=0.5)
    mon.start()
    idx_mw_start = mon.mark("merge_wait_start")
    death: Optional[Dict[str, Any]] = None
    cg_mw: Dict[str, Any] = _empty_cgroup_summary()
    cg_rest: Dict[str, Any] = _empty_cgroup_summary()
    cg_restart: Dict[str, Any] = _empty_cgroup_summary()
    disk: Optional[Dict[str, Any]] = None
    segs: Dict[str, Any] = {}
    t_search: Optional[float] = None
    cg_after: Optional[Dict[str, Any]] = None
    merge_wait: Dict[str, Any] = {}
    try:
        log(f"[{product}] Checking background merges before rest...")
        merge_wait = wait_merges_quiet(
            port,
            timeout=float(args.merge_wait_timeout_secs),
            container_name=name,
            mon=mon,
            step_name="rest_merge_wait",
        )
        idx_mw_end = mon.mark("merge_wait_end")
        cg_mw = mon.slice_summary(idx_mw_start, idx_mw_end)
        if merge_wait.get("death"):
            death = merge_wait["death"]
            log(f"[{product}] DIED during rest merge_wait: exit={death['exit_code']} oom={death['oom_killed']}")
        else:
            log(f"[{product}] Merges quiet in {merge_wait['waited_s']}s via {merge_wait['method']}")
            idx_rest_start = mon.mark("rest_start")
            log(f"[{product}] Resting for {args.rest_secs}s with no requests...")
            end_rest = time.time() + args.rest_secs
            while time.time() < end_rest:
                h = container_health(name)
                if is_container_dead(h, cg_latest=mon.latest()):
                    death = capture_death_info(name, "rest", mon=mon, health=h)
                    log(f"[{product}] DIED during rest: exit={death['exit_code']} oom={death['oom_killed']}")
                    break
                time.sleep(min(1.0, max(0.05, end_rest - time.time())))
            idx_rest_end = mon.mark("rest_end")
            rest_slice_start = max(idx_mw_start, idx_rest_start - 1) if idx_rest_start > idx_mw_start else idx_rest_start
            cg_rest = mon.slice_summary(rest_slice_start, idx_rest_end)

        disk = measure_volume_disk(product)
        if death is None:
            segs = get_segments_summary(port)
            log(f"[{product}] Restarting container to measure cold restart -> search latency (monitor stays active)...")
            idx_restart_start = mon.mark("restart_start")
            sh(["docker", "restart", "-t", "60", name])
            try:
                t_search = wait_search_ready(port, name, timeout=240.0)
            except Exception:
                h = container_health(name)
                death = capture_death_info(name, "restart", mon=mon, health=h)
                log(f"[{product}] DIED during restart: exit={death['exit_code']} oom={death['oom_killed']}")
            else:
                time.sleep(0.6)
                cg_after = mon.latest() or mon.read_once()
                log(
                    f"[{product}] Restart -> search 200 in {t_search:.2f}s | "
                    f"anon={fmt_opt(round(cg_after['anon_mib'], 1) if cg_after else None, ' MiB')}, "
                    f"file={fmt_opt(round(cg_after['file_mib'], 1) if cg_after else None, ' MiB')}"
                )
            idx_restart_end = mon.mark("restart_end")
            cg_restart = mon.slice_summary(idx_restart_start, idx_restart_end)
    finally:
        mon.stop()

    cpu_delta_rest = cg_rest.get("cpu_delta_s")
    cpu_per_min = round((cpu_delta_rest / max(1.0, args.rest_secs)) * 60.0, 3) if cpu_delta_rest is not None else None
    return {
        "storage_backend": storage_backend,
        "merge_wait": merge_wait,
        "merge_wait_cgroup": cg_mw,
        "rest_secs": args.rest_secs,
        "anon_end_mib": cg_rest.get("anon_end_mib"),
        "file_end_mib": cg_rest.get("file_end_mib"),
        "anon_peak_mib": cg_rest.get("anon_peak_mib"),
        "total_peak_mib": cg_rest.get("total_peak_mib"),
        "cgroup_peak_mib": cg_rest.get("cgroup_peak_mib"),
        "cpu_delta_s": cpu_delta_rest,
        "cpu_s_per_min": cpu_per_min,
        "oom_kill": cg_rest.get("oom_kill"),
        "cgroup": cg_rest,
        "disk": disk,
        "segments": segs,
        "restart_to_search_s": t_search,
        "after_restart_anon_mib": round(cg_after["anon_mib"], 1) if cg_after else None,
        "after_restart_file_mib": round(cg_after["file_mib"], 1) if cg_after else None,
        "restart_cgroup": cg_restart,
        "death": death,
        "_completed": True,
        "_finished_at": iso_now(),
    }


def resolve_warmup_secs(args: argparse.Namespace) -> int:
    if args.warmup_secs is not None:
        return max(0, int(args.warmup_secs))
    return 60 if args.mode == "full" else 5


def _load_daily_docs(
    daily_files: List[Path], skip_bytes: int, skip_docs: int, count: int
) -> List[bytes]:
    out: List[bytes] = []
    if count <= 0:
        return out
    seen = 0
    for raw in iter_zst_lines(daily_files, skip_bytes=skip_bytes):
        if seen < skip_docs:
            seen += 1
            continue
        out.append(raw)
        if len(out) >= count:
            break
    return out


def _run_mixed_rate(
    args: argparse.Namespace,
    product: str,
    port: int,
    container_name: str,
    samples: Dict[str, Any],
    rate_label: str,
    search_rps: float,
    write_rps: float,
    dur: int,
    warmup_secs: int,
    write_prefix: str,
    daily_skip_docs: int,
    mon: CgroupMonitor,
    base_restarts: int = 0,
    base_oom_kill: int = 0,
    seed_base: int = 0,
    drain_after: bool = True,
) -> Dict[str, Any]:
    _, daily_files, _, skip_bytes = data_paths_for(args)
    frontier_share = float(args.frontier_share)

    def build_schedule(secs: int, seed_offset: int) -> List[Tuple[str, str, str, Optional[bytes]]]:
        total_s = max(len(SEARCH_TYPES), int(round(search_rps * secs)))
        per_t = (total_s + len(SEARCH_TYPES) - 1) // len(SEARCH_TYPES)
        qsets = generate_query_sequence(samples, args.seed + seed_offset, per_t, frontier_share=frontier_share)
        sched: List[Tuple[str, str, str, Optional[bytes]]] = []
        for i in range(per_t):
            for k in SEARCH_TYPES:
                m, p, b = qsets[k][i]
                sched.append((k, m, p, b))
        random.Random(args.seed + seed_offset + 100).shuffle(sched)
        return sched[:total_s]

    warmup_schedule = build_schedule(warmup_secs, seed_base + 50) if warmup_secs > 0 else []
    schedule = build_schedule(dur, seed_base + 100)
    sched_hash = schedule_hash(schedule)
    n_frontier_per_type = int(round(((len(schedule) + len(SEARCH_TYPES) - 1) // len(SEARCH_TYPES)) * frontier_share))

    warmup_writes = int(round(write_rps * warmup_secs)) if warmup_secs > 0 else 0
    target_writes = int(round(write_rps * dur))
    write_batch_size = max(1, min(100, int(write_rps / 5)))
    all_wdocs = _load_daily_docs(daily_files, skip_bytes, daily_skip_docs, warmup_writes + target_writes)
    if len(all_wdocs) <= warmup_writes:
        raise RuntimeError(f"Not enough held-out daily write docs for {rate_label} (got {len(all_wdocs)}, need > {warmup_writes})")
    warmup_write_docs = all_wdocs[:warmup_writes]
    write_docs = all_wdocs[warmup_writes : warmup_writes + target_writes]

    def run_mixed_phase(
        sched: List[Tuple[str, str, str, Optional[bytes]]],
        wdocs: List[bytes],
        wprefix: str,
        phase_name: str,
    ) -> Dict[str, Any]:
        service_by_type: Dict[str, List[float]] = {k: [] for k in SEARCH_TYPES}
        qwait_by_type: Dict[str, List[float]] = {k: [] for k in SEARCH_TYPES}
        total_by_type: Dict[str, List[float]] = {k: [] for k in SEARCH_TYPES}
        planned_by_type: Dict[str, int] = {k: 0 for k in SEARCH_TYPES}
        err_by_type: Dict[str, int] = {k: 0 for k in SEARCH_TYPES}
        aborted_by_type: Dict[str, int] = {k: 0 for k in SEARCH_TYPES}
        for k, _, _, _ in sched:
            planned_by_type[k] += 1

        err_samples: List[str] = []
        backlog_samples: List[int] = []
        lock = threading.Lock()
        state = {"started": 0, "in_flight": 0, "backlog_peak": 0, "death": None}
        wstats: Dict[str, Any] = {
            "planned": len(wdocs),
            "ok": 0,
            "failed": 0,
            "aborted": 0,
            "batches": 0,
            "service_ms": [],
            "qwait_ms": [],
            "total_ms": [],
            "backlog_peak": 0,
            "errors": [],
            "wall_s": 0.0,
        }
        sq: queue.Queue[Optional[Tuple[float, str, str, str, Optional[bytes]]]] = queue.Queue()
        dead_event = threading.Event()
        done_event = threading.Event()
        s_end_ref = [0.0]

        def record_death_once(step_lbl: str, h: Optional[Dict[str, Any]] = None) -> None:
            with lock:
                if state["death"] is None:
                    state["death"] = capture_death_info(container_name, step_lbl, mon=mon, health=h)
                    dead_event.set()
                    log(
                        f"[{product}] DIED during {step_lbl}: "
                        f"exit={state['death']['exit_code']} oom={state['death']['oom_killed']}"
                    )

        def watchdog() -> None:
            while not done_event.is_set() and not dead_event.is_set():
                h = container_health(container_name)
                if is_container_dead(h, base_restarts, base_oom_kill, mon.latest()):
                    record_death_once(phase_name, h)
                    return
                done_event.wait(0.5)

        t_start = time.perf_counter()

        def search_worker() -> None:
            cl = KeepAliveClient(port, timeout=60.0)
            while True:
                item = sq.get()
                if item is None:
                    return
                due, kind, method, path, body = item
                if dead_event.is_set():
                    with lock:
                        aborted_by_type[kind] += 1
                    continue
                wait = due - time.perf_counter()
                if wait > 0:
                    if dead_event.wait(wait):
                        with lock:
                            aborted_by_type[kind] += 1
                        continue
                now_start = time.perf_counter()
                qwait_ms = max(0.0, (now_start - due) * 1000.0)
                with lock:
                    state["started"] += 1
                    state["in_flight"] += 1
                    expected_by_now = min(len(sched), int((now_start - t_start) * search_rps) + 1)
                    overdue = max(0, expected_by_now - state["started"])
                    backlog = overdue + state["in_flight"]
                    backlog_samples.append(backlog)
                    if backlog > state["backlog_peak"]:
                        state["backlog_peak"] = backlog
                try:
                    st, raw, svc_ms = cl.request(method, path, body=body)
                    total_ms = max(svc_ms, (time.perf_counter() - due) * 1000.0)
                    if st != 200:
                        with lock:
                            err_by_type[kind] += 1
                            if len(err_samples) < 5:
                                err_samples.append(f"{kind} HTTP {st}: {raw[:220].decode('utf-8','replace')}")
                    else:
                        with lock:
                            service_by_type[kind].append(svc_ms)
                            qwait_by_type[kind].append(qwait_ms)
                            total_by_type[kind].append(total_ms)
                except Exception as e:
                    with lock:
                        if dead_event.is_set():
                            aborted_by_type[kind] += 1
                        else:
                            err_by_type[kind] += 1
                            if len(err_samples) < 5:
                                err_samples.append(f"{kind} EXC: {e!r}")
                    h = container_health(container_name)
                    if is_container_dead(h, base_restarts, base_oom_kill, mon.latest()):
                        record_death_once(phase_name, h)
                finally:
                    with lock:
                        state["in_flight"] -= 1

        def write_worker() -> None:
            cl = KeepAliveClient(port, timeout=60.0)
            idx = 0
            seq = 0
            bnum = 0
            while idx < len(wdocs):
                if dead_event.is_set():
                    wstats["aborted"] += len(wdocs) - idx
                    break
                chunk = wdocs[idx : idx + write_batch_size]
                idx += len(chunk)
                due = t_start + (bnum * write_batch_size) / max(1.0, write_rps)
                bnum += 1
                wait = due - time.perf_counter()
                if wait > 0:
                    if dead_event.wait(wait):
                        wstats["aborted"] += len(chunk) + (len(wdocs) - idx)
                        break
                now_start = time.perf_counter()
                qwait_ms = max(0.0, (now_start - due) * 1000.0)
                expected_docs = min(len(wdocs), int((now_start - t_start) * write_rps) + write_batch_size)
                wb = max(0, expected_docs - (idx - len(chunk)))
                if wb > wstats["backlog_peak"]:
                    wstats["backlog_peak"] = wb
                lines = []
                for doc in chunk:
                    lines.append(f'{{"create":{{"_index":"logs","_id":"{wprefix}{seq}"}}}}\n'.encode())
                    lines.append(doc)
                    lines.append(b"\n")
                    seq += 1
                payload = b"".join(lines)
                try:
                    st, raw, svc_ms = cl.request("POST", "/_bulk", body=payload, content_type="application/x-ndjson")
                    total_ms = max(svc_ms, (time.perf_counter() - due) * 1000.0)
                    failed = 0
                    if st != 200:
                        failed = len(chunk)
                        if len(wstats["errors"]) < 5:
                            wstats["errors"].append(f"HTTP {st}: {raw[:200].decode('utf-8','replace')}")
                    else:
                        r = json.loads(raw)
                        if r.get("errors"):
                            for it in r.get("items", []):
                                act = next(iter(it.values()), {})
                                if act.get("status", 200) >= 300 or "error" in act:
                                    failed += 1
                                    if len(wstats["errors"]) < 5:
                                        wstats["errors"].append(json.dumps(act)[:220])
                    wstats["ok"] += len(chunk) - failed
                    wstats["failed"] += failed
                    wstats["batches"] += 1
                    if failed < len(chunk):
                        wstats["service_ms"].append(svc_ms)
                        wstats["qwait_ms"].append(qwait_ms)
                        wstats["total_ms"].append(total_ms)
                except Exception as e:
                    if dead_event.is_set():
                        wstats["aborted"] += len(chunk)
                    else:
                        wstats["failed"] += len(chunk)
                        if len(wstats["errors"]) < 5:
                            wstats["errors"].append(repr(e)[:220])
                    h = container_health(container_name)
                    if is_container_dead(h, base_restarts, base_oom_kill, mon.latest()):
                        record_death_once(phase_name, h)
            wstats["wall_s"] = max(0.001, time.perf_counter() - t_start)

        for i, (kind, m, p, b) in enumerate(sched):
            sq.put((t_start + i / max(1.0, search_rps), kind, m, p, b))
        wd = threading.Thread(target=watchdog, daemon=True)
        wd.start()
        s_threads = [threading.Thread(target=search_worker, daemon=True) for _ in range(4)]
        for t in s_threads:
            t.start()
            sq.put(None)
        wt = threading.Thread(target=write_worker, daemon=True)
        wt.start()
        for t in s_threads:
            t.join()
        s_end_ref[0] = time.perf_counter()
        wt.join()
        done_event.set()
        wd.join(timeout=5)
        wall = max(0.001, time.perf_counter() - t_start)
        s_wall = max(0.001, s_end_ref[0] - t_start)
        return {
            "wall_s": wall,
            "search_wall_s": s_wall,
            "planned_by_type": planned_by_type,
            "service_by_type": service_by_type,
            "qwait_by_type": qwait_by_type,
            "total_by_type": total_by_type,
            "err_by_type": err_by_type,
            "aborted_by_type": aborted_by_type,
            "err_samples": err_samples,
            "backlog_samples": backlog_samples,
            "backlog_peak": state["backlog_peak"],
            "wstats": wstats,
            "death": state["death"],
        }

    cache_before = read_cache_stats(port, product)
    idx_w_start = mon.mark(f"{rate_label}_warmup_start")
    warmup_summary: Dict[str, Any] = {"secs": warmup_secs, "ran": False}
    death: Optional[Dict[str, Any]] = None
    phase_res: Optional[Dict[str, Any]] = None
    merge_wait: Dict[str, Any] = {"waited_s": None, "method": "not_run"}
    idx_w_end = idx_w_start
    idx_l_end = idx_w_start
    idx_d_end = idx_w_start

    if warmup_secs > 0:
        log(
            f"[{product}] [{rate_label}] Warm-up (observed, not in latency summary): "
            f"{len(warmup_schedule)} searches ({search_rps}/s) + {len(warmup_write_docs)} writes ({write_rps}/s) over {warmup_secs}s"
        )
        wres = run_mixed_phase(warmup_schedule, warmup_write_docs, f"{write_prefix}w-", f"{rate_label}_warmup")
        warmup_summary = {
            "secs": warmup_secs,
            "ran": True,
            "wall_s": round(wres["wall_s"], 2),
            "searches_ok": sum(len(v) for v in wres["service_by_type"].values()),
            "search_errors": sum(wres["err_by_type"].values()),
            "search_aborted": sum(wres["aborted_by_type"].values()),
            "writes_ok": wres["wstats"]["ok"],
            "writes_failed": wres["wstats"]["failed"],
            "writes_aborted": wres["wstats"]["aborted"],
        }
        death = wres["death"]
    idx_w_end = mon.mark(f"{rate_label}_warmup_end")

    if death is None:
        log(
            f"[{product}] [{rate_label}] Mixed load: {len(schedule)} searches ({search_rps}/s) + "
            f"{len(write_docs)} new log writes ({write_rps}/s, batch={write_batch_size}) over {dur}s"
        )
        phase_res = run_mixed_phase(schedule, write_docs, write_prefix, f"{rate_label}_load")
        death = phase_res["death"]
    idx_l_end = mon.mark(f"{rate_label}_load_end")

    if death is None and drain_after:
        merge_wait = wait_merges_quiet(
            port,
            timeout=float(args.merge_wait_timeout_secs),
            container_name=container_name,
            mon=mon,
            step_name=f"{rate_label}_drain",
            base_restarts=base_restarts,
            base_oom_kill=base_oom_kill,
        )
        if merge_wait.get("death"):
            death = merge_wait["death"]
    idx_d_end = mon.mark(f"{rate_label}_drain_end")

    warmup_cg = mon.slice_summary(idx_w_start, idx_w_end) if warmup_secs > 0 else _empty_cgroup_summary()
    load_slice_start = max(idx_w_start, idx_w_end - 1) if idx_w_end > idx_w_start else idx_w_end
    load_cg = mon.slice_summary(load_slice_start, idx_l_end) if phase_res is not None else _empty_cgroup_summary()
    drain_slice_start = max(idx_w_start, idx_l_end - 1) if idx_l_end > idx_w_start else idx_l_end
    drain_cg = mon.slice_summary(drain_slice_start, idx_d_end) if (death is None and drain_after) else _empty_cgroup_summary()
    total_cg = mon.slice_summary(idx_w_start, idx_d_end)

    cache_after = read_cache_stats(port, product) if death is None else None
    cache_delta = compute_cache_delta(cache_before, cache_after)
    if death is None:
        assert_no_request_cache_hits(product, f"daily:{rate_label}", cache_delta)

    if phase_res is None:
        # Died during warm-up: do NOT write 0 ms for unmeasured searches/writes.
        return {
            "rate_label": rate_label,
            "schedule_hash": sched_hash,
            "frontier_share": frontier_share,
            "frontier_queries_per_range_type": n_frontier_per_type,
            "warmup_secs": warmup_secs,
            "warmup_summary": warmup_summary,
            "duration_s": None,
            "search_wall_s": None,
            "write_wall_s": None,
            "target_search_rps": search_rps,
            "target_write_rps": write_rps,
            "write_batch_size": write_batch_size,
            "actual_search_rps": None,
            "search_only_rps": None,
            "searches_planned": len(schedule),
            "total_searches_ok": 0,
            "total_search_errors": 0,
            "total_search_aborted": len(schedule),
            "overall_p50_ms": None,
            "overall_p95_ms": None,
            "overall_p99_ms": None,
            "total_p50_ms": None,
            "total_p95_ms": None,
            "total_p99_ms": None,
            "queue_wait_p50_ms": None,
            "queue_wait_p95_ms": None,
            "queue_wait_p99_ms": None,
            "backlog_peak": None,
            "backlog_mean": None,
            "backlog_end": None,
            "searches": {
                k: {
                    "planned": sum(1 for sk, _, _, _ in schedule if sk == k),
                    "count": 0,
                    "errors": 0,
                    "aborted": sum(1 for sk, _, _, _ in schedule if sk == k),
                    "p50_ms": None, "p95_ms": None, "p99_ms": None,
                    "total_p50_ms": None, "total_p95_ms": None, "total_p99_ms": None,
                    "queue_wait_p50_ms": None, "queue_wait_p95_ms": None, "queue_wait_p99_ms": None,
                }
                for k in SEARCH_TYPES
            },
            "search_error_samples": [],
            "writes": {
                "planned": len(write_docs),
                "ok": 0,
                "failed": 0,
                "aborted": len(write_docs),
                "batches": 0,
                "batch_size": write_batch_size,
                "actual_rps": None,
                "write_only_rps": None,
                "p50_ms": None, "p95_ms": None, "p99_ms": None,
                "total_p50_ms": None, "total_p95_ms": None, "total_p99_ms": None,
                "queue_wait_p50_ms": None, "queue_wait_p95_ms": None, "queue_wait_p99_ms": None,
                "backlog_peak": None,
                "error_samples": [],
            },
            "cpu_cores_used": None,
            "warmup_cgroup": warmup_cg,
            "cgroup": load_cg,
            "drain_cgroup": drain_cg,
            "warmup_to_drain_cgroup": total_cg,
            "merge_wait": merge_wait,
            "cache_delta": cache_delta,
            "death": death,
            "daily_docs_consumed": warmup_writes + target_writes,
        }

    wall = phase_res["wall_s"]
    s_wall = phase_res["search_wall_s"]
    wstats = phase_res["wstats"]
    w_wall = wstats["wall_s"] or wall
    mixed_summary: Dict[str, Any] = {}
    all_svc: List[float] = []
    all_qwait: List[float] = []
    all_total: List[float] = []
    total_search_errors = 0
    total_search_aborted = 0
    for k in SEARCH_TYPES:
        ls = sorted(phase_res["service_by_type"][k])
        lq = sorted(phase_res["qwait_by_type"][k])
        lt = sorted(phase_res["total_by_type"][k])
        all_svc.extend(ls)
        all_qwait.extend(lq)
        all_total.extend(lt)
        total_search_errors += phase_res["err_by_type"][k]
        total_search_aborted += phase_res["aborted_by_type"][k]
        mixed_summary[k] = {
            "planned": phase_res["planned_by_type"][k],
            "count": len(ls),
            "errors": phase_res["err_by_type"][k],
            "aborted": phase_res["aborted_by_type"][k],
            "p50_ms": pct(ls, 0.50),
            "p95_ms": pct(ls, 0.95),
            "p99_ms": pct(ls, 0.99),
            "total_p50_ms": pct(lt, 0.50),
            "total_p95_ms": pct(lt, 0.95),
            "total_p99_ms": pct(lt, 0.99),
            "queue_wait_p50_ms": pct(lq, 0.50),
            "queue_wait_p95_ms": pct(lq, 0.95),
            "queue_wait_p99_ms": pct(lq, 0.99),
        }
    all_svc.sort()
    all_qwait.sort()
    all_total.sort()
    wl_svc = sorted(wstats["service_ms"])
    wl_qwait = sorted(wstats["qwait_ms"])
    wl_total = sorted(wstats["total_ms"])
    cpu_delta = load_cg.get("cpu_delta_s")
    bl_samples = phase_res["backlog_samples"]
    return {
        "rate_label": rate_label,
        "schedule_hash": sched_hash,
        "frontier_share": frontier_share,
        "frontier_queries_per_range_type": n_frontier_per_type,
        "warmup_secs": warmup_secs,
        "warmup_summary": warmup_summary,
        "duration_s": round(wall, 2),
        "search_wall_s": round(s_wall, 2),
        "write_wall_s": round(w_wall, 2),
        "target_search_rps": search_rps,
        "target_write_rps": write_rps,
        "write_batch_size": write_batch_size,
        "actual_search_rps": round(len(all_svc) / wall, 2),
        "search_only_rps": round(len(all_svc) / s_wall, 2),
        "searches_planned": len(schedule),
        "total_searches_ok": len(all_svc),
        "total_search_errors": total_search_errors,
        "total_search_aborted": total_search_aborted,
        "overall_p50_ms": pct(all_svc, 0.50),
        "overall_p95_ms": pct(all_svc, 0.95),
        "overall_p99_ms": pct(all_svc, 0.99),
        "total_p50_ms": pct(all_total, 0.50),
        "total_p95_ms": pct(all_total, 0.95),
        "total_p99_ms": pct(all_total, 0.99),
        "queue_wait_p50_ms": pct(all_qwait, 0.50),
        "queue_wait_p95_ms": pct(all_qwait, 0.95),
        "queue_wait_p99_ms": pct(all_qwait, 0.99),
        "backlog_peak": phase_res["backlog_peak"] if bl_samples else None,
        "backlog_mean": mean_opt([float(x) for x in bl_samples]),
        "backlog_end": bl_samples[-1] if bl_samples else None,
        "searches": mixed_summary,
        "search_error_samples": phase_res["err_samples"],
        "writes": {
            "planned": wstats["planned"],
            "ok": wstats["ok"],
            "failed": wstats["failed"],
            "aborted": wstats["aborted"],
            "batches": wstats["batches"],
            "batch_size": write_batch_size,
            "actual_rps": round(wstats["ok"] / wall, 1),
            "write_only_rps": round(wstats["ok"] / w_wall, 1),
            "p50_ms": pct(wl_svc, 0.50),
            "p95_ms": pct(wl_svc, 0.95),
            "p99_ms": pct(wl_svc, 0.99),
            "total_p50_ms": pct(wl_total, 0.50),
            "total_p95_ms": pct(wl_total, 0.95),
            "total_p99_ms": pct(wl_total, 0.99),
            "queue_wait_p50_ms": pct(wl_qwait, 0.50),
            "queue_wait_p95_ms": pct(wl_qwait, 0.95),
            "queue_wait_p99_ms": pct(wl_qwait, 0.99),
            "backlog_peak": wstats["backlog_peak"],
            "error_samples": wstats["errors"],
        },
        "cpu_cores_used": round(cpu_delta / wall, 2) if cpu_delta is not None else None,
        "warmup_cgroup": warmup_cg,
        "cgroup": load_cg,
        "drain_cgroup": drain_cg,
        "warmup_to_drain_cgroup": total_cg,
        "merge_wait": merge_wait,
        "cache_delta": cache_delta,
        "death": death,
        "daily_docs_consumed": warmup_writes + target_writes,
    }


def step_daily(
    args: argparse.Namespace,
    product: str,
    samples: Dict[str, Any],
    write_prefix: str = "d-",
    cpus: Optional[int] = None,
    mem: Optional[str] = None,
    os_heap: Optional[str] = None,
    duration_override: Optional[int] = None,
    run_peak_qps: bool = True,
    run_low_rate: bool = True,
    measure_disk: bool = True,
    existing_daily: Optional[Dict[str, Any]] = None,
    on_checkpoint: Optional[Any] = None,
    external_mon: Optional[CgroupMonitor] = None,
    base_restarts: int = 0,
    base_oom_kill: int = 0,
) -> Dict[str, Any]:
    name = CONTAINER_NAMES[product]
    port = product_port(args, product)
    if external_mon is None:
        start_product(args, product, cpus=cpus, mem=mem, os_heap=os_heap, recreate=False)

    daily_res: Dict[str, Any] = dict(existing_daily) if isinstance(existing_daily, dict) else {}
    daily_res.setdefault("rates", {})
    dur = duration_override if duration_override is not None else args.daily_secs
    warmup_secs = resolve_warmup_secs(args)

    owns_mon = external_mon is None
    mon = external_mon if external_mon is not None else CgroupMonitor(name, interval=0.5)
    if owns_mon:
        mon.start()

    try:
        if measure_disk and "disk_before" not in daily_res:
            daily_res["disk_before"] = measure_volume_disk(product)

        low_docs_consumed = 0
        if run_low_rate and args.low_search_rps > 0 and args.low_write_rps > 0:
            if "low" not in daily_res["rates"] or not daily_res["rates"]["low"].get("_completed"):
                low_res = _run_mixed_rate(
                    args, product, port, name, samples,
                    rate_label="low",
                    search_rps=args.low_search_rps,
                    write_rps=args.low_write_rps,
                    dur=dur,
                    warmup_secs=warmup_secs,
                    write_prefix=f"{write_prefix}l-",
                    daily_skip_docs=0,
                    mon=mon,
                    base_restarts=base_restarts,
                    base_oom_kill=base_oom_kill,
                    seed_base=1000,
                    drain_after=True,
                )
                low_res["_completed"] = True
                daily_res["rates"]["low"] = low_res
                if on_checkpoint:
                    on_checkpoint(daily_res)
                if low_res.get("death"):
                    daily_res["death"] = low_res["death"]
                    daily_res["_completed"] = True
                    daily_res["_finished_at"] = iso_now()
                    if measure_disk:
                        daily_res["disk_after"] = measure_volume_disk(product)
                        daily_res["disk_delta"] = compute_disk_delta(daily_res.get("disk_before"), daily_res["disk_after"])
                    return daily_res
            low_docs_consumed = int(daily_res["rates"]["low"].get("daily_docs_consumed", 0))

        if "high" not in daily_res["rates"] or not daily_res["rates"]["high"].get("_completed"):
            high_res = _run_mixed_rate(
                args, product, port, name, samples,
                rate_label="high",
                search_rps=args.search_rps,
                write_rps=args.write_rps,
                dur=dur,
                warmup_secs=warmup_secs,
                write_prefix=f"{write_prefix}h-",
                daily_skip_docs=low_docs_consumed,
                mon=mon,
                base_restarts=base_restarts,
                base_oom_kill=base_oom_kill,
                seed_base=0,
                drain_after=True,
            )
            high_res["_completed"] = True
            daily_res["rates"]["high"] = high_res
            # Mirror primary rate fields at top level for concise access.
            for k, v in high_res.items():
                if k not in ("_completed", "daily_docs_consumed"):
                    daily_res[k] = v
            if on_checkpoint:
                on_checkpoint(daily_res)
            if high_res.get("death"):
                daily_res["death"] = high_res["death"]
                daily_res["_completed"] = True
                daily_res["_finished_at"] = iso_now()
                if measure_disk:
                    daily_res["disk_after"] = measure_volume_disk(product)
                    daily_res["disk_delta"] = compute_disk_delta(daily_res.get("disk_before"), daily_res["disk_after"])
                return daily_res

        if run_peak_qps and "max_qps" not in daily_res:
            log(f"[{product}] Measuring peak QPS (no writes, {args.max_qps_clients} clients, {args.max_qps_secs}s/type)...")
            qps_sets = generate_query_sequence(samples, args.seed + 300, 2000, frontier_share=float(args.frontier_share))
            cache_qps_before = read_cache_stats(port, product)
            max_qps: Dict[str, Any] = {}
            qps_death: Optional[Dict[str, Any]] = None
            for k in SEARCH_TYPES:
                if qps_death is not None:
                    max_qps[k] = {"qps": None, "count": 0, "errors": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "aborted_due_to_death": True}
                    continue
                qs = qps_sets[k]
                wcl = KeepAliveClient(port, timeout=60.0)
                for m, p, b in qs[:20]:
                    try:
                        wcl.request(m, p, body=b)
                    except Exception:
                        pass
                lats: List[float] = []
                errs = 0
                qlock = threading.Lock()
                t_end = time.perf_counter() + args.max_qps_secs
                t_s = time.perf_counter()

                def qps_worker(wid: int) -> None:
                    nonlocal errs, qps_death
                    cl = KeepAliveClient(port, timeout=60.0)
                    i = wid * 400
                    local_l: List[float] = []
                    local_e = 0
                    while time.perf_counter() < t_end:
                        m, p, b = qs[i % len(qs)]
                        i += 1
                        try:
                            st, _, ms = cl.request(m, p, body=b)
                            if st == 200:
                                local_l.append(ms)
                            else:
                                local_e += 1
                        except Exception:
                            local_e += 1
                            h = container_health(name)
                            if is_container_dead(h, base_restarts, base_oom_kill, mon.latest()):
                                with qlock:
                                    if qps_death is None:
                                        qps_death = capture_death_info(name, f"max_qps_{k}", mon=mon, health=h)
                                break
                    with qlock:
                        lats.extend(local_l)
                        errs += local_e

                ts = [threading.Thread(target=qps_worker, args=(w,), daemon=True) for w in range(args.max_qps_clients)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join()
                dw = max(0.001, time.perf_counter() - t_s)
                lats.sort()
                max_qps[k] = {
                    "qps": round(len(lats) / dw, 1) if lats else None,
                    "count": len(lats),
                    "errors": errs,
                    "p50_ms": pct(lats, 0.50),
                    "p95_ms": pct(lats, 0.95),
                    "p99_ms": pct(lats, 0.99),
                }
                log(
                    f"  [{product}] peak {k:18s}: {fmt_opt(max_qps[k]['qps'])} qps  "
                    f"p50={fmt_opt(max_qps[k]['p50_ms'])} p99={fmt_opt(max_qps[k]['p99_ms'])} err={errs}"
                )
            daily_res["max_qps"] = max_qps
            if qps_death is None:
                cache_qps_after = read_cache_stats(port, product)
                qps_cache_delta = compute_cache_delta(cache_qps_before, cache_qps_after)
                daily_res["max_qps_cache_delta"] = qps_cache_delta
                assert_no_request_cache_hits(product, "max_qps", qps_cache_delta)
            else:
                daily_res["death"] = qps_death
    finally:
        if owns_mon:
            mon.stop()

    if measure_disk:
        daily_res["disk_after"] = measure_volume_disk(product)
        daily_res["disk_delta"] = compute_disk_delta(daily_res.get("disk_before"), daily_res["disk_after"])

    daily_res["_completed"] = True
    daily_res["_finished_at"] = iso_now()
    return daily_res


def step_forcemerge(args: argparse.Namespace, product: str) -> Dict[str, Any]:
    name = CONTAINER_NAMES[product]
    start_product(args, product, recreate=False)
    port = product_port(args, product)
    disk_before = measure_volume_disk(product)
    segs_before = get_segments_summary(port)
    timeout_s = float(args.forcemerge_timeout_secs)
    log(f"[{product}] Force merging `logs` and `texts` to max_num_segments=1 (timeout={timeout_s:.0f}s)...")
    mon = CgroupMonitor(name, interval=0.5)
    mon.start()
    t0 = time.perf_counter()
    timed_out = False
    http_status: Optional[int] = None
    refresh_status: Optional[int] = None
    err_msg: Optional[str] = None
    death: Optional[Dict[str, Any]] = None
    try:
        try:
            st, raw = http_req(port, "POST", "/logs,texts/_forcemerge?max_num_segments=1", timeout=timeout_s)
            http_status = st
            if st >= 300:
                err_msg = f"HTTP {st}: {raw[:400].decode('utf-8', 'replace')}"
            else:
                st_r, raw_r = http_req(port, "POST", "/logs,texts/_refresh", timeout=300.0)
                refresh_status = st_r
                if st_r >= 300:
                    err_msg = f"refresh HTTP {st_r}: {raw_r[:400].decode('utf-8', 'replace')}"
        except (TimeoutError, OSError) as e:
            if "timed out" in str(e).lower():
                timed_out = True
            err_msg = repr(e)[:400]
            h = container_health(name)
            if is_container_dead(h, cg_latest=mon.latest()):
                death = capture_death_info(name, "forcemerge", mon=mon, health=h)
                log(f"[{product}] DIED during forcemerge: exit={death['exit_code']} oom={death['oom_killed']}")
        except Exception as e:
            err_msg = repr(e)[:400]
            h = container_health(name)
            if is_container_dead(h, cg_latest=mon.latest()):
                death = capture_death_info(name, "forcemerge", mon=mon, health=h)
                log(f"[{product}] DIED during forcemerge: exit={death['exit_code']} oom={death['oom_killed']}")
    finally:
        dur = time.perf_counter() - t0
        cg = mon.stop()

    disk_after = measure_volume_disk(product)
    segs_after = get_segments_summary(port) if death is None and not timed_out else {}
    log(
        f"[{product}] Force merge finished in {dur:.2f}s (status={http_status} timed_out={timed_out}) | "
        f"disk {disk_before['total_mib']:.1f} -> {disk_after['total_mib']:.1f} MiB | "
        f"anon_peak={fmt_opt(cg.get('anon_peak_mib'), ' MiB')} cg_peak={fmt_opt(cg.get('cgroup_peak_mib'), ' MiB')} | "
        f"segs {segs_before} -> {segs_after}"
    )
    return {
        "duration_s": round(dur, 2),
        "timeout_secs": timeout_s,
        "timed_out": timed_out,
        "http_status": http_status,
        "refresh_status": refresh_status,
        "error": err_msg,
        "cgroup": cg,
        "disk_before": disk_before,
        "disk_after": disk_after,
        "disk_delta": compute_disk_delta(disk_before, disk_after),
        "segments_before": segs_before,
        "segments_after": segs_after,
        "death": death,
        "_completed": True,
        "_finished_at": iso_now(),
    }


def capture_correctness(args: argparse.Namespace, product: str, samples: Dict[str, Any]) -> Dict[str, Any]:
    start_product(args, product, recreate=False)
    port = product_port(args, product)
    st_r, raw_r = http_req(port, "POST", "/logs,texts/_refresh", timeout=120.0)
    if st_r >= 300:
        raise RuntimeError(f"[{product}] correctness _refresh failed (HTTP {st_r}): {raw_r[:300].decode('utf-8','replace')}")
    counts = get_counts(port)
    cache_before = read_cache_stats(port, product)

    # Build exactly 100 deterministic searches across the 5 search types.
    qsets = generate_query_sequence(samples, args.seed + 999, 20, frontier_share=float(args.frontier_share))
    search_only_types = ["full_text_hl", "phrase", "log_range_sort", "log_terms_histo", "log_status_count"]
    flat_sched = [(k, m, p, b) for k in search_only_types for (m, p, b) in qsets[k]]
    sched_hash = schedule_hash(flat_sched)
    results = []
    for k in search_only_types:
        for i, (m, p, b) in enumerate(qsets[k]):
            st, raw = http_req(port, m, p, body=b, timeout=60.0)
            entry: Dict[str, Any] = {"type": k, "idx": i, "status": st}
            if st == 200:
                d = json.loads(raw)
                tot = d.get("hits", {}).get("total")
                entry["total"] = tot.get("value") if isinstance(tot, dict) else tot
                hits = d.get("hits", {}).get("hits", [])
                entry["top"] = [
                    {
                        "id": h.get("_id"),
                        "score": round(h["_score"], 4) if isinstance(h.get("_score"), (int, float)) else None,
                        "sort": h.get("sort"),
                    }
                    for h in hits[:10]
                ]
                aggs = d.get("aggregations", {})
                entry["aggs"] = {
                    an: [(bk.get("key_as_string", bk.get("key")), bk.get("doc_count")) for bk in av.get("buckets", [])]
                    for an, av in aggs.items()
                }
            else:
                entry["error"] = raw[:300].decode("utf-8", "replace")
            results.append(entry)

    cache_after = read_cache_stats(port, product)
    cache_delta = compute_cache_delta(cache_before, cache_after)
    assert_no_request_cache_hits(product, "correctness", cache_delta)

    out_path = Path(args.out_dir) / f"correctness-{product}.json"
    payload = {
        "product": product,
        "schedule_hash": sched_hash,
        "counts": counts,
        "cache_delta": cache_delta,
        "queries": results,
    }
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(out_path)
    stop_product(product)
    return {
        "counts": counts,
        "queries_run": len(results),
        "schedule_hash": sched_hash,
        "cache_delta": cache_delta,
        "file": str(out_path),
        "_completed": True,
        "_finished_at": iso_now(),
    }


def compare_correctness(out_dir: Path) -> Dict[str, Any]:
    os_p = out_dir / "correctness-os.json"
    qx_p = out_dir / "correctness-qx.json"
    present = [name for name, p in (("os", os_p), ("qx", qx_p)) if p.exists()]
    missing = [name for name, p in (("os", os_p), ("qx", qx_p)) if not p.exists()]
    if missing:
        return {
            "status": "missing_other_product",
            "present": present,
            "missing": missing,
        }
    a = json.loads(os_p.read_text())
    b = json.loads(qx_p.read_text())

    counts_equal = a["counts"] == b["counts"]
    schedule_equal = (
        a.get("schedule_hash") == b.get("schedule_hash")
        if a.get("schedule_hash") and b.get("schedule_hash")
        else None
    )
    equal = 0
    total_mismatches = 0
    id_mismatches = 0
    agg_mismatches = 0
    http_errors = 0
    length_mismatch = len(a["queries"]) != len(b["queries"])
    examples: List[Dict[str, Any]] = []

    def same_key(x: tuple, y: tuple) -> bool:
        if len(x) != len(y):
            return False
        for vx, vy in zip(x, y):
            if isinstance(vx, float) and isinstance(vy, float):
                if abs(vx - vy) > 2e-3:
                    return False
            elif vx != vy:
                return False
        return True

    for qa, qb in zip(a["queries"], b["queries"]):
        q_ok = True
        if qa["status"] != 200 or qb["status"] != 200:
            http_errors += 1
            q_ok = False
            if len(examples) < 10:
                examples.append({
                    "type": qa["type"], "idx": qa["idx"], "reason": "http_error",
                    "os": qa.get("status"), "qx": qb.get("status"),
                    "os_err": qa.get("error"), "qx_err": qb.get("error"),
                })
            continue
        if qa.get("total") != qb.get("total"):
            total_mismatches += 1
            q_ok = False
            if len(examples) < 10:
                examples.append({
                    "type": qa["type"], "idx": qa["idx"], "reason": "total",
                    "os": qa.get("total"), "qx": qb.get("total"),
                })
        ta, tb = qa.get("top", []), qb.get("top", [])
        if ta or tb:
            key_fn = lambda h: tuple(h["sort"]) if h.get("sort") is not None else (h.get("score"),)
            ok = len(ta) == len(tb)
            if ok and ta:
                k0_a, k0_b = key_fn(ta[0]), key_fn(tb[0])
                if not same_key(k0_a, k0_b):
                    ok = False
                else:
                    tied_ids_a = {h["id"] for h in ta if same_key(key_fn(h), k0_a)}
                    tied_ids_b = {h["id"] for h in tb if same_key(key_fn(h), k0_b)}
                    if ta[0]["id"] != tb[0]["id"] and not (tb[0]["id"] in tied_ids_a or ta[0]["id"] in tied_ids_b):
                        ok = False
            if not ok:
                id_mismatches += 1
                q_ok = False
                if len(examples) < 10:
                    examples.append({
                        "type": qa["type"], "idx": qa["idx"], "reason": "top_ids",
                        "os": ta[:3], "qx": tb[:3],
                    })
        if qa.get("aggs") != qb.get("aggs"):
            agg_mismatches += 1
            q_ok = False
            if len(examples) < 10:
                examples.append({
                    "type": qa["type"], "idx": qa["idx"], "reason": "aggs",
                    "os_len": {an: len(av) for an, av in (qa.get("aggs") or {}).items()},
                    "qx_len": {an: len(av) for an, av in (qb.get("aggs") or {}).items()},
                })
        if q_ok:
            equal += 1

    compared = min(len(a["queries"]), len(b["queries"]))
    return {
        "status": "compared",
        "counts_os": a["counts"],
        "counts_qx": b["counts"],
        "counts_equal": counts_equal,
        "schedule_equal": schedule_equal,
        "queries_compared": compared,
        "queries_os": len(a["queries"]),
        "queries_qx": len(b["queries"]),
        "length_mismatch": length_mismatch,
        "equal": equal,
        "different": compared - equal,
        "http_errors": http_errors,
        "total_mismatches": total_mismatches,
        "first_id_mismatches": id_mismatches,
        "agg_mismatches": agg_mismatches,
        "examples": examples,
    }


def format_correctness_report(corr: Dict[str, Any]) -> str:
    if corr.get("status") != "compared":
        missing = ", ".join(corr.get("missing", ["unknown"]))
        present = ", ".join(corr.get("present", [])) or "none"
        return f"Correctness: MISSING side ({missing}); present: {present}. Cannot compare."
    lines = [
        f"Correctness: {corr['equal']}/{corr['queries_compared']} equal, "
        f"{corr['different']} different "
        f"(counts_equal={corr['counts_equal']}, schedule_equal={corr.get('schedule_equal')}, "
        f"http_errors={corr['http_errors']}, total_mismatches={corr['total_mismatches']}, "
        f"first_id_mismatches={corr['first_id_mismatches']}, agg_mismatches={corr['agg_mismatches']})"
    ]
    if corr.get("examples"):
        lines.append("First differences:")
        for ex in corr["examples"][:5]:
            lines.append(f"  - {json.dumps(ex)}")
    return "\n".join(lines)


def estimate_minutes(args: argparse.Namespace) -> Dict[str, float]:
    # Estimates anchored to the first 15 GB run (load+drain OS 858s, QX 1540s) scaled by bytes.
    logs_mb, texts_mb = resolve_caps_mb(args)
    warmup = resolve_warmup_secs(args)
    scale = (logs_mb + texts_mb) / 15000.0
    prep_min = round(max(0.5, 4.5 * scale), 1) if args.mode == "full" else 0.3
    load_drain_min = max(0.5, 22.0 * scale)  # avg of OS ~14m and QX ~26m at 15 GB
    rest_min = args.rest_secs / 60.0 + 1.0
    n_rates = 2 if (args.low_search_rps > 0 and args.low_write_rps > 0) else 1
    daily_min = (
        n_rates * (warmup + args.daily_secs) / 60.0
        + n_rates * (1.5 if args.mode == "full" else 0.2)
        + (args.max_qps_secs * len(SEARCH_TYPES)) / 60.0
        + 0.5
    )
    fm_min = max(0.2, 10.0 * scale)
    corr_min = 1.0
    per_prod = load_drain_min + rest_min + daily_min + fm_min + corr_min
    return {
        "prepare_min": round(prep_min, 1),
        "per_product_min": round(per_prod, 1),
        "total_both_products_min": round(prep_min + per_prod * 2, 1),
        "run_without_prepare_min": round(per_prod * 2, 1),
    }


def load_result(out_dir: Path, product: str) -> Dict[str, Any]:
    p = out_dir / f"result-{product}.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"product": product, "steps": {}}


def save_result(out_dir: Path, product: str, data: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"result-{product}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(p)


def do_clean() -> None:
    log("Cleaning quorix-compare-* containers and volumes...")
    for c in (CONTAINER_NAMES["os"], CONTAINER_NAMES["qx"], CG_HELPER, DU_HELPER):
        sh(["docker", "rm", "-f", c], check=False)
    for v in (VOLUME_NAMES["os"], VOLUME_NAMES["qx"]):
        sh(["docker", "volume", "rm", v], check=False)
    log("Clean complete.")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Real-data benchmark: OpenSearch vs Quorix")
    p.add_argument("--mode", choices=["full", "trial"], default="full")
    p.add_argument("--product", choices=["os", "qx", "both"], default="both")
    p.add_argument("--steps", default="load,rest,daily,forcemerge,correctness")
    p.add_argument("--os-image", default="opensearchproject/opensearch:3.10.1")
    p.add_argument("--quorix-image", default="ghcr.io/emresimseeek/quorix:1.2.1")
    p.add_argument("--os-port", type=int, default=29300)
    p.add_argument("--qx-port", type=int, default=29400)
    p.add_argument("--cpus", type=int, default=4)
    p.add_argument("--mem", default="2g")
    p.add_argument("--os-heap", default="1g")
    p.add_argument("--total-gb", type=float, default=5.0, help="Uncompressed JSON total (half logs, half texts)")
    p.add_argument("--logs-max-mb", type=float, default=None, help="Override logs cap in MB")
    p.add_argument("--texts-max-mb", type=float, default=None, help="Override texts cap in MB")
    p.add_argument("--load-clients", type=int, default=4)
    p.add_argument("--bulk-logs", type=int, default=5000)
    p.add_argument("--bulk-texts", type=int, default=100)
    p.add_argument("--rest-secs", type=int, default=60)
    p.add_argument("--daily-secs", type=int, default=300)
    p.add_argument("--warmup-secs", type=int, default=None, help="Unrecorded warm-up before each daily rate (default: 60 full, 5 trial)")
    p.add_argument("--search-rps", type=float, default=40.0)
    p.add_argument("--write-rps", type=float, default=500.0)
    p.add_argument("--low-search-rps", type=float, default=12.0, help="Second lower offered search rate (0 disables)")
    p.add_argument("--low-write-rps", type=float, default=150.0, help="Second lower offered write rate (0 disables)")
    p.add_argument("--frontier-share", type=float, default=0.30, help="Share of range queries covering the newest write frontier")
    p.add_argument("--max-qps-secs", type=int, default=20)
    p.add_argument("--max-qps-clients", type=int, default=4)
    p.add_argument("--forcemerge-timeout-secs", type=int, default=1800, help="Timeout for force merge (default 30 min)")
    p.add_argument("--merge-wait-timeout-secs", type=int, default=1800, help="Timeout for background merge drain (default 30 min)")
    p.add_argument("--min-free-gb", type=float, default=40.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default=str(root / "data"))
    p.add_argument("--out-dir", default=str(root / "results"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.clean:
        do_clean()
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    products = ["os", "qx"] if args.product == "both" else [args.product]

    est = estimate_minutes(args)
    log(
        f"Estimated runtime ({args.mode}): prepare ~{est['prepare_min']} min, "
        f"~{est['per_product_min']} min/product, ~{est['total_both_products_min']} min total "
        f"(~{est['run_without_prepare_min']} min without prepare)"
    )

    if "prepare" in steps:
        prep = step_prepare(args)
        for prod in products:
            r = load_result(out_dir, prod)
            r["prepare"] = prep
            r["config"] = vars(args)
            save_result(out_dir, prod, r)
        if steps == ["prepare"]:
            log("Prepare step complete (no containers started).")
            return

    samples: Optional[Dict[str, Any]] = None
    if any(s in steps for s in ("daily", "correctness")):
        samples = build_samples(args)

    for prod in products:
        r = load_result(out_dir, prod)
        r.setdefault("steps", {})
        r["config"] = vars(args)
        r["image"] = product_image(args, prod)

        def save_step(step_name: str, payload: Dict[str, Any]) -> None:
            r["steps"][step_name] = payload
            save_result(out_dir, prod, r)

        try:
            if "load" in steps:
                save_step("load", step_load(args, prod))

            if "rest" in steps:
                save_step("rest", step_rest(args, prod))

            if "daily" in steps:
                assert samples is not None
                save_step("daily", step_daily(args, prod, samples, write_prefix="d-"))

            if "forcemerge" in steps:
                save_step("forcemerge", step_forcemerge(args, prod))

            if "correctness" in steps:
                assert samples is not None
                save_step("correctness", capture_correctness(args, prod, samples))
        finally:
            stop_product(prod)

    if "correctness" in steps:
        corr = compare_correctness(out_dir)
        log(format_correctness_report(corr))
        for prod in products:
            r = load_result(out_dir, prod)
            r["correctness_compare"] = corr
            save_result(out_dir, prod, r)
        if corr.get("status") == "compared" and (
            not corr.get("counts_equal")
            or corr.get("schedule_equal") is False
            or corr.get("length_mismatch")
            or corr.get("http_errors", 0) > 0
            or corr.get("queries_compared", 0) != 100
            or corr.get("equal", 0) != 100
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
