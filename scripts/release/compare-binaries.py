#!/usr/bin/env python3
"""Compare the speed of quorix binaries with the same documents and queries.

Usage: scripts/release/compare-binaries.py [--docs N] [--rounds N] [--config FILE] NAME=BINARY NAME=BINARY ...

Every round starts each binary once, in turns, with its own empty data directory. Printed are the
medians over the rounds: seconds of processor time and of the clock for the ingest, and requests per
second and processor time per request for each query.
"""
import argparse
import http.client
import json
import os
import random
import shutil
import statistics
import subprocess
import tempfile
import time

PORT = 19420
WORDS = [
    "error", "timeout", "server", "connection", "client", "request", "index", "shard", "query",
    "cache", "node", "cluster", "disk", "memory", "thread", "latency", "warning", "retry",
]
QUERIES = {
    "match": lambda r: {"query": {"match": {"message": f"{r.choice(WORDS)} {r.choice(WORDS)}"}}},
    "bool": lambda r: {
        "query": {
            "bool": {
                "must": [{"match": {"message": r.choice(WORDS)}}],
                "filter": [{"range": {"size": {"gte": r.randrange(5000)}}}],
            }
        }
    },
    "phrase": lambda r: {
        "query": {"match_phrase": {"message": f"{r.choice(WORDS)} {r.choice(WORDS)}"}}
    },
    "sort": lambda r: {
        "query": {"range": {"size": {"gte": r.randrange(5000)}}},
        "sort": [{"@timestamp": "desc"}],
    },
    "terms": lambda r: {
        "size": 0,
        "query": {"range": {"size": {"gte": r.randrange(5000)}}},
        "aggs": {"h": {"terms": {"field": "host"}, "aggs": {"s": {"avg": {"field": "size"}}}}},
    },
    "histogram": lambda r: {
        "size": 0,
        "query": {"range": {"size": {"gte": r.randrange(5000)}}},
        "aggs": {"d": {"date_histogram": {"field": "@timestamp", "fixed_interval": "1h"}}},
    },
    "knn": lambda r: {"query": {"knn": {"vector": {"vector": [r.random() for _ in range(64)], "k": 10}}}},
}


def call(connection, method, path, body=None):
    connection.request(method, path, body, {"content-type": "application/json"})
    answer = connection.getresponse()
    data = answer.read()
    if answer.status >= 400:
        raise SystemExit(f"{method} {path}: {answer.status} {data[:300]!r}")
    return data


def cpu_seconds(pid):
    with open(f"/proc/{pid}/stat", encoding="ascii") as stat:
        fields = stat.read().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def documents(count):
    r = random.Random(7)
    lines = []
    for i in range(count):
        lines.append('{"index":{}}')
        lines.append(
            json.dumps(
                {
                    "@timestamp": 1704067200000 + i * 60000,
                    "message": " ".join(r.choices(WORDS, k=12)) + f" id{r.randrange(10000)}",
                    "host": f"host-{r.randrange(200)}",
                    "size": r.randrange(10000),
                    "vector": [round(r.random(), 4) for _ in range(64)],
                }
            )
        )
    step = 2000
    return ["\n".join(lines[i : i + step]) + "\n" for i in range(0, len(lines), step)]


def run(binary, batches, config, requests):
    work = tempfile.mkdtemp(prefix="compare-")
    log = open(os.path.join(work, "log"), "wb")
    arguments = [binary, "-E", f"path.data={work}/data", "-E", f"http.port={PORT}"]
    if config:
        arguments += ["-c", config]
    node = subprocess.Popen(arguments, stdout=log, stderr=log, cwd=work)
    results = {}
    try:
        for _ in range(300):
            try:
                connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
                call(connection, "GET", "/")
                break
            except OSError:
                if node.poll() is not None:
                    raise SystemExit(open(log.name, encoding="utf-8", errors="replace").read()[-2000:])
                time.sleep(0.1)
        mapping = {
            "settings": {"number_of_shards": 1, "number_of_replicas": 0, "index.knn": True},
            "mappings": {
                "properties": {
                    "@timestamp": {"type": "date"},
                    "message": {"type": "text"},
                    "host": {"type": "keyword"},
                    "size": {"type": "integer"},
                    "vector": {"type": "knn_vector", "dimension": 64},
                }
            },
        }
        call(connection, "PUT", "/compare", json.dumps(mapping))
        clock, cpu = time.monotonic(), cpu_seconds(node.pid)
        for batch in batches:
            call(connection, "POST", "/compare/_bulk", batch)
        call(connection, "POST", "/compare/_forcemerge?max_num_segments=1")
        call(connection, "POST", "/compare/_refresh")
        results["ingest"] = (time.monotonic() - clock, cpu_seconds(node.pid) - cpu)
        for name, make in QUERIES.items():
            r = random.Random(11)
            bodies = [json.dumps(make(r)) for _ in range(requests)]
            for body in bodies[:50]:
                call(connection, "POST", "/compare/_search", body)
            clock, cpu = time.monotonic(), cpu_seconds(node.pid)
            for body in bodies:
                call(connection, "POST", "/compare/_search?request_cache=false", body)
            results[name] = (time.monotonic() - clock, cpu_seconds(node.pid) - cpu)
    finally:
        node.terminate()
        node.wait(60)
        log.close()
        shutil.rmtree(work, ignore_errors=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", nargs="+")
    parser.add_argument("--docs", type=int, default=60000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--requests", type=int, default=1500)
    parser.add_argument("--config")
    options = parser.parse_args()
    binaries = [item.split("=", 1) for item in options.binaries]
    batches = documents(options.docs)
    found = {name: {} for name, _ in binaries}
    for number in range(options.rounds):
        for name, binary in binaries if number % 2 == 0 else reversed(binaries):
            for step, times in run(os.path.abspath(binary), batches, options.config, options.requests).items():
                found[name].setdefault(step, []).append(times)
    base = binaries[0][0]
    print("| step | " + " | ".join(f"{n} clock s | {n} cpu s" for n, _ in binaries) + " | cpu change |")
    print("|---" * (2 * len(binaries) + 2) + "|")
    for step in found[base]:
        cells, cpus = [], []
        for name, _ in binaries:
            clock = statistics.median(t[0] for t in found[name][step])
            cpu = statistics.median(t[1] for t in found[name][step])
            cells.append(f"{clock:.2f} | {cpu:.2f}")
            cpus.append(cpu)
        print(f"| {step} | " + " | ".join(cells) + f" | {(cpus[-1] / cpus[0] - 1) * 100:+.1f}% |")


if __name__ == "__main__":
    main()
