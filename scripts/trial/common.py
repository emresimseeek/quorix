"""Shared stdlib helpers for release-trial HTTP calls, state waits, and OpenSearch comparison."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

URL_ID_RE = re.compile(r"(?=[A-Za-z_]*[0-9])[A-Za-z0-9_\-=+/]{20,}")
INDEX_UUID_LIST_RE = re.compile(r"\[\[[^\]]+\]\]")
INDEX_UUID_ITEM_RE = re.compile(r"([^,\s/\[\]]+/)[A-Za-z0-9_-]{22}(?=[,\]])")
POS_PREFIX_RE = re.compile(r"^\[\d+:\d+\] ")
VOLATILE_KEY_RE = re.compile(r"millis|nanos|_time$|uuid|size_in|memory|bytes")


def mask_index_uuids(text: str) -> str:
    """Replace 22-char base64url index UUIDs inside [[index/uuid]] lists with ID."""
    return INDEX_UUID_LIST_RE.sub(lambda m: INDEX_UUID_ITEM_RE.sub(r"\1ID", m.group(0)), text)


def http_call(
    base_url: str,
    method: str,
    path: str,
    body: Any = None,
    content_type: str | None = None,
    timeout: float = 60.0,
) -> tuple[int, Any]:
    """Send one HTTP request and return (status, decoded JSON or text). Status 0 means transport error."""
    if body is None:
        data = None
    elif isinstance(body, bytes):
        data = body
    elif isinstance(body, str):
        data = body.encode()
    else:
        data = json.dumps(body).encode()

    headers: dict[str, str] = {}
    if data is not None:
        default_ct = "application/x-ndjson" if isinstance(body, str) else "application/json"
        headers["content-type"] = content_type or default_ct

    url = f"{base_url.rstrip('/')}{path}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode(errors="replace")
            status = resp.status
    except urllib.error.HTTPError as err:
        raw = err.read().decode(errors="replace")
        status = err.code
    except Exception as err:
        return 0, {"client": type(err).__name__, "detail": str(err)}

    if not raw:
        return status, {}
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw


def wait_until(
    description: str,
    predicate: Callable[[], bool],
    limit: float = 300.0,
    interval: float = 0.5,
) -> bool:
    """Poll predicate until it returns True; limit only stops a hang and never judges speed."""
    deadline = time.monotonic() + limit
    start = time.monotonic()
    while time.monotonic() < deadline:
        try:
            if predicate():
                print(f"  {description}: ready ({time.monotonic() - start:.1f}s)", flush=True)
                return True
        except Exception:
            pass
        time.sleep(interval)
    print(f"FAILED waiting for {description} (limit {limit:.0f}s)", flush=True)
    return False


def strip_keys(value: Any, drop: tuple[str, ...]) -> Any:
    """Recursively drop volatile keys from decoded JSON."""
    if not drop:
        return value
    if isinstance(value, dict):
        return {k: strip_keys(v, drop) for k, v in value.items() if k not in drop}
    if isinstance(value, list):
        return [strip_keys(item, drop) for item in value]
    return value


def first_diff(a: Any, b: Any, path: str = "") -> str:
    """Return a concise one-line description of the first structural difference."""
    if type(a) is type(b) and isinstance(a, dict):
        for key in list(a) + [k for k in b if k not in a]:
            if key not in a:
                return f"{path}.{key} Q <none> | O {json.dumps(b[key])[:120]}"
            if key not in b:
                return f"{path}.{key} Q {json.dumps(a[key])[:120]} | O <none>"
            found = first_diff(a[key], b[key], f"{path}.{key}")
            if found:
                return found
        return ""
    if type(a) is type(b) and isinstance(a, list) and len(a) == len(b):
        for idx, (x, y) in enumerate(zip(a, b)):
            found = first_diff(x, y, f"{path}[{idx}]")
            if found:
                return found
        return ""
    if a != b:
        loc = path or "."
        return f"{loc} Q {json.dumps(a)[:120]} | O {json.dumps(b)[:120]}"
    return ""


@dataclass
class SuiteResult:
    """Result returned by every comparison module."""

    name: str
    total: int = 0
    order_only: int = 0
    diffs: dict[str, str] = field(default_factory=dict)

    def add_diff(self, case: str, reason: str) -> None:
        one_line = " ".join(str(reason).splitlines()).strip()
        if case in self.diffs:
            self.diffs[case] = f"{self.diffs[case]} || {one_line}"
        else:
            self.diffs[case] = one_line


class Pair:
    """Send identical requests to Quorix and OpenSearch and record normalized differences."""

    LOOSE = frozenset(
        (
            "took",
            "pit_id",
            "_scroll_id",
            "creation_time",
            "creation_date",
            "node",
            "node_id",
            "keep_alive",
            "uuid",
            "allocation_id",
            "cluster_uuid",
            "provided_name",
            "transport_address",
            "ephemeral_id",
            "build_hash",
            "build_date",
            "cluster_name",
            "nodes",
            "ip",
            "host",
        )
    )

    def __init__(
        self,
        quorix_url: str,
        opensearch_url: str,
        name: str = "pair",
        only: str | None = None,
        timeout: float = 60.0,
        verbose: bool = False,
    ) -> None:
        self.quorix_url = quorix_url.rstrip("/")
        self.opensearch_url = opensearch_url.rstrip("/")
        self.urls = (self.quorix_url, self.opensearch_url)
        self.state: dict[str, dict[str, Any]] = {self.quorix_url: {}, self.opensearch_url: {}}
        self.only = only
        self.timeout = timeout
        self.verbose = verbose
        self.result = SuiteResult(name=name)

    def call(
        self,
        base_url: str,
        method: str,
        path: str,
        body: Any = None,
        content_type: str | None = None,
    ) -> tuple[int, Any]:
        return http_call(base_url, method, path, body, content_type, timeout=self.timeout)

    def norm(self, value: Any, key: str = "") -> Any:
        if isinstance(value, dict):
            return {k: self.norm(v, k) for k, v in value.items() if k != "root_cause"}
        if isinstance(value, list):
            return [self.norm(item, key) for item in value]
        if key in self.LOOSE or VOLATILE_KEY_RE.search(key):
            return type(value).__name__
        if isinstance(value, str):
            text = POS_PREFIX_RE.sub("", value)
            text = mask_index_uuids(text)
            return URL_ID_RE.sub("ID", text)
        return value

    def __call__(
        self,
        name: str,
        method: str,
        path: Any,
        body: Any = None,
        content_type: str | None = None,
        pick: Callable[[dict[str, Any], Any], None] | None = None,
        drop: tuple[str, ...] = (),
    ) -> None:
        if self.only and self.only not in name:
            return
        responses: list[tuple[int, Any]] = []
        for base in self.urls:
            st = self.state[base]
            p = path(st) if callable(path) else path
            b = body(st) if callable(body) else body
            res = self.call(base, method, p, b, content_type)
            responses.append(res)
            if pick:
                pick(st, res[1])

        x, y = ((code, strip_keys(self.norm(resp), drop)) for code, resp in responses)
        self.result.total += 1
        if json.dumps(x) == json.dumps(y):
            return
        if x == y:
            self.result.order_only += 1
            if self.verbose:
                print(f"ORDER {name}", flush=True)
            return
        reason = first_diff(list(x), list(y)) or "differs"
        self.result.add_diff(name, reason)
        if self.verbose:
            print(f"DIFF  {name}: {reason}", flush=True)


def run_standalone(name: str, runner: Callable[..., SuiteResult]) -> None:
    """CLI wrapper for running a single comparison script directly."""
    parser = argparse.ArgumentParser(description=f"Compare {name} between Quorix and OpenSearch.")
    parser.add_argument("--quorix", required=True, help="Quorix base URL (e.g. http://127.0.0.1:19201)")
    parser.add_argument("--opensearch", required=True, help="OpenSearch base URL (e.g. http://127.0.0.1:19200)")
    parser.add_argument("--only", default=None, help="Run only cases whose name contains this substring")
    args = parser.parse_args()
    res = runner(args.quorix, args.opensearch, only=args.only)
    for case, reason in sorted(res.diffs.items()):
        print(f"DIFF {case}: {reason}")
    print(f"{res.name}: {res.total} cases, {len(res.diffs)} diffs, {res.order_only} key-order only")
    raise SystemExit(1 if res.diffs else 0)
