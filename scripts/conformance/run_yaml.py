#!/usr/bin/env python3
"""Runner for OpenSearch YAML REST tests (standard library + PyYAML).

Examples:
  venv/bin/python run_yaml.py --url http://127.0.0.1:19270 --suite core -k 'search/10_source_filtering' -v
  venv/bin/python run_yaml.py --url http://127.0.0.1:29270 --suite all --out results-quorix.json
WARNING: the runner wipes ALL indices, templates, snapshots, pipelines, scripts and
cluster settings of the target server between tests. Use a throwaway server only.
"""
import argparse, base64, glob, http.client, json, os, re, sys, time, urllib.parse, subprocess
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPEC_DIR = os.environ.get("OPENSEARCH_SPEC_DIR", os.path.join(HERE, "os"))
CORE_API = os.path.join(DEFAULT_SPEC_DIR, "rest-api-spec/src/main/resources/rest-api-spec/api")
CORE_TEST = os.path.join(DEFAULT_SPEC_DIR, "rest-api-spec/src/main/resources/rest-api-spec/test")
MODULES = os.path.join(DEFAULT_SPEC_DIR, "modules")
SUPPORTED_FEATURES = {
    "allowed_warnings", "allowed_warnings_regex", "warnings", "warnings_regex", "headers", "contains",
    "arbitrary_key", "node_selector", "stash_in_key", "stash_in_path", "embedded_stash_key", "yaml",
    "catch_unauthorized", "transform_and_set", "default_shards",
}
COMMON_PARAMS = {"pretty", "human", "error_trace", "source", "filter_path", "format", "request_timeout", "ignore"}
CATCH_STATUS = {"bad_request": 400, "unauthorized": 401, "forbidden": 403, "missing": 404,
                "request_timeout": 408, "conflict": 409, "unavailable": 503}
REQ_TIMEOUT = 60
TEST_TIMEOUT = 300


# ---------------------------------------------------------------- YAML loader
_BASE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class Loader(_BASE_LOADER):
    pass


_drop = {"tag:yaml.org,2002:bool", "tag:yaml.org,2002:int", "tag:yaml.org,2002:float", "tag:yaml.org,2002:timestamp"}
Loader.yaml_implicit_resolvers = {
    k: [(t, r) for t, r in v if t not in _drop] for k, v in _BASE_LOADER.yaml_implicit_resolvers.items()}
Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
Loader.add_implicit_resolver("tag:yaml.org,2002:int", re.compile(r"^[-+]?(?:0|[1-9][0-9]*)$"), list("-+0123456789"))
Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][-+]?[0-9]+)?$"), list("-+0123456789."))
# only floats that contain '.', or an exponent, are floats (ints matched earlier by order)


def _float_ctor(loader, node):
    return float(loader.construct_scalar(node).replace("_", ""))


Loader.add_constructor("tag:yaml.org,2002:float", _float_ctor)


def load_yaml_docs(path):
    with open(path, encoding="utf-8") as f:
        return [d for d in yaml.load_all(f, Loader=Loader) if d is not None]


# ---------------------------------------------------------------- API specs
_API = {}


def api_spec(name):
    if name not in _API:
        p = os.path.join(CORE_API, name + ".json")
        if not os.path.exists(p):
            c = glob.glob(os.path.join(MODULES, "*/src/yamlRestTest/resources/rest-api-spec/api", name + ".json"))
            p = c[0] if c else p
        if not os.path.exists(p):
            _API[name] = None
        else:
            with open(p) as f:
                _API[name] = list(json.load(f).values())[0]
    return _API[name]


# ---------------------------------------------------------------- versions
def vtuple(s):
    s = s.strip()
    if not s:
        return None
    m = re.match(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?", s)
    if not m:
        return None
    return tuple(int(x) if x else 0 for x in m.groups())


def version_in_range(cur, spec):
    spec = str(spec).strip()
    if spec == "all":
        return True
    parts = [p.strip() for p in spec.split(" - ")] if " - " in spec else None
    if parts is None:
        m = re.match(r"^\s*(\S*)\s*-\s*(\S*)\s*$", spec)
        parts = [m.group(1), m.group(2)] if m else [spec, spec]
    lo, hi = vtuple(parts[0]), vtuple(parts[1]) if len(parts) > 1 else None
    if lo is not None and cur < lo:
        return False
    if hi is not None and cur > hi:
        return False
    return True


# ---------------------------------------------------------------- errors
class StepFail(Exception):
    def __init__(self, msg, **info):
        Exception.__init__(self, msg)
        self.info = info


class SkipTest(Exception):
    pass


class ServerDead(Exception):
    pass


# ---------------------------------------------------------------- HTTP client
class Client:
    def __init__(self, url):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname, u.port or 80
        self.conn = None
        self.timeouts = 0

    def _connect(self, timeout):
        self.conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def request(self, method, path, body=None, headers=None, timeout=REQ_TIMEOUT):
        headers = dict(headers or {})
        data = body.encode("utf-8") if isinstance(body, str) else body
        for attempt in (0, 1):
            if self.conn is None:
                self._connect(timeout)
            self.conn.timeout = timeout
            if self.conn.sock:
                self.conn.sock.settimeout(timeout)
            try:
                self.conn.request(method, path, body=data, headers=headers)
                r = self.conn.getresponse()
                raw = r.read()
                hdrs = r.getheaders()
                if (r.getheader("Connection") or "").lower() == "close":
                    self.conn.close()
                    self.conn = None
                self.timeouts = 0
                return r.status, hdrs, raw
            except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError, http.client.CannotSendRequest,
                    http.client.BadStatusLine) as e:
                self._close()
                if attempt == 1:
                    raise
            except ConnectionRefusedError:
                self._close()
                raise ServerDead("connection refused")
            except (TimeoutError, OSError) as e:
                self._close()
                if isinstance(e, ConnectionRefusedError):
                    raise ServerDead("connection refused")
                raise

    def _close(self):
        try:
            if self.conn:
                self.conn.close()
        except Exception:
            pass
        self.conn = None


# ---------------------------------------------------------------- path utilities
def split_path(path):
    toks, cur, i = [], "", 0
    while i < len(path):
        c = path[i]
        if c == "\\" and i + 1 < len(path) and path[i + 1] == ".":
            cur += "."
            i += 2
            continue
        if c == ".":
            toks.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    toks.append(cur)
    return toks


class Missing(object):
    pass


MISSING = Missing()


class Ctx:
    """State of one test run: stash, last response."""

    def __init__(self, runner):
        self.r = runner
        self.stash = {}
        self.resp = None  # parsed
        self.raw = ""
        self.status = None
        self.headers = []
        self.last_req = None

    # stash replacement
    def sub(self, v):
        if isinstance(v, str):
            m = re.match(r"^\$\{?([A-Za-z0-9_\.]+)\}?$", v)
            if m and (v.startswith("$")):
                name = m.group(1)
                if name in self.stash:
                    return self.stash[name]
                if v.startswith("${") or name == "body":
                    pass
                r = self.lookup_stash(name)
                if r is not MISSING:
                    return r
                return v
            def rep(mm):
                name = mm.group(1)
                if name in self.stash:
                    val = self.stash[name]
                    return val if isinstance(val, str) else json.dumps(val) if isinstance(val, (dict, list)) else (
                        "true" if val is True else "false" if val is False else str(val))
                return mm.group(0)
            return re.sub(r"\$\{([A-Za-z0-9_\.\-]+)\}", rep, v)
        if isinstance(v, list):
            return [self.sub(x) for x in v]
        if isinstance(v, dict):
            return {(self.sub(k) if isinstance(k, str) else k): self.sub(x) for k, x in v.items()}
        return v

    def lookup_stash(self, name):
        if name in self.stash:
            return self.stash[name]
        # $body.foo style: lookup path in stash
        toks = split_path(name)
        if toks[0] == "body" and self.resp is not None:
            return self.eval_tokens(self.resp, toks[1:])
        if toks[0] in self.stash:
            return self.eval_tokens(self.stash[toks[0]], toks[1:])
        return MISSING

    def eval_tokens(self, cur, toks):
        i = 0
        while i < len(toks):
            t = toks[i]
            if t.startswith("$") and not t.startswith("${"):
                nm = t[1:]
                if nm in self.stash:
                    t = str(self.stash[nm])
            elif "${" in t:
                t = self.sub(t)
            if isinstance(cur, dict):
                if t == "_arbitrary_key_":
                    if not cur:
                        return MISSING
                    cur = next(iter(cur.values()))
                elif t in cur:
                    cur = cur[t]
                else:
                    # keys containing dots: try to glue tokens
                    found = False
                    acc = t
                    for j in range(i + 1, len(toks)):
                        acc = acc + "." + toks[j]
                        if acc in cur:
                            cur = cur[acc]
                            i = j
                            found = True
                            break
                    if not found:
                        return MISSING
            elif isinstance(cur, list):
                try:
                    cur = cur[int(t)]
                except (ValueError, IndexError):
                    return MISSING
            else:
                return MISSING
            i += 1
        return cur

    def get(self, path):
        path = str(path)
        if path == "" or path is None:
            return self.resp if self.resp is not None else MISSING if self.status is None else self.resp
        if path == "$body":
            return self.resp if (self.resp is not None and not isinstance(self.resp, bool)) else self.raw
        if path.startswith("$") and "." not in path and path[1:] in self.stash:
            return self.stash[path[1:]]
        toks = split_path(path)
        if toks and toks[-1] == "_arbitrary_key_":
            parent = self.eval_tokens(self.resp, toks[:-1]) if len(toks) > 1 else self.resp
            if isinstance(parent, dict) and parent:
                return next(iter(parent.keys()))
            return MISSING
        return self.eval_tokens(self.resp, toks)


# ---------------------------------------------------------------- comparison
def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def deep_eq(a, b):
    if is_num(a) and is_num(b):
        if isinstance(a, float) or isinstance(b, float):
            return float(a) == float(b)
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(deep_eq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(deep_eq(x, y) for x, y in zip(a, b))
    if type(a) != type(b) and not (is_num(a) and is_num(b)):
        return False
    return a == b


def subset(actual, exp):
    if isinstance(exp, dict):
        return isinstance(actual, dict) and all(k in actual and subset(actual[k], v) for k, v in exp.items())
    if isinstance(exp, list):
        return isinstance(actual, list) and len(actual) == len(exp) and all(subset(a, e) for a, e in zip(actual, exp))
    return deep_eq(actual, exp)


import signal


class RegexTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise RegexTimeout()


def _timed(fn, secs):
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, secs)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def rx_search(rx, text, secs=3):
    """Python's re backtracks much more than Java's for patterns like (\\S+\\s?){1,10}; on timeout retry with
    possessive-equivalent tokens (\\S+(?!\\S)) in stdlib re, which cannot change the result for token-separated patterns."""
    try:
        return _timed(lambda: rx.search(text), secs)
    except RegexTimeout:
        pass
    try:
        pat = rx.pattern.replace("\\S+", "\\S+(?!\\S)")
        r2 = re.compile(pat, rx.flags)
        return _timed(lambda: r2.search(text), 20)
    except RegexTimeout:
        raise StepFail("runner: regex backtracking timeout", kind="runner")
    except Exception as e:
        raise StepFail("runner: regex fallback failed: %s" % e, kind="runner")


def java_regex(s):
    s = re.sub(r"\(\?<([A-Za-z]\w*)>", r"(?P<\1>", s)
    s = s.replace("\\p{Alpha}", "[A-Za-z]").replace("\\p{Digit}", "[0-9]").replace("\\p{Alnum}", "[A-Za-z0-9]")
    s = s.replace("\\p{Upper}", "[A-Z]").replace("\\p{Lower}", "[a-z]").replace("\\h", "[ \\t]").replace("\\R", "(?:\\r\\n|\\n|\\r)")
    s = re.sub(r"(\*|\+|\?|\})\+", r"\1", s)  # possessive quantifiers
    return s


def trunc(x, n=300):
    if x is MISSING:
        return "<missing>"
    s = x if isinstance(x, str) else json.dumps(x, default=str, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "...(%d chars)" % len(s)


def check_match(ctx, path, expected):
    exp = ctx.sub(expected)
    actual = ctx.get(path)
    if path == "$body" and isinstance(exp, str) and exp.strip().startswith("/"):
        actual = ctx.raw
    if isinstance(exp, str) and len(exp.strip()) >= 2 and exp.strip().startswith("/") and exp.strip().endswith("/"):
        pat = exp.strip()[1:-1]
        if actual is MISSING or not isinstance(actual, str):
            raise StepFail("match regex on non-string/missing %s: %s" % (path, trunc(actual)),
                           kind="match", path=path, expected=trunc(exp), actual=trunc(actual if actual is not MISSING else "<missing>"))
        try:
            rx = re.compile(java_regex(pat), re.VERBOSE)
        except re.error as e:
            raise StepFail("runner: cannot compile regex %r: %s" % (pat[:100], e), kind="runner")
        if not rx_search(rx, actual):
            raise StepFail("regex mismatch at %s: /%s/ vs %s" % (path, trunc(pat, 120), trunc(actual, 200)),
                           kind="match", path=path, expected=trunc(exp), actual=trunc(actual))
        return
    if actual is MISSING:
        actual = None
        if exp is None:
            return
        raise StepFail("match %s: expected %s but path missing" % (path, trunc(exp)),
                       kind="match", path=path, expected=trunc(exp), actual="<missing>")
    if not deep_eq(actual, exp):
        raise StepFail("match %s: expected %s got %s" % (path, trunc(exp), trunc(actual)),
                       kind="match", path=path, expected=trunc(exp), actual=trunc(actual))


def java_str(v):
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (dict, list)):
        return json.dumps(v)
    return str(v)


def check_unary(ctx, op, path, arg):
    v = ctx.get(path)
    if op == "is_true":
        if v is MISSING or v is None:
            raise StepFail("is_true %s: missing/null" % path, kind="is_true", path=path, actual="<missing>")
        s = java_str(v)
        if s == "" or s.lower() == "false" or s == "0":
            raise StepFail("is_true %s: got %s" % (path, trunc(v)), kind="is_true", path=path, actual=trunc(v))
    elif op == "is_false":
        if not (v is MISSING or v is None or java_str(v) in ("", "false", "0") or (isinstance(v, str) and v.lower() == "false")):
            raise StepFail("is_false %s: got %s" % (path, trunc(v)), kind="is_false", path=path, actual=trunc(v))


def check_length(ctx, path, n):
    v = ctx.get(path)
    n = ctx.sub(n)
    if isinstance(n, str) and re.match(r"^-?\d+$", n):
        n = int(n)
    if v is MISSING or v is None:
        raise StepFail("length %s: path missing" % path, kind="length", path=path, expected=n, actual="<missing>")
    try:
        ln = len(v)
    except TypeError:
        raise StepFail("length %s: not sized: %s" % (path, trunc(v)), kind="length", path=path, expected=n, actual=trunc(v))
    if ln != n:
        raise StepFail("length %s: expected %s got %s (%s)" % (path, n, ln, trunc(v, 160)),
                       kind="length", path=path, expected=n, actual=ln)


def check_cmp(ctx, op, path, arg):
    v = ctx.get(path)
    e = ctx.sub(arg)
    if v is MISSING or v is None:
        raise StepFail("%s %s: path missing" % (op, path), kind=op, path=path, expected=e, actual="<missing>")
    if not (is_num(v) and is_num(e)):
        try:
            v, e = float(v), float(e)
        except Exception:
            raise StepFail("%s %s: not numeric %s vs %s" % (op, path, trunc(v), trunc(e)), kind=op, path=path)
    ok = {"gt": v > e, "gte": v >= e, "lt": v < e, "lte": v <= e}[op]
    if not ok:
        raise StepFail("%s %s: %s vs %s" % (op, path, v, e), kind=op, path=path, expected=e, actual=v)


# ---------------------------------------------------------------- the runner
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost"})
REQUIRED_CLUSTER_NAME = "yaml-test-cluster"


class Runner:
    def __init__(self, url, args):
        self.url = url.rstrip("/")
        self.args = args
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme not in ("http", "https") or (parsed.hostname or "").lower() not in ALLOWED_HOSTS:
            print(
                "refusing: target host must be 127.0.0.1 or localhost, got %r" % (parsed.hostname or url),
                file=sys.stderr,
            )
            raise SystemExit(2)
        self.c = Client(self.url)
        self.version = (3, 10, 1)
        self.baseline = {}
        self.wipe_errors = {}
        self.restart_cmd = args.restart_cmd
        self.node_attrs = None
        try:
            st, _, raw = self.c.request("GET", "/", timeout=20)
            self.info = json.loads(raw)
            v = vtuple(self.info["version"]["number"])
            if v:
                self.version = v
        except Exception as e:
            print("cannot reach %s: %s" % (url, e), file=sys.stderr)
            raise SystemExit(2)
        cluster_name = self.info.get("cluster_name")
        if cluster_name != REQUIRED_CLUSTER_NAME:
            print(
                "refusing: target cluster_name must be %r, got %r" % (REQUIRED_CLUSTER_NAME, cluster_name),
                file=sys.stderr,
            )
            raise SystemExit(2)

    # --- raw helpers used by wipe
    def j(self, method, path, body=None, timeout=30):
        try:
            st, _, raw = self.c.request(method, path, body=json.dumps(body) if body is not None else None,
                                        headers={"Content-Type": "application/json"} if body is not None else {}, timeout=timeout)
        except ServerDead:
            raise
        except Exception as e:
            self.wipe_errors[method + " " + path.split("?")[0]] = "%s: %s" % (type(e).__name__, e)
            return None, None
        try:
            return st, json.loads(raw) if raw else None
        except ValueError:
            return st, None

    def names_of(self, path, key=None):
        st, d = self.j("GET", path)
        if st is None or st >= 400 or d is None:
            return None
        return d

    def snapshot_state(self):
        """names present at start (kept by wipe)"""
        b = {}
        st, d = self.j("GET", "/_cat/indices?h=index&format=json&expand_wildcards=all")
        b["indices"] = set(x["index"] for x in d) if isinstance(d, list) else set()
        for k, p in (("legacy", "/_template"),):
            st, d = self.j("GET", p)
            b[k] = set(d.keys()) if isinstance(d, dict) else set()
        st, d = self.j("GET", "/_index_template")
        b["itpl"] = set(x["name"] for x in d.get("index_templates", [])) if isinstance(d, dict) else set()
        st, d = self.j("GET", "/_component_template")
        b["ctpl"] = set(x["name"] for x in d.get("component_templates", [])) if isinstance(d, dict) else set()
        st, d = self.j("GET", "/_ingest/pipeline")
        b["ingest"] = set(d.keys()) if isinstance(d, dict) else set()
        st, d = self.j("GET", "/_search/pipeline")
        b["spipe"] = set(d.keys()) if isinstance(d, dict) else set()
        self.baseline = b

    def wipe(self):
        b = self.baseline
        self.j("DELETE", "/_search/scroll/_all")
        self.j("DELETE", "/_search/point_in_time/_all")
        self.j("DELETE", "/_data_stream/*?expand_wildcards=all")
        st, d = self.j("GET", "/_cat/indices?h=index&format=json&expand_wildcards=all")
        if isinstance(d, list):
            names = [x["index"] for x in d if x["index"] not in b["indices"]]
            for i in range(0, len(names), 40):
                chunk = ",".join(urllib.parse.quote(n, safe="") for n in names[i:i + 40])
                self.j("PUT", "/%s/_settings?expand_wildcards=all&ignore_unavailable=true" % chunk,
                       {"index.blocks.read_only": None, "index.blocks.metadata": None})
                self.j("DELETE", "/%s?expand_wildcards=all&ignore_unavailable=true" % chunk, timeout=60)
        st, d = self.j("GET", "/_template")
        if isinstance(d, dict):
            for n in d:
                if n not in b["legacy"]:
                    self.j("DELETE", "/_template/" + urllib.parse.quote(n, safe=""))
        st, d = self.j("GET", "/_index_template")
        if isinstance(d, dict):
            for x in d.get("index_templates", []):
                if x["name"] not in b["itpl"]:
                    self.j("DELETE", "/_index_template/" + urllib.parse.quote(x["name"], safe=""))
        st, d = self.j("GET", "/_component_template")
        if isinstance(d, dict):
            for x in d.get("component_templates", []):
                if x["name"] not in b["ctpl"]:
                    self.j("DELETE", "/_component_template/" + urllib.parse.quote(x["name"], safe=""))
        st, d = self.j("GET", "/_snapshot/_all")
        if isinstance(d, dict):
            for repo in d:
                st2, sd = self.j("GET", "/_snapshot/%s/_all?ignore_unavailable=true" % urllib.parse.quote(repo, safe=""))
                if isinstance(sd, dict):
                    for s in sd.get("snapshots", []):
                        self.j("DELETE", "/_snapshot/%s/%s" % (urllib.parse.quote(repo, safe=""), urllib.parse.quote(s["snapshot"], safe="")), timeout=60)
                self.j("DELETE", "/_snapshot/" + urllib.parse.quote(repo, safe=""))
        st, d = self.j("GET", "/_ingest/pipeline")
        if isinstance(d, dict):
            for n in d:
                if n not in b["ingest"]:
                    self.j("DELETE", "/_ingest/pipeline/" + urllib.parse.quote(n, safe=""))
        st, d = self.j("GET", "/_search/pipeline")
        if isinstance(d, dict):
            for n in d:
                if n not in b["spipe"]:
                    self.j("DELETE", "/_search/pipeline/" + urllib.parse.quote(n, safe=""))
        st, d = self.j("GET", "/_cluster/state/metadata?filter_path=metadata.stored_scripts")
        if isinstance(d, dict):
            for n in (d.get("metadata", {}).get("stored_scripts") or {}):
                self.j("DELETE", "/_scripts/" + urllib.parse.quote(n, safe=""))
        st, d = self.j("GET", "/_cluster/settings?flat_settings=true")
        if isinstance(d, dict):
            body = {}
            for sect in ("persistent", "transient"):
                if d.get(sect):
                    body[sect] = {k: None for k in d[sect]}
            if body:
                self.j("PUT", "/_cluster/settings", body)
        self.j("DELETE", "/_cluster/voting_config_exclusions?wait_for_removal=false")

    # --- request building
    def build(self, api, args):
        spec = api_spec(api)
        if spec is None:
            raise StepFail("runner: unknown api %s" % api, kind="runner")
        args = dict(args)
        body = args.pop("body", None) if "body" in args else None
        has_body = body is not None
        if (spec.get("body") or {}).get("required") and body is None:
            raise StepFail("param: body required for %s" % api, kind="param", client_side=True)
        paths = spec["url"]["paths"]
        best, bestn = None, -1
        for p in paths:
            parts = list((p.get("parts") or {}).keys())
            if all(k in args for k in parts) and len(parts) > bestn:
                best, bestn = p, len(parts)
        if best is None:
            raise StepFail("param: no path of %s matches params %s" % (api, list(args)), kind="param", client_side=True)
        parts = set((best.get("parts") or {}).keys())
        path = best["path"]
        for k in parts:
            v = args.pop(k)
            if isinstance(v, list):
                v = ",".join(java_str(x) for x in v)
            elif isinstance(v, bool):
                v = "true" if v else "false"
            elif v is None:
                v = ""
            path = path.replace("{%s}" % k, urllib.parse.quote(str(v), safe=",*:"))
        known = set((spec.get("params") or {}).keys()) | COMMON_PARAMS
        q = []
        for k, v in args.items():
            if k not in known:
                raise StepFail("param: unknown parameter [%s] for api %s" % (k, api), kind="param", client_side=True)
            if k == "ignore":
                continue
            if isinstance(v, list):
                v = ",".join(java_str(x) for x in v)
            elif isinstance(v, bool):
                v = "true" if v else "false"
            elif v is None:
                v = ""
            q.append((k, str(v)))
        methods = best["methods"]
        method = methods[0]
        if body is not None and method == "GET" and "POST" in methods and False:
            method = "POST"
        ctype = "application/json"
        if ((spec.get("body") or {}).get("serialize")) == "bulk":
            ctype = "application/x-ndjson"
        data = None
        if body is not None:
            if isinstance(body, str):
                data = body
            elif isinstance(body, list):
                data = "".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in body)
            else:
                data = json.dumps(body)
            if ctype == "application/x-ndjson" and not data.endswith("\n"):
                data += "\n"
        url = path + ("?" + urllib.parse.urlencode(q) if q else "")
        return method, url, data, ctype

    def node_selector_ok(self, sel):
        if "version" in sel and not version_in_range(self.version, sel["version"]):
            return False
        if "attribute" in sel:
            if self.node_attrs is None:
                st, d = self.j("GET", "/_nodes?filter_path=nodes.*.attributes")
                self.node_attrs = [n.get("attributes", {}) for n in (d or {}).get("nodes", {}).values()] if d else []
            for k, v in sel["attribute"].items():
                if not any(str(a.get(k)) == str(v) for a in self.node_attrs):
                    return False
        return True

    def do(self, ctx, spec):
        spec = dict(spec)
        catch = spec.pop("catch", None)
        warnings = spec.pop("warnings", None)
        warnings_re = spec.pop("warnings_regex", None)
        allowed = spec.pop("allowed_warnings", None) or []
        allowed_re = spec.pop("allowed_warnings_regex", None) or []
        headers = spec.pop("headers", None) or {}
        node_sel = spec.pop("node_selector", None)
        if len(spec) > 1:
            for k, v in list(spec.items()):
                sub = {k: v}
                if catch is not None:
                    sub["catch"] = catch
                self.do(ctx, sub)
            return
        if len(spec) != 1:
            raise StepFail("runner: do needs exactly one api, got %s" % list(spec), kind="runner")
        api, args = next(iter(spec.items()))
        args = ctx.sub(args or {})
        headers = ctx.sub(headers)
        warnings = ctx.sub(warnings) if warnings is not None else None
        if node_sel and not self.node_selector_ok(node_sel):
            raise StepFail("no node matches node_selector %s" % node_sel, kind="node_selector")
        try:
            method, url, data, ctype = self.build(api, args)
        except StepFail as e:
            if catch == "param" and e.info.get("client_side"):
                ctx.resp, ctx.raw, ctx.status = None, "", 0
                return
            raise
        if catch == "param":
            raise StepFail("expected client-side param error for %s" % api, kind="catch_not_thrown", api=api)
        h = {}
        if data is not None:
            h["Content-Type"] = ctype
        for k, v in headers.items():
            h[k] = str(v)
        ctx.last_req = {"api": api, "method": method, "url": url, "body": trunc(data, 400) if data else None}
        ignore = args.get("ignore") if isinstance(args, dict) else None
        ignore = [int(x) for x in ignore] if isinstance(ignore, list) else ([int(ignore)] if ignore is not None else [])
        try:
            status, hdrs, raw = self.c.request(method, url, body=data, headers=h, timeout=REQ_TIMEOUT)
        except ServerDead:
            raise
        except Exception as e:
            raise StepFail("request failed (%s: %s)" % (type(e).__name__, e), kind="transport", api=api, req=ctx.last_req)
        text = raw.decode("utf-8", "replace")
        ct = ""
        wh = []
        for k, v in hdrs:
            if k.lower() == "content-type":
                ct = v.lower()
            if k.lower() == "warning":
                wh.append(v)
        parsed = None
        if method == "HEAD":
            parsed = status == 200
        elif text.strip():
            try:
                if "json" in ct or text.lstrip()[:1] in "{[" and "yaml" not in ct:
                    parsed = json.loads(text)
                elif "yaml" in ct:
                    parsed = yaml.load(text, Loader=Loader)
            except Exception:
                parsed = None
        ctx.status, ctx.raw, ctx.headers = status, text, hdrs
        ctx.stash["body"] = text
        is_err = status >= 400 and not (method == "HEAD" and status == 404) and status not in ignore
        # warnings
        got = []
        for w in wh:
            m = re.match(r'^\d+ \S+ "((?:[^"\\]|\\.)*)"', w)
            got.append(m.group(1).replace('\\"', '"').replace("\\\\", "\\") if m else w)
        if catch is None and not is_err:
            ctx.resp = parsed
            self.check_warnings(ctx, got, warnings, warnings_re, allowed, allowed_re)
            return
        if catch is None:
            ctx.resp = parsed
            err = parsed.get("error") if isinstance(parsed, dict) else None
            et = err.get("type") if isinstance(err, dict) else None
            er = err.get("reason") if isinstance(err, dict) else (err if isinstance(err, str) else text[:200])
            raise StepFail("%s %s -> %d %s: %s" % (method, url.split("?")[0], status, et, trunc(er, 250)),
                           kind="unexpected_error", http=status, etype=et, ereason=trunc(er, 300), api=api, req=ctx.last_req, resp=trunc(text, 1500))
        # catch given
        if not is_err and not (method == "HEAD" and status == 404 and catch == "missing"):
            raise StepFail("expected error [%s] but got %d" % (catch, status), kind="catch_not_thrown", http=status, api=api, req=ctx.last_req)
        ctx.resp = parsed
        if isinstance(catch, str) and catch.startswith("/") and catch.endswith("/") and len(catch) > 1:
            if not (rx_search(re.compile(java_regex(catch[1:-1]), re.DOTALL), text) or rx_search(re.compile(java_regex(catch[1:-1]), re.DOTALL), text.replace('\\"', '"'))):
                raise StepFail("error body does not match %s: %s" % (catch, trunc(text, 300)),
                               kind="catch_regex", http=status, expected=catch, actual=trunc(text, 300), api=api, req=ctx.last_req)
        elif catch == "request":
            if status in (400, 401, 403, 404, 408, 409):
                raise StepFail("catch request: got %d (named class)" % status, kind="catch_status", http=status, api=api, req=ctx.last_req)
        elif catch in CATCH_STATUS:
            if status != CATCH_STATUS[catch]:
                raise StepFail("catch %s: expected %d got %d: %s" % (catch, CATCH_STATUS[catch], status, trunc(text, 200)),
                               kind="catch_status", http=status, expected=CATCH_STATUS[catch], api=api, req=ctx.last_req)
        elif catch != "request":
            raise StepFail("runner: unknown catch %s" % catch, kind="runner")

    def check_warnings(self, ctx, got, warnings, warnings_re, allowed, allowed_re):
        left = list(got)
        for w in (warnings or []):
            if w in left:
                left.remove(w)
            else:
                raise StepFail("missing expected warning %r; got %s" % (trunc(w, 150), trunc(got, 300)),
                               kind="warnings", expected=trunc(w), actual=trunc(got), req=ctx.last_req)
        for rx in (warnings_re or []):
            for w in left:
                if re.search(java_regex(rx), w):
                    left.remove(w)
                    break
            else:
                raise StepFail("missing warning matching %s; got %s" % (rx, trunc(got)), kind="warnings", expected=rx, actual=trunc(got), req=ctx.last_req)
        left = [w for w in left if w not in allowed and not any(re.search(java_regex(r), w) for r in allowed_re)]
        if left:
            raise StepFail("unexpected warning(s): %s" % trunc(left, 300), kind="warnings", actual=trunc(left), req=ctx.last_req)

    def check_skip(self, spec):
        feats = spec.get("features")
        if feats is not None:
            if isinstance(feats, str):
                feats = [x.strip() for x in feats.split(",")]
            bad = [f for f in feats if f not in SUPPORTED_FEATURES]
            if bad:
                raise SkipTest("feature not supported: " + ",".join(bad))
        if "version" in spec and spec["version"] is not None:
            if version_in_range(self.version, spec["version"]):
                raise SkipTest("version %s: %s" % (spec["version"], str(spec.get("reason", "")).strip()[:100]))
        if "os" in spec:
            raise SkipTest("os skip: %s" % spec["os"])

    def run_steps(self, ctx, steps, t0):
        for idx, step in enumerate(steps):
            if time.time() - t0 > TEST_TIMEOUT:
                raise StepFail("test timeout (%ds)" % TEST_TIMEOUT, kind="test_timeout")
            if not isinstance(step, dict) or len(step) != 1:
                raise StepFail("runner: odd step %s" % trunc(step, 100), kind="runner")
            op, arg = next(iter(step.items()))
            try:
                if op == "skip":
                    self.check_skip(arg)
                elif op == "do":
                    self.do(ctx, arg)
                elif op == "match":
                    for p, e in arg.items():
                        check_match(ctx, p, e)
                elif op in ("is_true", "is_false"):
                    check_unary(ctx, op, arg, None)
                elif op == "length":
                    for p, n in arg.items():
                        check_length(ctx, p, n)
                elif op in ("gt", "gte", "lt", "lte"):
                    for p, n in arg.items():
                        check_cmp(ctx, op, p, n)
                elif op == "set":
                    for p, name in arg.items():
                        v = ctx.get(p)
                        if v is MISSING:
                            raise StepFail("set: path %s missing" % p, kind="set", path=p)
                        ctx.stash[name] = v
                elif op == "transform_and_set":
                    for name, spec in arg.items():
                        m = re.match(r"#base64EncodeCredentials\(([^,]+),([^)]+)\)", spec)
                        if m:
                            u, pw = ctx.get(m.group(1).strip()), ctx.get(m.group(2).strip())
                            ctx.stash[name] = base64.b64encode(("%s:%s" % (u, pw)).encode()).decode()
                        else:
                            ctx.stash[name] = ctx.get(spec)
                elif op == "contains":
                    for p, e in arg.items():
                        v = ctx.get(p)
                        e = ctx.sub(e)
                        if not isinstance(v, list) or not any(subset(x, e) for x in v):
                            raise StepFail("contains %s: %s not in %s" % (p, trunc(e, 100), trunc(v, 200)),
                                           kind="contains", path=p, expected=trunc(e), actual=trunc(v))
                else:
                    raise StepFail("runner: unsupported operation %s" % op, kind="runner")
            except StepFail as e:
                e.info.setdefault("step", idx)
                e.info.setdefault("op", op)
                if "req" not in e.info and ctx.last_req:
                    e.info["req"] = ctx.last_req
                raise

    def run_test(self, doc_setup, doc_teardown, name, steps):
        ctx = Ctx(self)
        t0 = time.time()
        res = {"status": "pass"}
        try:
            try:
                # a skip in setup or the test itself skips the test: check early
                for s in (doc_setup or []) + steps:
                    if isinstance(s, dict) and "skip" in s:
                        self.check_skip(s["skip"])
                self.run_steps(ctx, doc_setup or [], t0)
                self.run_steps(ctx, steps, t0)
            finally:
                try:
                    if doc_teardown:
                        self.run_steps(ctx, doc_teardown, time.time())
                except (StepFail, SkipTest):
                    pass
        except SkipTest as e:
            res = {"status": "skip", "reason": str(e)}
        except StepFail as e:
            res = {"status": "fail", "msg": str(e)[:600]}
            res.update({k: v for k, v in e.info.items() if k != "client_side"})
        except ServerDead:
            raise
        except Exception as e:
            res = {"status": "fail", "msg": "runner exception %s: %s" % (type(e).__name__, e), "kind": "runner"}
        res["secs"] = round(time.time() - t0, 2)
        return res


def discover(args):
    out = []  # (suite, relpath, abspath)
    if args.suite in ("core", "all"):
        for p in sorted(glob.glob(CORE_TEST + "/**/*.yml", recursive=True)):
            out.append(("core", os.path.relpath(p, CORE_TEST), p))
    if args.suite in ("modules", "all"):
        for mdir in sorted(glob.glob(MODULES + "/*/")):
            mod = os.path.basename(mdir.rstrip("/"))
            base = os.path.join(mdir, "src/yamlRestTest/resources/rest-api-spec/test")
            for p in sorted(glob.glob(base + "/**/*.yml", recursive=True)):
                out.append((mod, os.path.relpath(p, base), p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--spec-dir", default=DEFAULT_SPEC_DIR, help="path to unpacked OpenSearch 3.10.1 specs")
    ap.add_argument("--suite", default="all", help="core | modules | all")
    ap.add_argument("-k", "--filter", default=None, help="regex on 'suite:relpath::test name'")
    ap.add_argument("--known-failures", default=None, help="JSON map of known failing test id -> reason")
    ap.add_argument("--check-stale", action="store_true", help="exit 1 if any known failure passes")
    ap.add_argument("--out", default=None, help="results json")
    ap.add_argument("-v", "--verbose", action="store_true", help="print failure messages")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-wipe", action="store_true")
    ap.add_argument("--restart-cmd", default=None, help="shell command that restarts the server when it died")
    ap.add_argument("--yes-wipe-everything", action="store_true", help="required: confirms the target is a throwaway server")
    args = ap.parse_args()
    global CORE_API, CORE_TEST, MODULES
    CORE_API = os.path.join(args.spec_dir, "rest-api-spec/src/main/resources/rest-api-spec/api")
    CORE_TEST = os.path.join(args.spec_dir, "rest-api-spec/src/main/resources/rest-api-spec/test")
    MODULES = os.path.join(args.spec_dir, "modules")
    known_failures = {}
    if args.known_failures:
        with open(args.known_failures, encoding="utf-8") as f:
            known_failures = json.load(f)
    files = discover(args)
    flt = re.compile(args.filter) if args.filter else None
    if not args.list:
        parsed = urllib.parse.urlparse(args.url)
        if parsed.scheme not in ("http", "https") or (parsed.hostname or "").lower() not in ALLOWED_HOSTS:
            print(
                "refusing: target host must be 127.0.0.1 or localhost, got %r" % (parsed.hostname or args.url),
                file=sys.stderr,
            )
            sys.exit(2)
        if not args.yes_wipe_everything:
            print("refusing: this runner deletes ALL data on the target; pass --yes-wipe-everything", file=sys.stderr)
            sys.exit(2)
    runner = None if args.list else Runner(args.url, args)
    if runner:
        runner.snapshot_state()
        if not args.no_wipe:
            runner.wipe()
    results, t_start = [], time.time()
    counts = {"run": 0, "pass": 0, "fail": 0, "skip": 0}
    for suite, rel, path in files:
        try:
            docs = load_yaml_docs(path)
        except Exception as e:
            tid = "%s:%s::<file>" % (suite, rel)
            results.append({"id": tid, "suite": suite, "file": rel, "name": "<file>", "status": "fail", "kind": "runner", "msg": "yaml parse: %s" % str(e)[:200]})
            counts["run"] += 1; counts["fail"] += 1
            print("FAIL %s (yaml parse)" % tid)
            continue
        setup = teardown = None
        tests = []
        for d in docs:
            if "setup" in d:
                setup = d["setup"]
            elif "teardown" in d:
                teardown = d["teardown"]
            else:
                for n, steps in d.items():
                    tests.append((n, steps or []))
        for n, steps in tests:
            tid = "%s:%s::%s" % (suite, rel, n)
            if flt and not flt.search(tid):
                continue
            if args.list:
                print(tid)
                continue
            for attempt in (0, 1):
                try:
                    res = runner.run_test(setup, teardown, n, steps)
                    break
                except ServerDead:
                    if attempt == 0 and runner.restart_cmd:
                        print("server died, restarting ...", flush=True)
                        subprocess.call(runner.restart_cmd, shell=True)
                        for _ in range(60):
                            time.sleep(1)
                            try:
                                runner.c.request("GET", "/", timeout=5)
                                break
                            except Exception:
                                pass
                        runner.snapshot_state()
                        res = {"status": "fail", "kind": "crash", "msg": "server connection refused during test (crash?)", "secs": 0}
                        break
                    res = {"status": "fail", "kind": "crash", "msg": "server unreachable", "secs": 0}
                    break
            tw = time.time()
            try:
                if not args.no_wipe:
                    runner.wipe()
            except ServerDead:
                if runner.restart_cmd:
                    subprocess.call(runner.restart_cmd, shell=True)
                    time.sleep(5)
            res["wipe_secs"] = round(time.time() - tw, 2)
            res.update({"id": tid, "suite": suite, "file": rel, "name": n})
            results.append(res)
            counts[res["status"]] += 1
            if res["status"] != "skip":
                counts["run"] += 1
            tag = res["status"].upper()
            line = "%s %s (%.1fs, wipe %.1fs)" % (tag, tid, res["secs"], res["wipe_secs"])
            if res["status"] == "fail" and args.verbose:
                line += "\n      " + res.get("msg", "")[:300]
            elif res["status"] == "skip" and args.verbose:
                line += " [%s]" % res.get("reason", "")
            print(line, flush=True)
    if args.list:
        return
    by_suite = {}
    for r in results:
        s = by_suite.setdefault(r["suite"], {"run": 0, "pass": 0, "fail": 0, "skip": 0})
        s[r["status"]] += 1
        if r["status"] != "skip":
            s["run"] += 1
    skips = {}
    for r in results:
        if r["status"] == "skip":
            k = re.sub(r"\d+\.\d+\.\d+", "X", r.get("reason", "")).split(":")[0] if r.get("reason", "").startswith("feature") else (
                "version-range skip" if r.get("reason", "").startswith("version") else r.get("reason", "")[:60])
            skips[k] = skips.get(k, 0) + 1
    print("\nSUMMARY %s (server %s): run=%d pass=%d fail=%d skip=%d  [%.0fs]" % (
        args.url, ".".join(map(str, runner.version)), counts["run"], counts["pass"], counts["fail"], counts["skip"], time.time() - t_start))
    for s, c in by_suite.items():
        print("  %-22s run=%-4d pass=%-4d fail=%-4d skip=%d" % (s, c["run"], c["pass"], c["fail"], c["skip"]))
    print("  skip reasons:", json.dumps(skips))
    if runner.wipe_errors:
        print("  wipe errors:", json.dumps(runner.wipe_errors)[:500])
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"url": args.url, "version": ".".join(map(str, runner.version)), "summary": counts, "by_suite": by_suite,
                       "skip_reasons": skips, "wipe_errors": runner.wipe_errors, "tests": results}, f, indent=1, default=str)
    if args.known_failures:
        unexpected = [r for r in results if r["status"] == "fail" and r["id"] not in known_failures]
        stale = [r for r in results if r["status"] == "pass" and r["id"] in known_failures]
        if unexpected:
            print("\nUNEXPECTED FAILURES (%d):" % len(unexpected), file=sys.stderr)
            for r in unexpected:
                print("  %s: %s" % (r["id"], r.get("msg", "")[:200]), file=sys.stderr)
        if stale and (args.check_stale or not args.filter):
            print("\nSTALE KNOWN FAILURES (now passing, remove from %s) (%d):" % (args.known_failures, len(stale)), file=sys.stderr)
            for r in stale:
                print("  %s" % r["id"], file=sys.stderr)
        if unexpected or (stale and (args.check_stale or not args.filter)):
            sys.exit(1)


if __name__ == "__main__":
    main()
