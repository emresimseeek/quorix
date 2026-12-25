"""Compare ingest processors and edge cases through /_ingest/pipeline/_simulate."""

from __future__ import annotations

import json
from typing import Any

from common import Pair, SuiteResult, http_call, run_standalone

SAMPLE_DOC: dict[str, Any] = {
    "s": " Hello World ",
    "u": "ABC",
    "l": "abc",
    "n": 5,
    "f": 1.5,
    "b": True,
    "nul": None,
    "a": ["b", "a", "c", "a"],
    "na": [3, 1, 2],
    "o": {"x": 1, "y": {"z": "q"}},
    "dot.ted": 7,
    "num": "42",
    "hex": "0x1F",
    "json": '{"k": [1, 2]}',
    "kv": "a=1 b=2 c=x=y",
    "csv": 'a;b;"c;d"',
    "date": "2024-02-03T04:05:06Z",
    "unix": 1700000000,
    "html": "<b>bold</b> text",
    "url": "a%20b+c",
    "bytes": "1.5kb",
    "ip": "10.1.2.3",
    "log": "55.3.244.1 GET /index.html 15824 0.043",
    "objs": [{"v": 1}, {"v": 2}],
    "ua": "Mozilla/5.0",
}


def simulate_summary(base_url: str, body: dict[str, Any]) -> tuple[int, Any]:
    status, resp = http_call(base_url, "POST", "/_ingest/pipeline/_simulate", body, timeout=20.0)
    try:
        doc = resp["docs"][0]
        if "doc" in doc:
            return status, doc.get("doc", {}).get("_source")
        err = doc["error"]
        return status, f"{err['type']}: {err['reason']}"
    except Exception:
        return status, json.dumps(resp)[:200]


def run(quorix_url: str, opensearch_url: str, only: str | None = None) -> SuiteResult:
    pair = Pair(quorix_url, opensearch_url, name="ingest", only=only)

    def sim(case: str, proc: Any, doc: dict[str, Any] | None = None, query: str = "") -> None:
        procs = proc if isinstance(proc, list) else [proc]
        pair(
            case,
            "POST",
            "/_ingest/pipeline/_simulate" + query,
            {"pipeline": {"processors": procs}, "docs": [{"_index": "i", "_id": "1", "_source": SAMPLE_DOC if doc is None else doc}]},
            drop=("timestamp",),
        )

    def proc_variants(kind: str, *variants: dict[str, Any]) -> None:
        for variant in variants:
            sim(f"{kind} {json.dumps(variant)}", {kind: variant})

    proc_variants(
        "append",
        {"field": "a", "value": "z"},
        {"field": "a", "value": ["z", "a"]},
        {"field": "a", "value": "a", "allow_duplicates": False},
        {"field": "new", "value": "{{u}}"},
        {"field": "n", "value": 6},
        {"field": "u"},
        {"field": "o.y.w", "value": 1},
    )
    proc_variants(
        "bytes",
        {"field": "bytes"},
        {"field": "u"},
        {"field": "nope"},
        {"field": "nope", "ignore_missing": True},
        {"field": "bytes", "target_field": "t"},
        {"field": "n"},
    )
    proc_variants(
        "convert",
        *[{"field": "num", "type": t} for t in ("integer", "long", "float", "double", "string", "boolean", "ip", "auto", "foo")],
        {"field": "hex", "type": "integer"},
        {"field": "a", "type": "integer"},
        {"field": "na", "type": "string"},
        {"field": "ip", "type": "ip"},
        {"field": "u", "type": "auto"},
        {"field": "nul", "type": "integer"},
        {"field": "f", "type": "integer"},
        {"field": "b", "type": "string"},
        {"field": "nope", "type": "string"},
        {"field": "num"},
        {"field": "num", "type": "integer", "target_field": "x.y"},
    )
    proc_variants(
        "copy",
        {"source_field": "u", "target_field": "v"},
        {"source_field": "u", "target_field": "l"},
        {"source_field": "u", "target_field": "l", "override_target": True},
        {"source_field": "u", "target_field": "v", "remove_source": True},
        {"source_field": "nope", "target_field": "v"},
        {"source_field": "nope", "target_field": "v", "ignore_missing": True},
    )
    proc_variants(
        "csv",
        {"field": "csv", "target_fields": ["x", "y", "z"], "separator": ";"},
        {"field": "csv", "target_fields": ["x"], "separator": ";"},
        {"field": "csv", "target_fields": ["x", "y", "z", "w"], "separator": ";", "empty_value": "E"},
        {"field": "s", "target_fields": ["x"], "trim": True},
        {"field": "csv", "target_fields": ["x"], "separator": ";;"},
        {"field": "csv"},
    )
    proc_variants(
        "date",
        {"field": "date", "formats": ["ISO8601"]},
        {"field": "unix", "formats": ["UNIX"]},
        {"field": "unix", "formats": ["UNIX_MS"]},
        {"field": "date", "formats": ["yyyy-MM-dd'T'HH:mm:ssX"], "timezone": "Europe/Istanbul"},
        {"field": "date", "formats": ["ISO8601"], "target_field": "d", "output_format": "yyyy/MM/dd"},
        {"field": "u", "formats": ["ISO8601"]},
        {"field": "date"},
        {"field": "date", "formats": ["dd/MM"]},
        {"field": "nope", "formats": ["ISO8601"]},
    )
    proc_variants(
        "date_index_name",
        {"field": "date", "date_rounding": "M", "index_name_prefix": "p-"},
        {"field": "date", "date_rounding": "d", "date_formats": ["ISO8601"], "index_name_format": "yyyy.MM.dd"},
        {"field": "date", "date_rounding": "q"},
        {"field": "u", "date_rounding": "d"},
        {"field": "date"},
    )
    proc_variants(
        "dissect",
        {"field": "log", "pattern": "%{ip} %{verb} %{path} %{size} %{dur}"},
        {"field": "log", "pattern": "%{ip} %{} %{?skip} %{+ip} %{dur}", "append_separator": "-"},
        {"field": "log", "pattern": "%{ip},%{x}"},
        {"field": "log", "pattern": "abc"},
        {"field": "kv", "pattern": "%{*k}=%{&k} %{r}"},
        {"field": "nope", "pattern": "%{a}"},
    )
    proc_variants(
        "dot_expander",
        {"field": "dot.ted"},
        {"field": "u"},
        {"field": "a.b"},
        {"field": "ted", "path": "dot"},
        {"field": "dot.ted", "override": True},
        {"field": "*"},
    )
    proc_variants("drop", {}, {"if": "ctx.n == 6"})
    proc_variants(
        "fail",
        {"message": "no {{u}}"},
        {},
        {"message": "x", "ignore_failure": True},
        {
            "message": "x",
            "on_failure": [
                {
                    "set": {
                        "field": "err",
                        "value": "{{_ingest.on_failure_message}} {{_ingest.on_failure_processor_type}} {{_ingest.on_failure_processor_tag}}",
                    }
                }
            ],
            "tag": "tt",
        },
    )
    proc_variants(
        "foreach",
        {"field": "a", "processor": {"uppercase": {"field": "_ingest._value"}}},
        {"field": "objs", "processor": {"set": {"field": "_ingest._value.w", "value": 1}}},
        {"field": "o", "processor": {"uppercase": {"field": "_ingest._value"}}},
        {"field": "nope", "processor": {"trim": {"field": "_ingest._value"}}},
        {"field": "nope", "ignore_missing": True, "processor": {"trim": {"field": "_ingest._value"}}},
        {"field": "na", "processor": {"uppercase": {"field": "_ingest._value"}}},
        {"field": "a"},
    )
    proc_variants(
        "grok",
        {"field": "log", "patterns": ["%{IP:client} %{WORD:method} %{URIPATHPARAM:req} %{NUMBER:bytes:int} %{NUMBER:dur:float}"]},
        {"field": "log", "patterns": ["%{FOO:x} .*"], "pattern_definitions": {"FOO": "\\d+"}},
        {"field": "log", "patterns": ["nope", "%{IP:ip}"], "trace_match": True},
        {"field": "log", "patterns": ["nope"]},
        {"field": "log", "patterns": ["%{NOPE:x}"]},
        {"field": "log", "patterns": []},
        {"field": "log", "patterns": ["%{IP:o.ip}"]},
        {"field": "log", "patterns": ["(?<cap>\\d+)"]},
        {"field": "nope", "patterns": ["a"]},
        {"field": "n", "patterns": ["a"]},
    )
    proc_variants(
        "gsub",
        {"field": "s", "pattern": "[aeiou]", "replacement": "-"},
        {"field": "s", "pattern": "(l+)", "replacement": "<$1>"},
        {"field": "a", "pattern": "a", "replacement": "x"},
        {"field": "n", "pattern": "a", "replacement": "x"},
        {"field": "s", "pattern": "(", "replacement": ""},
        {"field": "s", "pattern": "a"},
        {"field": "s", "pattern": "l", "replacement": "$2"},
    )
    proc_variants("html_strip", {"field": "html"}, {"field": "n"})
    proc_variants(
        "join",
        {"field": "a", "separator": "-"},
        {"field": "na", "separator": ","},
        {"field": "u", "separator": ","},
        {"field": "a"},
        {"field": "nul", "separator": ","},
    )
    proc_variants(
        "json",
        {"field": "json"},
        {"field": "json", "target_field": "j"},
        {"field": "json", "add_to_root": True},
        {"field": "json", "add_to_root": True, "target_field": "x"},
        {"field": "u"},
        {"field": "n"},
        {"field": "num"},
        {"field": "nope"},
    )
    proc_variants(
        "kv",
        {"field": "kv", "field_split": " ", "value_split": "="},
        {"field": "kv", "field_split": " ", "value_split": "=", "prefix": "p_", "target_field": "t", "include_keys": ["a", "b"], "exclude_keys": ["b"]},
        {"field": "kv", "field_split": " ", "value_split": "=", "trim_key": "a", "trim_value": "1", "strip_brackets": True},
        {"field": "u", "field_split": " ", "value_split": "="},
        {"field": "kv", "field_split": " "},
        {"field": "n", "field_split": " ", "value_split": "="},
    )
    proc_variants(
        "lowercase",
        {"field": "u"},
        {"field": "a"},
        {"field": "n"},
        {"field": "nul"},
        {"field": "nul", "ignore_missing": True},
        {"field": "nope"},
        {"field": "u", "target_field": "k.m"},
        {"field": "u", "foo": 1},
        {},
        {"field": 5},
    )
    proc_variants("uppercase", {"field": "l"}, {"field": "a", "target_field": "t"})
    proc_variants("trim", {"field": "s"}, {"field": "n"})
    proc_variants(
        "remove",
        {"field": "u"},
        {"field": ["u", "l"]},
        {"field": "nope"},
        {"field": "nope", "ignore_missing": True},
        {"field": "o.y.z"},
        {"exclude_field": ["u", "l"]},
        {"field": "u", "exclude_field": "l"},
        {},
        {"field": "_id"},
        {"field": "_index"},
        {"exclude_field_pattern": ["a*"]},
        {"field_pattern": ["n*", "o"]},
        {"field": "a.1"},
    )
    proc_variants(
        "rename",
        {"field": "u", "target_field": "v"},
        {"field": "u", "target_field": "l"},
        {"field": "u", "target_field": "l", "override_target": True},
        {"field": "nope", "target_field": "v"},
        {"field": "o.y.z", "target_field": "top"},
        {"field": "u"},
    )
    proc_variants("remove_by_pattern", {"field_pattern": "n*"}, {"field_pattern": ["n*", "o*"]}, {"exclude_field_pattern": ["u"]}, {})
    proc_variants(
        "script",
        {"source": "ctx.n = ctx.n + 1; ctx.x = ctx.a.size()"},
        {"source": "ctx._index = 'z'; ctx.tags = new ArrayList(); ctx.tags.add(params.p)", "params": {"p": 1}},
        {"source": "ctx.o.nope.x = 1"},
        {"source": "foo("},
        {},
    )
    proc_variants(
        "set",
        {"field": "z", "value": "{{u}}-{{n}}"},
        {"field": "u", "value": 1, "override": False},
        {"field": "nul", "value": 1, "override": False},
        {"field": "z", "value": "{{nope}}", "ignore_empty_value": True},
        {"field": "z", "value": {"a": ["{{u}}"]}},
        {"field": "_index", "value": "other"},
        {"field": "_id", "value": "9"},
        {"field": "_routing", "value": "r"},
        {"field": "o.x.y", "value": 1},
        {"field": "a.0", "value": "first"},
        {"field": "a.9", "value": "first"},
        {"field": "z"},
        {"field": "z", "value": "{{{html}}} {{html}}"},
        {"field": "z", "value": "{{_ingest.timestamp}}", "if": "false"},
        {"field": "z{{n}}", "value": 1},
        {"field": "z", "copy_from": "a"},
    )
    proc_variants("sort", {"field": "a"}, {"field": "na", "order": "desc"}, {"field": "na", "order": "foo"}, {"field": "u"}, {"field": "na", "target_field": "t"})
    proc_variants(
        "split",
        {"field": "log", "separator": "\\s+"},
        {"field": "csv", "separator": ";", "preserve_trailing": True, "target_field": "t"},
        {"field": "n", "separator": "a"},
        {"field": "u"},
    )
    proc_variants("urldecode", {"field": "url"}, {"field": "n"}, {"field": "bytes", "target_field": "t"})
    proc_variants(
        "fingerprint",
        {"fields": ["u", "n"]},
        {"fields": ["o"], "hash_method": "SHA-256@2.16.0"},
        {"exclude_fields": ["a"], "target_field": "fp"},
        {"fields": ["nope"]},
        {"fields": ["u"], "hash_method": "foo"},
        {"fields": ["u"], "hash_method": "MD5@2.16.0"},
        {},
    )
    proc_variants(
        "community_id",
        {"source_ip_field": "ip", "destination_ip_field": "ip", "source_port_field": "n", "destination_port_field": "n", "protocol_field": "u"},
        {"source_ip_field": "ip", "destination_ip_field": "ip", "iana_protocol_number_field": "n"},
    )
    proc_variants("user_agent", {"field": "ua"}, {"field": "nope", "ignore_missing": True})
    proc_variants("pipeline", {"name": "nope"}, {"name": "nope", "ignore_missing_pipeline": True})
    proc_variants("foo", {})

    sim("if true", {"set": {"field": "z", "value": 1, "if": "ctx.n == 5", "tag": "t1", "description": "d"}})
    sim("if error", {"set": {"field": "z", "value": 1, "if": "ctx.nope.x == 5"}})
    sim(
        "verbose",
        [
            {"set": {"field": "z", "value": 1, "tag": "t1", "description": "d"}},
            {"drop": {"if": "ctx.n == 6"}},
            {"rename": {"field": "nope", "target_field": "k", "ignore_failure": True}},
            {"rename": {"field": "nope", "target_field": "k", "on_failure": [{"set": {"field": "e", "value": 1}}]}},
        ],
        query="?verbose=true",
    )
    sim("verbose drop", [{"drop": {}}, {"set": {"field": "z", "value": 1}}], query="?verbose=true")
    sim("two in one", {"set": {"field": "z", "value": 1}, "trim": {"field": "s"}})
    sim("empty", {})
    sim("none", [])

    simulate_requests = {
        "no docs": {"pipeline": {"processors": []}},
        "empty docs": {"pipeline": {"processors": []}, "docs": []},
        "no pipeline": {"docs": []},
        "no processors": {"pipeline": {}, "docs": [{"_source": {}}]},
        "no source": {"pipeline": {"processors": []}, "docs": [{"_id": "1"}]},
        "unknown key": {"pipeline": {"processors": [], "foo": 1}, "docs": [{"_source": {}}]},
        "doc metadata": {
            "pipeline": {"processors": [{"set": {"field": "v", "value": "{{_routing}}{{_version}}"}}]},
            "docs": [{"_source": {}, "_routing": "r", "_version": 3, "_version_type": "external", "_if_seq_no": 1, "_if_primary_term": 1}],
        },
        "on_failure": {
            "pipeline": {
                "processors": [{"fail": {"message": "m"}}],
                "on_failure": [{"set": {"field": "e", "value": "{{_ingest.on_failure_message}}"}}],
            },
            "docs": [{"_source": {}}],
        },
    }
    for name, body in simulate_requests.items():
        pair(f"simulate {name}", "POST", "/_ingest/pipeline/_simulate", body, drop=("timestamp",))

    pair("grok patterns", "GET", "/_ingest/processor/grok")
    pair("grok patterns sorted", "GET", "/_ingest/processor/grok?s=true")

    # Edge cases covering replacement escaping, kv collisions, list inputs, split, and join.
    edge_cases: list[tuple[dict[str, Any], dict[str, Any]]] = [
        ({"gsub": {"field": "a", "pattern": p, "replacement": r}}, {"a": s})
        for p, r, s in [
            ("(b)", "$12", "abc"),
            ("(b)", "$1a", "abc"),
            ("(b)", "$1_x", "abc"),
            ("b", "$1", "xyz"),
            ("b", "$1", "abc"),
            ("(b)", "\\$1", "abc"),
            ("(b)", "a\\\\b", "abc"),
            ("(b)", "$", "abc"),
            ("(b)", "$x", "abc"),
            ("(?<n>b)", "${n}!", "abc"),
            ("(b)", "${n}", "abc"),
            ("(b)", "$0$0", "abc"),
            ("b", "\\", "abc"),
        ]
    ]
    edge_cases += [
        ({"kv": {"field": "a", "field_split": " ", "value_split": "=", **extra}}, doc)
        for extra, doc in [
            ({}, {"a": "x=1 y"}),
            ({}, {"a": "x=1 x=2"}),
            ({"target_field": "t"}, {"a": "x=1", "t": {"z": 1}}),
            ({"target_field": "t"}, {"a": "x=1", "t": {"x": 9}}),
            ({}, {"a": "x=1 x=2 x=3"}),
            ({}, {"a": "x=1=2"}),
            ({}, {"a": "x="}),
            ({}, {"a": "=1"}),
            ({}, {"a": "x.y=1"}),
            ({}, {"a": "x=1", "x": {"q": 1}}),
            ({"include_keys": ["x"]}, {"a": "x=1 y"}),
            ({"exclude_keys": ["x"]}, {"a": "x=1 y=2"}),
            ({"prefix": "p_"}, {"a": "x=1", "p_x": 5}),
            ({"trim_key": "_", "trim_value": "_"}, {"a": "_x_=_1_"}),
            ({"strip_brackets": True}, {"a": "x=(1) y='2' z=<3> w=[4]"}),
            ({}, {"a": ""}),
            ({}, {"a": 5}),
        ]
    ]
    edge_cases += [
        ({kind: {"field": "a"}}, {"a": val})
        for kind in ("lowercase", "trim", "uppercase", "html_strip", "urldecode", "bytes")
        for val in ([], ["A ", " b"], ["A", None], None, [["A"]], ["1kb"])
    ]
    edge_cases += [
        ({"split": {"field": "a", "separator": sep, **extra}}, {"a": val})
        for sep, extra, val in [
            (",", {}, "a,b,,"),
            (",", {"preserve_trailing": True}, "a,b,,"),
            ("", {}, "abc"),
            (",", {}, ""),
            ("(,)", {}, "a,b"),
            (",", {}, ",a"),
        ]
    ]
    edge_cases += [
        ({"join": {"field": "a", "separator": "$1-"}}, {"a": val})
        for val in ([1, "b", True], [None, 1], [], "x", [{"a": 1}], [1.0])
    ]

    result = pair.result
    for proc, doc in edge_cases:
        case = f"edge {json.dumps(proc)} {json.dumps(doc)}"
        if only and only not in case:
            continue
        body = {"pipeline": {"processors": [proc]}, "docs": [{"_source": doc}]}
        q_res = simulate_summary(pair.quorix_url, body)
        o_res = simulate_summary(pair.opensearch_url, body)
        result.total += 1
        if q_res != o_res:
            result.add_diff(case, f"Q {json.dumps(q_res)[:160]} | O {json.dumps(o_res)[:160]}")
    return result


if __name__ == "__main__":
    run_standalone("ingest", run)
