"""Compare whether common query parameters are accepted or rejected across common REST routes.

Pass --openapi <file> to extend the built-in parameter list from an OpenSearch OpenAPI YAML file.
"""

from __future__ import annotations

import argparse
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from common import SuiteResult, http_call

INDEX = "tmp_trial_pr"

DEFAULT_PARAMS = (
    "_source _source_excludes _source_includes actions active_only allow_no_indices "
    "allow_partial_search_results analyze_wildcard analyzer batch_size batched_reduce_size "
    "bytes cancel_after_time_interval cause ccs_minimize_roundtrips cluster_manager_timeout "
    "conflicts copy_settings create default_operator detailed df docvalue_fields dry_run "
    "error_trace expand_wildcards explain fielddata fields filter_path flat_settings flush "
    "force format from full_id group_by h help human id ids if_primary_term if_seq_no "
    "ignore_throttled ignore_unavailable include_defaults include_type_name index_name "
    "keep_alive lenient level list_executed_pipelines local master_node master_timeout "
    "max_concurrent_shard_requests max_docs max_num_segments metric name nodes "
    "only_expunge_deletes op_type order parent_task_id phase_took pipeline "
    "pre_filter_shard_size prefer_nodes pretty primary_only q query refresh request "
    "requests_per_second require_alias rest_total_hits_as_int retry_failed routing s "
    "scroll scroll_id scroll_size search_pipeline search_timeout search_type segments "
    "seq_no_primary_term shards size slices sort stats stored_fields suggest_field "
    "suggest_mode suggest_size suggest_text task_execution_timeout terminate_after time "
    "timeout track_scores track_total_hits typed_keys v verbose verify version version_type "
    "wait_for_active_shards wait_for_completion wait_for_events wait_for_no_initializing_shards "
    "wait_for_no_relocating_shards wait_for_nodes wait_for_status wait_if_ongoing "
    "write_index_only"
).split()

PARAM_VALUES = {
    "timeout": "1m",
    "scroll": "1m",
    "keep_alive": "1m",
    "op_type": "index",
    "level": "indices",
    "size": "1",
    "from": "0",
    "h": "index",
    "s": "index",
    "bytes": "b",
    "time": "s",
    "format": "json",
    "wait_for_status": "yellow",
    "source_content_type": "application/json",
    "source": "{}",
}

SKIP_PARAMS = {"wait_for_completion", "wait_for_events", "wait_for_nodes"}


def build_routes(index: str) -> list[tuple[str, str, Any]]:
    base_routes: list[tuple[str, str, Any]] = [
        ("GET", "/", None),
        ("GET", f"/{index}/_search", None),
        ("POST", "/_msearch", f'{{"index":"{index}"}}\n{{"size":0}}\n'),
        ("POST", f"/{index}/_msearch/template", '{}\n{"source":{"size":0}}\n'),
        ("GET", f"/{index}/_search/template", {"source": {"size": 0}}),
        ("GET", f"/{index}/_count", None),
        ("GET", f"/{index}/_doc/1", None),
        ("GET", f"/{index}/_source/1", None),
        ("GET", f"/{index}/_explain/1", {"query": {"match_all": {}}}),
        ("GET", f"/{index}/_termvectors/1", None),
        ("POST", "/_mtermvectors", {"docs": [{"_index": index, "_id": "1"}]}),
        ("POST", f"/{index}/_mget", {"ids": ["1"]}),
        ("POST", f"/{index}/_validate/query", None),
        ("GET", f"/{index}/_field_caps?fields=a", None),
        ("GET", f"/{index}/_rank_eval", {"requests": [{"id": "a", "request": {}, "ratings": []}], "metric": {"precision": {}}}),
        ("GET", f"/{index}/_search_shards", None),
        ("PUT", f"/{index}/_doc/2", {"a": 1}),
        ("POST", f"/{index}/_doc", {"a": 1}),
        ("PUT", f"/{index}/_create/1", {"a": 1}),
        ("POST", f"/{index}/_update/1", {"doc": {"a": 1}}),
        ("DELETE", f"/{index}/_doc/zz", None),
        ("POST", f"/{index}/_bulk", '{"index":{"_id":"3"}}\n{"a":1}\n'),
        ("POST", f"/{index}/_update_by_query", None),
        ("POST", f"/{index}/_delete_by_query", {"query": {"term": {"a": 99}}}),
        ("POST", "/_reindex", {"source": {"index": index}, "dest": {"index": index + "_x", "op_type": "create"}, "conflicts": "proceed"}),
        ("PUT", f"/{index}/_mapping", {"properties": {"z": {"type": "long"}}}),
        ("GET", f"/{index}/_mapping", None),
        ("GET", f"/{index}/_mapping/field/a", None),
        ("PUT", f"/{index}/_settings", {"index.max_result_window": 10000}),
        ("GET", f"/{index}/_settings", None),
        ("GET", f"/{index}", None),
        ("HEAD", f"/{index}", None),
        ("PUT", f"/{index}", None),
        ("GET", "/_alias", None),
        ("PUT", f"/{index}/_alias/{index}_al", None),
        ("POST", "/_aliases", {"actions": [{"add": {"index": index, "alias": index + "_al2"}}]}),
        ("GET", f"/{index}/_stats", None),
        ("GET", f"/{index}/_segments", None),
        ("GET", f"/{index}/_recovery", None),
        ("GET", f"/{index}/_shard_stores", None),
        ("POST", f"/{index}/_refresh", None),
        ("POST", f"/{index}/_flush", None),
        ("POST", f"/{index}/_forcemerge", None),
        ("POST", f"/{index}/_cache/clear", None),
        ("POST", f"/{index}/_open", None),
        ("POST", f"/{index}/_analyze", {"text": "a"}),
        ("GET", "/_resolve/index/x", None),
        ("GET", "/_index_template", None),
        ("PUT", f"/_index_template/{index}", {"index_patterns": ["zzq*"]}),
        ("PUT", f"/_component_template/{index}", {"template": {}}),
        ("PUT", f"/_template/{index}", {"index_patterns": ["zzr*"]}),
        ("GET", "/_template", None),
        ("GET", "/_component_template", None),
        ("GET", "/_cluster/health", None),
        ("GET", "/_cluster/state", None),
        ("GET", "/_cluster/stats", None),
        ("GET", "/_cluster/settings", None),
        ("PUT", "/_cluster/settings", {"transient": {}}),
        ("GET", "/_cluster/pending_tasks", None),
        ("POST", "/_cluster/reroute", None),
        ("GET", "/_nodes", None),
        ("GET", "/_nodes/stats", None),
        ("GET", "/_tasks", None),
        ("GET", "/_ingest/pipeline", None),
        ("PUT", f"/_ingest/pipeline/{index}", {"processors": []}),
        ("GET", "/_scripts/x", None),
        ("PUT", f"/_scripts/{index}", {"script": {"lang": "painless", "source": "1"}}),
        ("GET", "/_snapshot", None),
        ("GET", "/_search/pipeline", None),
        ("POST", f"/{index}/_search/point_in_time", None),
        ("GET", "/_search/scroll", {"scroll_id": "x"}),
        ("GET", "/_data_stream", None),
    ]
    cat_routes = [
        ("GET", f"/_cat/{cat}", None)
        for cat in (
            "indices shards aliases allocation count health nodes segments templates thread_pool "
            "tasks recovery plugins master nodeattrs fielddata pending_tasks repositories cluster_manager"
        ).split()
    ]
    return base_routes + cat_routes


def load_params(openapi_path: str | None) -> list[str]:
    params = set(DEFAULT_PARAMS)
    if openapi_path:
        text = Path(openapi_path).read_text(errors="replace")
        params.update(re.findall(r"^\s+name: ([a-z_]+)\s*$", text, re.M))
    return sorted(params)


def is_param_refused(base_url: str, method: str, path: str, body: Any) -> bool | str:
    status, resp = http_call(base_url, method, path, body, timeout=30.0)
    if status == 0:
        client = resp.get("client", "error") if isinstance(resp, dict) else "error"
        return f"?{client}"
    if status >= 400:
        text = resp if isinstance(resp, str) else str(resp)
        return "unrecognized parameter" in text
    return False


def cleanup(urls: tuple[str, str]) -> None:
    targets = [
        ("DELETE", f"/{INDEX}"),
        ("DELETE", f"/{INDEX}_x"),
        ("DELETE", f"/_index_template/{INDEX}"),
        ("DELETE", f"/_component_template/{INDEX}"),
        ("DELETE", f"/_template/{INDEX}"),
        ("DELETE", f"/_ingest/pipeline/{INDEX}"),
        ("DELETE", f"/_scripts/{INDEX}"),
    ]
    for base in urls:
        for method, path in targets:
            http_call(base, method, path, timeout=30.0)


def run(
    quorix_url: str,
    opensearch_url: str,
    only: str | None = None,
    workers: int = 4,
    openapi_path: str | None = None,
) -> SuiteResult:
    result = SuiteResult(name="params")
    urls = (quorix_url.rstrip("/"), opensearch_url.rstrip("/"))
    params = load_params(openapi_path)
    routes = build_routes(INDEX)
    jobs = [
        (route, param)
        for route in routes
        for param in params
        if param not in SKIP_PARAMS and (not only or only in f"{route[0]} {route[1]}?{param}")
    ]

    cleanup(urls)
    try:
        for base in urls:
            http_call(base, "PUT", f"/{INDEX}/_doc/1?refresh=true", {"a": 1}, timeout=30.0)

        def check_one(item: tuple[tuple[str, str, Any], str]) -> tuple[str, bool | str, bool | str] | None:
            (method, path, body), param = item
            sep = "&" if "?" in path else "?"
            val = urllib.parse.quote(PARAM_VALUES.get(param, "true"))
            full_path = f"{path}{sep}{param}={val}"
            q_res = is_param_refused(urls[0], method, full_path, body)
            o_res = is_param_refused(urls[1], method, full_path, body)
            if q_res != o_res:
                return f"{method} {path}?{param}", q_res, o_res
            return None

        result.total = len(jobs)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for item in pool.map(check_one, jobs):
                if item is None:
                    continue
                case, q_res, o_res = item
                if q_res is True and o_res is False:
                    reason = "refused by quorix only"
                elif o_res is True and q_res is False:
                    reason = "refused by opensearch only"
                else:
                    reason = f"Q={q_res} O={o_res}"
                result.add_diff(case, reason)
    finally:
        cleanup(urls)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare unrecognized-parameter rejections.")
    parser.add_argument("--quorix", required=True)
    parser.add_argument("--opensearch", required=True)
    parser.add_argument("--only", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--openapi", default=None)
    args = parser.parse_args()
    res = run(args.quorix, args.opensearch, only=args.only, workers=args.workers, openapi_path=args.openapi)
    for case, reason in sorted(res.diffs.items()):
        print(f"DIFF {case}: {reason}")
    print(f"{res.name}: {res.total} cases, {len(res.diffs)} diffs")
    raise SystemExit(1 if res.diffs else 0)


if __name__ == "__main__":
    main()
