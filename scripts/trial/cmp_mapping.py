"""Compare mapping field types and parameters across index creation and _mapping readback."""

from __future__ import annotations

import json
from typing import Any

from common import Pair, SuiteResult, run_standalone

INDEX = "tmp_trial_mp"

PARAMS: dict[str, Any] = {
    "boost": 2,
    "copy_to": "z",
    "doc_values": False,
    "index": False,
    "store": True,
    "null_value": "x",
    "ignore_above": 5,
    "coerce": False,
    "ignore_malformed": True,
    "norms": False,
    "fielddata": True,
    "index_options": "docs",
    "similarity": "boolean",
    "analyzer": "keyword",
    "search_analyzer": "keyword",
    "term_vector": "yes",
    "format": "yyyy",
    "locale": "tr",
    "scaling_factor": 10,
    "enabled": False,
    "dynamic": "strict",
    "eager_global_ordinals": True,
    "split_queries_on_whitespace": True,
    "normalizer": "lowercase",
    "index_prefixes": {"min_chars": 1, "max_chars": 3},
    "index_phrases": True,
    "position_increment_gap": 5,
    "meta": {"a": "b"},
    "fields": {"r": {"type": "keyword"}},
    "foo": 1,
    "path": "x",
    "max_shingle_size": 3,
    "value": "v",
    "relations": {"a": "b"},
    "dims": 3,
    "dimension": 3,
    "ignore_z_value": False,
    "orientation": "cw",
    "depth_limit": 3,
    "max_input_length": 9,
    "skip_list": True,
    "include_in_parent": True,
}

TYPES = [
    "text", "keyword", "integer", "long", "unsigned_long", "double", "scaled_float", "half_float",
    "date", "date_nanos", "boolean", "ip", "binary", "geo_point", "geo_shape", "object", "nested",
    "integer_range", "date_range", "ip_range", "completion", "search_as_you_type", "token_count",
    "flat_object", "wildcard", "constant_keyword", "match_only_text", "alias", "join", "percolator",
    "rank_feature", "rank_features", "version", "knn_vector", "xy_point", "semantic",
    "sparse_vector", "derived", "murmur3", "annotated_text", "point", "star_tree", "nope",
]

REQUIRED_PARAMS: dict[str, dict[str, Any]] = {
    "scaled_float": {"scaling_factor": 10},
    "token_count": {"analyzer": "standard"},
    "constant_keyword": {"value": "v"},
    "alias": {"path": "k"},
    "join": {"relations": {"a": "b"}},
    "knn_vector": {"dimension": 3},
}


class MappingRunner:
    """Shared index reset and create+readback helper for mapping comparison suites."""

    def __init__(self, quorix_url: str, opensearch_url: str, name: str, only: str | None = None) -> None:
        self.pair = Pair(quorix_url, opensearch_url, name=name, only=only)

    def fresh(self, body: dict[str, Any] | None = None) -> None:
        for base in self.pair.urls:
            # A read-only index refuses DELETE until the block is lifted.
            self.pair.call(base, "PUT", f"/{INDEX}/_settings", {"index.blocks.read_only": False})
            self.pair.call(base, "DELETE", f"/{INDEX}")
            if body is not None:
                self.pair.call(base, "PUT", f"/{INDEX}", body)

    def check(self, props: dict[str, Any], label: str | None = None, **root: Any) -> None:
        text = label or json.dumps({**props, **root})[:150]
        if self.pair.only and self.pair.only not in f"create {text}" and self.pair.only not in f"mapping {text}":
            return
        self.fresh()
        body = {"settings": {"number_of_replicas": 0}, "mappings": {"properties": props, **root}}
        self.pair(f"create {text}", "PUT", f"/{INDEX}", body)
        self.pair(f"mapping {text}", "GET", f"/{INDEX}/_mapping")


def run(quorix_url: str, opensearch_url: str, only: str | None = None) -> SuiteResult:
    runner = MappingRunner(quorix_url, opensearch_url, name="mapping", only=only)
    try:
        for field_type in TYPES:
            req = REQUIRED_PARAMS.get(field_type, {})
            runner.check({"k": {"type": "keyword"}, "a": {"type": field_type, **req}}, f"{field_type} plain")
            if field_type == "nope":
                continue
            if req:
                runner.check({"k": {"type": "keyword"}, "a": {"type": field_type}}, f"{field_type} without needed")
            for param, val in PARAMS.items():
                runner.check(
                    {"k": {"type": "keyword"}, "a": {"type": field_type, **req, param: val}},
                    f"{field_type} {param}={json.dumps(val)}",
                )
    finally:
        runner.fresh()
    return runner.pair.result


if __name__ == "__main__":
    run_standalone("mapping", run)
