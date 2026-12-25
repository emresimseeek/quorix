"""Compare search scores for combined_fields, match_only_text, parent_id, decay, and function_score."""

from __future__ import annotations

import json
from typing import Any

from common import SuiteResult, http_call, run_standalone

INDEX = "tmp_trial_s93"


def run(quorix_url: str, opensearch_url: str, only: str | None = None) -> SuiteResult:
    result = SuiteResult(name="scores")
    urls = (quorix_url.rstrip("/"), opensearch_url.rstrip("/"))
    try:
        for base in urls:
            http_call(base, "DELETE", f"/{INDEX}")
            status, body = http_call(
                base,
                "PUT",
                f"/{INDEX}",
                {
                    "settings": {"number_of_shards": 1, "number_of_replicas": 0},
                    "mappings": {
                        "properties": {
                            "a": {"type": "text"},
                            "b": {"type": "text"},
                            "m": {"type": "match_only_text"},
                            "n": {"type": "integer"},
                            "j": {"type": "join", "relations": {"p": "c"}},
                        }
                    },
                },
            )
            if status != 200:
                raise RuntimeError(f"create {INDEX} failed on {base}: {status} {body}")
            docs = [
                ("1", {"a": "quick brown fox", "b": "lazy dog", "m": "quick brown fox", "n": 1, "j": "p"}),
                ("2", {"a": "quick quick dog", "m": "brown fox quick brown", "n": 5}),
                ("3", {"b": "brown fox jumps over the lazy dog", "n": 3, "m": "fox"}),
                ("4", {"a": "dog", "b": "quick", "n": 9}),
                ("5", {"n": 2, "j": {"name": "c", "parent": "1"}}),
            ]
            for doc_id, doc in docs:
                st, resp = http_call(base, "PUT", f"/{INDEX}/_doc/{doc_id}?routing=1", doc)
                if st not in (200, 201):
                    raise RuntimeError(f"index {doc_id} failed on {base}: {st} {resp}")
            http_call(base, "POST", f"/{INDEX}/_refresh")

        funcs = [
            {"filter": {"range": {"n": {"gte": 3}}}, "weight": 2},
            {"field_value_factor": {"field": "n"}, "weight": 3},
        ]
        funcs_none = [{"filter": {"term": {"n": 1000}}, "weight": 2}]
        queries: dict[str, dict[str, Any]] = {
            "combined": {"combined_fields": {"query": "quick dog", "fields": ["a", "b"]}},
            "combined boost": {"combined_fields": {"query": "quick dog", "fields": ["a^2", "b"]}},
            "combined and": {"combined_fields": {"query": "quick dog", "fields": ["a", "b"], "operator": "and"}},
            "phrase match_only": {"match_phrase": {"m": "quick brown"}},
            "term match_only": {"match": {"m": "quick"}},
            "parent_id": {"parent_id": {"type": "c", "id": "1"}},
            "decay": {"function_score": {"query": {"match": {"a": "quick"}}, "gauss": {"n": {"origin": 1, "scale": 3}}}},
            "fvf log": {
                "function_score": {
                    "query": {"match": {"a": "quick"}},
                    "field_value_factor": {"field": "n", "modifier": "log1p", "factor": 1.2},
                }
            },
        }
        for sm in ("multiply", "sum", "avg", "first", "max", "min"):
            for bm in ("multiply", "sum", "avg", "replace", "max", "min"):
                queries[f"fs {sm} {bm}"] = {
                    "function_score": {
                        "query": {"match": {"a": "quick"}},
                        "functions": funcs,
                        "score_mode": sm,
                        "boost_mode": bm,
                    }
                }
                queries[f"fs none {sm} {bm}"] = {
                    "function_score": {
                        "query": {"match": {"a": "quick"}},
                        "functions": funcs_none,
                        "score_mode": sm,
                        "boost_mode": bm,
                    }
                }

        for case, query in queries.items():
            if only and only not in case:
                continue
            observed = []
            for base in urls:
                st, resp = http_call(base, "POST", f"/{INDEX}/_search", {"query": query})
                if st == 200 and isinstance(resp, dict):
                    scores = {h["_id"]: h["_score"] for h in resp.get("hits", {}).get("hits", [])}
                    observed.append((st, scores))
                else:
                    observed.append((st, str(resp)[:160]))
            result.total += 1
            if observed[0] != observed[1]:
                result.add_diff(case, f"Q {json.dumps(observed[0])[:160]} | O {json.dumps(observed[1])[:160]}")
    finally:
        for base in urls:
            http_call(base, "DELETE", f"/{INDEX}")
    return result


if __name__ == "__main__":
    run_standalone("scores", run)
