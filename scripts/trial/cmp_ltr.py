"""Compare LTR (sltr and ext.ltr_log) responses between Quorix and OpenSearch."""

from __future__ import annotations

import json
from typing import Any

from common import POS_PREFIX_RE, SuiteResult, http_call, run_standalone

INDEX = "tmp_trial_ltr"
STORE = "tmp_trial_ltr"
PARAMS = {"keywords": "rust", "cat": "tech", "scale": 0.01}


def rescore(
    model: str,
    params: dict[str, Any],
    window: int = 10,
    mode: str = "total",
    qw: float = 0.0,
    rw: float = 1.0,
    active: list[str] | None = None,
    ext: dict[str, Any] | None = None,
    cache: bool | None = None,
) -> dict[str, Any]:
    sltr: dict[str, Any] = {"store": STORE, "model": model, "params": params}
    if active is not None:
        sltr["active_features"] = active
    if cache is not None:
        sltr["cache"] = cache
    body: dict[str, Any] = {
        "query": {"match_all": {}},
        "rescore": {
            "window_size": window,
            "query": {
                "score_mode": mode,
                "query_weight": qw,
                "rescore_query_weight": rw,
                "rescore_query": {"sltr": sltr},
            },
        },
    }
    if ext is not None:
        body["ext"] = ext
    return body


CASES: list[tuple[str, str, str, dict[str, Any]]] = [
    ("linear_rescore", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS)),
    ("linear_norm", "POST", f"/{INDEX}/_search", rescore("m_linear_norm", PARAMS)),
    ("linear_minmax", "POST", f"/{INDEX}/_search", rescore("m_linear_minmax", PARAMS)),
    ("linear_multiply", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS, mode="multiply", qw=1.0, rw=2.0)),
    ("linear_avg", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS, mode="avg", qw=1.0, rw=1.0)),
    ("linear_max", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS, mode="max", qw=1.0, rw=1.0)),
    ("linear_min", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS, mode="min", qw=1.0, rw=1.0)),
    ("linear_window2", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS, window=2)),
    ("linear_cache_true", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS, cache=True)),
    ("linear_cache_false", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS, cache=False)),
    ("linear_active", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS, active=["title_bm25", "rating_script"])),
    ("xgb_missing_nan", "POST", f"/{INDEX}/_search", rescore("m_xgb", PARAMS)),
    ("xgb_sig_zero", "POST", f"/{INDEX}/_search", rescore("m_xgb_sig", PARAMS)),
    ("ranklib_rescore", "POST", f"/{INDEX}/_search", rescore("m_ranklib", PARAMS)),
    ("standalone_linear", "POST", f"/{INDEX}/_search", {"query": {"sltr": {"store": STORE, "model": "m_linear", "params": PARAMS}}}),
    ("standalone_boost", "POST", f"/{INDEX}/_search", {"query": {"sltr": {"store": STORE, "model": "m_ranklib", "params": PARAMS, "boost": 2.0}}}),
    ("standalone_xgb", "POST", f"/{INDEX}/_search", {"query": {"sltr": {"store": STORE, "model": "m_xgb", "params": PARAMS}}}),
    ("standalone_featureset", "POST", f"/{INDEX}/_search", {"query": {"sltr": {"store": STORE, "featureset": "fs_all", "params": PARAMS}}}),
    ("log_rescore_default", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS, ext={"ltr_log": {"log_specs": [{"rescore_index": 0}]}})),
    ("log_rescore_zero", "POST", f"/{INDEX}/_search", rescore("m_linear", PARAMS, ext={"ltr_log": {"log_specs": [{"name": "rlog", "rescore_index": 0, "missing_as_zero": True}]}})),
    (
        "log_named_query",
        "POST",
        f"/{INDEX}/_search",
        {
            "query": {"bool": {"must": [{"match_all": {}}], "filter": [{"sltr": {"_name": "feat", "store": STORE, "featureset": "fs_all", "params": PARAMS}}]}},
            "ext": {"ltr_log": {"log_specs": [{"name": "nf", "named_query": "feat", "missing_as_zero": False}]}},
        },
    ),
    (
        "log_named_zero",
        "POST",
        f"/{INDEX}/_search",
        {
            "query": {"sltr": {"_name": "feat2", "store": STORE, "model": "m_ranklib", "params": PARAMS}},
            "ext": {"ltr_log": {"log_specs": [{"named_query": "feat2", "missing_as_zero": True}]}},
        },
    ),
    ("quoted_param", "POST", f"/{INDEX}/_search", rescore("m_linear", {"keywords": 'rust "engine"', "cat": "tech", "scale": 0.01})),
    ("validate_linear", "POST", f"/{INDEX}/_validate/query?explain=true", {"query": {"sltr": {"store": STORE, "model": "m_linear", "params": PARAMS}}}),
    ("explain_ranklib", "POST", f"/{INDEX}/_explain/3", {"query": {"sltr": {"store": STORE, "model": "m_ranklib", "params": PARAMS}}}),
    ("err_missing_params", "POST", f"/{INDEX}/_search", {"query": {"sltr": {"store": STORE, "model": "m_linear"}}}),
    ("err_missing_model", "POST", f"/{INDEX}/_search", {"query": {"sltr": {"store": STORE, "model": "nope", "params": PARAMS}}}),
    ("err_missing_store", "POST", f"/{INDEX}/_search", {"query": {"sltr": {"store": "no_such_store", "model": "m", "params": PARAMS}}}),
    ("err_bad_cache", "POST", f"/{INDEX}/_search", {"query": {"sltr": {"store": STORE, "model": "m_linear", "params": PARAMS, "cache": "yes"}}}),
    ("err_empty_logspecs", "POST", f"/{INDEX}/_search", {"query": {"match_all": {}}, "ext": {"ltr_log": {"log_specs": []}}}),
]


def setup(base: str) -> None:
    http_call(base, "DELETE", f"/{INDEX}", timeout=15.0)
    http_call(base, "DELETE", f"/_ltr/{STORE}", timeout=15.0)
    http_call(
        base,
        "PUT",
        f"/{INDEX}",
        {
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "title": {"type": "text"},
                    "body": {"type": "text"},
                    "category": {"type": "keyword"},
                    "rating": {"type": "float"},
                    "popularity": {"type": "integer"},
                }
            },
        },
        timeout=15.0,
    )
    docs = [
        ("1", {"title": "rust search engine", "body": "fast memory safe", "category": "tech", "rating": 4.5, "popularity": 100}),
        ("2", {"title": "python web framework", "body": "rust binding fast", "category": "web", "rating": 3.0, "popularity": 50}),
        ("3", {"title": "rust rust systems", "body": "borrow checker", "category": "tech", "rating": 5.0, "popularity": 200}),
        ("4", {"title": "go microservice", "body": "simple concurrent", "category": "web", "rating": 4.0}),
        ("5", {"title": "search ranking guide", "body": "learning to rank", "category": "ml", "rating": 2.5, "popularity": 80}),
    ]
    for doc_id, doc in docs:
        http_call(base, "PUT", f"/{INDEX}/_doc/{doc_id}?refresh=true", doc, timeout=15.0)

    st, body = http_call(base, "PUT", f"/_ltr/{STORE}", {}, timeout=15.0)
    if st not in (200, 201):
        raise RuntimeError(f"create LTR store failed on {base}: {st} {body}")

    featureset = {
        "featureset": {
            "name": "fs_all",
            "features": [
                {"name": "title_bm25", "params": ["keywords"], "template_language": "mustache", "template": {"match": {"title": "{{keywords}}"}}},
                {"name": "body_bm25", "params": ["keywords"], "template_language": "mustache", "template": {"match": {"body": "{{keywords}}"}}},
                {"name": "cat_match", "params": ["cat"], "template_language": "mustache", "template": {"term": {"category": "{{cat}}"}}},
                {"name": "rating_script", "params": [], "template_language": "script_feature", "template": {"lang": "painless", "source": "doc['rating'].value"}},
                {"name": "pop_script", "params": ["scale"], "template_language": "script_feature", "template": {"lang": "painless", "source": "doc['popularity'].size() == 0 ? 0 : doc['popularity'].value * params.scale"}},
                {"name": "title_plus_rating", "params": [], "template_language": "derived_expression", "template": "title_bm25 + rating_script * 0.5"},
            ],
        }
    }
    st, body = http_call(base, "PUT", f"/_ltr/{STORE}/_featureset/fs_all", featureset, timeout=15.0)
    if st not in (200, 201):
        raise RuntimeError(f"put featureset failed on {base}: {st} {body}")

    xgb = {
        "objective": "rank:pairwise",
        "missing_as_zero": False,
        "splits": [
            {
                "nodeid": 0,
                "depth": 0,
                "split": "body_bm25",
                "split_condition": 0.5,
                "yes": 1,
                "no": 2,
                "missing": 1,
                "children": [{"nodeid": 1, "leaf": 0.8}, {"nodeid": 2, "leaf": -0.3}],
            }
        ],
    }
    xgb_sig = {**xgb, "objective": "binary:logistic", "missing_as_zero": True}
    ranklib = (
        "## LambdaMART\n"
        "<ensemble>\n"
        '      <tree id="1" weight="1.0">\n'
        "        <split>\n"
        "          <feature>4</feature>\n"
        "          <threshold>3.5</threshold>\n"
        '          <split pos="left"><output>0.2</output></split>\n'
        '          <split pos="right"><output>1.8</output></split>\n'
        "        </split>\n"
        "      </tree>\n"
        "    </ensemble>"
    )
    models = [
        ("m_linear", "model/linear", {"title_bm25": 2.0, "body_bm25": 0.5, "rating_script": 1.0, "title_plus_rating": 0.25}, None),
        ("m_linear_norm", "model/linear", {"title_bm25": 1.0, "rating_script": 1.0}, {"rating_script": {"standard": {"mean": 3.5, "standard_deviation": 1.0}}}),
        ("m_linear_minmax", "model/linear", {"rating_script": 2.0, "title_bm25": 1.0}, {"rating_script": {"min_max": {"minimum": 2.0, "maximum": 5.0}}}),
        ("m_xgb", "model/xgboost+json", json.dumps(xgb), None),
        ("m_xgb_sig", "model/xgboost+json", json.dumps(xgb_sig), None),
        ("m_ranklib", "model/ranklib", ranklib, None),
    ]
    for name, model_type, definition, normalizers in models:
        spec: dict[str, Any] = {"type": model_type, "definition": definition}
        if normalizers is not None:
            spec["feature_normalizers"] = normalizers
        st, body = http_call(base, "POST", f"/_ltr/{STORE}/_featureset/fs_all/_createmodel", {"model": {"name": name, "model": spec}}, timeout=15.0)
        if st not in (200, 201):
            raise RuntimeError(f"create model {name} failed on {base}: {st} {body}")


def cleanup(base: str) -> None:
    http_call(base, "DELETE", f"/{INDEX}", timeout=15.0)
    http_call(base, "DELETE", f"/_ltr/{STORE}", timeout=15.0)


def summarize(status: int, body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        return {"status": status, "raw": str(body)[:200]}
    if status >= 400:
        err = body.get("error", {})
        rc = (err.get("root_cause") or [{}])[0] if isinstance(err, dict) else {}
        rc_reason = rc.get("reason", err.get("reason") if isinstance(err, dict) else None)
        if isinstance(rc_reason, str):
            rc_reason = POS_PREFIX_RE.sub("", rc_reason)
        return {
            "status": status,
            "type": err.get("type") if isinstance(err, dict) else None,
            "rc_type": rc.get("type") if isinstance(rc, dict) else None,
            "rc_reason": rc_reason,
        }
    if "hits" in body:
        hits = []
        for hit in body["hits"]["hits"]:
            item: dict[str, Any] = {"id": hit["_id"], "score": None if hit.get("_score") is None else round(hit["_score"], 4)}
            if "fields" in hit and "_ltrlog" in hit["fields"]:
                item["log"] = hit["fields"]["_ltrlog"]
            hits.append(item)
        return {"status": status, "hits": hits}
    return {"status": status, "valid": body.get("valid"), "matched": body.get("matched")}


def run(quorix_url: str, opensearch_url: str, only: str | None = None) -> SuiteResult:
    result = SuiteResult(name="ltr")
    urls = (quorix_url.rstrip("/"), opensearch_url.rstrip("/"))
    try:
        for base in urls:
            setup(base)
        for case, method, path, body in CASES:
            if only and only not in case:
                continue
            q_res = summarize(*http_call(urls[0], method, path, body, timeout=15.0))
            o_res = summarize(*http_call(urls[1], method, path, body, timeout=15.0))
            result.total += 1
            if q_res != o_res:
                result.add_diff(case, f"Q {json.dumps(q_res)[:160]} | O {json.dumps(o_res)[:160]}")
    finally:
        for base in urls:
            cleanup(base)
    return result


if __name__ == "__main__":
    run_standalone("ltr", run)
