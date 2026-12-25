"""Compare _validate/query?explain=true and _explain trees recursively across two servers."""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from common import SuiteResult, http_call

IX1 = "tmp_trial_ex"
IX2 = "tmp_trial_ex2"

MAP1: dict[str, Any] = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "analysis": {
            "filter": {"syn": {"type": "synonym", "synonyms": ["quick,fast"]}},
            "analyzer": {"sy": {"tokenizer": "standard", "filter": ["lowercase", "syn"]}},
        },
    },
    "mappings": {
        "properties": {
            "n": {"type": "long"},
            "i": {"type": "integer"},
            "f": {"type": "float"},
            "d": {"type": "date"},
            "b": {"type": "boolean"},
            "k": {"type": "keyword"},
            "t": {"type": "text"},
            "u": {"type": "text"},
            "s": {"type": "text", "analyzer": "standard", "search_analyzer": "sy"},
            "ip": {"type": "ip"},
            "g": {"type": "geo_point"},
            "rf": {"type": "rank_feature"},
            "rfs": {"type": "rank_features"},
            "p": {"type": "nested", "properties": {"x": {"type": "long"}, "c": {"type": "text"}}},
            "j": {"type": "join", "relations": {"par": "chi"}},
        }
    },
}

DOCS1: dict[str, dict[str, Any]] = {
    "1": {
        "n": 1, "i": 1, "f": 1.5, "d": "2025-01-01", "b": True, "k": "k1",
        "t": "red fox jumps", "u": "red", "s": "quick fast dog", "ip": "10.0.0.1",
        "g": {"lat": 1, "lon": 1}, "rf": 2, "rfs": {"a": 3},
        "p": [{"x": 1, "c": "blue"}, {"x": 5, "c": "blue sky blue"}], "j": "par",
    },
    "2": {
        "n": 5, "i": 5, "f": 2.5, "d": "2025-02-01", "b": False, "k": "k2",
        "t": "red red fox over the lazy dog", "u": "green fox", "s": "fast",
        "ip": "10.0.1.1", "g": {"lat": 40, "lon": 40}, "rf": 8,
        "rfs": {"a": 1, "z": 5}, "p": [{"x": 9, "c": "sky"}], "j": "par",
    },
    "3": {"n": 9, "k": "k3", "t": "green tree", "u": "red fox", "s": "slow"},
    "4": {"n": 7, "k": "k1", "t": "fox and red", "j": {"name": "chi", "parent": "1"}},
    "5": {"n": 2, "k": "k5", "t": "red foxes"},
}

PROPS2: dict[str, Any] = {
    "n": {"type": "long"},
    "sh": {"type": "short"},
    "by": {"type": "byte"},
    "db": {"type": "double"},
    "hf": {"type": "half_float"},
    "sf": {"type": "scaled_float", "scaling_factor": 100},
    "ul": {"type": "unsigned_long"},
    "dn": {"type": "date_nanos"},
    "d": {"type": "date"},
    "b": {"type": "boolean"},
    "k": {"type": "keyword"},
    "t": {"type": "text"},
    "u": {"type": "text"},
    "ip": {"type": "ip"},
    "g": {"type": "geo_point"},
    "wc": {"type": "wildcard"},
    "ck": {"type": "constant_keyword", "value": "abc"},
    "mt": {"type": "match_only_text"},
    "gs": {"type": "geo_shape"},
    "tc": {"type": "token_count", "analyzer": "standard"},
    "rf": {"type": "rank_feature"},
    "nk": {"type": "keyword", "normalizer": "lowercase"},
    "ni": {"type": "long", "index": False},
}

DOCS2: dict[str, dict[str, Any]] = {
    "1": {
        "n": 1, "sh": 1, "by": 2, "db": 1.5, "hf": 1.5, "sf": 1.25, "ul": 7,
        "dn": "2025-01-01T00:00:00Z", "d": "2025-01-01", "b": True, "k": "k1",
        "t": "red fox jumps over", "u": "red", "ip": "10.0.0.1", "g": {"lat": 1, "lon": 1},
        "wc": "abcd", "ck": "abc", "mt": "red fox", "gs": {"type": "point", "coordinates": [1, 1]},
        "tc": "a b c", "rf": 2, "nk": "Ab", "ni": 3,
    },
    "2": {"n": 5, "k": "k2", "t": "red red fox over the lazy dog", "u": "green fox", "rf": 8, "b": False},
    "3": {"t": "green tree", "k": "k3"},
}


def _term(field: str, value: Any, **extra: Any) -> dict[str, Any]:
    return {"term": {field: {"value": value, **extra}}}


def _match(field: str, value: Any, **extra: Any) -> dict[str, Any]:
    return {"match": {field: {"query": value, **extra}}}


def _fs(**extra: Any) -> dict[str, Any]:
    return {"function_score": extra}


def _script(source: str, **params: Any) -> dict[str, Any]:
    return {"script": {"source": source, "params": params}}


def _iv(rule: dict[str, Any]) -> dict[str, Any]:
    return {"intervals": {"t": rule}}


def _imm(query: str, **extra: Any) -> dict[str, Any]:
    return {"match": {"query": query, **extra}}


def _st(val: str, field: str = "t") -> dict[str, Any]:
    return {"span_term": {field: val}}


def _rng(field: str, **extra: Any) -> dict[str, Any]:
    return {"range": {field: extra}}


Q1: dict[str, dict[str, Any]] = {
    "term_text": _term("t", "red"), "term_text_boost": _term("t", "red", boost=2.5),
    "term_text_none": _term("t", "zebra"), "term_nofield": _term("zz", "a"),
    "term_kw": _term("k", "k1"), "term_kw_boost": _term("k", "k1", boost=2),
    "term_kw_ci": _term("k", "K1", case_insensitive=True), "term_long": _term("n", 5),
    "term_bool": _term("b", True), "term_ip": _term("ip", "10.0.0.1"),
    "term_date": _term("d", "2025-01-01"), "term_float": _term("f", 1.5), "term_id": _term("_id", "1"),
    "match_all": {"match_all": {}}, "match_all_boost": {"match_all": {"boost": 3}}, "match_none": {"match_none": {}},
    "match_one": _match("t", "red"), "match_two": _match("t", "red fox"),
    "match_boost": _match("t", "red fox", boost=2), "match_and": _match("t", "red fox", operator="and"),
    "match_msm": _match("t", "red fox tree lazy", minimum_should_match=2),
    "match_unknown_term": _match("t", "zebra red"), "match_none_of": _match("t", "zebra lion"),
    "match_fuzzy": _match("t", "foxs", fuzziness=1), "match_syn": _match("s", "quick"),
    "match_syn_two": _match("s", "quick dog"), "match_empty": _match("t", ""),
    "match_num": _match("n", "5"), "match_dup": _match("t", "red red"),
    "phrase": {"match_phrase": {"t": "red fox"}},
    "phrase_slop": {"match_phrase": {"t": {"query": "fox red", "slop": 3, "boost": 2}}},
    "phrase_one": {"match_phrase": {"t": "red"}},
    "phrase_prefix": {"match_phrase_prefix": {"t": "red fo"}},
    "bool_prefix": {"match_bool_prefix": {"t": "red fo"}},
    "range_long": _rng("n", gte=3), "range_long_ex": _rng("n", gt=1, lt=9, boost=2),
    "range_int": _rng("i", gte=3), "range_float": _rng("f", gt=1.5),
    "range_date": _rng("d", gte="2025-01-15"), "range_kw": _rng("k", gte="k2", lt="k4"),
    "range_ip": _rng("ip", gte="10.0.1.0"),
    "exists": {"exists": {"field": "f"}}, "exists_text": {"exists": {"field": "u"}},
    "exists_boost": {"exists": {"field": "k", "boost": 2}}, "exists_none": {"exists": {"field": "zz"}},
    "terms_kw": {"terms": {"k": ["k1", "k3"]}}, "terms_long": {"terms": {"n": [1, 9], "boost": 2}},
    "terms_text": {"terms": {"t": ["red", "tree"]}}, "ids": {"ids": {"values": ["1", "3"]}},
    "prefix": {"prefix": {"k": "k1"}}, "prefix_text": {"prefix": {"t": {"value": "fo", "boost": 2}}},
    "prefix_scoring": {"prefix": {"t": {"value": "fo", "rewrite": "scoring_boolean"}}},
    "wildcard": {"wildcard": {"t": "f*x"}}, "regexp": {"regexp": {"t": "fo.*"}}, "fuzzy": {"fuzzy": {"t": "foxs"}},
    "const": {"constant_score": {"filter": _term("k", "k1")}},
    "const_boost": {"constant_score": {"filter": _term("t", "red"), "boost": 1.7}},
    "const_range": {"constant_score": {"filter": _rng("n", gte=3)}},
    "const_bool": {"constant_score": {"filter": {"bool": {"must": [_term("t", "red")], "must_not": [_term("k", "k2")]}}}},
    "bool_must": {"bool": {"must": [_match("t", "red"), _term("k", "k1")]}},
    "bool_filter": {"bool": {"filter": [_term("k", "k1")]}},
    "bool_filter_two": {"bool": {"filter": [_term("k", "k1"), _rng("n", lte=1)]}},
    "bool_must_filter": {"bool": {"must": [_match("t", "red")], "filter": [_term("k", "k1")]}},
    "bool_must_not": {"bool": {"must": [_match("t", "red")], "must_not": [_term("k", "k2")]}},
    "bool_only_not": {"bool": {"must_not": [_term("k", "k2")]}},
    "bool_should": {"bool": {"should": [_match("t", "tree"), _match("u", "red"), _term("k", "k1")]}},
    "bool_msm": {"bool": {"should": [_term("k", "k1"), _match("t", "red"), _match("u", "fox")], "minimum_should_match": 2}},
    "bool_mixed": {"bool": {"must": [_match("t", "red fox")], "should": [_term("k", "k2", boost=3)], "filter": [{"exists": {"field": "n"}}], "boost": 2}},
    "bool_nested": {"bool": {"must": [{"bool": {"should": [_term("t", "red"), _term("t", "tree")]}}, {"bool": {"must_not": [_term("k", "k5")]}}]}},
    "bool_empty": {"bool": {}},
    "bool_two_fail": {"bool": {"must": [_term("k", "k9"), _term("t", "zebra")], "must_not": [_term("n", 1)]}},
    "dis_max": {"dis_max": {"queries": [_match("t", "red"), _match("u", "red")]}},
    "dis_max_tie": {"dis_max": {"queries": [_match("t", "red"), _match("u", "red"), _term("k", "k1")], "tie_breaker": 0.3, "boost": 2}},
    "boosting": {"boosting": {"positive": _match("t", "red"), "negative": _term("k", "k2"), "negative_boost": 0.2}},
    "mm_best": {"multi_match": {"query": "red fox", "fields": ["t", "u^2"]}},
    "mm_most": {"multi_match": {"query": "red fox", "fields": ["t", "u"], "type": "most_fields"}},
    "mm_cross": {"multi_match": {"query": "red fox", "fields": ["t", "u"], "type": "cross_fields"}},
    "mm_phrase": {"multi_match": {"query": "red fox", "fields": ["t", "u"], "type": "phrase"}},
    "combined": {"combined_fields": {"query": "red fox", "fields": ["t", "u"]}},
    "qs": {"query_string": {"query": "t:red AND NOT k:k2"}},
    "sqs": {"simple_query_string": {"query": "red +fox", "fields": ["t"]}},
    "fs_weight": _fs(query=_match("t", "red"), weight=3),
    "fs_plain": _fs(query=_match("t", "red")),
    "fs_fvf": _fs(query=_match("t", "red"), field_value_factor={"field": "n", "factor": 1.2, "modifier": "log1p"}),
    "fs_fvf_missing": _fs(query={"match_all": {}}, field_value_factor={"field": "f", "missing": 4}, boost_mode="replace"),
    "fs_two": _fs(query=_match("t", "red"), functions=[{"filter": _term("k", "k1"), "weight": 2}, {"filter": _rng("n", gte=3), "field_value_factor": {"field": "n"}, "weight": 3}], score_mode="sum", boost_mode="multiply"),
    "fs_modes": _fs(query=_match("t", "red"), functions=[{"filter": _term("k", "k1"), "weight": 2}, {"weight": 5}], score_mode="avg", boost_mode="sum", max_boost=4, boost=2),
    "fs_first": _fs(query=_match("t", "red"), functions=[{"filter": _term("k", "k1"), "weight": 2}], score_mode="first", boost_mode="max"),
    "fs_min": _fs(query=_match("t", "red"), weight=3, min_score=2),
    "fs_random": _fs(query=_match("t", "red"), random_score={"seed": 7, "field": "n"}, boost_mode="replace"),
    "fs_gauss": _fs(query=_match("t", "red"), gauss={"n": {"origin": 1, "scale": 4}}),
    "fs_exp": _fs(query=_match("t", "red"), exp={"n": {"origin": 1, "scale": 4, "offset": 1}}),
    "fs_linear": _fs(query=_match("t", "red"), linear={"d": {"origin": "2025-01-01", "scale": "40d"}}),
    "fs_geo": _fs(query=_match("t", "red"), gauss={"g": {"origin": "1,1", "scale": "100km"}}),
    "fs_script": _fs(query=_match("t", "red"), script_score=_script("_score * doc['n'].value")),
    "script_score": {"script_score": {"query": _match("t", "red"), **_script("doc['n'].value + params.a", a=2)}},
    "script_score_min": {"script_score": {"query": _match("t", "red"), **_script("doc['n'].value"), "min_score": 3, "boost": 2}},
    "script_filter": {"script": _script("doc['n'].value > 3")},
    "nested": {"nested": {"path": "p", "query": _match("p.c", "blue")}},
    "nested_sum": {"nested": {"path": "p", "query": _rng("p.x", gte=1), "score_mode": "sum"}},
    "nested_max": {"nested": {"path": "p", "query": _match("p.c", "blue sky"), "score_mode": "max", "boost": 2}},
    "nested_none": {"nested": {"path": "p", "query": _match("p.c", "blue"), "score_mode": "none"}},
    "nested_min": {"nested": {"path": "p", "query": _match("p.c", "blue"), "score_mode": "min"}},
    "has_child": {"has_child": {"type": "chi", "query": _match("t", "red"), "score_mode": "max"}},
    "has_parent": {"has_parent": {"parent_type": "par", "query": _match("t", "red"), "score": True}},
    "parent_id": {"parent_id": {"type": "chi", "id": "1"}},
    "span_term": _st("red"),
    "span_near": {"span_near": {"clauses": [_st("red"), _st("fox")], "slop": 2, "in_order": True}},
    "span_or": {"span_or": {"clauses": [_st("red"), _st("tree")]}},
    "span_first": {"span_first": {"match": _st("fox"), "end": 2}},
    "span_not": {"span_not": {"include": _st("red"), "exclude": _st("tree")}},
    "intervals": {"intervals": {"t": {"match": {"query": "red fox", "max_gaps": 2}}}},
    "rank_feature": {"rank_feature": {"field": "rf"}},
    "rank_feature_log": {"rank_feature": {"field": "rf", "log": {"scaling_factor": 2}, "boost": 2}},
    "rank_features": {"rank_feature": {"field": "rfs.a"}},
    "distance": {"distance_feature": {"field": "d", "origin": "2025-01-01", "pivot": "10d"}},
    "geo_distance": {"geo_distance": {"distance": "200km", "g": "1,1"}},
    "geo_box": {"geo_bounding_box": {"g": {"top_left": "5,0", "bottom_right": "0,5"}}},
    "terms_set": {"terms_set": {"t": {"terms": ["red", "fox"], "minimum_should_match_script": {"source": "2"}}}},
    "mlt": {"more_like_this": {"fields": ["t"], "like": "red fox red", "min_term_freq": 1, "min_doc_freq": 1}},
    "deep_const": {"bool": {"must": [{"constant_score": {"filter": {"bool": {"should": [_term("k", "k1"), _term("k", "k2")]}}, "boost": 4}}, {"dis_max": {"queries": [_term("k", "k2"), _match("t", "fox")]}}]}},
}

Q2: dict[str, dict[str, Any]] = {
    "t_sh": _term("sh", 1), "t_by": _term("by", 2), "t_db": _term("db", 1.5),
    "t_hf": _term("hf", 1.5), "t_sf": _term("sf", 1.25), "t_ul": _term("ul", 7),
    "t_dn": _term("dn", "2025-01-01T00:00:00Z"), "t_wc": _term("wc", "abcd"),
    "t_ck": _term("ck", "abc"), "t_mt": _term("mt", "red"), "t_tc": _term("tc", 3),
    "t_nk": _term("nk", "AB"), "t_idx": _term("_index", IX2), "t_ni": _term("ni", 3),
    "t_ipc": _term("ip", "10.0.0.0/24"), "t_n_dec": _term("n", 1.5),
    "t_ci_t": _term("t", "RED", case_insensitive=True),
    "r_sh": _rng("sh", gt=0), "r_db": _rng("db", gt=1.5, lt=9), "r_hf": _rng("hf", gte=1.5),
    "r_sf": _rng("sf", gte=1.2), "r_ul": _rng("ul", gt=3), "r_dn": _rng("dn", gte="2025-01-01"),
    "r_k": _rng("k", gt="k1"), "r_t": _rng("t", gte="red"), "r_n_dec": _rng("n", gte=0.5, lt=5.5),
    "r_all": _rng("n", gte=1), "r_ni": _rng("ni", gte=1), "r_nk": _rng("nk", gte="A"),
    "r_dlt": _rng("d", lt="2025-02-01"),
    "ts_db": {"terms": {"db": [1.5, 2]}}, "ts_ip": {"terms": {"ip": ["10.0.0.1", "10.0.0.9"]}},
    "ts_d": {"terms": {"d": ["2025-01-01"]}}, "ts_b": {"terms": {"b": [True]}},
    "ts_k1": {"terms": {"k": ["k1"]}}, "ts_sh": {"terms": {"sh": [1, 2]}},
    "ts_hf": {"terms": {"hf": [1.5, 2]}}, "ts_sf": {"terms": {"sf": [1.25]}},
    "ts_ul": {"terms": {"ul": [7, 8]}}, "ts_n1": {"terms": {"n": [1]}},
    "ts_empty": {"terms": {"k": []}},
    "ts_kf": {"bool": {"filter": [{"terms": {"n": [1, 5]}}, {"terms": {"k": ["k1", "k2"]}}]}},
    "ex_all": {"exists": {"field": "t"}}, "ex_n": {"exists": {"field": "n"}}, "ex_id": {"exists": {"field": "_id"}},
    "ids_s": {"ids": {"values": ["1", "abc", "a!b"]}},
    "m_and1": _match("t", "red", operator="and"), "m_k": _match("k", "k1"),
    "m_n": _match("n", "5"), "m_zero": _match("t", "", zero_terms_query="all"),
    "m_b": _match("b", "true"), "m_dup3": _match("t", "red red fox"),
    "iv_ord": _iv(_imm("red fox", ordered=True)), "iv_one": _iv(_imm("red")),
    "iv_gap0": _iv(_imm("red fox", ordered=True, max_gaps=0)),
    "iv_all": _iv({"all_of": {"intervals": [_imm("red"), _imm("fox")]}}),
    "iv_allg": _iv({"all_of": {"ordered": True, "max_gaps": 3, "intervals": [_imm("red"), _imm("fox")]}}),
    "iv_any": _iv({"any_of": {"intervals": [_imm("red"), _imm("tree")]}}),
    "iv_pre": _iv({"prefix": {"prefix": "fo"}}), "iv_wc": _iv({"wildcard": {"pattern": "f*x"}}),
    "iv_fz": _iv({"fuzzy": {"term": "foxs"}}), "iv_rx": _iv({"regexp": {"pattern": "fo.*"}}),
    "iv_not": _iv(_imm("red", filter={"not_contained_by": _imm("red fox")})),
    "iv_boost": {"intervals": {"t": {**_imm("red"), "boost": 2}}},
    **{
        f"iv_f_{k}": _iv(_imm("red", filter={k: _imm("fox")}))
        for k in ("after", "before", "contained_by", "containing", "not_containing", "overlapping", "not_overlapping")
    },
    "iv_script": _iv(_imm("red", filter={"script": {"source": "interval.start > 0"}})),
    "iv_uno": _iv(_imm("red fox", mode="unordered_no_overlap")),
    "sp_multi": {"span_multi": {"match": {"prefix": {"t": "fo"}}}},
    "sp_multi2": {"span_near": {"clauses": [_st("red"), {"span_multi": {"match": {"wildcard": {"t": "f*x"}}}}], "slop": 1, "in_order": False}},
    "sp_mask": {"span_near": {"clauses": [_st("red"), {"field_masking_span": {"query": _st("red", "u"), "field": "t"}}], "slop": 3, "in_order": False}},
    "sp_cont": {"span_containing": {"little": _st("red"), "big": {"span_near": {"clauses": [_st("red"), _st("fox")], "slop": 3, "in_order": True}}}},
    "sp_with": {"span_within": {"little": _st("red"), "big": {"span_near": {"clauses": [_st("red"), _st("fox")], "slop": 3, "in_order": True}}}},
    "sp_boost": {"span_term": {"t": {"value": "red", "boost": 2}}},
    "sp_not2": {"span_not": {"include": _st("red"), "exclude": _st("fox"), "pre": 1, "post": 2}},
    "sp_inb": {"span_near": {"clauses": [{"span_term": {"t": {"value": "red", "boost": 3}}}, _st("fox")], "slop": 2, "in_order": True, "boost": 2}},
    "sp_two": {"bool": {"must": [{"span_or": {"clauses": [_st("red"), _st("red")]}}]}},
    "df_geo": {"distance_feature": {"field": "g", "origin": "1,2", "pivot": "10km"}},
    "df_nano": {"distance_feature": {"field": "dn", "origin": "2025-01-02T00:00:00Z", "pivot": "1d", "boost": 2}},
    "rf_sig": {"rank_feature": {"field": "rf", "sigmoid": {"pivot": 3, "exponent": 0.5}}},
    "rf_lin": {"rank_feature": {"field": "rf", "linear": {}}},
    "rf_sat": {"rank_feature": {"field": "rf", "saturation": {"pivot": 3}, "boost": 2}},
    "wc_k": {"wildcard": {"k": {"value": "K*", "case_insensitive": True}}},
    "wc_wc": {"wildcard": {"wc": "ab*"}},
    "rx_ci": {"regexp": {"t": {"value": "FO.*", "case_insensitive": True}}},
    "px_ci": {"prefix": {"t": {"value": "FO", "case_insensitive": True}}},
    "px_mt": {"prefix": {"mt": "re"}},
    "fz_k": {"fuzzy": {"k": "k9"}},
    "tsf": {"terms_set": {"t": {"terms": ["red", "fox"], "minimum_should_match_field": "n"}}},
    "tsf_dup": {"terms_set": {"t": {"terms": ["red", "red"], "minimum_should_match_script": {"source": "params.num_terms"}}}},
    "ph_mt": {"match_phrase": {"mt": "red fox"}},
    "ph_gap": {"match_phrase": {"t": {"query": "red the fox", "analyzer": "stop"}}},
    "ph_k": {"match_phrase": {"k": "k1"}},
    "ph_px1": {"match_phrase_prefix": {"t": "re"}},
    "ph_pxn": {"match_phrase_prefix": {"t": "red zz"}},
    "common": {"match": {"t": {"query": "red fox lazy", "minimum_should_match": "2"}}},
    "qs_f": {"query_string": {"query": "red fox", "fields": ["t", "u^2"]}},
    "qs_d": {"query_string": {"query": "red"}},
    "qs_r": {"query_string": {"query": 'n:[1 TO 3] OR t:fo* OR t:"red fox"'}},
    "qs_star": {"query_string": {"query": "*"}},
    "qs_ex": {"query_string": {"query": "_exists_:n"}},
    "mm_pp": {"multi_match": {"query": "red fo", "fields": ["t", "u"], "type": "phrase_prefix"}},
    "mm_bp": {"multi_match": {"query": "red fo", "fields": ["t", "u"], "type": "bool_prefix"}},
    "mm_tie": {"multi_match": {"query": "red", "fields": ["t", "u"], "tie_breaker": 0.5}},
    "mm_one": {"multi_match": {"query": "red fox", "fields": ["t"]}},
    "mm_cand": {"multi_match": {"query": "red fox", "fields": ["t", "u^3"], "type": "cross_fields", "operator": "and", "tie_breaker": 0.2}},
    "geo_poly": {"geo_polygon": {"g": {"points": ["0,0", "0,5", "5,5", "5,0"]}}},
    "gsh": {"geo_shape": {"gs": {"shape": {"type": "envelope", "coordinates": [[0, 5], [5, 0]]}, "relation": "intersects"}}},
    "gsh_p": {"geo_shape": {"g": {"shape": {"type": "envelope", "coordinates": [[0, 5], [5, 0]]}, "relation": "intersects"}}},
    "geo_box_2": {"geo_bounding_box": {"g": {"top_left": "5,-0.5", "bottom_right": "-0.5,5"}}},
    "nest_c": {"bool": {"must": [{"match_all": {}}], "filter": [_term("k", "k1")]}},
    "nest_should": {"bool": {"filter": [_term("k", "k1")], "should": [_match("t", "red"), _match("t", "zebra")]}},
    "nest_not_all": {"bool": {"must_not": [{"match_all": {}}]}},
    "b_inline": {"bool": {"must": [{"bool": {"must": [_term("t", "red")], "filter": [_term("k", "k1")]}}, _term("t", "fox")]}},
    "b_ff": {"bool": {"filter": [{"bool": {"should": [_term("k", "k1"), _term("k", "k2")]}}, {"bool": {"must": [_term("t", "red"), _rng("n", gte=2)]}}]}},
    "b_msm0": {"bool": {"should": [_term("t", "red"), _term("t", "fox")], "minimum_should_match": "100%"}},
    "b_msm_over": {"bool": {"should": [_term("t", "red")], "minimum_should_match": 3}},
    "b_shf": {"bool": {"should": [_term("t", "red")], "filter": [_term("t", "red")]}},
    "b_dup": {"bool": {"must": [_term("t", "red"), _term("t", "red")], "should": [_term("t", "fox"), _term("t", "fox", boost=2)]}},
    "b_boost0": {"bool": {"must": [_term("t", "red", boost=0)]}},
    "b_neg": {"bool": {"must_not": [_term("k", "k1")], "should": [_term("t", "red")]}},
    "b_fmsm": {"bool": {"filter": [{"exists": {"field": "n"}}], "should": [_term("t", "fox"), _term("k", "k1"), _term("u", "red")], "minimum_should_match": 2}},
    "b_range": {"bool": {"must": [_rng("n", gte=1, lte=3), {"match_all": {}}]}},
    "b_range_b": _rng("n", gte=2, boost=2),
    "c_all": {"constant_score": {"filter": {"match_all": {}}, "boost": 3}},
    "c_none": {"constant_score": {"filter": {"match_none": {}}}},
    "c_c": {"constant_score": {"filter": {"constant_score": {"filter": _term("t", "red"), "boost": 3}}, "boost": 2}},
    "dm_one": {"dis_max": {"queries": [_match("t", "red")], "boost": 2}},
    "dm_tie1": {"dis_max": {"queries": [_match("t", "red"), _match("u", "red")], "tie_breaker": 1}},
    "fs_nest": _fs(
        query={"bool": {"should": [_match("t", "red"), _match("t", "fox")]}},
        functions=[
            {"filter": {"bool": {"must": [_term("t", "red")], "must_not": [_term("k", "k9")]}}, "weight": 2},
            {"filter": _match("t", "zebra"), "weight": 9},
            {"random_score": {"seed": 3, "field": "n"}},
        ],
        score_mode="max",
        boost_mode="avg",
    ),
    "fs_all_w": _fs(functions=[{"weight": 2}, {"weight": 3}]),
    "fs_minm": _fs(query=_match("t", "red"), weight=0.1, boost_mode="min"),
    "fs_noq": _fs(weight=2),
    "fs_rand0": _fs(query=_match("t", "red"), random_score={}),
    "nm": {"term": {"t": {"value": "red", "_name": "x"}}},
    "fs_nm": _fs(query=_match("t", "red"), functions=[{"filter": {"term": {"k": {"value": "k1", "_name": "f1"}}}, "weight": 2}], _name="top"),
}

SETS = [
    (IX1, MAP1, DOCS1, Q1),
    (IX2, {"settings": {"number_of_shards": 1, "number_of_replicas": 0}, "mappings": {"properties": PROPS2}}, DOCS2, Q2),
]


def norm(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: norm(v) for k, v in val.items()}
    if isinstance(val, list):
        return [norm(v) for v in val]
    if isinstance(val, str):
        text = re.sub(r"( in |match id |doc |docs? |document |Document |id=|docId=)\d+", r"\1N", val)
        text = re.sub(r"from \d+ to \d+", "from N to N", text)
        return re.sub(r"@[0-9a-f]{1,8}", "@H", text)
    return val


def ordered(exp: Any) -> Any:
    """Sort clauses emitted from hash maps whose order is not guaranteed."""
    if not isinstance(exp, dict) or "description" not in exp:
        return exp
    sorted_exp = {**exp, "details": [ordered(d) for d in exp["details"]]}
    if re.search(r"^(sum|max|max plus .*) of:$|No matching clause|matches for|idf, sum of|Failure to", sorted_exp["description"]):
        sorted_exp["details"].sort(key=lambda d: json.dumps(d))
    return sorted_exp


def ordered_all(resp: dict[str, Any]) -> dict[str, Any]:
    return {**resp, "explanation": ordered(resp["explanation"])} if resp.get("explanation") else resp


def first_exp_diff(a: Any, b: Any, path: str = "") -> str:
    if a is None or b is None:
        return f"{path or '/'} Q {a} | O {b}" if a != b else ""
    for key in ("value", "description"):
        if a.get(key) != b.get(key):
            return f"{path}/{key} Q {json.dumps(a.get(key))[:120]} | O {json.dumps(b.get(key))[:120]}"
    if len(a["details"]) != len(b["details"]):
        qa = [d["description"][:40] for d in a["details"]]
        oa = [d["description"][:40] for d in b["details"]]
        return f"{path}/details Q {qa} | O {oa}"
    for idx, (x, y) in enumerate(zip(a["details"], b["details"])):
        found = first_exp_diff(x, y, f"{path}/{idx}")
        if found:
            return found
    return ""


def setup_indices(base: str) -> None:
    for ix, mapping, docs, _ in SETS:
        http_call(base, "DELETE", f"/{ix}")
        st, resp = http_call(base, "PUT", f"/{ix}", mapping, timeout=20.0)
        if st != 200 or not isinstance(resp, dict) or not resp.get("acknowledged"):
            raise RuntimeError(f"create {ix} failed on {base}: {st} {resp}")
        raw = "".join(
            json.dumps({"index": {"_id": doc_id, "routing": "1"}}) + "\n" + json.dumps(doc) + "\n"
            for doc_id, doc in docs.items()
        )
        st, resp = http_call(base, "POST", f"/{ix}/_bulk?refresh=true", raw, timeout=20.0)
        if st != 200 or not isinstance(resp, dict) or resp.get("errors"):
            raise RuntimeError(f"bulk {ix} failed on {base}: {st} {str(resp)[:400]}")
        http_call(base, "POST", f"/{ix}/_forcemerge?max_num_segments=1", timeout=20.0)
        http_call(base, "POST", f"/{ix}/_refresh", timeout=20.0)


def explain_one(base: str, job: tuple[str, str, dict[str, Any], str | None]) -> dict[str, Any]:
    ix, _, query, doc_id = job
    if doc_id is None:
        st, resp = http_call(base, "POST", f"/{ix}/_validate/query?explain=true", {"query": query}, timeout=20.0)
        entry = (resp.get("explanations") or [resp])[0] if isinstance(resp, dict) else {"error": resp}
        return norm(
            {
                "status": st,
                "matched": resp.get("valid") if isinstance(resp, dict) else None,
                "explanation": {"value": 0, "description": str(entry.get("explanation") or entry.get("error") or entry), "details": []},
            }
        )
    st, resp = http_call(base, "POST", f"/{ix}/_explain/{doc_id}?routing=1", {"query": query}, timeout=20.0)
    if isinstance(resp, dict) and "matched" in resp:
        return ordered_all(norm({"status": st, "matched": resp.get("matched"), "explanation": resp.get("explanation")}))
    err = resp.get("error", {}) if isinstance(resp, dict) else resp
    cause = err.get("root_cause", err) if isinstance(err, dict) else err
    return norm({"status": st, "error": cause})


def run(quorix_url: str, opensearch_url: str, only: str | None = None, workers: int = 4) -> SuiteResult:
    result = SuiteResult(name="explain")
    urls = (quorix_url.rstrip("/"), opensearch_url.rstrip("/"))
    jobs = [
        (ix, name, query, doc_id)
        for ix, _, docs, queries in SETS
        for name, query in queries.items()
        if not only or only in name
        for doc_id in [None, *docs]
    ]
    try:
        setup_indices(urls[0])
        setup_indices(urls[1])
        grouped_diffs: dict[str, tuple[list[str | None], str]] = {}
        result.total = len(jobs)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            q_results = list(pool.map(lambda j: explain_one(urls[0], j), jobs))
            o_results = list(pool.map(lambda j: explain_one(urls[1], j), jobs))
        for job, a, b in zip(jobs, q_results, o_results):
            if a == b:
                continue
            what = "text" if job[3] is None else "explain"
            case = f"{job[1]} {what}"
            if a.get("status") != b.get("status"):
                reason = f"status Q {a.get('status')} | O {b.get('status')}"
            else:
                ea = a.get("explanation") or {"value": a.get("error"), "description": "", "details": []}
                eb = b.get("explanation") or {"value": b.get("error"), "description": "", "details": []}
                reason = first_exp_diff(ea, eb) or f"matched Q {a.get('matched')} | O {b.get('matched')}"
            docs_list, first_reason = grouped_diffs.get(case, ([], reason))
            docs_list.append(job[3])
            grouped_diffs[case] = (docs_list, first_reason)
        for case, (docs_list, reason) in grouped_diffs.items():
            result.add_diff(case, f"docs={docs_list} {reason}")
    finally:
        for base in urls:
            for ix, _, _, _ in SETS:
                http_call(base, "DELETE", f"/{ix}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare _validate/query and _explain trees.")
    parser.add_argument("--quorix", required=True)
    parser.add_argument("--opensearch", required=True)
    parser.add_argument("--only", default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    res = run(args.quorix, args.opensearch, only=args.only, workers=args.workers)
    for case, reason in sorted(res.diffs.items()):
        print(f"DIFF {case}: {reason}")
    print(f"{res.name}: {res.total} checks, {len(res.diffs)} differing query groups")
    raise SystemExit(1 if res.diffs else 0)


if __name__ == "__main__":
    main()
