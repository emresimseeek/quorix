"""Compare geo_point and geo_shape queries, sorts, and aggregations against OpenSearch."""

from __future__ import annotations

import json
from typing import Any

from common import Pair, SuiteResult, run_standalone

INDEX = "/tmp_trial_gq"

GEO_POINTS = [
    "52.5,13.4",
    "52.03125,12.65625",
    "41.0,29.0",
    "40.9,28.9",
    "0,0",
    "0,180",
    "0,-180",
    "10,179.5",
    "10,-179.5",
    "89.9,10",
    "-90,0",
    "u33",
    ["1,1", "50,10"],
    None,
    "u33dc0",
    "-33.8,151.2",
]

POINT_INPUTS = [
    '"52,13"',
    '"u33"',
    '"u33dc0"',
    "[13,52]",
    "[13,52,5]",
    '["13","52"]',
    '{"lat":52,"lon":13}',
    '{"lat":"52","lon":"13"}',
    '{"geohash":"u33"}',
    '{"lat":52}',
    '{"lat":52,"lon":13,"x":1}',
    '"POINT (13 52)"',
    '"POINT (13"',
    '{"type":"Point","coordinates":[13,52]}',
    '"91,13"',
    '"52,181"',
    '"x"',
    "5",
    "null",
    '"52,13,4"',
    "[]",
    "{}",
    '"U33"',
    '"52;13"',
]

BOX_CASES: dict[str, dict[str, Any]] = {
    "tr bl": {"top_right": "60,30", "bottom_left": "40,10"},
    "hash cell": {"top_left": "u33", "bottom_right": "u33"},
    "hash": {"top_left": "u3", "bottom_right": "u0"},
    "wkt": {"wkt": "BBOX (10, 30, 60, 40)"},
    "wkt lower": {"wkt": "bbox (10, 30, 60, 40)"},
    "wkt bad": {"wkt": "POINT (1 2)"},
    "wkt and more": {"wkt": "BBOX (10, 30, 60, 40)", "top": 1},
    "edges": {"top": 60, "left": 10, "bottom": 40, "right": 30},
    "dateline": {"top": 20, "left": 170, "bottom": 0, "right": -170},
    "world": {"top": 90, "left": -180, "bottom": -90, "right": 180},
    "flat": {"top": 40, "left": 10, "bottom": 40, "right": 30},
    "upside": {"top": 30, "left": 10, "bottom": 40, "right": 30},
    "missing": {"top": 60, "left": 10, "bottom": 40},
    "one corner": {"top_left": "60,10"},
    "unknown": {"top": 60, "left": 10, "bottom": 40, "right": 30, "x": 1},
    "tl and top": {"top_left": "60,10", "bottom_right": "40,30", "top": 50},
    "out": {"top": 95, "left": 10, "bottom": 40, "right": 30},
    "empty": {},
}

DIST_CASES: dict[str, dict[str, Any]] = {
    "no field": {"distance": "1km"},
    "no distance": {"g": "1,1"},
    "bad distance": {"distance": "x", "g": "1,1"},
    "negative": {"distance": -1, "g": "1,1"},
    "zero": {"distance": 0, "g": "1,1"},
    "number": {"distance": 100000, "g": "52,13"},
    "unit": {"distance": 100, "unit": "km", "g": "52,13"},
    "unit bad": {"distance": 100, "unit": "foo", "g": "52,13"},
    "mi": {"distance": "60mi", "g": "52,13"},
    "plane": {"distance": "100km", "distance_type": "plane", "g": "52,13"},
    "type bad": {"distance": "100km", "distance_type": "foo", "g": "52,13"},
    "field.lat": {"distance": "100km", "g.lat": 52, "g.lon": 13},
    "field.geohash": {"distance": "100km", "g.geohash": "u33"},
    "two": {"distance": "1km", "g": "1,1", "h": "1,1"},
    "coerce": {"distance": "9000km", "g": "91,13", "validation_method": "COERCE"},
    "ignore": {"distance": "9000km", "g": "91,13", "validation_method": "IGNORE_MALFORMED"},
    "unmapped": {"distance": "1km", "nope": "1,1"},
    "unmapped ok": {"distance": "1km", "nope": "1,1", "ignore_unmapped": True},
    "keyword": {"distance": "1km", "k": "1,1"},
    "shape field": {"distance": "100km", "s": "52,13"},
    "unknown": {"distance": "1km", "g": "1,1", "foo": 1},
    "dateline": {"distance": "200km", "g": "10,180"},
    "pole": {"distance": "200km", "g": "90,100"},
}

POLY_CASES: dict[str, dict[str, Any]] = {
    "few": {"points": ["1,1", "2,2"]},
    "closed": {"points": ["60,10", "60,30", "40,30", "40,10", "60,10"]},
    "open": {"points": ["60,10", "60,30", "40,30", "40,10"]},
    "none": {"points": []},
    "not list": {"points": "1,1"},
    "unknown": {"points": ["60,10", "60,30", "40,30"], "x": 1},
    "missing": {},
    "dateline": {"points": ["20,170", "20,-170", "-5,-170", "-5,170"]},
}

SORT_OPT_CASES: dict[str, dict[str, Any]] = {
    "asc": {"g": "52,13"},
    "desc m": {"g": "52,13", "order": "desc", "unit": "m"},
    "many": {"g": ["52,13", "0,0"]},
    "many geohash": {"g": ["u33", "s00"]},
    "mode": {"g": "0,0", "mode": "max"},
    "mode bad": {"g": "0,0", "mode": "sum"},
    "unit bad": {"g": "0,0", "unit": "x"},
    "type": {"g": "0,0", "distance_type": "plane"},
    "ignore_unmapped": {"nope": "0,0", "ignore_unmapped": True},
    "unmapped": {"nope": "0,0"},
    "none": {"order": "asc"},
    "coerce": {"g": "91,0", "validation_method": "COERCE"},
    "flat list": {"g": [13, 52]},
    "flat list 3": {"g": [13, 52, 1]},
    "pairs": {"g": [[13, 52], [0, 0]]},
    "keyword": {"k": "0,0"},
    "objects": {"g": [{"lat": 1, "lon": 2}, "u33"]},
    "unknown": {"g": "0,0", "foo": 2},
}


def run(quorix_url: str, opensearch_url: str, only: str | None = None) -> SuiteResult:
    pair = Pair(quorix_url, opensearch_url, name="geoquery", only=only)

    def search(name: str, query: dict[str, Any], **extra: Any) -> None:
        pair(name, "POST", f"{INDEX}/_search", {"query": query, "size": 20, "_source": False, "sort": ["_doc"], **extra}, drop=("took",))

    def agg(name: str, aggs: dict[str, Any]) -> None:
        pair(f"aggs {name}", "POST", f"{INDEX}/_search", {"size": 0, "aggs": {"a": aggs}}, drop=("took",))

    try:
        for base in pair.urls:
            pair.call(base, "DELETE", INDEX)
            pair.call(
                base,
                "PUT",
                INDEX,
                {"mappings": {"properties": {"g": {"type": "geo_point"}, "s": {"type": "geo_shape"}, "k": {"type": "keyword"}}}},
            )
            for i, g in enumerate(GEO_POINTS):
                shape = None
                if isinstance(g, str) and "," in g:
                    lat, lon = g.split(",")
                    shape = {"type": "point", "coordinates": [float(lon), float(lat)]}
                pair.call(base, "PUT", f"{INDEX}/_doc/{i}", {"g": g, "s": shape, "k": f"k{i % 3}"})
            pair.call(base, "POST", f"{INDEX}/_refresh")

        for raw in POINT_INPUTS:
            val = json.loads(raw)
            search(f"distance {raw}", {"geo_distance": {"distance": "100km", "g": val}})
            search(f"sort {raw}", {"match_all": {}}, sort=[{"_geo_distance": {"g": val, "unit": "km"}}, "_doc"])
            pair(
                f"agg {raw}",
                "POST",
                f"{INDEX}/_search",
                {"size": 0, "aggs": {"a": {"geo_distance": {"field": "g", "origin": val, "unit": "km", "ranges": [{"to": 100}, {"from": 100, "to": 1000}]}}}},
                drop=("took",),
            )
            search(f"bbox tl {raw}", {"geo_bounding_box": {"g": {"top_left": val, "bottom_right": {"lat": 40, "lon": 30}}}})
            search(f"bbox br {raw}", {"geo_bounding_box": {"g": {"top_left": {"lat": 60, "lon": 10}, "bottom_right": val}}})
            search(f"polygon {raw}", {"geo_polygon": {"g": {"points": [val, [30, 40], [10, 30]]}}})

        for name, body in BOX_CASES.items():
            search(f"box {name}", {"geo_bounding_box": {"g": body}})
            search(f"box coerce {name}", {"geo_bounding_box": {"g": body, "validation_method": "COERCE"}})
            search(f"box ignore {name}", {"geo_bounding_box": {"g": body, "validation_method": "IGNORE_MALFORMED"}})

        for name, opt in {
            "type": {"type": "indexed"},
            "type bad": {"type": "foo"},
            "method bad": {"validation_method": "foo"},
            "unknown": {"foo": 1},
            "name": {"_name": "n"},
        }.items():
            search(f"box opt {name}", {"geo_bounding_box": {"g": {"top": 60, "left": 10, "bottom": 40, "right": 30}, **opt}})

        for name, body in DIST_CASES.items():
            search(f"dist {name}", {"geo_distance": body})

        for name, body in POLY_CASES.items():
            search(f"poly {name}", {"geo_polygon": {"g": body}})

        for name, body in SORT_OPT_CASES.items():
            search(f"sortopt {name}", {"match_all": {}}, sort=[{"_geo_distance": body}, "_doc"])

        for prec in (0, 1, 5, 12, 13, "10km", "x", "1m"):
            agg(f"geohash {prec}", {"geohash_grid": {"field": "g", "precision": prec}})
        for prec in (0, 1, 8, 29, 30, "x"):
            agg(f"geotile {prec}", {"geotile_grid": {"field": "g", "precision": prec}})

        for bounds in (
            {"top_left": "60,10", "bottom_right": "40,30"},
            {"top_left": "u3", "bottom_right": "u0"},
            {"wkt": "BBOX (10, 30, 60, 40)"},
            {"top": 20, "left": 170, "bottom": 0, "right": -170},
        ):
            agg(f"bounds {json.dumps(bounds)}", {"geohash_grid": {"field": "g", "precision": 3, "bounds": bounds}})
            agg(f"tile bounds {json.dumps(bounds)}", {"geotile_grid": {"field": "g", "precision": 5, "bounds": bounds}})

        agg("geo_bounds", {"geo_bounds": {"field": "g"}})
        agg("geo_bounds no wrap", {"geo_bounds": {"field": "g", "wrap_longitude": False}})
        agg("centroid", {"geo_centroid": {"field": "g"}})
        agg("bounds missing", {"geo_bounds": {"field": "g", "missing": "u33"}})
        agg("size", {"geohash_grid": {"field": "g", "precision": 2, "size": 2}})
        agg("composite", {"composite": {"sources": [{"a": {"geotile_grid": {"field": "g", "precision": 4}}}]}})
        agg("keyed", {"geo_distance": {"field": "g", "origin": "0,0", "keyed": True, "ranges": [{"to": 1000000}, {"key": "x", "from": 5}]}})
        agg("plane", {"geo_distance": {"field": "g", "origin": "0,0", "distance_type": "plane", "ranges": [{"to": 1000000}]}})
        agg("no origin", {"geo_distance": {"field": "g", "ranges": [{"to": 1}]}})
        agg("terms", {"terms": {"field": "g"}})
        agg("cardinality", {"cardinality": {"field": "g"}})
        agg("value_count", {"value_count": {"field": "g"}})
        agg("missing", {"missing": {"field": "g"}})
        agg("max", {"max": {"field": "g"}})

        search("exists", {"exists": {"field": "g"}})
        search("term", {"term": {"g": "52,13"}})
        search("match", {"match": {"g": "52,13"}})
        search("range", {"range": {"g": {"gte": "1,1"}}})
        search("distance_feature", {"distance_feature": {"field": "g", "origin": "u33", "pivot": "100km"}}, sort=["_score", "_doc"])
        search("distance_feature list", {"distance_feature": {"field": "g", "origin": [13, 52], "pivot": "100km"}}, sort=["_score", "_doc"])
        search("gauss", {"function_score": {"gauss": {"g": {"origin": "u33", "scale": "100km", "offset": "1km"}}}}, sort=["_score", "_doc"])
        search("gauss bad", {"function_score": {"gauss": {"g": {"origin": "x", "scale": "100km"}}}})
        search("exp list", {"function_score": {"exp": {"g": {"origin": [13, 52], "scale": "100km", "decay": 0.3}}}}, sort=["_score", "_doc"])

        for wkt in (
            "POINT (13.4 52.5)",
            "POLYGON ((10 40, 30 40, 30 60, 10 60, 10 40))",
            "BBOX (10, 30, 60, 40)",
            "LINESTRING (1 1, 60 60)",
        ):
            for rel in ("intersects", "within", "contains", "disjoint"):
                search(f"shape {wkt} {rel}", {"geo_shape": {"g": {"shape": wkt, "relation": rel}}})
                search(f"shape s {wkt} {rel}", {"geo_shape": {"s": {"shape": wkt, "relation": rel}}})

        search("sorted by g", {"match_all": {}}, sort=["g"])
        search("collapse", {"match_all": {}}, collapse={"field": "g"})
        search("highlight", {"match_all": {}}, fields=["g", {"field": "g", "format": "wkt"}], stored_fields=["g"])
    finally:
        for base in pair.urls:
            pair.call(base, "DELETE", INDEX)
    return pair.result


if __name__ == "__main__":
    run_standalone("geoquery", run)
