#!/usr/bin/env python3
"""Unmodified official opensearch-py E2E smoke suite against live Quorix."""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from typing import Any

from opensearchpy import OpenSearch, exceptions, helpers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run unmodified opensearch-py E2E smoke tests against Quorix."
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("QUORIX_URL", "http://127.0.0.1:9200"),
        help="Target Quorix HTTP endpoint (default: $QUORIX_URL or http://127.0.0.1:9200)",
    )
    return parser.parse_args()


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run_smoke(url: str) -> None:
    client = OpenSearch(
        hosts=[url],
        use_ssl=url.startswith("https://"),
        verify_certs=False,
        timeout=15,
        max_retries=2,
        retry_on_timeout=True,
    )

    suffix = uuid.uuid4().hex[:8]
    index_name = f"quorix-py-smoke-{suffix}"
    dynamic_index = f"quorix-py-dyn-{suffix}"

    try:
        # 1. Cluster root info & Lucene 10.6.0 compatibility handshake
        info: dict[str, Any] = client.info()
        version = info.get("version", {})
        assert_true(
            version.get("distribution") == "opensearch",
            f"expected distribution=opensearch, got {version!r}",
        )
        assert_true(
            version.get("number") == "3.10.1",
            f"expected version.number=3.10.1, got {version!r}",
        )
        assert_true(
            version.get("lucene_version") == "10.6.0",
            f"expected lucene_version=10.6.0, got {version!r}",
        )
        print("[PASS] 1. info() handshake (opensearch 3.10.1 / lucene 10.6.0)")

        # 2. Explicit index creation + dynamic mapping auto-creation on first write
        create_resp = client.indices.create(
            index=index_name,
            body={
                "settings": {"number_of_shards": 1, "number_of_replicas": 0},
                "mappings": {
                    "properties": {
                        "title": {"type": "text"},
                        "category": {"type": "keyword"},
                        "price": {"type": "long"},
                        "in_stock": {"type": "boolean"},
                    }
                },
            },
        )
        assert_true(
            bool(create_resp.get("acknowledged")),
            f"expected acknowledged=true from indices.create, got {create_resp!r}",
        )

        dyn_resp = client.index(
            index=dynamic_index,
            id="dyn-1",
            body={"title": "dynamic mapping doc", "count": 7, "active": True},
        )
        assert_true(
            dyn_resp.get("result") == "created",
            f"expected dynamic index created, got {dyn_resp!r}",
        )
        print("[PASS] 2. indices.create() & dynamic mapping auto-creation")

        # 3. Bulk NDJSON ingestion via both client.bulk and helpers.bulk
        bulk_body = [
            {"index": {"_index": index_name, "_id": "b1"}},
            {"title": "rust search engine", "category": "books", "price": 40, "in_stock": True},
            {"index": {"_index": index_name, "_id": "b2"}},
            {"title": "distributed systems guide", "category": "books", "price": 60, "in_stock": True},
            {"index": {"_index": index_name, "_id": "b3"}},
            {"title": "mechanical keyboard", "category": "hardware", "price": 120, "in_stock": False},
        ]
        bulk_resp = client.bulk(body=bulk_body)
        assert_true(not bulk_resp.get("errors"), f"client.bulk returned errors: {bulk_resp!r}")

        helper_actions = [
            {
                "_index": index_name,
                "_id": "b4",
                "_source": {
                    "title": "rust async networking",
                    "category": "books",
                    "price": 35,
                    "in_stock": True,
                },
            },
            {
                "_index": index_name,
                "_id": "b5",
                "_source": {
                    "title": "ergonomic mouse",
                    "category": "hardware",
                    "price": 80,
                    "in_stock": True,
                },
            },
        ]
        ok_count, helper_errors = helpers.bulk(client, helper_actions)
        assert_true(ok_count == 2 and not helper_errors, f"helpers.bulk failed: {ok_count}, {helper_errors}")
        print("[PASS] 3. client.bulk() & helpers.bulk() multi-doc NDJSON ingest")

        # 4. Refresh index
        client.indices.refresh(index=index_name)
        client.indices.refresh(index=dynamic_index)
        print("[PASS] 4. indices.refresh()")

        # 5. _doc CRUD + optimistic concurrency (if_seq_no + if_primary_term) + 409 + 404
        idx_resp = client.index(
            index=index_name,
            id="crud-1",
            body={"title": "initial rust doc", "category": "books", "price": 25, "in_stock": True},
        )
        assert_true(idx_resp.get("result") == "created", f"unexpected index result: {idx_resp!r}")
        seq_no = idx_resp["_seq_no"]
        primary_term = idx_resp["_primary_term"]

        assert_true(client.exists(index=index_name, id="crud-1"), "exists() should return True")
        get_resp = client.get(index=index_name, id="crud-1")
        assert_true(get_resp.get("found") is True, f"get() expected found=true: {get_resp!r}")
        assert_true(
            get_resp["_source"]["title"] == "initial rust doc",
            f"unexpected _source: {get_resp!r}",
        )

        # Valid update with current if_seq_no / if_primary_term
        upd_resp = client.update(
            index=index_name,
            id="crud-1",
            if_seq_no=seq_no,
            if_primary_term=primary_term,
            body={"doc": {"price": 30, "title": "updated rust doc"}},
        )
        assert_true(
            upd_resp.get("result") in ("updated", "noop"),
            f"unexpected update result: {upd_resp!r}",
        )
        new_seq_no = upd_resp["_seq_no"]
        assert_true(new_seq_no > seq_no, f"expected _seq_no to advance: {seq_no} -> {new_seq_no}")

        # Stale if_seq_no must raise 409 ConflictError
        conflict_raised = False
        try:
            client.update(
                index=index_name,
                id="crud-1",
                if_seq_no=seq_no,
                if_primary_term=primary_term,
                body={"doc": {"price": 999}},
            )
        except exceptions.ConflictError:
            conflict_raised = True
        assert_true(conflict_raised, "expected ConflictError (409) on stale if_seq_no")

        # Delete & verify 404 NotFoundError
        del_resp = client.delete(index=index_name, id="crud-1")
        assert_true(del_resp.get("result") == "deleted", f"unexpected delete result: {del_resp!r}")

        not_found_raised = False
        try:
            client.get(index=index_name, id="crud-1")
        except exceptions.NotFoundError:
            not_found_raised = True
        assert_true(not_found_raised, "expected NotFoundError (404) on deleted doc")
        print("[PASS] 5. _doc CRUD + optimistic concurrency (409) + delete (404)")

        # 6. Search: match, bool, range, sort, _source filtering, from/size, 400 error
        client.indices.refresh(index=index_name)

        match_res = client.search(
            index=index_name,
            body={"query": {"match": {"title": "rust"}}},
        )
        assert_true(
            match_res["hits"]["total"]["value"] == 2,
            f"match expected 2 hits, got {match_res!r}",
        )

        bool_res = client.search(
            index=index_name,
            body={
                "query": {
                    "bool": {
                        "must": [{"match": {"title": "rust"}}],
                        "should": [{"term": {"category": "books"}}],
                        "filter": [{"range": {"price": {"gte": 30, "lte": 50}}}],
                        "must_not": [{"term": {"in_stock": False}}],
                    }
                },
                "sort": [{"price": {"order": "asc"}}],
                "_source": ["title", "price"],
                "from": 0,
                "size": 10,
            },
        )
        hits = bool_res["hits"]["hits"]
        assert_true(len(hits) == 2, f"bool+range+sort expected 2 hits, got {bool_res!r}")
        prices = [h["_source"]["price"] for h in hits]
        assert_true(prices == [35, 40], f"expected sorted prices [35, 40], got {prices!r}")
        assert_true("category" not in hits[0]["_source"], "_source filter leaked 'category'")

        bad_query_raised = False
        try:
            client.search(
                index=index_name,
                body={"query": {"definitely_not_a_real_query": {"foo": "bar"}}},
            )
        except exceptions.RequestError:
            bad_query_raised = True
        assert_true(bad_query_raised, "expected RequestError (400) on invalid query DSL")
        print("[PASS] 6. search() (match, bool, range, sort, _source, from/size, 400)")

        # 7. Cleanup indices
        del_idx = client.indices.delete(index=index_name)
        assert_true(bool(del_idx.get("acknowledged")), f"delete index not acknowledged: {del_idx!r}")
        client.indices.delete(index=dynamic_index)
        print("[PASS] 7. indices.delete() cleanup")
    finally:
        for idx in (index_name, dynamic_index):
            try:
                client.indices.delete(index=idx)
            except exceptions.OpenSearchException:
                pass


def main() -> int:
    args = parse_args()
    run_smoke(args.url)
    print(f"\nopensearch-py E2E smoke suite PASSED against {args.url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
