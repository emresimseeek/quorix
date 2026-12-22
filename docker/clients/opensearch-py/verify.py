import os
from opensearchpy import (
    AuthenticationException,
    ConflictError,
    NotFoundError,
    OpenSearch,
    RequestError,
    helpers,
)

url = os.environ.get("QUORIX_URL", "https://quorix:9200")
user = os.environ.get("QUORIX_USER", "admin")
password = os.environ.get("QUORIX_PASSWORD", "QuorixTest!123")

client = OpenSearch(
    hosts=[url],
    http_auth=(user, password),
    http_compress=True,
    use_ssl=url.startswith("https"),
    verify_certs=False,
    ssl_show_warn=False,
    sniff_on_start=True,
)

info = client.info()
assert info["version"]["distribution"] == "opensearch"
assert info["version"]["number"] == "3.10.1"
assert info["version"]["lucene_version"] == "10.6.0"

index = "ci-client-py"
actions = [
    {"_index": index, "_id": "1", "_source": {"service": "api", "latency_ms": 12}},
    {"_index": index, "_id": "2", "_source": {"service": "web", "latency_ms": 28}},
]
ok, errors = helpers.bulk(client, actions, refresh=True)
assert ok == 2 and not errors

res = client.search(
    index=index,
    body={
        "query": {"match_all": {}},
        "aggs": {"latency_avg": {"avg": {"field": "latency_ms"}}},
    },
    headers={"X-Opaque-Id": "ci-py-search"},
)
assert res["hits"]["total"]["value"] >= 2

# SQL & PPL
sql_res = client.transport.perform_request(
    "POST", "/_plugins/_sql", body={"query": f"SELECT service FROM `{index}` LIMIT 2"}
)
assert len(sql_res["datarows"]) >= 1
ppl_res = client.transport.perform_request(
    "POST", "/_plugins/_ppl", body={"query": f"source=`{index}` | head 2"}
)
assert len(ppl_res["datarows"]) >= 1

# PIT lifecycle
pit = client.create_pit(index=index, params={"keep_alive": "1m"})
client.delete_pit(body={"pit_id": [pit["pit_id"]]})

# Typed exception checks
for fn, exc_cls in [
    (lambda: client.search(index=index, body={"query": {"bad_clause": {}}}), RequestError),
    (lambda: client.search(index="nonexistent-ci-client-py"), NotFoundError),
    (lambda: client.create(index=index, id="1", body={"service": "dup"}), ConflictError),
]:
    try:
        fn()
        raise AssertionError(f"expected {exc_cls.__name__}")
    except exc_cls:
        pass

bad_client = OpenSearch(
    hosts=[url],
    http_auth=(user, "wrong-password"),
    use_ssl=url.startswith("https"),
    verify_certs=False,
    ssl_show_warn=False,
)
try:
    bad_client.info()
    raise AssertionError("expected AuthenticationException")
except AuthenticationException:
    pass

print("opensearch-py E2E PASSED")
