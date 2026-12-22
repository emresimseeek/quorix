import assert from "node:assert/strict";
import { Client, errors } from "@opensearch-project/opensearch";

const url = process.env.QUORIX_URL ?? "https://quorix:9200";
const user = process.env.QUORIX_USER ?? "admin";
const password = process.env.QUORIX_PASSWORD ?? "QuorixTest!123";

const parsed = new URL(url);
parsed.username = user;
parsed.password = password;

const client = new Client({
  node: parsed.toString(),
  compression: "gzip",
  ssl: { rejectUnauthorized: false },
});

const info = await client.info();
assert.equal(info.body.version.distribution, "opensearch");
assert.equal(info.body.version.number, "3.10.1");
assert.equal(info.body.version.lucene_version, "10.6.0");

const index = "ci-client-js";
const bulk = await client.bulk({
  refresh: true,
  body: [
    { index: { _index: index, _id: "1" } },
    { service: "api", latency_ms: 14 },
    { create: { _index: index, _id: "2" } },
    { service: "web", latency_ms: 26 },
  ],
});
assert.equal(bulk.body.errors, false);

const search = await client.search(
  {
    index,
    body: {
      query: { match_all: {} },
      aggs: { latency_avg: { avg: { field: "latency_ms" } } },
    },
  },
  { headers: { "X-Opaque-Id": "ci-js-search" } }
);
assert.ok(search.body.hits.total.value >= 2);
assert.equal(search.headers["x-opaque-id"], "ci-js-search");

await assert.rejects(
  () => client.search({ index: "nonexistent-ci-client-js" }),
  (err) => err instanceof errors.ResponseError && err.meta.statusCode === 404
);

console.log("opensearch-js E2E PASSED");
