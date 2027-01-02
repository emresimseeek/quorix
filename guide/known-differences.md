# Known Differences from OpenSearch 3.10.1

Quorix answers are compared with OpenSearch 3.10.1 before each release. This page summarizes the most important differences; see [CHANGELOG.md#known-differences](../CHANGELOG.md#known-differences) for the complete list.

## Storage, snapshots, and plugins

- Quorix uses its own segment format. It cannot read OpenSearch data directories or restore OpenSearch snapshots directly. Use `quorix migrate snapshot-import` or `quorix migrate reindex` instead.
- JVM plugins do not load.
- Security Analytics (`/_plugins/_security_analytics/*`) is excluded from default builds and `_cat/plugins`, and returns HTTP `501`.
- Pull-based Kafka ingestion (`index.ingestion_source.*`) is not implemented and returns HTTP `501`.
- `index.derived_source.enabled: true` is accepted with a `Warning: 299` header while `_source` stays stored normally.
- `index.codec` (including `best_compression`) is accepted and returned, but stored fields use the same compression for every codec.
- Star trees cannot be created over REST yet: `mappings.composite` is rejected with HTTP `400` (`mapper_parsing_exception`), while `index.composite_index` and `index.append_only.enabled` alone are accepted and stored without effect (aggregations return the same answers without pre-aggregation speed).
- OpenSearch Dashboards system index endpoints (`/_opensearch_dashboards/*`) do not exist.

## Vector, ML, and hybrid search

- Machine learning models run over remote connectors only. On-node model execution, training, tools, and agents under `/_plugins/_ml` are refused.
- `knn_vector` `method.parameters.encoder` (`sq`, `pq`, `binary`) is rejected with HTTP `400`; use `compression_level` (`1x` to `32x`).
- `knn_vector` `mode: on_disk` runs quantized HNSW with exact FP32 rescoring from `.qseg` rather than DiskANN `.qvec`. `data_type: byte` is stored as `f32` for segment compatibility with `1.2.1`. `method.name: ivf` and `flat` build HNSW.
- A `knn` query returns at most `k` hits per shard for every engine (OpenSearch `faiss` without memory-optimized search can return up to `k` per segment).
- A `hybrid` query without a search pipeline fuses with `min_max` and `arithmetic_mean` instead of returning raw marker scores. With `explain: true`, fused scores are kept unmutated.

## Analysis and text queries

- `icu_tokenizer` and `thai` use ICU4X dictionaries instead of ICU4J/JDK dictionaries, so word boundaries can differ in Japanese, Chinese, Thai, Lao, Khmer, and Myanmar text.
- Up to `1.3.0`, `query_string` wildcard and fuzzy terms containing Turkish uppercase dotted `İ` or dotless `I` (such as `İstan*`, `Iğd*`, `İstanbl~1`, `Iğdr~1`) return `0` hits on a `turkish`-analyzed field. `match` queries with `İ` and `I` work as expected.
- Indices created before `1.3.1` keep the previous analysis behavior for `html_strip`, `pattern_replace`, `truncate`, `length`, `uax_url_email`, and `search_as_you_type` at both write and query time; reindex them into a new index to adopt the updated behavior. An index created by `1.3.1` and opened by `1.3.0` is written with the previous analysis there.

## SQL, PPL, and scripting

- PPL rejects unknown or subsystem-specific functions (such as scalar `match`, `match_phrase`, `multi_match`, `json_append`, `json_delete`, `json_extend`, and `json_set`) with HTTP `400` `SemanticCheckException` instead of returning `null`.
- PPL keeps some extensions (such as `len`, `char_length`, `initcap`, `startswith`, `endswith`, `contains`, `case(...)`, `stddev`) that OpenSearch 3.10.1 with Calcite rejects.
- SQL `NOT (field = value)` and a `NOT IN` list of up to three strings leave out rows where the field is null or missing; OpenSearch keeps them. Integer lists and longer string lists keep them in both. Add `OR field IS NULL` to keep them always.
- SQL `!=` on a numeric field with several values matches when no value is equal; OpenSearch matches when any value differs.
- Painless omits rarely used Java classes (`Bidi`, `BreakIterator`, `Collator`, `Normalizer`, `AttributedString`, `ChoiceFormat`, `MessageFormat`, `Currency`, `Formatter`, `DateTimeFormatterBuilder`, `ZoneRules`, `Spliterator`, `Character.UnicodeBlock`, `Character.UnicodeScript`, `StackTraceElement`, and non-ISO calendars).

## Security, errors, and smaller differences

- With field rules or masking, `collapse` with `inner_hits` on a masked field returns HTTP `400`.
- `composite` pagination with `[date_histogram, terms(keyword), terms(boolean)]` returns the lexicographically next bucket after `after` (for example `(1459044000000, "beta", false)` after `(1459044000000, "alpha", true)`), whereas OpenSearch 3.10.1 skips that bucket on both 1- and 2-shard indices.
- Error messages can differ in wording while HTTP status and error type match. Some invalid requests that OpenSearch answers with HTTP `500` return HTTP `400`.
- Scores, distances, and `explain` text can differ in the last digit.
- `HEAD` responses omit `Content-Length`, `refresh=wait_for` refreshes immediately, and `_tasks` omits child tasks.
- Allocation awareness (`cluster.routing.allocation.awareness.*`) is accepted without effect.
