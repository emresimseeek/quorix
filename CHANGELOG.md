# Changelog

All notable changes to Quorix will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Graceful shutdown (`SIGTERM`) could hang past the termination grace period after flushing indices when a cancelled
  background merge was still inside a segment file write (`write_segment` or `discard_segment`) holding the shard file
  gate. `shutdown_all_wals` now uses `try_write()` on the file gate instead of blocking while shard removal and reopen
  paths keep blocking
  ([#411](https://github.com/emresimseeek/quorix/issues/411)).
- A node whose `metadata.qwal` was owned by another UID while readable and writable by this process (for example via
  Kubernetes `fsGroup`) failed to start when `fchmod(0600)` returned `EPERM`. It now logs a warning and starts; files
  that cannot be opened read-write still refuse startup
  ([#410](https://github.com/emresimseeek/quorix/issues/410)).
- A node whose `cluster_uuid` file was damaged or unreadable silently generated and overwrote a new cluster UUID on
  startup instead of refusing to start like `node_id`. It now fails with an error and leaves the file untouched
  ([#409](https://github.com/emresimseeek/quorix/issues/409)).
- Abandoned or cancelled `_search`, `_update_by_query`, and `_reindex` requests running Painless scripts with long loops
  kept executing until the end of the current 1,024-document batch. Script execution now checks task cancellation at
  entry and every 4,096 loop iterations (uncatchable by `try/catch`) across filter, score, `function_score`,
  `minimum_should_match`, sort, aggregation, and by-query update scripts
  ([#407](https://github.com/emresimseeek/quorix/issues/407)).
- SQL and PPL scan pushdown now follows OpenSearch 3.10.1 semantics: `CAST` and `TRY_CAST` are no longer stripped,
  multi-valued fields (`=`, `!=`, `NOT`, `IN`, `NOT IN`, ranges) and `text` fields are pushed as `Exact` so DataFusion
  does not re-filter against a single element or raw text, `=`/`!=`/`IN`/`NOT IN` on `text` fields with a `.keyword`
  subfield target `<field>.keyword`, SQL `!=` excludes null/missing/empty values, exact row-count statistics are disabled
  whenever a `LIMIT` is pushed into a scan, `SUM(...) OVER (...)` is no longer rewritten to
  `COALESCE(SUM(...), 0) OVER (...)`, and SQL `match`, `match_phrase`, and `match_phrase_prefix` now match tokenized
  words and phrases instead of unescaped `LIKE` substrings
  ([#402](https://github.com/emresimseeek/quorix/issues/402)).
- Painless String.lastIndexOf(int codePoint, int fromIndex) now searches backward up to `fromIndex` in UTF-16 code
  units instead of searching forward from `fromIndex`
  ([#403](https://github.com/emresimseeek/quorix/issues/403)).
- bucket_sort now preserves the requested bucket order for keyed `range`, `date_range`, `ip_range`, `filters`, and
  `geo_distance` aggregations instead of re-sorting the result keys alphabetically
  ([#404](https://github.com/emresimseeek/quorix/issues/404)).
- `_bulk?refresh=true` omitted `"forced_refresh": true` on `noop` `update` items, whereas OpenSearch 3.10.1 includes it
  ([#400](https://github.com/emresimseeek/quorix/issues/400)).
- Documents dropped by an ingest pipeline returned `_version: 0`, `_seq_no: -1`, and `_primary_term: 0` on single-document
  writes and `_bulk`. They now return `_version: -3`, `result: "noop"`, zero shards, and omit `_seq_no` and
  `_primary_term`, matching OpenSearch 3.10.1
  ([#399](https://github.com/emresimseeek/quorix/issues/399)).
- `_reindex` returned `parsing_exception` without `caused_by` for unknown fields in `dest`. It now returns
  `x_content_parse_exception` with `caused_by` (`[dest] unknown field [...]`), matching OpenSearch 3.10.1
  ([#398](https://github.com/emresimseeek/quorix/issues/398)).
- `composite` aggregations accepted `null` values in `after` when `missing_bucket` was `false`. They now return `400
  illegal_argument_exception` (`Invalid value for [after.<name>], expected comparable, got [null]`), matching OpenSearch
  3.10.1
  ([#397](https://github.com/emresimseeek/quorix/issues/397)).
- Scripted updates that set `ctx.op = 'create'` on an existing document overwrote the document and bumped `_version`
  instead of returning `200` `result: "noop"` with `_version` unchanged as OpenSearch 3.10.1 does
  ([#396](https://github.com/emresimseeek/quorix/issues/396)).
- Unknown fields in `_update` bodies returned `parsing_exception` instead of `x_content_parse_exception`, `_bulk`
  validated item versions before parsing `update` bodies, and unknown fields in `_mget` items returned
  `parsing_exception` instead of `parse_exception`. Error types and validation order now match OpenSearch 3.10.1
  ([#395](https://github.com/emresimseeek/quorix/issues/395)).
- `GET /{index}/_mapping` omitted `"dynamic": "true"` when explicitly set (both at index creation and on `PUT
  /_mapping`) and emitted `"format": "strict_date_optional_time||epoch_millis"` on `date` fields. Explicit `"dynamic":
  true` is now echoed back and the default `date` format is omitted, matching OpenSearch 3.10.1
  ([#394](https://github.com/emresimseeek/quorix/issues/394)).
- `copy_to` skipped target-type validation and dynamic mapping rules for unmapped targets. Mapped targets now coerce
  and validate values in all dynamic modes, and unmapped targets follow `dynamic` and `dynamic_templates` (registering
  under `true`, skipping under `false`, and returning `400 strict_dynamic_mapping_exception` under `strict`). WAL
  replay, peer recovery, replica apply, and `_split`/`_shrink`/`_clone` resize copies skip failing `copy_to` targets so
  records acknowledged by older releases stay readable
  ([#393](https://github.com/emresimseeek/quorix/issues/393)).
- Searching a sparse integer or date field with a range filter on that field, an additional exact filter, and sorting on
  the same field could drop the additional filter and return documents that did not match it when the filter's match
  count happened to equal the number of documents that have the sort field
  ([#375](https://github.com/emresimseeek/quorix/issues/375)).
- Paginating with `search_after` on a field using a numeric, date, or boolean `unmapped_type` could repeat the first
  page indefinitely under `missing: "_last"` or drop all remaining pages under `missing: "_first"`
  ([#376](https://github.com/emresimseeek/quorix/issues/376)).
- `geo_polygon` and `geo_shape` queries with polygon holes excluded points lying on the closing edge of a hole while
  including points on all other hole edges
  ([#377](https://github.com/emresimseeek/quorix/issues/377)).
- Reading corrupted Zstd-compressed segment sections (`QDV2`, `QNRZ`, `QSF2`, `QPOZ`, `QTD2`) with a forged header
  length above 64 MiB could pre-allocate up to 4 GiB and abort the node with OOM; decoding above 64 MiB now streams
  without trusting the declared length upfront, while blocks up to 64 MiB keep the fast bulk path
  ([#370](https://github.com/emresimseeek/quorix/issues/370)).
- `range` and `query_string` range queries using date math (`now`, `now-10m`, `||`) on numeric fields such as `long` now
  return `400` (`For input string: ...`) like OpenSearch (`query_string` honors `lenient: true`)
  ([#373](https://github.com/emresimseeek/quorix/issues/373)).
- Compaction returned a panic instead of `StorageCorruption` when a segment had `TERM_DICT_FST` without `POSTINGS`
  ([#371](https://github.com/emresimseeek/quorix/issues/371)).
- Background compaction now catches unwinding panics and backs off exponentially (1 s to 60 s) after repeated errors
  instead of retrying immediately; `refresh_all` and `flush_all` now continue past per-index failures so one broken
  shard does not skip flushing healthy indices during shutdown
  ([#372](https://github.com/emresimseeek/quorix/issues/372)).
- In the `star_tree` library (`quorix-index`), encoding a header whose CRC32C varint length flipped across a boundary
  (for example 4 vs 5 bytes at `2^28`) could recurse without bound; header encoding now converges iteratively with a
  bounded loop. Star trees cannot be created over REST yet, so released nodes could not reach this path
  ([#363](https://github.com/emresimseeek/quorix/issues/363)).
- In the `star_tree` aggregation library (`quorix-agg`), `date_histogram` now fills empty intermediate buckets when
  `min_doc_count` is `0`, and any option not explicitly supported by the star tree (including scripted `terms`,
  `shard_min_doc_count`, `shard_size`, `value_type`, and `meta`) falls back to the standard aggregation path. Star
  trees cannot be created over REST yet, so user queries were not affected
  ([#364](https://github.com/emresimseeek/quorix/issues/364)).
- Request cache eligibility now uses an allow list over query and aggregation specs plus clock-read tracking, so
  time-dependent or randomized searches (such as `query_string` / URI `?q=` ranges with `now`, time-reading scripts,
  `random_score`, `terms_lookup`, and `derived` fields) are never served stale from the request cache
  ([#365](https://github.com/emresimseeek/quorix/issues/365)).
- Multi-index searches with `filter` or `filters` aggregations over `scaled_float` fields now rewrite sub-queries
  against each target index's own mapping (including when the first index omits the field or uses a different
  `scaling_factor`), and `terms.missing` IP literals are validated against every target index mapping
  ([#366](https://github.com/emresimseeek/quorix/issues/366)).
- Cross-cluster and multi-node search merges now share one sort-value comparator that orders `"-Infinity"` before finite
  numbers and `"Infinity"` after them, preserves full `u64` precision above `2^53`, and compares IP addresses in
  network byte order
  ([#367](https://github.com/emresimseeek/quorix/issues/367)).
- Indices with `index.translog.durability: async` kept writes in memory until a refresh or flush instead of syncing
  them after `index.translog.sync_interval` (default 5 s), so memory could grow without bound when
  `index.refresh_interval` was `-1` and a crash could lose everything since the last commit. A node now syncs waiting
  batches when the interval elapses (one shard at a time in key order so a slow disk does not block other shards),
  bounds the queue to 64 MiB by flushing the oldest waiting batches and writing through when full, fails any shard whose
  background or drained write fails while healthy shards continue, and refuses any late write, segment file, deletion,
  or commit from a shard that was reopened or replaced (follow-up to
  [#332](https://github.com/emresimseeek/quorix/issues/332))
  ([#360](https://github.com/emresimseeek/quorix/issues/360)).
- A standalone node growing into a cluster reported `/_quorix/ready` as `200` before adopting and opening its existing
  indices, could serve a stale green health report while opening a newly assigned primary from disk, made forwarded
  `GET`/`HEAD` requests wait for an initializing primary instead of answering `503` immediately like OpenSearch, and
  turned a read RPC failure to the only holder of an index into a misleading `this node holds no copy of index [...]`
  error
  ([#358](https://github.com/emresimseeek/quorix/issues/358)).
- Clustered `_reindex` now forwards the query parameter `require_alias=true` through both the local structured bulk path and the remote
  NDJSON bulk action header instead of dropping it
  ([#356](https://github.com/emresimseeek/quorix/issues/356)).
- Batch ingest pipeline execution no longer feeds documents that failed an earlier stage into `final_pipeline`, skips
  downstream neural processors on documents terminated by `pipeline.on_failure`, routes neural and `if`-condition errors
  through `ignore_failure` / `on_failure` / `pipeline.on_failure` like single-document execution, and scopes fatal batch
  neural errors to participating documents
  ([#355](https://github.com/emresimseeek/quorix/issues/355)).
- `top_hits` sorting on an unmapped field returned `200` on an empty index instead of `400 search_phase_execution_exception`
  (`No mapping found for [...] in order to sort on`). It is now validated against the index mapping even with zero segments
  ([#352](https://github.com/emresimseeek/quorix/issues/352)).
- `PUT /{index}/_mapping` accepted updating a field with an existing `null_value` when `null_value` was omitted or set
  to `null`. It now rejects the update with `400 illegal_argument_exception`, matching OpenSearch 3.10.1
  ([#348](https://github.com/emresimseeek/quorix/issues/348)).
- `composite` pagination with a formatted `date_histogram` source and non-UTC `time_zone` parsed `after_key` dates in
  UTC instead of the source's `time_zone`, causing buckets to repeat on the next page. It now interprets `after_key` in
  the source's `time_zone`
  ([#346](https://github.com/emresimseeek/quorix/issues/346)).
- `date_histogram` sub-day calendar floors (`second`, `minute`, `hour`) re-resolved local time with `.compatible()`,
  collapsing post-fallback DST hours (such as `Europe/Istanbul` on `2015-11-08`) into the pre-fallback bucket. Sub-day
  floors now preserve the instant's UTC offset
  ([#345](https://github.com/emresimseeek/quorix/issues/345)).
- `ignore_above` on `keyword` fields measured UTF-8 byte length instead of UTF-16 code units, silently ignoring valid
  non-ASCII strings such as `"İstanbul"` and surrogate-pair strings. It now counts UTF-16 code units, matching OpenSearch
  3.10.1. Indices written by Quorix 1.3.0 keep answering without reindexing; non-ASCII values that 1.3.0 skipped remain
  absent until those documents are reindexed
  ([#344](https://github.com/emresimseeek/quorix/issues/344)).
- In a `_bulk` `update` with `_source: true` whose script set `ctx.op = 'delete'`, the response included
  `get._source` for the deleted document. It now returns only `_seq_no`, `_primary_term`, and `found: true`, matching
  OpenSearch 3.10.1
  ([#350](https://github.com/emresimseeek/quorix/issues/350)).
- `derivative` pipeline aggregations with `unit` omitted `normalized_value` on gap buckets instead of emitting
  `"normalized_value": null` as OpenSearch 3.10.1 does
  ([#351](https://github.com/emresimseeek/quorix/issues/351)).
- `PUT /{index}/_alias/{name}` silently ignored unknown fields whose value was a JSON array and returned `200`. It now
  returns `400 illegal_argument_exception`, matching OpenSearch 3.10.1
  ([#349](https://github.com/emresimseeek/quorix/issues/349)).
- `composite` aggregations rejected `null`, `true`, and `false` literals in `after` with `400 parsing_exception`
  (`invalid JSON literal; expected null`). The parser now consumes the leading byte before matching the literal
  ([#347](https://github.com/emresimseeek/quorix/issues/347)).
- Indexing the first array value into an existing numeric or date field dropped `coerce` and `ignore_malformed` from its
  live mapping (and dropped `search_analyzer`/`search_quote_analyzer` metadata on text fields), causing later malformed
  documents to fail with `400 mapper_parsing_exception`. `field_shell_from_existing` now preserves those fields
  ([#343](https://github.com/emresimseeek/quorix/issues/343)).
- Disk watermark stage transitions and flood-stage index block changes logged nothing. The node now emits one warning
  with the index (or node), used disk share, and active limit whenever a stage or flood-stage block changes, instead of
  repeating on every check
  ([#353](https://github.com/emresimseeek/quorix/issues/353)).
- Over TCP, calls to a node that vanished without closing its connection, for example behind a firewall, timed out with
  `408` until the system gave the connection up after about 15 minutes. A connection that received nothing during such a
  call is now closed, and the connections to a node that restarted or left are dropped, as QUIC does
  ([#339](https://github.com/emresimseeek/quorix/issues/339)).
- A shard that was opened again after a failed write to its WAL, or replaced by a recovery, did not wait for a commit of
  the former instance that was still running. That commit could overwrite the manifest of the new one or delete its
  segment files. Single document writes that waited meanwhile could be acknowledged and lost. Every replacement now waits
  for commits, writers and WAL appends of the old instance, and a commit of an old instance is refused on disk
  ([#332](https://github.com/emresimseeek/quorix/issues/332),
  [#333](https://github.com/emresimseeek/quorix/issues/333)).
- A `_bulk` request over several shards lost the check that its WAL records belong to the shard as it was opened, and a
  refused batch marked the healthy replacement of the shard as failed
  ([#334](https://github.com/emresimseeek/quorix/issues/334)).
- `date_histogram` and `histogram` with a fixed interval counted buckets wrong, or returned none with `hard_bounds`, when
  a column in ascending order had 1,024 or more documents in a row without a value, for example at the end of an index
  that is sorted by this field
  ([#335](https://github.com/emresimseeek/quorix/issues/335)).
- A node with more than 2 MiB of cluster metadata outside the indices (templates, aliases, pipelines, security, plugin
  state) wrote a Raft snapshot that it could not read again, so it did not open after a restart. One index with more than
  2 MiB of metadata stopped the node when it wrote a snapshot. Both may now have 32 MiB, every snapshot is read back once
  before the log is shortened, and a snapshot that 1.3.0 wrote and refused opens
  ([#336](https://github.com/emresimseeek/quorix/issues/336)).
- Multi-term queries (`prefix`, `wildcard`, `fuzzy`, `regexp`) and `query_string` wildcard highlighting now normalize
  terms with the field's analyzer filters (including Turkish casing and `asciifolding`) instead of raw lowercasing,
  and `regexp` no longer forces `case_insensitive: true` when not requested
  ([#319](https://github.com/emresimseeek/quorix/issues/319)).
- `query_string` now preserves backslash escapes inside wildcard terms (such as `a\?b*` and `a\\*`), honors
  `tie_breaker` for `type: "bool_prefix"`, and returns `number_format_exception` for fractional
  `minimum_should_match` percentages
  ([#320](https://github.com/emresimseeek/quorix/issues/320),
  [#321](https://github.com/emresimseeek/quorix/issues/321),
  [#322](https://github.com/emresimseeek/quorix/issues/322)).
- `fuzzy` queries with `rewrite: "constant_score"` now ignore `max_expansions` and expand all matching terms within the
  edit distance
  ([#323](https://github.com/emresimseeek/quorix/issues/323)).
- `match_bool_prefix` and fuzzy `match` queries with `operator: "and"` and `minimum_should_match: 1` returned
  matching documents instead of zero hits when query optimization flattened or collapsed a `bool` with empty `should`;
  the unsatisfiable constraint is now preserved
  ([#324](https://github.com/emresimseeek/quorix/issues/324)).
- `._index_prefix` subfields skip raw `keyword` lowering so single-term `match_phrase` queries (such as `"I "`) are
  analyzed and multi-term `match_phrase` queries fail with HTTP `400` (`type [prefix]`)
  ([#325](https://github.com/emresimseeek/quorix/issues/325)).
- Single-slot `match_phrase_prefix` queries now score each expanded term with its own IDF instead of summing every
  expanded term's IDF into one total
  ([#326](https://github.com/emresimseeek/quorix/issues/326)).
- `multi_match` queries now honor per-field `search_analyzer` mapping settings instead of always analyzing query text
  with the field's index analyzer
  ([#327](https://github.com/emresimseeek/quorix/issues/327)).
- The `unified` highlighter now validates `boundary_scanner: "chars"` only when fragments are actually generated
  (allowing `number_of_fragments: 0` and zero-hit searches), and the `plain` highlighter with `no_match_size > 0` on
  multi-valued fields skips fallback snippets when another value already matched
  ([#328](https://github.com/emresimseeek/quorix/issues/328),
  [#329](https://github.com/emresimseeek/quorix/issues/329)).
- `filter`, `filters`, `adjacency_matrix`, and `significant_text` aggregations now use the target index's analyzer
  registry instead of built-in analyzers only
  ([#330](https://github.com/emresimseeek/quorix/issues/330)).
- Indices created from `1.3.1` on use updated index- and query-time analysis for `html_strip` (unclosed quotes and
  numeric surrogate entities), `pattern_replace` (`$1_` on plain regexes and `CASE_INSENSITIVE` without
  `UNICODE_CASE`), `truncate` and `length` (UTF-16 code units), `uax_url_email` (non-ASCII URL splitting, flag
  emoji, and bare domain `<URL>` typing), and `search_as_you_type` (field analyzer, multi-field sub-fields, `text`
  `_2gram`/`_3gram` fields with shingle analyzers, and `norms: false` with duplicate prefix counts on `_index_prefix`).
  Existing indices keep the previous analysis at both write and query time until reindexed; an index created by `1.3.1`
  and opened by `1.3.0` is written with the previous analysis there
  ([#379](https://github.com/emresimseeek/quorix/issues/379),
  [#380](https://github.com/emresimseeek/quorix/issues/380),
  [#381](https://github.com/emresimseeek/quorix/issues/381),
  [#382](https://github.com/emresimseeek/quorix/issues/382),
  [#383](https://github.com/emresimseeek/quorix/issues/383),
  [#384](https://github.com/emresimseeek/quorix/issues/384),
  [#385](https://github.com/emresimseeek/quorix/issues/385)).
- `match_phrase_prefix` with `slop > 0` could match a single occurrence in a document for both an earlier word and the
  expanded prefix slot, returning reversed or distant documents that OpenSearch 3.10.1 excludes. Overlapping slots now
  share a repeat group and collide only on the same position
  ([#386](https://github.com/emresimseeek/quorix/issues/386)).
- `match_phrase_prefix` on a `._index_prefix` sub-field returned HTTP `200` when the query analyzed to a single term
  (for example after stopword removal). It is now rejected with HTTP `400` (`type [prefix]`), matching OpenSearch
  3.10.1
  ([#387](https://github.com/emresimseeek/quorix/issues/387)).
- `prefix` queries on `._index_prefix` sub-fields ignored BM25 scoring by default and failed with `too_many_clauses` or
  inflated scores when `case_insensitive: true` was combined with `rewrite: "scoring_boolean"`. Case-sensitive `prefix`
  queries now score as term queries and `case_insensitive` boolean rewrites use `constant_score` (`1.0`)
  ([#388](https://github.com/emresimseeek/quorix/issues/388)).
- `fuzzy` queries on multi-valued `keyword` fields used an average field length of `1.0` whenever the segment also
  contained `text` fields, producing wrong BM25 scores. Missing field BM25 statistics are now loaded from the segment
  term dictionary
  ([#389](https://github.com/emresimseeek/quorix/issues/389)).
- `unified` highlighting on multi-valued fields with `no_match_size > 0` returned fallback snippets for unmatched
  values when `number_of_fragments: 0` and leaked the `\u2029` paragraph separator into fallback fragments. It now
  defers fallback snippets until no value matches and stops fallback excerpts at `\u2029`
  ([#390](https://github.com/emresimseeek/quorix/issues/390)).
- Invalid `\u` escape sequences (such as `\uZZZZ`) in `mapping` character filter rules were silently turned into a
  literal `u` instead of failing. They now return HTTP `500` `runtime_exception`, matching OpenSearch 3.10.1
  ([#391](https://github.com/emresimseeek/quorix/issues/391)).
- The completion suggester decoded, analyzed and scanned every stored input of the field on each request. It now writes
  a hidden companion field (`<field>._index_completion`) ordered by the analyzed form and weight, with a max-weight
  summary tree so broad prefixes and fuzzy lookups skip most terms without holding a per-segment index on the heap.
  Older segments without the companion keep working through the previous scan
  ([#303](https://github.com/emresimseeek/quorix/issues/303)).

- `_bulk` and single-document write validation accepted `create` with `if_seq_no`/`if_primary_term`, negative `version`
  values with `external`/`external_gte` (silently dropped during NDJSON parsing), combined `if_seq_no` with `version`,
  and `_bulk` `update` items with invalid bodies or `if_seq_no` + `upsert`/`doc_as_upsert`/`retry_on_conflict`. These
  requests are now rejected with HTTP `400` before any item is executed, while `version: 0` and
  `if_seq_no: -2, if_primary_term: 0` remain accepted
  ([#309](https://github.com/emresimseeek/quorix/issues/309)).
- `_bulk` `update` forwarded per-item `pipeline` metadata and failed when that pipeline did not exist, instead of
  ignoring it as OpenSearch 3.10.1 does
  ([#310](https://github.com/emresimseeek/quorix/issues/310)).
- Scripted `_update` and `_bulk` `update` skipped indexing when the script left `ctx._source` unchanged under
  `detect_noop: true`. `detect_noop` now applies to `doc` updates only; scripted updates index unless the script sets
  `ctx.op = "none"` or `"noop"`
  ([#311](https://github.com/emresimseeek/quorix/issues/311)).
- In a `_bulk` `update` with `doc_as_upsert: true`, an existing document skipped the index's `default_pipeline` and
  `final_pipeline`, so a `drop` processor did not leave the document unchanged. The patch now passes through the index
  pipelines before merging, matching OpenSearch 3.10.1
  ([#312](https://github.com/emresimseeek/quorix/issues/312)).
- With `scripted_upsert: true`, `_update` and `_bulk` `update` passed `ctx.op == "index"` instead of `"create"` when
  creating a missing document. They now pass `"create"`, matching OpenSearch 3.10.1
  ([#313](https://github.com/emresimseeek/quorix/issues/313)).
- Setting `index.default_pipeline` or `index.final_pipeline` through `PUT /{index}/_settings` did not apply to the next
  write because the settings handler dropped the `index.` prefix, the shard read cached metadata before syncing it, and
  resolving pipelines through a write alias missed the target index's settings. Both now apply immediately, including
  through aliases and after a restart
  ([#314](https://github.com/emresimseeek/quorix/issues/314)).
- A `_bulk` `update` with a `routing` parameter different from an existing document's stored routing overwrote `_routing`
  when both values landed on the same shard. `_bulk` updates now keep the document's stored routing, matching OpenSearch
  3.10.1
  ([#315](https://github.com/emresimseeek/quorix/issues/315)).
- The term suggester with `prefix_length` 0, and the candidate search of the phrase suggester, compared the word with
  every term of the field. They now skip the parts of the term dictionary that cannot hold a suggestion
  ([#302](https://github.com/emresimseeek/quorix/issues/302)).
- A search with `fuzziness` compared the word with every term of the field, so it grew slower with the number of distinct
  words. Only the parts of the term dictionary that can hold a match are read now; the terms found and their scores are
  the same ([#298](https://github.com/emresimseeek/quorix/issues/298)).
- A search went on after its client had closed the connection. It is now cancelled, as in OpenSearch, also on the other
  nodes of a cluster. Every other request is now carried out to the end when its connection ends: before, a bulk in a
  cluster whose HTTP/2 stream was reset could be left unwritten. A client that closes only its side of the connection
  gets no answer, as in OpenSearch ([#299](https://github.com/emresimseeek/quorix/issues/299)).
- In a cluster, an old version of a document that had been replaced or deleted could come back after a node restarted,
  when a merge of the shard ran while its log was replayed
  ([#296](https://github.com/emresimseeek/quorix/issues/296)).
- `migrate clone-meta` and `reindex` left out parts of the source without a word. Hidden indices, legacy index templates
  and ingest pipelines are now copied. Data streams are not copied: the report names each with the number of its
  documents and the command exits with 2, unless `--skip-data-streams` is given. `migrate verify` names the data streams
  and closed indices of the source that the target does not have, with the same flag and exit code, and
  `migrate snapshot-import` names the data streams and dot indices that it leaves out. A list of the source that may not
  be read, for example for lack of a permission, was taken for an empty one; it now fails the run and is named
  ([#291](https://github.com/emresimseeek/quorix/issues/291)).
- Component templates were not copied, so every index template that was made of one failed. A closed index on the source
  made the request for the aliases fail, and no alias was copied. Closed indices are now named as not copied and their
  aliases left out ([#292](https://github.com/emresimseeek/quorix/issues/292)).
- `migrate verify` reported an exact copy as different when more than ten documents shared the value that the ranking is
  sorted by ([#293](https://github.com/emresimseeek/quorix/issues/293)).
- `quorix migrate clone-meta --include-ism` copied only the first 20 ISM policies of the source, without an error, and
  `migrate preflight` looked at no more ([#290](https://github.com/emresimseeek/quorix/issues/290)). All are read now.
- In a cluster, a node that built a snapshot of the cluster state while it received one from the
  leader could be left with a file it cannot read, or with an older state than its log allows. Such a
  node did not start again ([#279](https://github.com/emresimseeek/quorix/issues/279)). The two writes now run one after the other, and an older snapshot never
  replaces a newer one.
- A node did not start after a loss of power when the header of the last, unanswered change of the metadata log lay
  over two disk sectors and one of them was lost ([#274](https://github.com/emresimseeek/quorix/issues/274)). Such a
  record is cut off.
- Damage inside the metadata log (the start of a record, or its length) cut off every confirmed change behind it
  without an error ([#275](https://github.com/emresimseeek/quorix/issues/275)). The node now refuses to start, names
  the place and how many whole records stand behind it, and leaves the file as it is.
- A damaged entry in the middle of the cluster's log (`raft_log.bin`) cut off every entry behind it without an error,
  also committed ones ([#276](https://github.com/emresimseeek/quorix/issues/276)). The node now refuses to start, names
  the file, the place and the way out, and leaves the file as it is. It also refuses a log that lacks an entry recorded
  as committed. A torn last write is cut as before. The log can still be read by 1.3.0.
- Writes and gets of a shard waited while its commit was synced, at every flush, refresh and end of a merge, and a write
  with `refresh=true` held up the others of the shard for the same time. The commit is now written beside them
  ([#256](https://github.com/emresimseeek/quorix/issues/256)).
- Confirmed operations were also dropped without an error when a run of zeros longer than 1 MB stood in a log file
  before whole records. Such a shard is closed now. To see it, the start reads each log file to its end.
- A single node lost confirmed documents without an error in two cases. When the newest commit of a shard could not be
  read, the older one was opened although the log since it was gone; now it is opened only when the log still reaches
  back to it ([#269](https://github.com/emresimseeek/quorix/issues/269)). When the directory of a shard was missing or
  empty, an empty shard took its place; now the shard is closed with the reason, and is picked up when the directory
  comes back ([#270](https://github.com/emresimseeek/quorix/issues/270)). An entirely empty data volume still looks
  like a new installation. Also still not noticed: damage at the very end of the log, see the known differences.
- A sort over a mapped number, date or boolean field that no document has a value for showed `null`. It now shows the
  values of OpenSearch 3.10.1 for a missing value, which `search_after` reads back. `significant_terms` over such a field
  left out `doc_count` and `bg_count`, and over several indices it did not count the documents of those without a value
  ([#241](https://github.com/emresimseeek/quorix/issues/241)).
- `quorix migrate reindex` left out documents without an error when the source was written to during the copy, or had a
  number of shards that does not divide 1,000. It now reads each slice with a scroll, which gives every document once, and
  fails when fewer arrive than the scroll gave, or when the scroll gave fewer than the source had before it
  ([#284](https://github.com/emresimseeek/quorix/issues/284)).
- `migrate reindex` dropped the routing of documents, so a read with it found nothing and two documents with one `_id`
  became one. It ran the ingest pipelines of the index over the stored documents a second time, and an index with a write
  block could not be copied. The copy now passes the default pipeline by; the final pipeline and the blocks are set after
  the documents, so what others write during the copy goes without the final pipeline; an index that has a final pipeline or
  a write block on the target is not written to ([#285](https://github.com/emresimseeek/quorix/issues/285)).
- `migrate verify` read the ids of each index the same faulty way, reported exact copies as different and could miss
  lost documents. It looked at the source of 10 documents of an index, without their routing. It now compares every
  document of both sides by `_id` and routing, and checks a ranking only by a field of the documents
  ([#287](https://github.com/emresimseeek/quorix/issues/287)).
- `migrate reindex` put the copy of a document over a newer one that a dual write had made. A document that the target
  has is now left as it is, and the report counts them; `--overwrite` replaces them, as before. A document that the
  application deletes during the copy can come back; `migrate verify` shows it
  ([#286](https://github.com/emresimseeek/quorix/issues/286)).
- `quorix migrate snapshot-import` imports from the snapshot repository that OpenSearch 2.19 or 3.10.1 writes in a
  directory (`s3://` is accepted and was not tried against an S3 server). It creates each index with the mappings and
  settings of the snapshot, copies the documents with their `_id` and routing, and adds the aliases; `--dry-run` lists what it would do. It answered `snapshot was not found`
  before: the layout it read was made up. A document that the target already has is kept. With `--state <file>` a stopped
  import goes on behind its last finished segment. `--work-dir` needs room for the largest segment. The repository is only
  read. Indices without `_source` or with a hardware codec of `index.codec` are named and nothing is written; data
  streams, templates and the cluster state are not imported. `_version` and `_seq_no` are not carried over: a writer
  with external versions starts from 1. The documents arrive as they were stored; the final pipeline and the blocks
  of an index are set after them; a pipeline that the target does not have is named as a warning
  ([#214](https://github.com/emresimseeek/quorix/issues/214)).
- On a node without a cluster, a shard whose WAL had failed, for example on a disk that was full for a moment, was opened
  again only after a `_bulk` request. A client that writes single documents got `503` until the node was restarted. Every
  failed write now has the shard opened again ([#263](https://github.com/emresimseeek/quorix/issues/263)).
- A node could refuse to start for good, although its confirmed writes were on the disk: after a sync of a shard directory had
  failed, the shard was opened again on a commit that a later loss of power took away, and its log then did not replay
  (`WAL corruption ... non-monotonic WAL LSN`). A shard is now opened only after its directories were synced. 1.3.0 has the
  fault. **A node that already refuses to start with this error:** the update does not repair it. The
  process ends at the start, so there is no API to ask. Copy the data directory, then move the log file that the error names
  out of the shard's `wal` directory and start again; if the error then names another one, move that too. The node opens
  with what the older files hold. What was written after the shard had been opened again is lost with the moved files
  ([#262](https://github.com/emresimseeek/quorix/issues/262)).
- A node in a cluster whose Raft core stopped for good, after one failed write or sync of its vote or log, went on running:
  it no longer took part in the cluster, its copies stayed unassigned or recovering, and the probes of Kubernetes did not
  notice. The process now logs the reason and ends with exit code 1, so that it is started again
  ([#259](https://github.com/emresimseeek/quorix/issues/259)).
- A single node started not at all when the files of one shard could not be read. It now starts and leaves that shard
  closed: health is red, `_cat/shards` and `_cluster/allocation/explain` name it with the reason, the other indices
  work, and its files are not touched. A shard closed by an error that can pass (I/O error, disk full, too many open
  files) is tried again every 1 to 60 seconds and opens without a restart. Damaged files are not tried in a loop: put
  them back and call `POST /_cluster/reroute?retry_failed=true`, or delete the index and load it again. An index whose
  directories do not fit its layout is reported the same way instead of as green
  ([#264](https://github.com/emresimseeek/quorix/issues/264)).
- `percolate` reads the percolated document and the stored queries with the analyzers of their fields, multi-fields
  included. Before, every text field was read by the `standard` analyzer, so queries matched or missed documents
  where the field has another one ([#260](https://github.com/emresimseeek/quorix/issues/260)).
- A force merge that flushes first, which is the default, held up every write and get of the shard while the flushed segment
  was written to the disk. Only a second refresh or flush waits for it now ([#255](https://github.com/emresimseeek/quorix/issues/255)).
- Disk space of the write-ahead log was not freed after a restart, clean or after a crash: up to two retired log files of
  64 MiB per shard stayed for good, more with every further restart. A shard now removes them when it is opened ([#252](https://github.com/emresimseeek/quorix/issues/252)).
- A snapshot in a repository of the type `fs` could be gone or incomplete after a power failure although it had answered
  `SUCCESS`: its files were not synced to the disk. Deleting a snapshot now also reaches the disk before its data is removed.
  Repositories in S3, GCS and Azure were not affected. Versions 1.0.0 to 1.3.0 have the fault; snapshots that were written
  shortly before a power failure should be taken again ([#246](https://github.com/emresimseeek/quorix/issues/246)).
- A snapshot whose manifest is empty or damaged can be deleted. Before, it could not, and as long as it was there no other
  snapshot of the repository could be deleted either.
- The disk watermarks did nothing on a single node without a cluster, the default of the binary, the image and the Helm chart
  with one replica: writes went on until the volume was full. Such a node now makes its indices read-only at the flood stage
  (`429 cluster_block_exception`), blocks new indices at the high watermark and takes both back once space is free. **Before
  you update:** a volume that is 95 % full or more makes the indices read-only ([#247](https://github.com/emresimseeek/quorix/issues/247)).
- `cluster.routing.allocation.disk.watermark.low`, `high` and `flood_stage` in `quorix.yml` and in the chart's `extraConfig`
  had no effect, in a cluster too. They are now the defaults, and the cluster settings API replaces them. **Before you
  update:** check these lines; a node refuses to start with a value that is no watermark, and lower values take effect.
- Creating an index under the create-index block answers `index_create_block_exception`, as OpenSearch does.
- A write refused because the write-ahead log failed, for example on a full volume, names the cause, also while the shard is
  being opened again ([#247](https://github.com/emresimseeek/quorix/issues/247)).
- `_reindex?require_alias=true` no longer writes into an index that is not an alias ([#249](https://github.com/emresimseeek/quorix/issues/249)).
- `_explain` through an alias with a filter says `matched: false` for a document that the filter leaves out, and returns the
  `stored_fields` that were asked for ([#249](https://github.com/emresimseeek/quorix/issues/249)).
- `unsigned_long` sorts show a missing value as `18446744073709551615` or `0`, as OpenSearch does, instead of
  `9223372036854775807`; `search_after` with that value no longer leaves documents out ([#249](https://github.com/emresimseeek/quorix/issues/249)).
- `_shrink`, `_split` and `_clone` add the aliases of the request, and refuse one that cannot be added before the target
  exists ([#249](https://github.com/emresimseeek/quorix/issues/249)).
- `_validate/query` calls a query invalid when a date bound or a value of a `query_string` cannot be read ([#249](https://github.com/emresimseeek/quorix/issues/249)).
- The Java clients of OpenSearch work where they were refused: request lines without a leading slash, `mget`, create
  (`version=-4`), `_forcemerge`, `date_histogram`, `matrix_stats`, `if_seq_no` and `doc_as_upsert` in `_update` and
  `_remote/info` ([#249](https://github.com/emresimseeek/quorix/issues/249)).
- `DELETE /*` of templates, pipelines and snapshot repositories answers `acknowledged` when there is nothing to delete;
  snapshot repositories and search pipelines can be deleted by pattern ([#249](https://github.com/emresimseeek/quorix/issues/249)).
- Mapping flags written as text, such as `"doc_values": "false"`, are accepted ([#249](https://github.com/emresimseeek/quorix/issues/249)).
- A created document is named in the `Location` header ([#249](https://github.com/emresimseeek/quorix/issues/249)).

### Changed

- `_remote/info` returns only the fields of OpenSearch: `http_addresses`, `cluster_name`, `use_single_seed` and `version`
  are gone ([#249](https://github.com/emresimseeek/quorix/issues/249)).

## [1.3.0] - 2026-12-31

This version closes faults that could lose or change confirmed data after a crash. Everybody who runs 1.0.0 to 1.2.1 should update.
Several kinds of searches and aggregations that became slow with the size of an index are faster by factors of 2 to 350.

Before you update:

- **Take a snapshot. There is no way back to 1.2.1 without one once every node runs the new version.** Nodes with 1.2.1 and the new
  version work together during a rolling update. When the last node is updated, the cluster switches to the new rules for placing
  shards by itself; from then on a node with 1.2.1 cannot join.
- **Look at the free disk space.** After the switch, indices with a copy on a volume that is 95 % full or more become read-only
  (`429 cluster_block_exception` on writes) until space is free again, as in OpenSearch. This holds for volumes of Docker and
  Kubernetes too.
- **A shard can stay red where it became green before.** When the node that holds confirmed writes is missing, or a log file is
  damaged, the shard waits instead of dropping them silently. [What to do](deploy/README.md#when-a-shard-stays-red).
- **Check copies that may differ already.** The update does not repair damage from before; the first entries under "Fixed" say how to
  find and repair it.

### Added

- `knn_vector` fields apply `m`, `ef_construction`, `compression_level` (`1x` to `32x`), `mode: on_disk` and `data_type: byte` or
  `binary`, with the defaults of OpenSearch 3.10.1. The settings hold for new segments; existing ones stay searchable as they are.
  Nodes with 1.2.1 can read the new segments ([#215](https://github.com/emresimseeek/quorix/issues/215)).
- `semantic` fields support `model_selection`, `skip_existing_embedding`, `max_chunk_limit` and chunks of a fixed number of
  characters. A cluster refuses these options until every node runs the new version. Without `max_chunk_limit` the number of chunks
  stays unlimited, where OpenSearch stops at 100 ([#194](https://github.com/emresimseeek/quorix/issues/194)).
- The disk watermarks work: above 85 % a node gets no new replicas, above 90 % shards move away, at 95 % its indices become read-only
  until space is free again. `_cat/allocation` and `_nodes/stats/fs` show the real volumes of each node
  ([#219](https://github.com/emresimseeek/quorix/issues/219)).

### Changed

- The shards of each index are spread over the nodes, not only the total number of shards. The settings
  `cluster.routing.allocation.balance.*` of OpenSearch are respected. After the update some shards move, at most
  `cluster_concurrent_rebalance` at a time ([#200](https://github.com/emresimseeek/quorix/issues/200)).
- `wildcard`, `regexp`, `fuzzy`, `prefix`, `intervals` and `span_multi` read the terms of a field once for each segment, stop
  when the client is gone and respect `indices.query.bool.max_clause_count`. `*abcd*` on 400,000 documents takes 0.11 s
  instead of 14.5 s ([#211](https://github.com/emresimseeek/quorix/issues/211)).
- `nested`, `has_child`, `has_parent`, `parent_id`, `cross_fields`, `combined_fields`, `knn_score` scripts and nested sort filters
  no longer repeat their preparation for every batch of documents. `nested` on 400,000 parents takes 12 ms instead of 4.2 s
  ([#220](https://github.com/emresimseeek/quorix/issues/220)).
- Buckets inside buckets (`terms`, `date_histogram`, `histogram`, `range`, `date_range`, `filters` with metrics below them)
  are computed in one pass over the documents instead of one pass for each bucket. On 1 million documents
  `terms` (1,000 buckets) with `avg` takes 10 ms instead of 233 ms, `date_histogram` (10 minutes) with `terms` and `avg`
  142 ms instead of 303 ms ([#212](https://github.com/emresimseeek/quorix/issues/212)).
- Searches that sort a range by time do less work: alone, 4,560 instead of 3,886 of them run per second on 3 GB of logs, and the slowest
  one percent takes 3.7 ms instead of 5.0 ms.
- The hits of a page are read from several shards at the same time, for pages of up to 100 hits. This halves the time to load them.
- Frequent updates of documents with 10 KB of text take about a third less CPU time: 500 updates in batches of 10, each with a
  refresh, take 2.8 s instead of 4.1 s on one node, on average. Loading 5 GB takes about 15 % less ([#199](https://github.com/emresimseeek/quorix/issues/199)).
- Logins with a password are checked once and then remembered for `plugins.security.cache.ttl_minutes` (60 by default, 0 switches it
  off), instead of being hashed again for every request. A change of the security configuration clears them on all nodes, and
  is confirmed only when every node has applied it ([#204](https://github.com/emresimseeek/quorix/issues/204)).
- Features that did nothing are refused now instead of being accepted: `index.ingestion_source.*` and the routes of Security Analytics
  answer `501`. The `index.derived_source.*` settings answer with a warning, because `_source` is stored as usual
  ([#216](https://github.com/emresimseeek/quorix/issues/216)).

### Fixed

Data safety:

- After all nodes stopped at once, the copies of a shard could stay different while the cluster was green: a copy that lacked
  confirmed writes became the primary and gave their sequence numbers a second time. 1.0.0 to 1.2.1 have the fault
  ([#197](https://github.com/emresimseeek/quorix/issues/197)).
  - A copy now becomes primary only when it holds every confirmed write; it fetches missing ones from the other copies first.
    When the node that holds them is away, the shard stays red until the node is back. If it never comes back, accept the
    loss with `POST /_cluster/reroute`, `allocate_stale_primary` and `accept_data_loss: true`.
  - To find copies that differ already, compare the results of `?preference=_primary` and `?preference=_replica` after a refresh; set
    `index.number_of_replicas` to 0 and back to build the copies again.
- Confirmed writes could be lost after a restart when a large bulk request was written over two WAL files, or when a node
  stopped twice before a commit. 1.0.0 to 1.2.1 have the fault, single nodes too
  ([#226](https://github.com/emresimseeek/quorix/issues/226)).
  - A shard whose WAL is damaged in the middle, or misses a range of sequence numbers, now stays closed and names the file
    and the range; before, the rest of the log was dropped silently. In a cluster the copy is built again from another
    node. On a single node restore a snapshot, or accept the loss once with `allocate_stale_primary` as above.
  - When a write fails on the disk and cannot be cleaned up, the shard answers 503 until it is opened again.
  - A WAL file whose last block is incomplete no longer keeps the shard closed on Linux (`Invalid argument`).
- After a crash during a segment merge, deleted documents could come back and updated documents could be found twice. 1.1.2 and 1.2.1
  have the fault. `POST /_reindex` into a new index repairs an index that holds such documents
  ([#228](https://github.com/emresimseeek/quorix/issues/228)).

Vector search:

- A `knn` or `neural` query inside another query, in `_count`, in aggregations and in `explain` returns at most `k` hits for each
  shard, not for each segment. Under `nested`, `inner_hits` holds only the best child of a parent; `"expand_nested_docs": true` brings
  all of them ([#196](https://github.com/emresimseeek/quorix/issues/196)).
- Vectors of nested documents no longer get into a root field of the same name. Existing indices answer right without reindexing;
  `_forcemerge` removes the extra vectors ([#196](https://github.com/emresimseeek/quorix/issues/196)).
- `semantic` fields keep their generated data when they are set to `null` or removed by an `_update`, and embed again on an `_update`
  unless `skip_existing_embedding` is set ([#194](https://github.com/emresimseeek/quorix/issues/194)).

Searches and aggregations:

- A `top_hits` sort on a mapped field that no document holds sorts the documents as missing, instead of answering `400`.
- Field rules and masking are applied in one place on every read path: an index with rules answers like one that does not
  hold the hidden fields and holds the masked values. `collapse` with `inner_hits` on a masked field answers `400`.
- `slice` on a numeric field with `doc_values: false` answers `400` as OpenSearch does, instead of returning all documents.
- `min_score` filters aggregations and the total number of hits too ([#203](https://github.com/emresimseeek/quorix/issues/203)).
- A document that holds the same `keyword` or `ip` value twice counts it once in `value_count`, `terms`, sorting and scripts.
  Segments from before count it twice until they are merged ([#221](https://github.com/emresimseeek/quorix/issues/221)).
- `nested` inside `nested` that skips a level finds all hits; `wildcard` and `prefix` work on a field alias; the percolator applies the
  normalizer of keyword fields ([#220](https://github.com/emresimseeek/quorix/issues/220)).
- `prefix`, `match_phrase_prefix`, `wildcard`, `regexp` and `fuzzy` work on `search_as_you_type` fields, `fuzzy` on `flat_object` fields, and
  range queries on `ip` fields that have only doc values ([#221](https://github.com/emresimseeek/quorix/issues/221)).
- `percentiles` with `hdr` refuse fields that are neither numbers nor dates; percolator queries with `_exists_:<field>` check that
  field; `exists` on `_source` is an error; a `timeout` that is too large answers `400` instead of `500`
  ([#221](https://github.com/emresimseeek/quorix/issues/221)).
- `_rethrottle` is no longer ignored when it arrives before the slices of an update by query, delete by query or reindex have
  started, or just before one of them goes to sleep ([#233](https://github.com/emresimseeek/quorix/issues/233)).

Several clusters:

- Searches over remote clusters support `_shard_doc` sorting with a point in time and `search_after`, and visit every document once.
  `_search/point_in_time/_all` reports and closes contexts that span several clusters; closing one still works after the alias of a
  remote cluster was removed ([#193](https://github.com/emresimseeek/quorix/issues/193)).

SQL and PPL:

- PPL refuses unknown functions and a wrong number of arguments with `400` instead of answering `null`, and knows the common functions
  for mathematics, strings, dates, conditions, JSON, IP addresses, lists and statistics
  ([#213](https://github.com/emresimseeek/quorix/issues/213)).
- A mapped field that no document has reads as `null` instead of an error, and `SELECT *` leaves out `_score` unless the query names
  it ([#213](https://github.com/emresimseeek/quorix/issues/213), [#224](https://github.com/emresimseeek/quorix/issues/224)).

Mappings, ingest and scripts:

- The sample data of OpenSearch Dashboards 3.10.0 loads: `_id` and `_source` are allowed as names inside `object` and `nested` fields, and
  `strict_date_optional_time` accepts a `T` at the end and a comma before fractions of a second
  ([#217](https://github.com/emresimseeek/quorix/issues/217)).
- The ingest processors `date_index_name`, `csv`, `fail` and `kv` behave like those of OpenSearch in the cases that its tests check
  ([#221](https://github.com/emresimseeek/quorix/issues/221)).
- Painless keeps `char` values as characters, and scripts can read `binary` fields with doc values.

Cluster and statistics:

- A change of the cluster state answers `acknowledged: true` only after every node has applied it, or `acknowledged: false` after
  `timeout` (30 seconds by default) ([#201](https://github.com/emresimseeek/quorix/issues/201)).
- `indices.stats` counts `fielddata` over all shards and reports search `groups`; `_cat/indices` accepts `limit`
  ([#221](https://github.com/emresimseeek/quorix/issues/221)).

## [1.2.1] - 2026-12-29

The first published version since 1.1.2: it brings everything of [1.2.0](#120---2026-12-29) as well. Forced merges need less than half
of the CPU time, by-query requests are faster, `_bulk` refuses the versions that OpenSearch refuses, and a node that restarts or shuts
down leaves its copies in sync. The data format stays as it is, and nodes with 1.1.2 and 1.2.1 work together during an upgrade.

Before you update: the way back to 1.1.2 is open only until the first `_shrink`, `_split` or `_clone` with 1.2.1. `_bulk` requests
with a `version` need an external `version_type` now.

### Changed

- `_forcemerge` needs less than half of the CPU time and ends about a quarter sooner (5 GB, half of it long texts: 20 s of CPU instead
  of 54 s). The files are about 2.5 % larger afterwards, because stored documents are no longer compressed a second time.
- `_update_by_query` and `_delete_by_query` are faster: 200,000 small documents on one node take 1.9 s and 1.2 s instead of 2.8 s and
  1.4 s with 1.1.2. `_reindex` takes as long as before (1.1 s).
- `_bulk` refuses requests that OpenSearch refuses: with a `version` but no external `version_type`, with an `update` that has a version,
  or with an external `version_type` without a version, the whole request answers `400` and nothing is executed. Before, an `update`
  ignored the version and could overwrite a newer document ([#185](https://github.com/emresimseeek/quorix/issues/185)).

### Fixed

- `_reindex` with an external `version_type` and a script that sets `ctx.op = 'delete'` answers `400`, as OpenSearch does.
- `_reindex` with a script that deletes counts documents that are missing in the target as `deleted`, and no longer stops at them when
  another node holds the target.
- Operations of one `_bulk` request on the same document keep their order also when an ingest pipeline or an alias leads to it.
- An item in `_bulk` that fails after an ingest pipeline changed its `_id` is reported with the new `_id`.
- An `update` in `_bulk` that changes nothing reports the shard copies instead of zeros
  ([#186](https://github.com/emresimseeek/quorix/issues/186)).
- After a node restarts in a cluster, `_cluster/health` and `_cat/shards` now report primaries whose files are still opening as
  `INITIALIZING` (`red`) until they open ([#183](https://github.com/emresimseeek/quorix/issues/183)).
- When all nodes of a cluster restarted, a replica of an index that had never been flushed was thrown out and copied again although it
  held the same documents. Requests to that index could get `503` meanwhile.
- With two or more replicas, a new primary that crashed while it was taking over could leave two copies with different contents for a
  write that was never acknowledged. Failed copies are now taken out before the new primary changes anything.
- During a rolling restart, a primary that was shutting down could mark healthy replicas as failed when its own connections closed,
  leaving the index red until the stopped node came back. In-flight writes on a shutting-down primary now answer `503` (unknown
  outcome) instead of acknowledged.

## [1.2.0] - 2026-12-29

This version was not published: `_reindex` and `_delete_by_query` in a cluster were slower than in 1.1.2. There are no files, no image and no
chart of it; its changes come with 1.2.1.

Resizes, anomaly detectors, snapshot policies and by-query tasks survive the loss of the node that runs them, and hundreds of small
indices fit into a small node. The data format stays as it is, and nodes with 1.1.2 and 1.2.0 work together during an upgrade.

Before you update: the way back to 1.1.2 is open only until the first `_shrink`, `_split` or `_clone` with 1.2.0.

### Fixed

- `_shrink`, `_split` and `_clone` leave no blocked target index behind when they are interrupted: the cluster knows which node runs
  the operation and removes the target when that node stops or restarts ([#170](https://github.com/emresimseeek/quorix/issues/170)).
  Before the first of these operations all nodes need this version; with an older member they answer `503` and name it. After the
  first one a node with 1.1.2 or older can no longer join, so there is no way back from then on.
- The tasks of `_shrink`, `_split` and `_clone` report the copied documents and cannot be cancelled, as in OpenSearch.
- `POST /_tasks/{task_id}/_cancel` answers as OpenSearch: `200` with `node_failures` for tasks that are missing, finished or cannot
  be cancelled. A cancelled by-query task keeps the waiting time of its finished batches in `throttled_millis`, and the error of a
  stored task has no `root_cause`.
- `_update_by_query`, `_delete_by_query` and `_reindex` finish correctly when the copy on their node is removed or moves to another
  node during the run. Before, they failed or left the copies different.
- `_rethrottle` now matches OpenSearch: lowering `requests_per_second` leaves the current batch delay running and applies from the
  next batch, raising or repeating it scales the remaining wait by `old_rate / new_rate`, and `-1` wakes immediately without adding
  to `throttled_millis`.
- An index that is created in the first seconds of a new cluster no longer stays red. Creating an index waits until the cluster is
  founded, and answers `503` when that takes longer than the timeout ([#179](https://github.com/emresimseeek/quorix/issues/179)).
- Anomaly detectors keep their models after a restart and when another node becomes the cluster manager
  ([#172](https://github.com/emresimseeek/quorix/issues/172)). The models are stored in `.opendistro-anomaly-checkpoints` and
  deleted with the detector or when they are older than seven days and three intervals; what is missing is learned again from the
  last 40 windows. A window counts as done when its results are stored, after at most three attempts.
- A snapshot management policy records `creation.pending_name` before creating a snapshot, so a new cluster manager finishes or
  checks that snapshot instead of making a second one for the same trigger ([#173](https://github.com/emresimseeek/quorix/issues/173)).
  A snapshot stuck in `IN_PROGRESS` ends as `TIME_LIMIT_EXCEEDED` after `creation.time_limit` (24 hours when unset).
- Writing into hundreds of small indices at the same time stays within the node's memory instead of stopping a 1 GB node
  ([#167](https://github.com/emresimseeek/quorix/issues/167)); writers slow down under memory pressure and receive HTTP `429` if the
  node stays full for 2 seconds (or when 64 writers are already waiting).

### Changed

- Updating a detector that runs is refused with `400`, as in OpenSearch. A historical analysis that is interrupted by a restart
  ends as `STOPPED`, and one whose results cannot be stored as `FAILED`.

## [1.1.2] - 2026-12-29

Every node of a cluster gives the same answers, and jobs of plugins survive changes and a new cluster manager. The data format stays
as it is: nodes with 1.1.1 and 1.1.2 work together during an upgrade, and the way back to 1.1.1 is open.

Before you update: bring all nodes to 1.1.2 before you change monitors, policies, transforms, rollups or security settings.

### Fixed

- A snapshot management policy deletes only snapshots that it has made itself. Before, a policy `daily` also deleted the snapshots
  of a policy `daily-prod` and snapshots made by hand with a name like `daily-before-upgrade`, and counted them for `min_count` and
  `max_count` ([#177](https://github.com/emresimseeek/quorix/issues/177)). New snapshots name their policy in `metadata.sm_policy`,
  as in OpenSearch. Snapshots of older versions do not: a policy deletes them only when it remembers them or when the name is
  exactly `<policy>-<date>-<8 characters>`. Delete others by hand.
- Writes with an ingest pipeline into an index that does not exist yet (request pipeline, item pipeline, template
  `default_pipeline`/`final_pipeline`, pipelines that change `_index` or `_routing`, and data streams) now create the
  target index and succeed on every node of a cluster ([#162](https://github.com/emresimseeek/quorix/issues/162)).
- Closing and opening an index now work on every node of a cluster, including nodes without a copy of the index;
  closing refreshes the holders first, and subsequent `_refresh`, `_search`, `_count`, `msearch_template`, and by-query
  requests answer `400 index_closed_exception` with the index name across nodes
  ([#163](https://github.com/emresimseeek/quorix/issues/163)).
- Cloning, splitting, or shrinking an index through a follower node now runs on the cluster manager so it sees
  `index.blocks.write=true` immediately without reading stale cluster state.
- `_bulk` now matches OpenSearch 3.10.1 when an item names an invalid index (only that item fails with `400`), when the
  body omits the trailing newline (`400` on every node), when a `delete` uses an external version on a missing index
  (creates the index and returns `404 not_found` with `errors: false`, and bulk items omit `root_cause` while `not_found`
  deletes do not flip `errors` to `true`), when document JSON is broken
  (`mapper_parsing_exception: failed to parse`), and when `require_alias=true` is used with a `delete` on a real index
  ([#164](https://github.com/emresimseeek/quorix/issues/164)).
- `_delete_by_query`, `_update_by_query`, and `_reindex` now retry bulk writes refused with `429` (including
  `index.blocks.read_only_allow_delete`) up to 10 times with exponential backoff up to 10 seconds per retry on both
  single-node and cluster paths ([#165](https://github.com/emresimseeek/quorix/issues/165)).
- Writes reaching the primary node itself (and cluster-manager writes or `_bulk` items refused before execution) now
  wait for a new cluster manager or primary until `timeout` instead of failing immediately with `503`
  ([#168](https://github.com/emresimseeek/quorix/issues/168)).
- Restoring an index from a snapshot or recovering it from files now preserves its checkpoint so restarting the primary
  keeps equal in-sync replicas instead of re-copying them (including indices restored by 1.1.0 and 1.1.1)
  ([#169](https://github.com/emresimseeek/quorix/issues/169)).
- Shrinking a multi-shard index through a `cluster_manager`-only node now scopes rollup planning to the scrolled
  indices instead of failing with `404 search_context_missing_exception`.
- A write without an id whose primary node shuts down at that moment is no longer written twice by the retry (`_version` 2 for a
  new document). A node that shuts down now closes its QUIC and TCP connections at the same time.
- The store size of an index counts every segment that is on the disk, also after a refresh or write that failed
  ([#148](https://github.com/emresimseeek/quorix/issues/148)). `_stats` and `_cat/indices` showed too little until the next refresh that succeeded,
  and a rollover by size could come late.
- Settings of SQL and PPL that are set through `_plugins/_query/settings` are kept after a restart and are the same on every
  node ([#171](https://github.com/emresimseeek/quorix/issues/171)).
- The state of transforms, rollups, monitors and index policies ends the same on every node when two jobs finish at nearly the
  same time or the cluster manager changes, and an object whose creation was acknowledged is no longer replaced by an older
  state ([#153](https://github.com/emresimseeek/quorix/issues/153)). Complete upgrading all cluster nodes before modifying
  scheduled jobs or security settings.
- A change or deletion of a monitor, workflow, index policy or snapshot management policy wins over a run that is under way: the
  run no longer stores its older state over it, and an index that was taken out of its policy is not deleted by an action that was
  already prepared ([#153](https://github.com/emresimseeek/quorix/issues/153)).
- A snapshot management policy whose deletion of old snapshots fails waits between the attempts and gives up after three retries.
  Before, it tried again at every check and showed no error.

### Changed

- Alerts have random ids, as in OpenSearch, instead of ids that contain a counter. Ids of existing alerts stay.
- Executing a monitor or workflow that changes at the same moment answers `409`, and `503` when the result cannot be stored.
- Loading needs about 40 % less memory at its peak: documents leave the memory as soon as the segment they are in is on the disk,
  and not at the end of the refresh.
- Writing into some hundreds of indices at the same time is faster than in OpenSearch: 327,000 documents into 200 indices took 5 s,
  OpenSearch 21 s (4 processors, 4 GB; [#119](https://github.com/emresimseeek/quorix/issues/119)). Quorix takes more memory
  while it does so, see "Known differences".
- A `pinned` query inside another query, such as `bool`, looks up its ids once per segment instead of once per 1,024 documents
  ([#151](https://github.com/emresimseeek/quorix/issues/151)).

## [1.1.1] - 2026-12-28

Quorix on Kubernetes in production. Searches, the data format and the other ways to run Quorix stay as they are, so nodes with 1.1.0
and 1.1.1 work together and the way back to 1.1.0 is open.

Before you update a Helm release: use `helm upgrade --reset-then-reuse-values`. With `--reuse-values` the old image tag and the old
grace period stay in place, and the chart refuses them with a message that names the settings to pass.
[deploy/README.md](deploy/README.md) has a new chapter "Kubernetes in production" with a complete example.

### Fixed

- Helm: a pod is ready only when the open copies assigned to it at join time have caught up after
  its start (closed indices, copies blocked by `allocation.enable: none` or `new_primaries`, and
  replicas under `allocation.enable: primaries` are skipped). The 30-minute limit
  (`quorix.readiness.catch_up_timeout`) starts at process startup before joining; when it expires,
  the pod becomes ready once joined and logs what is missing
  ([#156](https://github.com/emresimseeek/quorix/issues/156)).
- Helm: pods stay ready when the password of `admin` changes. The probes use `GET /_quorix/live` and `GET /_quorix/ready`, which need no
  login and answer with an empty `200` or `503` ([#154](https://github.com/emresimseeek/quorix/issues/154)).
- Helm: a release that was installed with an older chart can be updated with its stored values
  ([#161](https://github.com/emresimseeek/quorix/issues/161)).
- A node that stops tells the service first and answers requests for a moment longer (`shutdown.pre_drain_wait`; 10 seconds in the
  chart), so clients no longer meet closed connections during an update.

### Added

- Renewed certificates of the HTTP and the transport port are used without a restart; the files are checked every 30 seconds. A
  broken, unreadable, oversized, or mismatched file is reported and the old certificate stays. A new or unreadable CA logs a warning; a new CA still needs a restart. The metric
  `quorix_tls_cert_expiry_seconds` shows when each certificate ends ([#157](https://github.com/emresimseeek/quorix/issues/157)).
- Helm: node selection, tolerations, affinity, topology spread, priority class, extra settings, environment, volumes and containers,
  Ingress, NetworkPolicy, ServiceMonitor, PrometheusRule, certificates of cert-manager and the policy for volumes of deleted pods. A
  schema checks the values. Passwords in `extraConfig` are refused, because they would be readable in a ConfigMap
  ([#158](https://github.com/emresimseeek/quorix/issues/158)).

## [1.1.0] - 2026-12-27

For indices that are larger than the memory of the machine. Searches no longer load whole parts of an index into memory,
sorted and filtered searches over logs lose their long tail, and loading takes less memory and processor time.

Before you update:

- **Take a snapshot. There is no way back to 1.0.8 without one.** Once every node runs 1.1.0, new segments hold a table that older
  versions refuse to open. While a node with an older version is in the cluster, segments are written in the old form.
- **Free disk space.** Segments of older versions hold some parts compressed as one piece. They are unpacked once into files
  beside the segment when a search needs them; for 15 GB of JSON the data directory grew from 11.8 to 17.3 GB. The space
  comes back when the segments are merged, for example by `POST /<index>/_forcemerge`. The first search over a large old
  index can take several seconds because of this. When the disk is almost full, the memory is used instead, within its limits.

Nodes can be updated one after the other, and data of all older versions is read; [deploy/README.md](deploy/README.md) describes
the steps under "From 1.0.8".

### Fixed

- A flush or refresh that fails while writing keeps every acknowledged write and delete visible to document reads and
  publishes them on the next refresh that succeeds, without a restart ([#146](https://github.com/emresimseeek/quorix/issues/146)).
- A search no longer shows two versions of a document, or a deleted one, when a merge ends or a second refresh starts while a
  refresh is running ([#147](https://github.com/emresimseeek/quorix/issues/147)).
- `preference` chooses the copy that answers, in searches and in document reads ([#143](https://github.com/emresimseeek/quorix/issues/143)). `_only_local` fails when the node has no copy
  that can answer; before, the request could be passed on to another node.
- The tokens of `icu_tokenizer` and `thai` have the types and positions of OpenSearch ([#144](https://github.com/emresimseeek/quorix/issues/144)): one type for Han, Hiragana and
  Katakana, flags are tokens, `½` is none, and numbers with letters, currency signs and combining marks are cut at the same
  places. What stays different comes from the dictionaries, see "Known differences". Reindex fields that use these tokenizers.
- A phrase search over a large index no longer takes several gigabytes of memory ([#138](https://github.com/emresimseeek/quorix/issues/138)). Positions, doc values, norms
  and the table from documents to ids are mapped from the disk. The request cache has a limit in bytes, the other caches
  follow the memory of the node, and what a search needs is counted: when it does not fit, the answer is `429` with
  `circuit_breaking_exception`.
- A merge writes the new segment to the disk piece by piece. Merging 8 GB of long texts into one segment needs about 200 MB of
  memory; before, it failed on a machine with 6 GB ([#138](https://github.com/emresimseeek/quorix/issues/138)).
- The first search after a restart sees every acknowledged write ([#142](https://github.com/emresimseeek/quorix/issues/142)). Deleted documents and old versions could
  appear again until the next refresh. An index with `refresh_interval: -1` no longer shows new documents before a refresh.
- Sorting log lines by time with a filter on another field no longer takes seconds on a large index ([#140](https://github.com/emresimseeek/quorix/issues/140)).
- `ids` queries look up their documents directly instead of walking the whole index ([#141](https://github.com/emresimseeek/quorix/issues/141)).
- Highlighting of long texts returns the same fragments as OpenSearch 3.10.1 ([#136](https://github.com/emresimseeek/quorix/issues/136)), and the `plain` highlighter no
  longer takes seconds for them ([#137](https://github.com/emresimseeek/quorix/issues/137)).
- The `standard` tokenizer needs time in proportion to the text for a long run of `_` in front of a letter and for very long
  words. Before, 40,000 such characters took more than a second. With `max_token_length: 1` an emoji no longer stops the node.
- The `icu_tokenizer` and `thai` tokenizers read a long run of Chinese, Japanese or Thai letters once instead of once per
  word. 20,000 Thai letters without a space took minutes with `icu_tokenizer`.
- The `icu_tokenizer` splits Thai, Lao, Khmer and Burmese text with the dictionaries, as OpenSearch does, and a `・` is no longer
  a word. Reindex fields with such text, because their words change.
- Very long scripts, SQL conditions and heavy regular expressions are refused or processed instead of stopping the node. The
  limits: 1,000 operators in a row in Painless and PPL, 512 in SQL, 256 `UNION` clauses, 400 PPL commands, and 50,000 states of a
  regular expression, also when `max_determinized_states` asks for more.
- Transforms, rollups, monitors and policies: two jobs that end at the same time no longer leave the cluster manager with an
  older state than the other nodes, and a node that is no longer the cluster manager does not write its state any more
  (part of [#153](https://github.com/emresimseeek/quorix/issues/153)).
- Helm: a node that needs more than three minutes to recover its data is no longer restarted again and again
  ([#155](https://github.com/emresimseeek/quorix/issues/155)).

### Changed

- `text` fields no longer store where each word starts and ends in the text, unless the mapping asks for it with
  `index_options: offsets`. OpenSearch does the same. Loading and merging have less to do; the highlighters analyze the text of
  the hits instead. Segments of older versions stay readable and lose these data when they are merged.
- Words that wait in memory for the next flush take less space, so more documents fit into one segment.
- The analyzer `standard`, and analyzers that begin with the tokenizer `standard` and the filter `lowercase`, are faster for ASCII
  text on ARM and x86 processors.
- `_bulk` parses each document once, and range indices of numbers and dates are built from the stored values.
- `_count`, range filters, and `terms` and `date_histogram` aggregations with a time range read only the segments and blocks at the
  edges of the range. Several such aggregations in one request share one pass over the documents.
- Searches wait less for writes: a refresh reuses the open parts of segments that did not change.
- Forced merges take less processor time: compatible blocks of stored documents are copied as they are, and ids and ranges are merged
  instead of built anew.
- The table from documents to ids is part of the segment, and the sequence numbers are read from the disk. Both took memory or
  extra files that grew with the number of documents. Filter caches count towards the circuit breakers.
- `_bulk` requests are faster, most of all into data streams ([#139](https://github.com/emresimseeek/quorix/issues/139)).
- `terms` and `date_histogram` aggregations over numbers and dates use all processors and count without a hash table when the
  values allow it.
- Phrase searches and all highlighters are faster on long texts.
- Searches over data that is larger than the memory read less from the disk: scattered lookups read only the pages they need,
  scans of whole columns still read ahead.
- Pages of a scroll or a point in time with `search_after` no longer walk over all documents that are left, so reading a large
  index to the end takes time in proportion to its size ([#145](https://github.com/emresimseeek/quorix/issues/145)).

### Added

- The Helm chart is published with every release: `helm install quorix oci://ghcr.io/emresimseeek/charts/quorix --version 1.1.0`
  ([#159](https://github.com/emresimseeek/quorix/issues/159)).
- `neural_sparse` queries work without a model ([#131](https://github.com/emresimseeek/quorix/issues/131)): the analyzers `bert-uncased` and `mbert-uncased` are built in,
  `analyzer` can be set in the query, and `bert-uncased` is used when neither a model nor `query_tokens` is given. Sparse
  `semantic` fields accept `semantic_field_search_analyzer`.

## [1.0.8] - 2026-12-26

Nodes can be updated one after the other, and a cluster can go back to 1.0.7. Before going back, search pipelines of a kind
that 1.0.7 does not know have to be deleted; [deploy/README.md](deploy/README.md) names them under "Back to 1.0.7". A node
with 1.0.8 starts although it cannot read a pipeline, script, model or policy of a newer version.

### Added

- Support the `semantic` highlighter ([#127](https://github.com/emresimseeek/quorix/issues/127)): `"type": "semantic"` sends
  the extracted query text and field values to the remote model given in `options.model_id` in batched `inputs` calls
  (chunked by `options.max_inference_batch_size`, default 100), validates and applies returned UTF-16 sentence spans with
  custom tags, `encoder: "html"`, and `no_match_size`, supports `nested.inner_hits` with
  `ext.semantic_highlighting_batch`, checks `cluster.search.enabled_system_generated_factories` when batch mode is
  requested explicitly, runs after DLS/FLS filtering outside shard locks, and executes once on the coordinating node in a
  cluster.
- A node calls remote models ([#126](https://github.com/emresimseeek/quorix/issues/126)): `semantic` fields, the processors
  `text_embedding`, `sparse_encoding`, `text_image_embedding` and `rerank`, `neural` and `neural_sparse` queries and
  `_plugins/_ml/models/{id}/_predict` send the text to the endpoint of the connector and work with its answer. The built-in
  `connector.pre_process.*` and `connector.post_process.*` functions and Painless scripts are supported.
  - The credentials of a connector are stored encrypted. A single node makes its key file by itself. In a cluster every node
    needs the same key (`plugins.ml_commons.keystore_path`, `QUORIX_ML_MASTER_KEY` or `ml.masterKeySecret` of the Helm
    chart), and every node has to run 1.0.8;
    before that, a connector with a credential is refused. A credential that was entered in an older version has to be
    entered again.
  - `plugins.ml_commons.trusted_connector_endpoints_regex` and `plugins.ml_commons.connector.private_ip_enabled` have the
    defaults of OpenSearch 3.10.1. Addresses for the metadata of cloud servers stay blocked unless they are named in the list
    of private endpoints.
  - Users need the permissions `cluster:admin/opensearch/ml/*` as in OpenSearch, and the access settings of model groups also
    hold for `neural` queries and for writing.
  - When too many requests wait for a model, further ones get HTTP 429; searches and writes without a model go on.
- Cross-cluster searches (`remote:index`, including mixed local and remote indices) now support `scroll`, point in time (with `search_after`, `slice`, and `allow_partial_pit_creation`), and `collapse` (including `inner_hits` and validated positive `max_concurrent_group_searches`) over HTTP(S) against Quorix 1.0.4+ and OpenSearch 3.10.1, sharing the `CrossId` (`m.<...>`) cursor format and `Contexts` storage with multi-node searches ([#125](https://github.com/emresimseeek/quorix/issues/125)).
  - Multi-cluster `scroll` maintains a bounded k-way merge buffer on the coordinator node (enforcing `search.max_open_scroll_context`), honors `skip_unavailable` when a remote stops between pages, and cleans up remote and local contexts on completion, failure, delete, or cancellation; `_shard_doc` sort is refused across more than one cluster.
  - Validation matches OpenSearch 3.10.1 for invalid `scroll`, `pit`, and `collapse` combinations (such as `scroll` + `collapse`, `scroll` + `pit`, `scroll` + `from > 0`, `pit` + indices in path, and non-positive `max_concurrent_group_searches`).
- `POST /_plugins/_ism/simulate` now returns OpenSearch 3.10.1 simulation results for `policy_id` and inline `policy` payloads.

### Changed

- Multi-shard `_bulk` requests now index eligible shard groups concurrently on the bounded `write` pool, replicate touched shards concurrently while releasing each shard's write permit as soon as it finishes, and refresh touched shards concurrently when `refresh` is requested ([#119](https://github.com/emresimseeek/quorix/issues/119)).
- Shard refreshes now release the shard state lock across `DwptPool::refresh_with_cut()`, metadata snapshots and bulk target routing avoid per-item shard locking, WAL batch submission looks up open shard handles under a single lock, and `ShardSegmentFiles` relies on one directory sync per commit instead of one per flushed segment ([#119](https://github.com/emresimseeek/quorix/issues/119)).

### Fixed

- ML connectors now parse, validate, store, return, and apply `client_config` (`max_connection`, `connection_timeout`, `read_timeout`, `retry_backoff_millis`, `retry_timeout_seconds`, `max_retry_times`, `retry_backoff_policy`, and per-connector `skip_ssl_verification`), including inline connectors on `models/_register`; unsupported `mutual_tls_enabled: true` and `keystore_type` are rejected with HTTP 400 ([#130](https://github.com/emresimseeek/quorix/issues/130)).
- ISM, Snapshot Management, Rollup, Transform, and Notifications REST responses now match OpenSearch 3.10.1 shapes and errors:
  - `PUT /_plugins/_ism/policies/{id}` returns the double-nested `"policy": {"policy": ...}` envelope and echoes the requested `schema_version` (defaulting to `1` on `PUT` and `31` on `GET`/list), empty `ism_template` serializes as `null`, `7d`/`14d` durations no longer collapse to weeks, list entries omit `_version` and support `size`/`from`/`sortField`/`sortOrder`/`queryString`, `DELETE` rejects unrecognized query parameters and returns the full config-index delete envelope, policy validation/JSON/conflict errors match OpenSearch types and messages, and `/_plugins/_ism/{add,remove,change_policy,retry,explain}` match missing-parameter/missing-policy/missing-index errors, `index_uuid` on failures, and `validate_action`/`show_policy` options.
  - Legacy `/_opendistro/_ism/*` and `/_opendistro/_rollup/*` routes now reach plugin handlers instead of being intercepted by the SQL/PPL legacy check.
  - Snapshot Management policies return `schema_version: 31`, `enabled_time: null` when disabled, optional `time_limit`, `acknowledged: true` on `_start`/`_stop`, full delete envelopes, list entries without `_version`, `{"policies": []}` on missing `_explain`, and require matching `if_seq_no`/`if_primary_term` on `PUT`.
  - Transform responses serialize `data_selection_query.match_all.boost` as float `1.0`, and Notifications responses include `total_hit_relation: "eq"`, `plugin_features.tooltip_support`, OpenSearch `allowed_config_type_list` ordering, and `delete_response_list` on single-config `DELETE`.
- `_bulk` writes (`index`, `create`, `update`, `delete`) to missing indices with `action.auto_create_index: false` now include `resource.id` and `resource.type: "index_expression"` on each item error.
- `rerank` search response processor now matches OpenSearch 3.10.1 (`ext.rerank.query_context` without query-text fallback, `ml_opensearch` and `by_field`, pipeline validation errors, `ml-commons` `TEXT_SIMILARITY` built-in pre/post-process functions, `max_score` propagation on forwarded searches, and caller security binding in forwarded search steps).
- Search, aggregation, and error parity fixes matching OpenSearch 3.10.1 ([#129](https://github.com/emresimseeek/quorix/issues/129)):
  - `percolate` hits now include `fields._percolator_document_slot` (or `_percolator_document_slot_<name|field>` with multiple clauses), including with `stored_fields: "_none_"`, and compute highlights against the percolated documents (unprefixed for a single document, `<slot>_<field>` when multiple documents are provided).
  - `geohex_grid` now computes real H3 cell indices using `h3o` (shared with `geo_grid` `geohex` queries, which decode H3 cell boundaries and filter exact cell membership), and `size: 0` searches with `geohex_grid` omit `terminated_early`.
  - `percentile_ranks` with `hdr` now includes the full matching bucket count to match HDR `getPercentileAtOrBelowValue`.
  - Single-point ascending `min` `_geo_distance` sorts in meters now match OpenSearch 3.10.1 arc distance even when `distance_type: "plane"` is specified.
  - Unsupported `multi_match` `type` values now return `parse_exception` with `failed to parse [multi_match] query type [<type>]. unknown type.`.
  - `terminated_early: true` on `size: 0` aggregation searches is now emitted only for queries whose hit count terminates early on OpenSearch 3.10.1 (omitted for `range`, `terms`, `prefix`, `match_none`, and `bool` queries containing them).
  - `hybrid` query execution no longer truncates sub-query hits across co-located shards on a single node before global fusion.
- `hybrid` fusion, search pipeline validation, and execution parity with OpenSearch 3.10.1 (`neural-search` 3.10.1.0):
  - `min_max` normalization now uses `f32` arithmetic with the `0.001` floor (`MinMaxScoreNormalizer.MIN_SCORE`), returns `1.0` for single/equal scores, and supports per-sub-query `lower_bounds` / `upper_bounds` with `apply`, `clip`, and `ignore` modes.
  - `l2`, `z_score` (Apache Commons `DescriptiveStatistics` sample standard deviation, `score == mean -> max`, `std_dev == 0 -> min`, `z <= 0 -> 0.001`), `rrf` (HALF_UP 10-decimal `f32` quantization, `rank_constant` in `1..=10000`, `normalization-processor` `rrf` support), and `arithmetic_mean` / `geometric_mean` / `harmonic_mean` combination now match OpenSearch `f32` semantics (including missing sub-queries treated as `0.0` in `arithmetic_mean`).
  - Search pipeline parsing now matches OpenSearch 3.10.1.0 validation and error messages for normalization/combination techniques, compatibility (`z_score` allows only `arithmetic_mean`), weight bounds (`[0.0, 1.0]`, sum within `0.01` of `1.0`), `score-ranker-processor` `combination.rank_constant`, and `min_max` bounds parameters.
  - `hybrid` queries now reject `boost != 1.0`, require `pagination_depth` when `from > 0`, honor `pagination_depth` without expanding to `from + size`, reject `from >` collected count, reject mixed `_score` + field sorts without `collapse`, run field-sorted sub-query collection and re-sorting via `rank_inner_docs`, compute exact union `hits.total`, return `max_score: 0.0` for empty score-sorted results, and compare `min_score` in `f32`.
- Anomaly detection `search_raw` now searches result indices across the cluster instead of only the local node.
- Snapshot create and restore now accept data stream names directly in `indices` and filter `_all`, `*`, `+`, and `-` expressions following OpenSearch 3.10.1 `RestoreService` and `IndexUtils.filterIndices` (including stripping `.ds-` before applying `rename_pattern`).
- Semantic fields and `neural` queries match OpenSearch 3.10.1 across live comparison checks:
  - `_explain` now rewrites `neural` queries targeting dense, sparse, and chunked `semantic` fields.
  - Coordinator-level `neural` validation and missing-model errors return direct `illegal_argument_exception` / `status_exception` responses instead of `search_phase_execution_exception`.
  - Default `chunking: true` / `fixed_token_length` `token_limit` is `384`, non-final `fixed_token_length` chunks keep their trailing space, `delimiter` chunking keeps delimiters (including delimiter-only segments), and empty/whitespace input on a chunked semantic field returns HTTP 400 `empty docs`.
  - Sparse `alpha_mass` pruning stops before exceeding the target mass sum instead of after.
  - Top-level `knn`/`neural` queries truncate merged multi-segment hits to `k` to match `hits.total.value`.
  - Nested `knn` (including chunked and nested `semantic` fields) translates internal distances to OpenSearch scores (for example `(1 + cos) / 2` for `cosinesimil`), compiles radial constraints with the same `score_transform` rules as top-level `knn`, and picks the best matching child per parent when `inner_hits` is absent.
  - `PUT /{index}/_mapping` rejects omitting `chunking` on an existing chunked `semantic` field, invalid `raw_field_type` returns `mapper_parsing_exception`, and missing-model errors include the model ID.
  - `POST /_plugins/_ml/models/_register` normalizes `function_name`/`algorithm` to uppercase, auto-deploys `REMOTE` models unless `?deploy=false`, and honors `?deploy=true`.

## [1.0.7] - 2026-12-25

Once every node of a cluster runs 1.0.7, the cluster switches to placement version 4. **After that switch, there is no way back to 1.0.6 or older** except restoring a snapshot taken before the upgrade, so take a snapshot first. A cluster with at least one node of 1.0.6 stays on version 3 and can still go back.

### Added

- A single node with data streams now grows into a cluster and brings the streams, generations, and backing indices along ([#111](https://github.com/emresimseeek/quorix/issues/111)).
- `POST /_cluster/reroute` accepts `allocate_replica`, `allocate_stale_primary` and `allocate_empty_primary` for each shard
  ([#115](https://github.com/emresimseeek/quorix/issues/115)), once the cluster is on placement version 4. `allocate_stale_primary` is refused when the node holds no
  data of the shard, all commands of a request are applied together or not at all, and a node that returns with an older
  copy deletes it only after another node confirms that it has the new one open.
- Fields of the type `semantic` ([#113](https://github.com/emresimseeek/quorix/issues/113)): the embeddings are written by themselves to `*_semantic_info` (dense vectors
  or sparse tokens, with optional chunks) for `_doc`, `_bulk`, `_update` and `_reindex`, without an ingest pipeline. A
  document whose model call fails does not fail the others, unchanged text does not call the model again, and other writes
  to the shard go on while the model answers. `neural` queries find the model from the mapping or from `search_model_id`,
  and a field that a user may not see hides its `*_semantic_info` too.
  - `model_selection`, `skip_existing_embedding: true`, `fixed_char_length` chunking and `semantic_field_search_analyzer`
    are refused with HTTP 400.
  - Unlike OpenSearch, a semantic field that is set to `null`, emptied or removed also loses its `*_semantic_info`, so the
    old text and vectors are no longer found.
  - A node cannot call remote models yet ([#126](https://github.com/emresimseeek/quorix/issues/126)). Until then these
    fields can be mapped, but documents that need an embedding are refused.

### Fixed

- `_delete_by_query`, `_update_by_query`, and `_reindex` over a filtered alias now keep the alias filter when their
  indices live on different nodes (including with slices and `wait_for_completion=false`), instead of touching or
  copying documents outside the alias ([#124](https://github.com/emresimseeek/quorix/issues/124)).
- Point in time, `_msearch`, `_search/template`, `_msearch/template`, asynchronous search, `_field_caps` with
  `index_filter`, document-level alerting monitors, and continuous transforms now preserve alias filters across indices
  and nodes instead of refusing or dropping them, and `SELECT COUNT(*)` works over filtered aliases and split indices.
- `_mapping` and `_settings` now match OpenSearch 3.10.1 for range `doc_values`, `version` `index: false`, flat `knn_vector` `doc_values`, scriptless `derived` mappings, `geo_point` `index` default, `index.codec.compression_level` sibling keys, and `index.knn.derived_source.enabled` ([#114](https://github.com/emresimseeek/quorix/issues/114)).
- Mapping, geo query/aggregation, ingest `date`/`date_index_name`/`json`, `PUT /_mapping` conflict, and index-settings errors now match OpenSearch 3.10.1 types, reasons, and nested causes ([#114](https://github.com/emresimseeek/quorix/issues/114)).
- Bulk writes to a missing index with `action.auto_create_index: false` now report plain `no such index [x]`, and adding a second write index to an alias now returns HTTP 500 `illegal_state_exception` ([#114](https://github.com/emresimseeek/quorix/issues/114)).
- Pruning of sparse vectors (`top_k`, `alpha_mass`) keeps the same tokens on every node when their weights are equal, and
  ingest processors write whole float numbers as `1.0` like OpenSearch.
- `POST /{alias}/_rollover` and data stream rollover work when the cluster manager executing them holds no copy of the
  write index, including rollovers started by ISM policies ([#121](https://github.com/emresimseeek/quorix/issues/121)).
- Requests sent to nodes that hold no copy of an index (or are excluded by allocation filters) now match the answers of
  nodes that do ([#123](https://github.com/emresimseeek/quorix/issues/123)):
  - `_search_shards`, `_analyze`, `_cat/count`, `_cat/segments`, `_update_by_query`, `_reindex`, and SQL/PPL `_explain`
    no longer treat indices placed on other nodes as unavailable.
  - `_cat/indices`, `_cat/shards`, `_cat/recovery`, `_cat/allocation`, `_list/indices`, `_list/shards`, and
    `_cluster/stats` now report the real store sizes of copies on other nodes instead of `0b`.
  - `_cat/segments` lists primary and replica copies from all nodes holding the index, and `_data_stream/_stats` sums
    store sizes across all nodes holding the backing indices.
  - `_cluster/stats` now sums `fielddata`, `completion`, and `segments.count` across all nodes, and
    `/_plugins/_knn/stats` reports every node in the cluster.
  - `/_plugins/_knn/warmup/{index}` and `/_plugins/_knn/clear_cache/{index}` now run on the nodes holding copies instead
    of failing on nodes without one.
  - Writes to a newly created alias on a node that has not yet received the new cluster state now wait for it instead of
    failing with `already exists as alias`.
- Alias and data stream `_rollover` with `max_age` now measure age from the write index's `index.creation_date`
  (alias rollover previously always evaluated age as 0, and data stream rollover used the stream's creation time)
  ([#122](https://github.com/emresimseeek/quorix/issues/122)).
- Searches over indices placed on different nodes now match OpenSearch 3.10.1 more closely:
  - Search-time `derived` fields no longer evaluate on nested child documents (which previously dropped matches to 0).
  - `terminated_early` is omitted on plain `size: 0` searches, empty indices, nested `size: 0` aggregation searches, and
    `sampler`/`diversified_sampler`/`parent` aggregations, and is reported as `false` when `terminate_after` is not reached.
  - `variable_width_histogram` reduces each shard before combining shard buckets, and `percentiles` merges shard digests
    with the public compression.
  - `_field_caps` merges per-node `indices` lists (including `unmapped` entries on conflicts) and returns them sorted.
  - Sorting by `_doc` subtracts each shard group's base offset, `terminate_after` caps per shard without dropping the
    summed total when nodes terminated early, and `hybrid` merges keep every shard's top candidates before fusion.
  - Point-in-time searches now allow `collapse.inner_hits`, `percolate` resolves across nodes without cross-document
    filter cache reuse, `_search/template` includes `"status": 200`, async search defaults `batched_reduce_size` to `5`,
    and invalid search parameters, `pit` with an index path, unknown `search_pipeline`, and malformed
    `collapse.inner_hits` return HTTP 400 validation errors instead of falling through.
- Index State Management now reads `index.creation_date` instead of when a shard was opened in memory, compares
  `min_primary_shard_size` against the largest primary shard instead of the average, stops instead of shrinking to 1
  shard when stats are unavailable, and reads background data stats without pinning a stale primary or remembering a
  failure for 30 seconds after a failover.
- `_data_stream/_stats` now reports the greatest timestamp across the primary shards of all backing indices (`0` when
  empty) without reading documents, matching across every node.
- `_cat/count` no longer double-counts split indices across nodes holding different shards.
- Without a configured model provider, `semantic` fields, neural ingest processors, `neural`/`neural_sparse` queries requiring encoding, `rerank`/`retrieval_augmented_generation` processors, and `/_plugins/_ml/.../_predict` now fail with HTTP 400 `illegal_argument_exception` instead of writing or returning placeholder vectors ([#126](https://github.com/emresimseeek/quorix/issues/126)).

## [1.0.6] - 2026-12-25

New multi-shard indices are split into one engine per shard; during a rolling upgrade, nothing is split until every node runs 1.0.6 and the cluster switches to placement version 3. **After that switch, there is no way back to 1.0.5 or older** except restoring a snapshot taken before the upgrade, so take a snapshot first. A standalone node splits new multi-shard indices immediately, and 1.0.5 refuses to start on that data directory afterwards.

### Added

- Multi-shard indices (`number_of_shards > 1`) are now split into one engine per shard and spread across data nodes once every node supports placement version 2; older unsplit indices stay whole until `POST /{index}/_convert_shards` is run in a cluster.
- SQL and PPL queries now run over indices whose shards or tables live on different nodes, streaming per-unit Arrow IPC pages over point-in-time scan contexts with DLS/FLS enforcement, circuit breaker limits, cancellation cleanup, copy failover before a unit's first page, cursor support, and remote scan reporting in `_explain`.

### Fixed

- Restored indices whose original index had changed its primary refused writes and never built replicas because they started at primary term 1 ([#116](https://github.com/emresimseeek/quorix/issues/116)). Stuck indices heal automatically after all nodes are upgraded.
- A node that restarted with an old cluster state no longer deletes local shard files before it has caught up with the leader.
- A document that was written twice before its segment was flushed could come back as a second, outdated hit after a crash
  or on a new replica. The older copy is now removed before the segment is stored.
- After a crash, the version of a document from before its last change could come back beside the new one, so searches
  found the document twice. The older version is now removed when the node starts, and copies that already hold such
  documents are cleaned when their segments are merged (`POST /{index}/_forcemerge?max_num_segments=1` does it at once).
- A write that waited while its primary moved to another node could be missing on a replica. The new primary now waits for
  such writes first.
- A write waiting for active copies or a multi-shard `_bulk` request holding a write permit for one shard while waiting on
  another could stall write drains (during promotion, recovery, move finish, or shard conversion). Writes no longer hold an
  in-flight slot while waiting for active copies, replication waits stop at once when the shard leaves its term, a
  multi-shard batch flushes and releases held permits before waiting on a blocked shard under one shared request deadline
  (reporting per-operation outcomes across partial flushes), and the global checkpoint no longer advances while a shard is
  not active.
- A forwarded request whose caller has gone is no longer run afterwards, so a retried write is not overwritten by its
  first attempt.
- When a node restarts, requests that already run on a connection to it are no longer cut off.
- When the node that manages the cluster was killed and came back at once, the other nodes kept using their old connection
  to it for up to a minute. Copies on that node missed the writes of that moment for so long, although the cluster was
  green, and writes to their shards waited. The old connection is now closed at once, and a copy that is found behind is
  taken out and built again.
- `_stats?level=shards` shows on a replica that it is one, with its own counters, and the real global checkpoint.
- SQL and PPL table names (quoted with backticks or double quotes, joins, subqueries, `UNION`, `DESCRIBE`, `source=`,
  `index=`, `join`, `lookup`, `append`) now resolve through the search index expression resolver: aliases with
  OR-combined filters, data streams, wildcards, comma lists, exclusions, and date math. Multi-index tables merge
  schemas with order-independent type widening and Arrow casts (missing fields become typed nulls, different scalar
  families widen to `keyword` text with mixed-field pushdown disabled so `SUM` returns `400`, and structural conflicts
  such as `geo_point`/list vs scalar error with `400` only when projected or filtered), derive remote
  `scaled_float`/`half_float` `_source` reads from each unit's own schema, expose `_index` when referenced,
  enforce DLS/FLS/masking per index, return `403` for forbidden named targets while omitting forbidden wildcard matches,
  route parameterized SQL statements when one node holds all units, and pin only referenced indices
  ([#99](https://github.com/emresimseeek/quorix/issues/99)).
- PPL aggregations now type-check at plan time (rejecting unknown functions and invalid `SUM`/`AVG` types with `400`, supporting typed `MIN`/`MAX` on text, boolean, and timestamp and `AVG` on timestamp), omit unused structural-conflict columns when output is limited or explicitly excluded, and format dates cast to text in mixed columns as UTC `yyyy-MM-dd HH:mm:ss[.fraction]`.
- `_cluster/stats`, `_stats`, `_segments`, `_recovery`, and `_cat/{shards,indices,recovery}` now report per-shard counts and placement for split indices, and maintenance operations target each shard's primary and copies.
- `_split`, `_shrink`, `_clone`, and data stream rollover now work across nodes for split indices in a cluster, including splitting a one-shard index into a split target.
- Small `_bulk` requests no longer wait 2 ms for extra companions before syncing the WAL, cutting single-client latency without reducing durability ([#118](https://github.com/emresimseeek/quorix/issues/118)).
- Multi-shard `_bulk` requests now enqueue all touched shards' WAL records before waiting for disk syncs so syncs overlap across shards and across blocking storage workers without reducing durability ([#119](https://github.com/emresimseeek/quorix/issues/119)).

## [1.0.5] - 2026-12-25

This version only repairs. A node can go back to 1.0.4, which does not know the mapping parameters that are new here
(`_source.includes`, `_source.excludes`, `_meta`, `_field_names`) and drops them.

### Fixed

- Index settings creation, update, and readback match OpenSearch 3.10.1: `write.wait_for_active_shards` applies to `shards_acknowledged`, `index.codec` stays a string when `codec.compression_level` is set, `blocks.read_only`, `mapping.ignore_malformed`, and `refresh_interval: null` are returned by `_settings`, empty/unknown `index.analysis` entries are omitted, `knn: true` reports `index.merge.policy.floor_segment: "2mb"` and `max_merge_at_once: "10"`, non-dynamic settings are rejected before value validation on open indices, and `similarity` float / `sort.field` text errors include `caused_by` ([#103](https://github.com/emresimseeek/quorix/issues/103)).
- Mapping parsing, storage, update, and readback match OpenSearch 3.10.1: `_field_names`, `_meta`, `_source.includes`/`_source.excludes` (also applied to stored `_source` while keeping full indexing and WAL replay), explicit empty `dynamic_templates: []`, template `analyzer` placeholders, `dynamic_templates` replacement on `_mapping` updates, empty multi-field names, `locale`/`print_format`/`skip_list`/`enable_position_increments` persistence and ISO locale validation, `knn_vector` flat validation/readback (`BYTE`/`BINARY`, `doc_values`, omitted default `space_type` and `index`), `version` `index: true`, `completion`/`geo_point`/`rank_feature*`/`wildcard`/`*_range` defaults, `analyzer: "default"` when `search_analyzer` or `search_quote_analyzer` is set, coerced `null_value` types (including `geo_point` strings, objects, and geohashes), negative `ignore_above`, `geo_point` `boost: 1.0` in `include_defaults`, omission of scriptless `derived` fields, trailing-dot field names stripped like Java `String.split("\\.")` across create index, `_mapping`, templates, and dynamic document mapping (while leading/middle empty segments and dot-only names are rejected, and existing indices storing trailing dots keep opening and staying searchable), rejection of `derived` inside `properties` (while existing indices keep opening), `sparse_vector` accepting, validating, and echoing `method` (requiring `method` on new mappings, refusing unknown parameters such as `term_vector`/`null_value`, and keeping existing indices without `method` open and searchable), acceptance of `und`/3-letter `locale` tags, `null_value` on `token_count`/`xy_point`, and aligned error types including `index_expression` on missing `_mapping` targets ([#103](https://github.com/emresimseeek/quorix/issues/103)).
- The `thai` tokenizer now follows Lucene/OpenJDK `BreakIteratorRules_th` for non-Thai tokens (keeping hyphenated and dotted words like `Quick-Brown` or `e-mail` as single tokens) and checks `isLetterOrDigit` on the first code point; indices analyzed before stay searchable ([#104](https://github.com/emresimseeek/quorix/issues/104)).
- Reject unrecognized query parameters on `/_cat/{aliases,count,fielddata,health,recovery,tasks}`, `/_cluster/settings`, `/_cluster/stats`, `/{index}/_source/{id}`, `/{index}/_delete_by_query`, `/{index}/_update_by_query`, `/_component_template/{name}`, and `/{index}/_open` (`task_execution_timeout` when `wait_for_completion` is not `false`), and refuse `q`- and `suggest_field`-dependent parameters when their parent parameter is absent; forwarded inter-node requests stay exempt ([#104](https://github.com/emresimseeek/quorix/issues/104)).
- Return OpenSearch-matching error types and `caused_by` details for ingest processors (`bytes`, `convert`, `date`, `date_index_name`, `dissect`, `gsub`, `fail`, `json`), check `remove` `field`/`exclude_field` before unknown parameters, and return `pattern_syntax_exception` for invalid regexes in pattern tokenizers ([#104](https://github.com/emresimseeek/quorix/issues/104)).
- Order `geohash_grid` precision-12 tie-breaks using signed `longEncode` order, return `x_content_parse_exception` for invalid `geo_distance` aggregation `origin` values, align error types and `error.line` for invalid geo queries and `_geo_distance` sorts (including rejecting `mode: "sum"` at parse time), and report `No distance unit match [...]` for unknown geo units ([#104](https://github.com/emresimseeek/quorix/issues/104)).
- `sltr` with a non-default `boost` no longer multiplies `script_feature` scores before running the model (matching OpenSearch `LtrScript.createWeight`), and `ext.ltr_log` emits shortest `f32` decimal values instead of widened `f64` digits ([#105](https://github.com/emresimseeek/quorix/issues/105)).
- `_explain` and `_validate/query?explain=true` match OpenSearch 3.10.1 for `query_string: "*"`, `function_score` filter `_name` labels, `query_string` expansion over `wildcard` and `boolean` fields, `intervals` `regexp` formatting, boosted `has_child`/`has_parent` join descriptions, and segment-proven `FieldExistsQuery` / `*:*` rewrites ([#105](https://github.com/emresimseeek/quorix/issues/105)).
- `_refresh`, `_flush`, `_forcemerge`, and `_cache/clear` in a cluster no longer fail with `503 no_shard_available_action_exception` while a replica is recovering: unstarted copies are skipped, `_shards` counts all configured copies in `total`, executed copies in `successful`, and real failures in `failed`/`failures` (without one missing index hiding other indices), status stays `200` unless an index is missing, closed, or a real shard failure occurs, and finalizing recoveries refresh before committing `CopyStarted` so acknowledged writes stay visible on newly in-sync copies ([#106](https://github.com/emresimseeek/quorix/issues/106)).
- Merge `dynamic_templates` by name in OpenSearch 3.10.1 order across component templates, composable index templates, and create-index requests (including auto-create, data streams, rollover, and `_index_template/_simulate` / `_simulate_index`), merge legacy `_template` definitions with `mergeDefaults`, preserve raw dynamic template `mapping` bodies (such as `type: "object"` and boolean `dynamic`), reject object values matching non-object dynamic templates without staging the field (matching `Can't get text on a START_OBJECT at 1:1`), and follow `TextParams.Analyzers` when omitting redundant `analyzer`, `search_analyzer`, and `search_quote_analyzer` readback ([#107](https://github.com/emresimseeek/quorix/issues/107)).
- Match OpenSearch 3.10.1 for queries on `_id`, `_index`, and `_routing` (`match`, `match_phrase`, `multi_match`, `query_string`, `simple_query_string`, `term` with `case_insensitive`, and rejections for unsupported `prefix`/`wildcard`/`regexp`/`fuzzy`/`match_phrase_prefix` queries), apply `normalizer` to `keyword` multi-field sub-fields at index time (and use raw source text when parent and sub-field have different normalizers), normalize `wildcard` and `prefix` values on `keyword` fields with a normalizer (leaving `text` wildcards unnormalized), restrict `wildcard`/`prefix`/`term` `case_insensitive` folding to ASCII while following Lucene 10.6.0 `CaseExpansion` for `regexp`, match OpenJDK `BreakIterator.getWordInstance` word splits in the `unified` highlighter (splitting at curly apostrophes such as U+2019), and apply OpenSearch's `copy_to` `sourcePaths` rule when highlighting fields ([#108](https://github.com/emresimseeek/quorix/issues/108)).
- Enforce `action.auto_create_index` (persistent, transient, and node setting; booleans and `+`/`-` pattern lists) on `_bulk` (including cluster forwarding), data stream auto-creation, and `require_alias` skips, reading the policy lazily from the current cluster state per request ([#109](https://github.com/emresimseeek/quorix/issues/109)).
- Report closed and write-blocked indices per `_bulk` item (`200` with `errors: true`, keeping the request alias in the item's `_index` and the concrete index in `error.index` for closed indices) so other items in the same request are still written ([#109](https://github.com/emresimseeek/quorix/issues/109)).
- Preserve only the error reason in replicated Raft delta replies so HTTP responses no longer double the error type and status prefix (for example on a second alias write index) ([#109](https://github.com/emresimseeek/quorix/issues/109)).
- Return `404 status_exception` for missing ISM policies (GET and DELETE), SM policies, notification configs, and anomaly detectors to match OpenSearch 3.10.1 ([#109](https://github.com/emresimseeek/quorix/issues/109)).
- Several writers that fill the index buffer at the same time no longer write more small segments than needed.

## [1.0.4] - 2026-12-25

### Added

- Cross-cluster search over HTTP(S) (`alias:pattern`, wildcard aliases, `-alias:*`, date math preserved): `_search` (with `_clusters`, `skip_unavailable`, `ccs_minimize_roundtrips=true`, `alias:index` in hits, inner hits and `top_hits`, and mergeable aggregations), `_msearch`, `_count`, `_field_caps`, `_resolve/index`, and live connection status in `_remote/info`. Runtime `cluster.remote.*` updates sync into the registry with a closed-by-default `cluster.remote.allowlist`, config/env-only credentials, redirect refusal, response size limits, sanitized remote errors, and `alias:index` caller authorization; `scroll`, PIT, writes, `ccs_minimize_roundtrips=false`, and non-mergeable aggregations over multiple clusters are refused ([#64](https://github.com/emresimseeek/quorix/issues/64)).
- A scroll and a point in time work over indices on different nodes. A node that is gone fails
  only its own shards, with `search_context_missing_exception`.
- Copies of indices are spread over the data nodes instead of staying on the first ones: a node that joins takes its
  share, and `cluster.routing.allocation.exclude._name` moves every copy off a node.
- The `move` and `cancel` commands of `POST /_cluster/reroute` move a copy of an index between nodes and stop a move.
- `cluster.routing.allocation.*` filters, `enable`, rebalance settings, `total_shards_per_node` and
  `index.auto_expand_replicas` apply to where copies are placed.
- Learning to rank `sltr` queries (standalone and in `rescore`), `ext.ltr_log`, `derived_expression` and `script_feature` features, `feature_normalizers`, and XGBoost `splits`/`missing_as_zero` models ([#78](https://github.com/emresimseeek/quorix/issues/78)).
- Searches over indices on different nodes run as a query step and a fetch step: `collapse`,
  `rescore`, `profile`, `suggest` (term, phrase and completion), asynchronous search and filtered
  aliases (also in `_count` and `_cat/count`) work there, sort values keep their type, and equal
  values come in the same order as from one node. A node that fails is reported per shard in
  `_shards.failures`, and `allow_partial_search_results` applies.
- Aggregations over indices on different nodes: every kind works, with sub-aggregations and pipelines, and gives the
  result of one node with all documents, because the nodes send partial results instead of finished ones.
- Search phase statistics: `phase_took=true` and `indices.search.request` in `_nodes/stats`
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).

### Changed

- A cluster switches to the new placement of copies when every node runs 1.0.4. After that it cannot go back to 1.0.3
  or older, only by restoring a snapshot; see `deploy/README.md`.

### Fixed

- Growing a standalone node into a cluster now initializes Raft with only the founder and holds peer joins until its
  standalone metadata is taken over, refuses takeover if another data node would receive an index primary, and rejects
  unadoptable data streams before founding ([#110](https://github.com/emresimseeek/quorix/issues/110)).
- `_update_by_query` with `ctx.op = "delete"` now sends `if_seq_no` and `if_primary_term` on single-node deletes so a
  document modified between read and delete fails with a version conflict instead of being lost.
- `_reindex` now resolves a destination multi-index write alias or data stream to its active write index before
  checking for self-reindex, refusing runs that write into an index they are reading from.
- `_explain`, `explain: true` and `_validate/query?explain=true` describe a query as OpenSearch does: each clause says
  whether it matched, functions show their filters, weights and limits, nested and joined queries show the child that
  scores, and the parts add up to the score of the hit ([#83](https://github.com/emresimseeek/quorix/issues/83)).
- `field_masking_span` is accepted as an alias for `span_field_masking`, checks field security on both the inner and
  masked fields, and scores with the collection statistics and norms of the masked field
  ([#94](https://github.com/emresimseeek/quorix/issues/94)).
- `doc_count_error_upper_bound` of `terms` and `multi_terms` is `-1` when the order says nothing about the terms that
  were left out, for example with `_count` ascending ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `significant_terms` does not count the documents of an index without the field, and `typed_keys` names
  `significant_text` `sigsterms` ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `now` in a query, a range or an aggregation stands for the same moment in the whole search.
- An index none of whose primaries is allocated: a search or a count over it and others counts its
  shards,
  `_validate/query` does not count them as successful, and `_analyze`, `_termvectors` and
  `_explain` answer `no_shard_available_action_exception`.
- A primary whose process restarted before the cluster noticed kept its term, so a late write sent before the restart
  could still reach another copy ([#45](https://github.com/emresimseeek/quorix/issues/45)).
- `_cat/segments`, `_cat/count` and `_upgrade` answer when the indices are on different nodes.
- `_shards` of `_refresh`, `_flush`, `_forcemerge` and `_cache/clear` counted a copy more than once when several nodes
  held copies of the index.
- `_recovery` and `_cat/recovery` show a moved copy as `peer` with its source node instead of `empty_store`.
- After a node was killed and started again, the first write to it waited about 30 s for the dead connection. Now it
  fails or succeeds within seconds.
- A primary that died while a new copy was becoming in sync could leave a failed, unacknowledged write on some copies
  only.
- Painless has nearly all classes and methods that OpenSearch allows: `java.time` with its formatters, units and fields,
  `BigDecimal` and `BigInteger`, `DecimalFormat`, `SimpleDateFormat`, `Calendar`, `Optional`, number streams, all
  `Collectors`, sorted maps and sets, and methods such as `groupBy`, `findResults` and `getByPath` on lists and maps
  ([#79](https://github.com/emresimseeek/quorix/issues/79)).
- A Painless script with a statement whose result is not used, such as `x + 1;`, is refused like in OpenSearch
  ([#79](https://github.com/emresimseeek/quorix/issues/79)).
- A Painless script that became native code failed on every document when it called a method that only the interpreter has,
  such as `List.stream`; it now stays in the interpreter. `hashCode` of lists, maps and numbers was 0 in native code, and
  `doc['field'][0]` failed there
  ([#79](https://github.com/emresimseeek/quorix/issues/79)).
- A `catch` of a Painless script catches only the classes it names. Before, the first `catch` ran for every exception, and
  the others never did ([#79](https://github.com/emresimseeek/quorix/issues/79)).
- `ZonedDateTime.parse` keeps the offset of the text instead of moving the time to UTC, and a negative index of a list or an
  array counts from its end ([#79](https://github.com/emresimseeek/quorix/issues/79)).
- Doc values in Painless have the methods of `List`, and those of a `geo_point` field also `lats`, `lons`,
  `geohashDistance` and `geohashDistanceWithDefault`. A geo point prints as `lat, lon`, a default distance is used for a
  document without the field, and an unknown name is an error of the document, not of the whole script
  ([#79](https://github.com/emresimseeek/quorix/issues/79)).
- `terms` over several indices shows its error bounds also without an `order`, and those of an index whose list of terms
  was just full
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `multi_terms` ordered by a sub-aggregation counts the documents of all buckets it leaves out in `sum_other_doc_count`
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `diversified_sampler` over several indices takes no documents from an index without its field
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).

## [1.0.3] - 2026-12-25

### Security

- SQL cursors now use 128-bit random IDs and are bound to the creator's user, tenant, and security epoch; foreign fetch
  and close requests return the same response as an unknown cursor without advancing or extending it.

### Added

- Helm chart: `snapshot.existingClaim` mounts a shared volume in every pod and sets `path.repo`
  ([#46](https://github.com/emresimseeek/quorix/issues/46)).
- Painless scripts now run lambdas and method references in the Tier-0 VM with `List`, `Map`, `Stream`,
  `Comparator.comparing`, and `Collectors` support ([#41](https://github.com/emresimseeek/quorix/issues/41)).

### Changed

- Ingest processors now match OpenSearch for `date` timezone handling, `date_index_name` date-math names,
  `csv` leading-only `trim`, `dissect` empty/skipped keys, `grok` literal named captures, `dot_expander`
  parameters, multi-key and empty processor objects, `gsub` Java replacement rules, `kv` validation and
  list appending, list inputs across text processors, `split` empty separator, `join` Java formatting,
  `bytes` `parse_exception`, `fingerprint` dotted lookups, `foreach` `_ingest._value`, and empty simulate
  `docs` ([#87](https://github.com/emresimseeek/quorix/issues/87)).
- Scores of `function_score`, `match_phrase` on `match_only_text` and `combined_fields` now follow OpenSearch 3.10.1,
  so the order of hits can change
  ([#93](https://github.com/emresimseeek/quorix/issues/93)).
- `terms`, `multi_terms`, `significant_terms`, and `significant_text` aggregations now reject `size: 0` and
  `shard_size: 0`, and `moving_avg` rejects `minimize: true` for `simple` and `linear` models
  ([#74](https://github.com/emresimseeek/quorix/issues/74)).
- `range` queries on `geo_point`, `geo_shape`, and `binary` fields and `intervals` queries on non-`text` fields are
  now rejected instead of matching or returning empty results ([#74](https://github.com/emresimseeek/quorix/issues/74)).

### Fixed

- Unknown query parameters are now rejected with `400` and OpenSearch-style `did you mean` suggestions across the
  verified routes instead of being silently ignored ([#88](https://github.com/emresimseeek/quorix/issues/88)).
- Geo queries, `_geo_distance` sorting, decay functions, `distance_feature`, and geo aggregations now share the
  `geo_point` reader. `geo_bounding_box` and geo grid `bounds` support `top_right`/`bottom_left`, `wkt` envelopes,
  and geohash cell outer corners; `validation_method` (`STRICT`, `COERCE`, `IGNORE_MALFORMED`) is enforced for boxes,
  distances, polygons, and sorts; and unknown parameters are rejected ([#89](https://github.com/emresimseeek/quorix/issues/89)).
- `kstem` and the stemmers `kstem` and `light_english` return the words of OpenSearch: `running` and
  `dogs` stay as they are, as their dictionary has them. Index documents again to get the new tokens
  ([#90](https://github.com/emresimseeek/quorix/issues/90)).
- Analyzers follow OpenSearch in more places: `char_group` without `tokenize_on_chars` keeps the text whole,
  `path_hierarchy` `skip` works for paths that start with the delimiter, `keep_words_case: true` ignores case
  (and the default now respects it), long tokens of `standard` end where a word may end, `minimal_galician`
  is known, the `keyword` tokenizer keeps empty values, `greek` folds `İ` to `i`, `fingerprint` leaves a
  position between texts, `pattern_replace` character filters take look-around,
  `condition` scripts may call `token.getTerm()`, filter numbers may be strings, and new indices refuse a
  `mapping` key given twice and a `synonym` rule with two arrows (existing indices still open with them).
  Several `_analyze` error types and texts match, including missing `word_list` for
  `hyphenation_decompounder`. Index documents again to get the new tokens
  ([#90](https://github.com/emresimseeek/quorix/issues/90)).
- An empty string in a numeric field and `null` in a `geo_point` field count as missing values instead of refusing the
  document, and a `binary` field that nothing can read takes any value. A single number in a range field is refused. Errors
  of values that do not fit name the document, the value and the cause
  ([#85](https://github.com/emresimseeek/quorix/issues/85)).
- Reads by id from a closed index, updates with both `doc` and `script`, unknown keys when an index or a template is
  created and an empty list of alias actions are refused. The errors of blocked and closed indices, of missing templates and
  of wrong mappings have the text and the keys of OpenSearch. `index.blocks.read_only_allow_delete` answers `429`, and
  `_shard_stores` lists green shards only when they are asked for
  ([#84](https://github.com/emresimseeek/quorix/issues/84)).
- Templates of all three kinds are checked when they are stored: mappings, settings and alias names from which no index can
  be created and unknown keys are refused. `_cluster/reroute` no longer acknowledges a command that names an unknown node or
  that is not carried out, `_cluster/allocation/explain` refuses incomplete questions, `_segments` and `_cache/clear` count
  all shards, and errors of scripts, pipelines, data streams and unknown paths are those of OpenSearch
  ([#91](https://github.com/emresimseeek/quorix/issues/91)).
- Index settings and mapping parameters are now validated like OpenSearch 3.10.1 on create, update, and template requests:
  bad values (durations, byte sizes, numeric bounds, enums, private settings, `codec.compression_level`, `soft_deletes.enabled`,
  `null_value`, unsupported parameters, reserved names `_id`/`_source`, and forbidden mapping updates) are refused, while
  valid forms (`skip_list`, `locale`, `coerce`/`ignore_malformed` on ranges, stringified scalars, `geo_point` object
  `null_value`, alias `path` updates, `_meta`, and empty analyzers at creation) are accepted. Existing stored settings and
  mappings continue to load unchecked ([#92](https://github.com/emresimseeek/quorix/issues/92)).
- A text that is no date is refused by `term`, `terms`, `match` and phrase queries on `date` fields, with the format of the
  field, and by `missing` of numeric aggregations. Geo grids refuse fields of other types, `reverse_nested` outside of
  `nested`, unknown keys in `ext`, and `after` keys without a source are refused
  ([#74](https://github.com/emresimseeek/quorix/issues/74)).
- YAML answers start with `---`, and a list or object on the line of the marker is read.
- `exists` on a field without values no longer finds documents through its multi-fields.
- `geo_point`: a geohash stands for the lower left corner of its cell instead of the center; `{"geohash": …}`, longer
  geohashes and a third coordinate are accepted, unknown keys are refused, and `ignore_malformed` wraps coordinates outside
  of the range around. `docvalue_fields` returns `"lat, lon"`, and errors name the cause. Documents that are indexed already
  keep their points until they are indexed again ([#86](https://github.com/emresimseeek/quorix/issues/86)).
- The request cache keeps the answers of filtered aliases apart from those of their index and of other aliases.
- Requests that OpenSearch refuses are refused: `_msearch` without the last newline or with an unknown key in a header,
  unknown keys and missing ids when a scroll or a point in time is read or closed, index options beside a point in time,
  `_explain` without a query and `_field_caps` without `fields`. `scroll_id` works as a parameter of the URL,
  `_cat/pit_segments` lists segments, a scroll page without `scroll` ends the scroll, and `_field_caps` shows the
  metadata fields of OpenSearch ([#82](https://github.com/emresimseeek/quorix/issues/82)).
- A search with a point in time returns its `pit_id`, also in `_msearch`
  ([#81](https://github.com/emresimseeek/quorix/issues/81)).
- `path.repo` allows every directory of a list, not only the first
  ([#67](https://github.com/emresimseeek/quorix/issues/67)).
- A write is repeated when the connection to the primary breaks before the answer, for example because its node was killed.
  A document without an id is still stored only once. Updates with a script are not repeated. When no primary is found in
  time, the answer is `503` with `unavailable_shards_exception`
  ([#50](https://github.com/emresimseeek/quorix/issues/50)).
- The documentation of the Helm chart names the step that raising one node to three needs: the first pod has to be
  deleted once, else the new pods wait for it forever ([#47](https://github.com/emresimseeek/quorix/issues/47)).
- `range`, `date_range`, `ip_range` and numeric `terms` aggregations count a document once in a bucket, also when several of
  its values fall into it ([#73](https://github.com/emresimseeek/quorix/issues/73)).
- `multi_match` with `cross_fields` also searches the keyword, number and date fields of its list, and `bool_prefix` adds
  the scores of its fields or uses its `tie_breaker` ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `top_hits` takes the `mode` of a sort and reads a field with several values like the sort of a search does
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `_source` beside `stored_fields` shows the source, `stored_fields` takes patterns such as `*`, and `top_hits` follows both
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- A search that sorts by `_score` alone returns no `sort` values, like one without a sort
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- Aggregations refuse a field type they cannot read with `400`, also on an index without documents, and statistics of a
  boolean field show their values as booleans ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- Nested `bool` queries add their scores in the order of Lucene, which changed the last digit of some scores, and a score
  halfway between two decimals is printed with the even digit ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- The `fvh` highlighter marks phrases as one, cuts its fragments like OpenSearch does, and follows `boundary_chars`,
  `boundary_max_scan`, `fragment_offset`, `phrase_limit` and `matched_fields`. `encoder: html` escapes the text of all
  highlighters ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- A script is compiled once per segment and not again for every 1,024 documents, and a script with long loops runs as native
  code on small indices too. Scripts also reuse their working memory between documents, and a regular expression is compiled
  once ([#75](https://github.com/emresimseeek/quorix/issues/75)).
- Scripts that only calculate with fields, `params`, `_score` and `Math` run without the interpreter, and a keyword that many
  documents share is read once. Native code of loops is optimized and divides whole numbers itself
  ([#75](https://github.com/emresimseeek/quorix/issues/75)).
- `more_like_this` reads a text with the analyzer of its first field and searches a word in the field where it is most
  frequent; `max_query_terms` and `minimum_should_match` count per field and per kind of source as in OpenSearch
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `span_not` guards the words before a match with `pre` and those after it with `post`; the two were exchanged
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- The scores of `span_near`, `span_or`, `span_containing` and `span_within` count overlapping and repeated matches like
  OpenSearch does ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `intervals` queries with nested rules, `max_gaps` or filters score like OpenSearch, a hole of a removed word counts as a
  gap, and a synonym of several words is matched as a phrase ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `quote_field_suffix` is ignored for a field that has no such sub-field
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- The score of `span_not` no longer counts the words of `exclude`, and `_explain` shows the score of span and `intervals`
  queries instead of 0 ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `percentiles` lists its values from the lowest to the highest percent, `geotile_grid` orders cells with equal counts
  by their number, and grids no longer lose documents of an index with many segments when `size` is small
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- The date format letters `VV` and `z` print `Z` when no `time_zone` is given
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- The members of a hit come in the order of OpenSearch, for example `highlight` before `sort`
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- A `join` field refuses `meta`, and `geo_bounding_box` refuses a box whose top is below its bottom
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `geo_bounding_box` leaves out points just below its lower corner and refuses a box without height or width
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- A script id that nobody has stored is reported as `resource_not_found_exception` for every kind of script
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `_termvectors` and `_mtermvectors` answer like OpenSearch: fields without `fields` in the request, the parts that
  `term_vector` stores, `per_field_analyzer`, `filter`, `version`, and statistics out of the index instead of the documents
  ([#76](https://github.com/emresimseeek/quorix/issues/76)).
- The `phrase` and `term` suggesters look up only the words they need and no longer read all words of a field for every
  request ([#77](https://github.com/emresimseeek/quorix/issues/77)).
- The `term` suggester takes `analyzer`, `accuracy`, `string_distance`, `shard_size` and `max_inspections`, and chooses and
  scores its suggestions like OpenSearch does ([#77](https://github.com/emresimseeek/quorix/issues/77)).
- `fuzzy` and `regexp` queries on `keyword` fields with a normalizer now normalize the pattern, and `term` queries on
  `completion` fields return no hits, matching OpenSearch ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `_reindex` validation errors for negative `max_docs` and invalid `version_type` now return `x_content_parse_exception`,
  and the kept result of a by-query task has all counters ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- Asynchronous search now supports `/{index}/_plugins/_asynchronous_search` and
  `/{index}/_opendistro/_asynchronous_search` and rejects unknown parameters on get and delete
  ([#38](https://github.com/emresimseeek/quorix/issues/38)).
- `match_phrase` on `text` fields with `index_phrases` and synonyms now scores like OpenSearch
  ([#71](https://github.com/emresimseeek/quorix/issues/71)).
- `multi_match` over `*` with `phrase`, `phrase_prefix`, or `bool_prefix` now scores like OpenSearch when a `text`
  field has `index_prefixes` ([#72](https://github.com/emresimseeek/quorix/issues/72)).
- Deleting a document that does not exist now counts as an operation with its own `_seq_no` and incrementing `_version`
  while its tombstone is kept, matching OpenSearch
  ([#69](https://github.com/emresimseeek/quorix/issues/69)).
- With `search_type=dfs_query_then_fetch` an index that maps a field as `keyword` no longer changes the scores of the
  indices that map it as `text`.
- `span_term` with `dfs_query_then_fetch` over indices that map the field as `text` and as `keyword` scores like OpenSearch: the
  terms of a shard that cannot run the query still count ([#80](https://github.com/emresimseeek/quorix/issues/80)).

## [1.0.2] - 2026-12-24

Shapes, phrases and snapshot repositories answer like OpenSearch, and a cluster takes writes without errors while its nodes
are restarted. Data of 1.0.0 and 1.0.1 is used as it is, and the nodes of a cluster can be updated one after the other.
Index files with shapes that 1.0.2 has written cannot be read by an older version: take a snapshot before the update if you
may want to go back.

### Changed

- Registering a snapshot repository (`PUT /_snapshot/{repository}`) now verifies every cluster manager and data node
  unless `verify=false` and fails with `repository_verification_exception` if any node cannot reach it. While some nodes
  still run an older version, use `verify=false` ([#51](https://github.com/emresimseeek/quorix/issues/51)).
- The files of an index are no longer copied to a node of an older version, which may not be able to read them. During an
  update a copy that such a node has to build again starts when that node is updated; until then the index is `yellow`.

### Fixed

- `geo_shape` queries compare the real shapes, with the precision of Lucene, for `intersects`, `disjoint`, `within` and
  `contains`, including holes, touching edges, the date line, `orientation`, `coerce`, `ignore_malformed`,
  `ignore_z_value` and `indexed_shape` ([#60](https://github.com/emresimseeek/quorix/issues/60)).
- Shape queries on `xy_shape` fields found nothing, because the shapes were not indexed. New documents are found; index
  documents written by 1.0.0 or 1.0.1 again, for example with `_reindex`
  ([#60](https://github.com/emresimseeek/quorix/issues/60)).
- A write that reaches a node while it shuts down is sent to another node instead of failing with status 500
  ([#68](https://github.com/emresimseeek/quorix/issues/68)).
- `text` fields with `index_phrases` or `index_prefixes` have the scores of OpenSearch, also in indices that an older
  version has written. `span_near` refuses fields without positions when a term matches
  ([#25](https://github.com/emresimseeek/quorix/issues/25)).
- `match_phrase` with one word that has synonyms scores them as a single term
  ([#70](https://github.com/emresimseeek/quorix/issues/70)).
- Keyed `histogram` and `date_histogram` aggregations keep the requested bucket order when results are merged across
  nodes ([#57](https://github.com/emresimseeek/quorix/issues/57)).
- `POST /_snapshot/{repository}/_verify` checks every cluster manager and data node with its real id and name, skips
  voting-only nodes, supports read-only repositories, removes test files after failures, and reports older nodes that
  cannot verify ([#51](https://github.com/emresimseeek/quorix/issues/51)).

## [1.0.1] - 2026-12-24

Repairs and closer answers. Data and clusters of 1.0.0 are used as they are; the nodes of a cluster can be updated one after
the other. Use `disable_objects` only when every node runs 1.0.1.

### Added

- The immutable mapping parameter `disable_objects`, at the root and on `object` and `nested` fields
  ([#43](https://github.com/emresimseeek/quorix/issues/43)).

### Changed

- The Docker Compose files and the Helm chart use the released image by default.
- Quorix is licensed under Apache-2.0 only. Version 1.0.0 stays available under MIT or Apache-2.0.

### Fixed

- Segments with an `ip`, `geo_point` or `geo_shape` field were never merged: `_forcemerge` failed, and in the background
  the number of segments and the space of deleted documents kept growing. No data was lost. Existing indices are merged
  after the update ([#65](https://github.com/emresimseeek/quorix/issues/65)).
- A write that arrives while a new copy of an index is becoming in sync can no longer be acknowledged without
  reaching that copy ([#66](https://github.com/emresimseeek/quorix/issues/66)).
- `terms` with `min_doc_count: 0` on a numeric field returns a bucket for every value, also for those that no
  document of the bucket matched ([#62](https://github.com/emresimseeek/quorix/issues/62)).
- `avg`, `sum`, `min`, `max`, `stats`, `extended_stats` and `median_absolute_deviation` refuse fields without numbers
  also where no document matches; `median_absolute_deviation` refuses `boolean` and date fields.
- Over an index without documents, `sum` on a `date` or `boolean` field has its `value_as_string`, and date buckets
  follow the format of the mapping.
- With `typed_keys`, `diversified_sampler` is named `sampler#`, like in OpenSearch.
- `scripted_metric` with a stored script that does not exist answers `404`, and `variable_width_histogram` below
  `missing` on an unmapped field is refused.
- `top_hits` in a search over several indices named the first index for every hit and could show `fields`, `script_fields`
  and `highlight` of another index's document with the same `_id`. Every hit now names its own index
  ([#63](https://github.com/emresimseeek/quorix/issues/63)).
- `top_hits` hits show `_routing`, nested hits keep their `_id` with `stored_fields: "_none_"`, and highlights are no
  longer lost with it.
- Single-bucket aggregations (`filter`, `missing`, `global`, `sampler`, `nested`, `reverse_nested`, `children`,
  `parent`) and `filters` buckets without matching documents now return the results of their sub-aggregations.
- A malformed aggregation `order` path now returns `400` (`x_content_parse_exception`) while parsing the request
  instead of `500`.
- `histogram` and `date_histogram` ignored an `order` by a sub-aggregation, and every `order` when their indices live on
  different nodes. Both are now sorted by it, and a path that leads to no number is an error
  ([#39](https://github.com/emresimseeek/quorix/issues/39)).
- A copy of an index that had just been recovered could answer searches without documents that other nodes already
  showed, until its next refresh. No document was lost. A copy is now refreshed before it answers.
- A sort with `numeric_type` compared the values before the conversion and only showed the converted ones. Values are now
  converted first, so equal ones fall through to the next sort key and `search_after` continues at the right document
  ([#40](https://github.com/emresimseeek/quorix/issues/40)).
- `percentiles` and `percentile_ranks` with the `hdr` method counted only the last index of a search over several indices
  ([#61](https://github.com/emresimseeek/quorix/issues/61)).
- Runtime script errors now report `script_stack` and `position` (`offset`, `start`, `end`) across query, sort, fields,
  aggregations, update, ingest, and `_scripts/painless/_execute`.
- Metric aggregations and `scripted_metric` can now read `_score`, including beneath bucket aggregations and across
  multiple segments.
- Painless now supports the `Character` static fields and methods and casts one-character string constants to `char`.
- The default Painless loop limit is now `1000000` (shared across nested loops), matching OpenSearch.
- `_render/template` passes valid JSON verbatim and returns non-JSON output as text.
- Indexing a stored `percolator` query that references an unmapped field now returns `400` unless
  `index.percolator.map_unmapped_fields_as_text` is `true` ([#42](https://github.com/emresimseeek/quorix/issues/42)).
- A search over many indices leaves out those that cannot match, decided from the smallest and largest value of a date
  field and from `constant_keyword` values. Before, every index was searched, and counted once more to report
  `_shards.skipped` ([#44](https://github.com/emresimseeek/quorix/issues/44)).
- A sort with `numeric_type` reads a `missing` number, documents without a value and `float` values like OpenSearch, and
  refuses `date_nanos` on fields that are no dates ([#56](https://github.com/emresimseeek/quorix/issues/56)).
- `exists` accepts a wildcard in the field name and finds objects that hold a `constant_keyword`; `regexp` and
  `doc[...]` in scripts read `constant_keyword` fields.
- `query_string` and `simple_query_string` apply the normalizer of a keyword field to wildcard, prefix, fuzzy, range and
  regular expression terms.
- `multi_match` with `most_fields` uses `tie_breaker`, and a `slop` above the integer range is refused.
- Sorting or aggregating on a `rank_feature` field is refused.
- By-query operations refuse a `max_docs` below the number of slices, and `_reindex` refuses `scroll_size`.
- `histogram`, `date_histogram` and `auto_date_histogram` counted a document several times when several of its values
  fell into the same bucket.
- `value_count` and `cardinality` on a range field returned `0`. All ranges of a document count as one value.
- `variable_width_histogram` dropped its sub-aggregations and formed other clusters than OpenSearch. Its parameters are
  now checked like in OpenSearch, and it is refused below an aggregation with several buckets.
- `moving_avg` accepts the model `holt_winters`; `moving_fn` can call `MovingFunctions.holtWinters`.
- `has_child` and `has_parent` inside `filter`, `filters` and `adjacency_matrix` aggregations, in a `post_filter`, and in the
  query of a request with aggregations only joined documents of the same segment.
- `bucket_script` and `bucket_selector` accept a text or a list as `buckets_path`.
- `scripted_metric` did not resolve stored scripts, and a parameter named both by the aggregation and by one of its scripts is
  now an error.
- `top_hits` below a `nested` aggregation ignored `fields`, `docvalue_fields` and `script_fields`.
- `percentiles`, `percentile_ranks`, `median_absolute_deviation`, `weighted_avg` and `histogram` on a date field refuse
  a `format` that is no date format, such as `#.00`, like the other statistics.
- `histogram` on a `boolean` field returns its buckets, with `false` and `true` as `key_as_string`.
- `variable_width_histogram` refuses `date` and `boolean` fields and `children`, `parent`, `sampler` and
  `diversified_sampler` above it.
- Nested hits of `top_hits` showed `_seq_no` and `_primary_term`, which OpenSearch leaves out.
- `histogram` and `date_histogram` with `keyed: true` return their buckets in the requested order, also with `meta` and
  `typed_keys`. Searches whose indices live on different nodes still sort them as text
  ([#57](https://github.com/emresimseeek/quorix/issues/57)).

## [1.0.0] - 2026-12-23

First release of Quorix, a Rust server compatible with the OpenSearch 3.10.1 REST API
(reporting a Lucene 10.6.0 compatibility handshake).

### Added

- REST API: OpenSearch 3.10.1 route set served by a static OpenAPI router on `hyper`, with JSON, CBOR,
  Smile and YAML encodings.
- Storage and indexing: immutable `.qseg` segments, a recycled 64MB direct-I/O write-ahead log
  (`io_uring` on Linux with a fallback, `F_NOCACHE`/`F_FULLFSYNC` on macOS), a `foyer` hybrid cache,
  SIMD-BP128 postings, BKD trees, `star_tree` and block-join documents.
- Search: Lucene 10 BM25 scoring, Block-Max WAND, aggregations (terms, date histogram, HLL++, TDigest/HDR,
  composite, pipeline aggregations), highlighters, suggesters and the percolator.
- Vector search: HNSW, IVF FastScan, on-disk Filtered-DiskANN, RaBitQ/OSQ quantisation, nested k-NN and
  hybrid BM25 + vector fusion.
- Scripting and query languages: Painless register VM with Cranelift JIT, OpenSearch SQL and PPL on
  Apache DataFusion.
- Clusters: nodes find each other with `discovery.seed_hosts` and `cluster.initial_cluster_manager_nodes`;
  metadata is agreed over OpenRaft on a QUIC transport with a TCP+TLS fallback and mutual TLS. Every index has
  replicas (full copies) on other nodes, writes go to the primary and all in-sync copies, a copy takes over when
  its node fails, and nodes can be added, removed or replaced while the cluster runs. An index is not split over
  nodes. A request is forwarded to the node that holds the data; `_search`, `_count`, `_mget` and `_msearch`
  over indices on different nodes are merged. Health, `_cat`, `_cluster/state`, `_nodes`, `_tasks` and
  allocation explain answer from the cluster state on every node. The remote-backed storage building block is
  still a library only.
- Cluster packaging: `docker/compose.cluster.yml` (three nodes, plus `docker/compose.cluster.security.yml` for
  login and TLS), a Helm chart for three or more nodes with `replicaCount`, `quorix health --joined` for
  readiness checks, and a guide in `deploy/README.md`.
- Security: TLS/mTLS with `rustls`, RBAC, document/field-level security and masking, audit logging.
- Plugins and ML: ISM, alerting, anomaly detection, rollups, transforms, WebAssembly plugins on
  `wasmtime`, registering of ML models and connectors.
- `quorix` CLI: server (`--config`, `-E key=value`, `--check-config`), `keystore` and `migrate`
  (`preflight`, `clone-meta`, `reindex`, `snapshot-import`, `shadow-diff`, `verify`) subcommands.
- Packaging: profile-guided optimised builds for Linux `x86_64` (glibc and static musl) and `aarch64`,
  container images, a Helm chart, SPDX SBOM and `SHA256SUMS`. The `x86_64` builds need x86-64-v2, the `aarch64`
  build needs Armv8.2 (Neoverse N1 or newer).

### Known differences

Answers are compared with OpenSearch 3.10.1 before each release. What still differs:

- Models that run on the node itself, the training of models, and the execution of tools and agents over
  `_plugins/_ml` are refused; remote models work.
- In a cluster, a damaged entry of the cluster's log with nothing whole behind it is cut like a torn write, unless it
  is recorded as committed. Entries that 1.3.0 wrote do not say which write they belong to: damage among them is cut
  as long as only such entries follow.
- The end of the write-ahead log is judged by what is on disk. When its last records are damaged, cut off or their
  file is removed and nothing later is there, or the oldest log file that a commit needs is removed, this looks like a
  state that a crash can leave: the shard opens without
  them and stays green. OpenSearch notices it through the checkpoint of its translog. The log line `torn_tail_dropped`
  says how many bytes went and the last sequence number that was kept; a file that is cut short or removed can leave
  no line at all.
- Index files are Quorix segments: data directories of OpenSearch are not read, snapshots of OpenSearch cannot be
  restored, and JVM plugins do not load. `quorix migrate snapshot-import` imports the documents of a snapshot;
  `quorix migrate reindex` copies the data of a running cluster.
- Indices created before 1.0.6 stay unsplit until `POST /{index}/_convert_shards` is run in a cluster.
- Painless leaves out Java classes that scripts rarely need; [README.md](README.md#compatibility) lists them.
- Fields of the type `semantic`: `fixed_char_length` snaps to the next UTF-8 character boundary when `char_limit` lands inside a surrogate pair (for example emoji), whereas OpenSearch 3.10.1 splits unpaired UTF-16 surrogates. With `skip_existing_embedding: true`, the embedding is reused when the node handling the request holds a copy of the document.
- Searches over remote clusters (`remote:index`) support `scroll`, point in time (with `search_after` and `_shard_doc`) and `collapse` (including `inner_hits`) over HTTP(S) against Quorix 1.0.4+ and OpenSearch 3.10.1 ([#125](https://github.com/emresimseeek/quorix/issues/125)). `_shard_doc` visits every document once across clusters, where OpenSearch 3.10.1 can lose documents at page boundaries; as in OpenSearch 3.10.1, `GET/DELETE /_search/point_in_time/_all` handles local and mixed contexts only. An idle remote scroll context can expire if one cluster dominates consecutive pages longer than the `scroll` keep-alive; ask for a `scroll` time that is longer than one cluster can deliver alone, or use a point in time with `search_after`.
- Targets of `_split`, `_shrink` or `_clone` that 1.1.2 or older left unfinished stay blocked for reads and writes; delete them and
  run the operation again.
- With field rules or masking, `collapse` with `inner_hits` on a masked field answers `400`.
- `composite` pagination with `[date_histogram, terms(keyword), terms(boolean)]` returns the lexicographically next bucket after `after` instead of skipping it as OpenSearch 3.10.1 does on 1- and 2-shard indices.
- Error texts differ in places while status and error type are the same. Some faulty requests that OpenSearch answers with
  HTTP 500 get HTTP 400.
- Scores, distances and the text of `explain` can differ in the last digit.
- A `hybrid` query without a search pipeline is fused with `min_max` and `arithmetic_mean`, while OpenSearch 3.10.1 returns raw delimiter-framed marker scores.
- A `hybrid` query with `explain: true` keeps the unmutated fused scores, while OpenSearch 3.10.1 alters scores during normalization because `MinMaxScoreNormalizationTechnique.explain()` mutates hit scores before `normalizeScores()` runs.
- A `knn` query with `k` returns at most `k` hits per shard for every vector engine; OpenSearch 3.10.1 with the `faiss` engine and without memory-optimized search can return up to `k` hits per segment.
- `knn_vector` `mode: on_disk` currently runs quantized HNSW with exact FP32 rescoring from the cold tail of `.qseg` instead of DiskANN/Vamana `.qvec`. `data_type: byte` is stored as exact `f32` (4x memory vs `int8`) to stay compatible with 1.2.1 segment readers. `method.name: ivf` and `flat` (and `nlist`) are accepted for client compatibility but build HNSW. `method.engine` (`faiss`, `lucene`, `nmslib`) applies the engine's score transform over one HNSW implementation; `ef_search` applies for every engine (OpenSearch 3.10.1 ignores `ef_search` on `lucene`). `method.parameters.encoder` (`sq`, `pq`, `binary`) is rejected with HTTP 400; use `compression_level`. Mapping-level `method.parameters.ef_search` is echoed and validated immutable, not used at query time (matching OpenSearch k-NN 3.10.1.0 `IndexHyperParametersUtil`). `knn.algo_param.index_thread_qty` defaults to `(cpus / 2).clamp(1, 4)` (cgroup-aware) whereas OpenSearch k-NN 3.10.1.0 defaults to `1` below 32 CPUs.
- `icu_tokenizer` and `thai` use the ICU4X dictionaries instead of OpenSearch's ICU4J and JDK dictionaries, so word splits can still differ inside Japanese, Chinese, Thai, Lao, Khmer, and Myanmar text (for example halfwidth voiced katakana `ｶﾞｷﾞ`, Thai words with `ๆ` or `ฯ`, and unknown Thai consonant runs such as `ฟฟฟฟฟ`). Token types, offsets, positions, and non-dictionary boundaries match OpenSearch 3.10.1.
- `index.codec` (including `best_compression`) is accepted and returned, but stored fields use the same compression for every codec.
- PPL rejects unknown or subsystem-specific functions (such as scalar relevance functions `match`/`match_phrase`/`multi_match`, `json_append`/`json_delete`/`json_extend`/`json_set`) with HTTP `400` `SemanticCheckException` instead of returning `null`.
- PPL keeps a few extensions accepted by Quorix that OpenSearch 3.10.1 (`plugins.calcite.enabled=true`) rejects (for example `len`, `char_length`, `initcap`, `space`, `repeat`, `lpad`/`rpad`, `startswith`/`endswith`/`contains`, `tanh`, `toboolean`, `case(...)`, `stddev`, 2-arg integer `date_add`/`date_sub`, and window forms of `median`/`percentile`/`list`/`values`/`first`/`last`/`take`). `rand(seed)` uses SplitMix64 rather than Java's PRNG, `take(field)` order follows segment/document order without `sort`, and `truncate` with invalid arity/type returns `400` instead of OpenSearch 3.10.1's `500 SQLException`.
- Pull-based Kafka ingestion (`index.ingestion_source.*`) is not implemented and is refused with HTTP `501`.
- `index.derived_source.enabled: true` and `index.derived_source.translog.enabled: false` are accepted with a `Warning: 299` header;
  `_source` is stored normally so answers stay exact, without disk savings.
- Star trees cannot be created over REST yet: `mappings.composite` is rejected with HTTP `400` (`mapper_parsing_exception`), while `index.composite_index` and `index.append_only.enabled` alone are accepted and stored without effect (aggregations return the same answers without pre-aggregation speed).
- Security Analytics (`/_plugins/_security_analytics/*`) is excluded from default builds (`all-plugins`) and `_cat/plugins`, and
  answers HTTP `501`.
- Allocation awareness (`cluster.routing.allocation.awareness.*`) is accepted without effect. `balance.threshold` below `1.0` works like
  `1.0`, and the roles of primary and replica are not exchanged for a better balance.
- Background merges do not reserve disk space, so keep the usual reserve below the watermarks.
- A search that the client gave up stops on the own cluster; the part that runs in a remote cluster goes on to its end.
- Aggregation profiler debug fields (`profile: true` internal `debug` maps) differ from OpenSearch and are not mirrored.
- `percentiles` with `hdr` supports negative values via signed octaves instead of throwing `array_index_out_of_bounds_exception`
  and dropping the shard as OpenSearch 3.10.1 does.
- The `/_opensearch_dashboards/*` endpoints for system indices of the OpenSearch Dashboards module do not exist.
- Smaller things: `HEAD` answers have no `Content-Length`; `refresh=wait_for` refreshes at once; `_tasks` lists no child tasks
  and `_nodes/usage` no counters; within one `_bulk` request, `_seq_no` order across different `_id`s can differ from
  request order (operations sharing an `_id` always keep their request order); by-query operations with `max_docs` may
  select a different subset of documents than OpenSearch 3.10.1; some faulty requests are accepted or answered with
  another status or error type.

[Unreleased]: https://github.com/emresimseeek/quorix/compare/v1.3.0...HEAD
[1.3.0]: https://github.com/emresimseeek/quorix/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/emresimseeek/quorix/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/emresimseeek/quorix/compare/v1.1.2...v1.2.0
[1.1.2]: https://github.com/emresimseeek/quorix/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/emresimseeek/quorix/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/emresimseeek/quorix/compare/v1.0.8...v1.1.0
[1.0.8]: https://github.com/emresimseeek/quorix/compare/v1.0.7...v1.0.8
[1.0.7]: https://github.com/emresimseeek/quorix/compare/v1.0.6...v1.0.7
[1.0.6]: https://github.com/emresimseeek/quorix/compare/v1.0.5...v1.0.6
[1.0.5]: https://github.com/emresimseeek/quorix/compare/v1.0.4...v1.0.5
[1.0.4]: https://github.com/emresimseeek/quorix/compare/v1.0.3...v1.0.4
[1.0.3]: https://github.com/emresimseeek/quorix/compare/v1.0.2...v1.0.3
[1.0.2]: https://github.com/emresimseeek/quorix/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/emresimseeek/quorix/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/emresimseeek/quorix/releases/tag/v1.0.0
