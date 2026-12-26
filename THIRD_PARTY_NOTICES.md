# Third-Party Notices

This document lists algorithms, data tables, formulas, and protocol semantics in Quorix that are ported from, generated from, or closely modelled on third-party open-source projects and standards. Runtime Rust crate dependencies are tracked separately in `Cargo.lock`, `deny.toml`, and the SPDX SBOM attached to each release.

| Component | Upstream Project | License | Repository Files | Notes |
| --- | --- | --- | --- | --- |
| `StandardTokenizer` JFlex UAX #29 DFA & tables | Apache Lucene (`10.6.0`) & Unicode UCD (`12.1.0`) | Apache-2.0 / Unicode-3.0 | `crates/quorix-analysis/src/standard_tokenizer.rs`, `crates/quorix-analysis/src/uax29_tables.rs` | Minimized DFA ported from Lucene `StandardTokenizerImpl.jflex` rules and Unicode 12.1.0 UCD property tables (`WordBreakProperty.txt`, `Scripts.txt`, `LineBreak.txt`, `emoji-data.txt`). |
| BM25 scoring formula (`LUCENE-8563`) | Apache Lucene (`10.6.0`) | Apache-2.0 | `crates/quorix-query/src/bm25.rs` | Exact Lucene 8+/10 BM25 formula (`f64` `idf`/`avgdl`, omitted `(k1 + 1)` numerator factor) with gather-free SIMD execution. |
| `SmallFloat` 1-byte length norm codec | Apache Lucene (`10.6.0`) | Apache-2.0 | `crates/quorix-index/src/dwpt/norms.rs`, `crates/quorix-index/src/norms_positions/norms.rs` | Mirrors `SmallFloat.intToByte4` / `SmallFloat.byte4ToInt` encoding and 256-entry LUT. |
| 2D shape encoding, tessellation & `Component2D` relations | Apache Lucene (`10.6.0`) | Apache-2.0 | `crates/quorix-index/src/lucene_shape/mod.rs`, `crates/quorix-index/src/lucene_shape/quant.rs`, `crates/quorix-index/src/lucene_shape/tess.rs`, `crates/quorix-index/src/lucene_shape/component.rs`, `crates/quorix-index/src/lucene_shape/parse.rs` | Coordinate quantization mirrors `GeoEncodingUtils`/`XYEncodingUtils`; triangle edge-flag classification mirrors `ShapeField.resolveTriangleType`; relation evaluation mirrors `Component2D`/`Polygon2D`. |
| Language stop-word sets & orthographic normalizers | Apache Lucene (`10.6.0`) | Apache-2.0 | `crates/quorix-analysis/src/filters/stopwords.rs`, `crates/quorix-analysis/src/filters/stopwords_intl.rs`, `crates/quorix-analysis/src/filters/language.rs`, `crates/quorix-analysis/src/filters/case_folding.rs` | Canonical named stop-word sets (`_<lang>_`), elision/override defaults, and Greek/Irish/Arabic/Persian/Indic/Hindi/Bengali/Sorani normalization rules matching Lucene 10. |
| Snowball stemmers | Snowball (`rust-stemmers` crate) | BSD-3-Clause (Snowball / `rust-stemmers`) | `crates/quorix-analysis/src/filters/snowball.rs`, `crates/quorix-analysis/src/filters/stemmers.rs` | Wrapper around `rust-stemmers` implementing 18 Snowball stemming algorithms; verify `rust-stemmers` license entry in `Cargo.lock` during review. |
| Unicode case folding & ICU normalization | ICU4X (`icu_casemap`, `icu_normalizer`, `icu_segmenter`, `icu_properties`, `icu_locale_core`) | Unicode-3.0 | `crates/quorix-analysis/src/filters/case_folding.rs`, `crates/quorix-analysis/src/filters/icu.rs` | Uses ICU4X crates for Turkish/Azeri locale case mapping, Unicode normalization, and folding. |
| `MurmurHash3_x86_32` shard routing | MurmurHash3 (Austin Appleby) / OpenSearch (`3.10.1`) | Public Domain / Apache-2.0 | `crates/quorix-common/src/routing.rs` | Bit-exact UTF-16 LE `MurmurHash3_x86_32` (seed `0`) and `Math.floorMod` shard routing semantics. |
| OpenSearch REST API, Query DSL, Aggregations & Painless semantics | OpenSearch (`3.10.1`) | Apache-2.0 | `crates/quorix-agg/src/ast.rs`, `crates/quorix-query/src/dsl/ast.rs`, `crates/quorix-http/src/router/routes_table.rs`, `crates/quorix-painless/src/regex_engine.rs` | Clean-room implementation matching OpenSearch 3.10.1 REST routes, JSON schemas, defaults, limits, and regex backtrack limits. |
| HyperLogLog++ (`cardinality`) | Google HyperLogLog++ algorithm (Heule, Nunkesser, Hall) | Academic / Algorithm specification | `crates/quorix-agg/src/cardinality.rs` | Pure-Rust implementation with exact sparse mode and dense promotion. |
| Merging T-Digest & HDR Histogram (`percentiles`) | T-Digest (Ted Dunning) & HdrHistogram (Gil Tene) | Apache-2.0 / BSD-2-Clause / CC0 (verify upstream refs) | `crates/quorix-agg/src/percentiles.rs` | Pure-Rust implementations of `k_1` (`arcsin`) merging T-Digest and sparse logarithmic `HdrHistogram`. |
| Vector ANN algorithms (HNSW, DiskANN, RaBitQ, ACORN) | Academic literature / OpenSearch k-NN semantics | N/A (Algorithm specifications) | `crates/quorix-vector/src/hnsw/`, `crates/quorix-vector/src/diskann/`, `crates/quorix-vector/src/rabitq.rs` | Pure-Rust implementations of HNSW, Filtered-DiskANN (`.qvec`), RaBitQ/OSQ, and ACORN-1 filtering. |
| User-Agent parsing rules (`regexes.yml`) | uap-core (Copyright 2009 Google Inc.) | Apache-2.0 | `crates/quorix-http/src/ingest/user_agent_regexes.yml` | Data file bundled unchanged with its license header; read by the own rule parser in `crates/quorix-http/src/ingest/user_agent.rs`. |
| KStem (Krovetz) stemmer and word list | Apache Lucene (`10.6.0`), from CIIR's KStemmer | Apache-2.0 / CIIR BSD-style (below) | `crates/quorix-analysis/src/filters/kstem.rs`, `crates/quorix-analysis/src/filters/kstem_words.txt` | Port of `KStemmer.java`; the word list is generated from `KStemData1..8.java` and the word tables of `KStemmer.java`. |
| `bert-uncased` and `mbert-uncased` WordPiece vocabularies and IDF token weights | OpenSearch `ml-commons` (`3.10.1.0`), `google-bert/bert-base-uncased` & `google-bert/bert-base-multilingual-uncased` | Apache-2.0 | `crates/quorix-analysis/src/wordpiece.rs`, `crates/quorix-analysis/data/bert_uncased.bin.z`, `crates/quorix-analysis/data/mbert_uncased.bin.z` | Packed zlib-compressed vocabularies and `idf.json` weights extracted from `ml-algorithms/src/main/resources/analysis/{bert-uncased.zip,mbert-uncased.zip}` in `opensearch-project/ml-commons` tag `3.10.1.0` (30,522 and 105,879 tokens). |

## KStem license

```text
Copyright © 2003,
Center for Intelligent Information Retrieval,
University of Massachusetts, Amherst.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. The names "Center for Intelligent Information Retrieval" and
"University of Massachusetts" must not be used to endorse or promote products
derived from this software without prior written permission. To obtain
permission, contact info@ciir.cs.umass.edu.

THIS SOFTWARE IS PROVIDED BY UNIVERSITY OF MASSACHUSETTS AND OTHER CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
SUCH DAMAGE.
```
