# Third-Party Notices

This document lists algorithms, data tables, formulas, and protocol semantics in Quorix that are ported from, generated from, or closely modelled on third-party open-source projects and standards. Runtime Rust crate dependencies are tracked separately in `Cargo.lock`, `deny.toml`, and the SPDX SBOM attached to each release.

| Component | Upstream Project | License | Repository Files | Notes |
| --- | --- | --- | --- | --- |
| `StandardTokenizer` JFlex UAX #29 DFA & tables | Apache Lucene (`10.6.0`) & Unicode UCD (`12.1.0`) | Apache-2.0 / Unicode-3.0 | `crates/quorix-analysis/src/standard_tokenizer.rs`, `crates/quorix-analysis/src/uax29_tables.rs` | Minimized DFA ported from Lucene `StandardTokenizerImpl.jflex` rules and Unicode 12.1.0 UCD property tables (`WordBreakProperty.txt`, `Scripts.txt`, `LineBreak.txt`, `emoji-data.txt`). |
| Readers of the Lucene 9/10 index files and of the OpenSearch snapshot repository | Apache Lucene (`10.6.0`), OpenSearch (`3.10.1`) & OpenSearch `custom-codecs` | Apache-2.0 | `crates/quorix-cli/src/migrate/opensearch/` | Own Rust readers written after the format classes of these projects (segment, field and stored-field files, live and soft-deleted documents, repository metadata, zstd stored fields); used by `quorix migrate snapshot-import` only. |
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
| Sentence and word break rules and backward turnaround behavior | ICU4J (`icu4j-release-2-4`) | ICU4J license (X11-style, below) | `crates/quorix-query/src/highlight/break_rules.rs` | Adapted from `src/com/ibm/icu/impl/data/BreakIteratorRules.java` (Revision 1.10, `2002/03/01`) and `src/com/ibm/icu/text/RuleBasedBreakIterator.java` in `https://github.com/unicode-org/icu/tree/icu4j-release-2-4`. |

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

## ICU4J license - ICU4J 1.3.1 and later

Source: `https://github.com/unicode-org/icu/blob/icu4j-release-2-4/license.html`

```text
COPYRIGHT AND PERMISSION NOTICE

Copyright (c) 1995-2001 International Business Machines Corporation and others

All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, and/or sell copies of the Software, and to permit persons
to whom the Software is furnished to do so, provided that the above copyright notice(s) and this permission notice appear in all copies of the Software and that both the above copyright notice(s) and this permission notice appear in supporting documentation.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF THIRD PARTY RIGHTS. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES, OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall not be used in advertising or otherwise to promote the sale, use or other dealings in this Software without prior written authorization of the copyright holder.
```
