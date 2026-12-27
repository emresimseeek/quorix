//! The statistics of an index or a node in the shape OpenSearch reports them: a typed snapshot
//! that adds up over shards and indices, and a writer that renders the sections in the order of
//! `CommonStats` with the readable `size` and `time` keys when `human` is asked.

use std::collections::BTreeMap;

use quorix_common::QuorixError;

use crate::cat_list::{format_bytes, format_time_ms};
use crate::stats_counters::GroupCounters;

/// Sizes of the segment files of one kind.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FileSize {
    pub size_in_bytes: u64,
    pub description: String,
}

/// Everything the statistics sections need, summed over the shards it describes.
#[derive(Debug, Clone, Default)]
pub(crate) struct StatsData {
    pub docs_count: u64,
    pub docs_deleted: u64,
    pub store_bytes: u64,
    pub index_total: u64,
    pub index_millis: u64,
    pub index_failed: u64,
    pub delete_total: u64,
    pub delete_millis: u64,
    pub noop_update: u64,
    pub last_index_ms: u64,
    pub get_exists: u64,
    pub get_exists_millis: u64,
    pub get_missing: u64,
    pub get_missing_millis: u64,
    pub query_total: u64,
    pub query_millis: u64,
    pub query_failed: u64,
    pub fetch_total: u64,
    pub fetch_millis: u64,
    pub suggest_total: u64,
    pub suggest_millis: u64,
    pub scroll_total: u64,
    pub scroll_millis: u64,
    pub groups: BTreeMap<String, GroupCounters>,
    pub refresh_total: u64,
    pub refresh_millis: u64,
    pub flush_total: u64,
    pub flush_periodic: u64,
    pub flush_millis: u64,
    pub warmer_total: u64,
    pub warmer_millis: u64,
    pub merge_total: u64,
    pub merge_millis: u64,
    pub merge_docs: u64,
    pub merge_bytes: u64,
    pub merge_current: u64,
    pub merge_current_docs: u64,
    pub merge_current_bytes: u64,
    pub request_cache_hits: u64,
    pub request_cache_misses: u64,
    pub request_cache_bytes: u64,
    /// Node-wide/process-wide filter cache snapshot; populated once per response section so
    /// summing shard rows never multiplies cache totals by shard count.
    pub query_cache: quorix_query::QueryCacheStatsSnapshot,
    pub segments_count: u64,
    pub translog_ops: u64,
    pub translog_bytes: u64,
    pub translog_age_ms: u64,
    pub fielddata: BTreeMap<String, u64>,
    pub completion: BTreeMap<String, u64>,
    pub file_sizes: BTreeMap<String, FileSize>,
    pub max_seq_no: i64,
    pub local_checkpoint: i64,
    pub global_checkpoint: i64,
    /// Phase times of the searches a node received: in the node statistics only.
    pub request: Option<crate::request_phases::Snapshot>,
}

impl StatsData {
    /// Adds the numbers of `other` to this snapshot.
    pub(crate) fn add(&mut self, other: &Self) {
        macro_rules! sum {
            ($($f:ident),*) => { $( self.$f = self.$f.saturating_add(other.$f); )* };
        }
        sum!(
            docs_count,
            docs_deleted,
            store_bytes,
            index_total,
            index_millis,
            index_failed,
            delete_total,
            delete_millis,
            noop_update,
            get_exists,
            get_exists_millis,
            get_missing,
            get_missing_millis,
            query_total,
            query_millis,
            query_failed,
            fetch_total,
            fetch_millis,
            suggest_total,
            suggest_millis,
            scroll_total,
            scroll_millis,
            refresh_total,
            refresh_millis,
            flush_total,
            flush_periodic,
            flush_millis,
            warmer_total,
            warmer_millis,
            merge_total,
            merge_millis,
            merge_docs,
            merge_bytes,
            merge_current,
            merge_current_docs,
            merge_current_bytes,
            request_cache_hits,
            request_cache_misses,
            request_cache_bytes,
            segments_count,
            translog_ops,
            translog_bytes
        );
        self.last_index_ms = self.last_index_ms.max(other.last_index_ms);
        self.translog_age_ms = self.translog_age_ms.max(other.translog_age_ms);
        self.max_seq_no = self.max_seq_no.max(other.max_seq_no);
        self.local_checkpoint = if self.local_checkpoint < 0 {
            other.local_checkpoint
        } else if other.local_checkpoint < 0 {
            self.local_checkpoint
        } else {
            self.local_checkpoint.min(other.local_checkpoint)
        };
        self.global_checkpoint = if self.global_checkpoint < 0 {
            other.global_checkpoint
        } else if other.global_checkpoint < 0 {
            self.global_checkpoint
        } else {
            self.global_checkpoint.min(other.global_checkpoint)
        };
        for (name, g) in &other.groups {
            let mine = self.groups.entry(name.clone()).or_default();
            mine.query_total += g.query_total;
            mine.query_nanos += g.query_nanos;
            mine.query_failed += g.query_failed;
            mine.fetch_total += g.fetch_total;
            mine.fetch_nanos += g.fetch_nanos;
            mine.suggest_total += g.suggest_total;
            mine.suggest_nanos += g.suggest_nanos;
        }
        for (name, bytes) in &other.fielddata {
            *self.fielddata.entry(name.clone()).or_default() += bytes;
        }
        for (name, bytes) in &other.completion {
            *self.completion.entry(name.clone()).or_default() += bytes;
        }
        for (name, file) in &other.file_sizes {
            let mine = self.file_sizes.entry(name.clone()).or_default();
            mine.size_in_bytes += file.size_in_bytes;
            mine.description.clone_from(&file.description);
        }
    }
}

/// A JSON value that keeps the order of its keys.
pub(crate) enum Json {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    Null,
    Obj(Vec<(String, Json)>),
    Arr(Vec<Json>),
}

impl Json {
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        use crate::json_out::{
            write_bool, write_f64, write_i64, write_json_str, write_key, write_u64,
        };
        match self {
            Self::U(v) => write_u64(out, *v),
            Self::I(v) => write_i64(out, *v),
            Self::F(v) if v.is_finite() && v.fract() == 0.0 => {
                out.extend_from_slice(format!("{v:.1}").as_bytes());
            }
            Self::F(v) => write_f64(out, *v),
            Self::B(v) => write_bool(out, *v),
            Self::S(v) => write_json_str(out, v),
            Self::Null => out.extend_from_slice(b"null"),
            Self::Obj(items) => {
                out.push(b'{');
                for (i, (key, value)) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    write_key(out, key);
                    value.write(out);
                }
                out.push(b'}');
            }
            Self::Arr(items) => {
                out.push(b'[');
                for (i, value) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    value.write(out);
                }
                out.push(b']');
            }
        }
    }
}

/// Builder of one object of the report.
pub(crate) struct Obj {
    human: bool,
    items: Vec<(String, Json)>,
}

impl Obj {
    pub(crate) fn new(human: bool) -> Self {
        Self {
            human,
            items: Vec::new(),
        }
    }

    pub(crate) fn u(mut self, key: &str, v: u64) -> Self {
        self.items.push((key.to_owned(), Json::U(v)));
        self
    }

    pub(crate) fn i(mut self, key: &str, v: i64) -> Self {
        self.items.push((key.to_owned(), Json::I(v)));
        self
    }

    pub(crate) fn f(mut self, key: &str, v: f64) -> Self {
        self.items.push((key.to_owned(), Json::F(v)));
        self
    }

    pub(crate) fn b(mut self, key: &str, v: bool) -> Self {
        self.items.push((key.to_owned(), Json::B(v)));
        self
    }

    pub(crate) fn s(mut self, key: &str, v: &str) -> Self {
        self.items.push((key.to_owned(), Json::S(v.to_owned())));
        self
    }

    pub(crate) fn j(mut self, key: &str, v: Json) -> Self {
        self.items.push((key.to_owned(), v));
        self
    }

    /// `<human>` and `<raw>` for a size: the readable form only when asked.
    pub(crate) fn size(mut self, human_key: &str, raw_key: &str, bytes: u64) -> Self {
        if self.human {
            self.items
                .push((human_key.to_owned(), Json::S(format_bytes(bytes, None))));
        }
        self.items.push((raw_key.to_owned(), Json::U(bytes)));
        self
    }

    /// `<human>` and `<raw>` for a time in milliseconds.
    pub(crate) fn time(mut self, human_key: &str, raw_key: &str, millis: u64) -> Self {
        if self.human {
            self.items
                .push((human_key.to_owned(), Json::S(format_time_ms(millis, None))));
        }
        self.items.push((raw_key.to_owned(), Json::U(millis)));
        self
    }

    pub(crate) fn done(self) -> Json {
        Json::Obj(self.items)
    }
}

/// What a request asks of the report.
#[derive(Debug, Clone, Default)]
pub(crate) struct StatsOptions {
    pub human: bool,
    /// Requested metrics; `None` is all of them.
    pub metrics: Option<std::collections::BTreeSet<String>>,
    pub fielddata_fields: Vec<String>,
    pub completion_fields: Vec<String>,
    pub groups: Vec<String>,
    pub include_file_sizes: bool,
}

impl StatsOptions {
    fn want(&self, metric: &str) -> bool {
        self.metrics
            .as_ref()
            .is_none_or(|m| m.contains("_all") || m.contains(metric))
    }
}

fn millis_of_nanos(nanos: u64) -> u64 {
    nanos / 1_000_000
}

/// Whether `name` matches one of the patterns (`*` wildcards; a bare `*` matches all).
pub(crate) fn matches_any(patterns: &[String], name: &str) -> bool {
    patterns
        .iter()
        .any(|p| p == "*" || p == "_all" || quorix_common::wildcard_match(p, name))
}

/// The sections of `data` that `opts` asks for, in the order of OpenSearch.
pub(crate) fn render_sections(data: &StatsData, opts: &StatsOptions) -> Vec<(String, Json)> {
    let h = opts.human;
    let mut out: Vec<(String, Json)> = Vec::new();
    let mut put = |name: &str, value: Json| out.push((name.to_owned(), value));
    if opts.want("docs") {
        put(
            "docs",
            Obj::new(h)
                .u("count", data.docs_count)
                .u("deleted", data.docs_deleted)
                .done(),
        );
    }
    if opts.want("store") {
        put(
            "store",
            Obj::new(h)
                .size("size", "size_in_bytes", data.store_bytes)
                .size("reserved", "reserved_in_bytes", 0)
                .done(),
        );
    }
    if opts.want("indexing") {
        let mut o = Obj::new(h)
            .u("index_total", data.index_total)
            .time("index_time", "index_time_in_millis", data.index_millis)
            .u("index_current", 0)
            .u("index_failed", data.index_failed)
            .u("delete_total", data.delete_total)
            .time("delete_time", "delete_time_in_millis", data.delete_millis)
            .u("delete_current", 0)
            .u("noop_update_total", data.noop_update)
            .b("is_throttled", false)
            .time("throttle_time", "throttle_time_in_millis", 0);
        if data.last_index_ms > 0 {
            o = o.u("max_last_index_request_timestamp", data.last_index_ms);
        }
        put("indexing", o.done());
    }
    if opts.want("get") {
        let total = data.get_exists + data.get_missing;
        let millis = data.get_exists_millis + data.get_missing_millis;
        let mut o = Obj::new(h)
            .u("total", total)
            .s("getTime", &format_time_ms(millis, None));
        o = o
            .time("time", "time_in_millis", millis)
            .u("exists_total", data.get_exists)
            .time(
                "exists_time",
                "exists_time_in_millis",
                data.get_exists_millis,
            )
            .u("missing_total", data.get_missing)
            .time(
                "missing_time",
                "missing_time_in_millis",
                data.get_missing_millis,
            )
            .u("current", 0);
        put("get", o.done());
    }
    if opts.want("search") {
        let mut o = Obj::new(h)
            .u("open_contexts", 0)
            .u("query_total", data.query_total)
            .time("query_time", "query_time_in_millis", data.query_millis)
            .u("query_current", 0)
            .u("query_failed", data.query_failed)
            .u("concurrent_query_total", 0)
            .time(
                "concurrent_query_time",
                "concurrent_query_time_in_millis",
                0,
            )
            .u("concurrent_query_current", 0)
            .f("concurrent_avg_slice_count", 0.0)
            .u("startree_query_total", 0)
            .time("startree_query_time", "startree_query_time_in_millis", 0)
            .u("startree_query_current", 0)
            .u("startree_query_failed", 0)
            .u("fetch_total", data.fetch_total)
            .time("fetch_time", "fetch_time_in_millis", data.fetch_millis)
            .u("fetch_current", 0)
            .u("scroll_total", data.scroll_total)
            .time("scroll_time", "scroll_time_in_millis", data.scroll_millis)
            .u("scroll_current", 0)
            .u("point_in_time_total", 0)
            .time("point_in_time_time", "point_in_time_time_in_millis", 0)
            .u("point_in_time_current", 0)
            .u("suggest_total", data.suggest_total)
            .time(
                "suggest_time",
                "suggest_time_in_millis",
                data.suggest_millis,
            )
            .u("suggest_current", 0)
            .u("search_idle_reactivate_count_total", 0);
        if let Some(phases) = &data.request {
            let mut request = Obj::new(h);
            for (name, (millis, current, total)) in phases {
                request = request.j(
                    name,
                    Obj::new(h)
                        .time("time", "time_in_millis", *millis)
                        .u("current", *current)
                        .u("total", *total)
                        .done(),
                );
            }
            o = o.j("request", request.done());
        }
        if !opts.groups.is_empty() {
            let mut groups = Obj::new(h);
            for (name, g) in &data.groups {
                if !matches_any(&opts.groups, name) {
                    continue;
                }
                groups = groups.j(
                    name,
                    Obj::new(h)
                        .u("query_total", g.query_total)
                        .time(
                            "query_time",
                            "query_time_in_millis",
                            millis_of_nanos(g.query_nanos),
                        )
                        .u("query_current", 0)
                        .u("query_failed", g.query_failed)
                        .u("fetch_total", g.fetch_total)
                        .time(
                            "fetch_time",
                            "fetch_time_in_millis",
                            millis_of_nanos(g.fetch_nanos),
                        )
                        .u("fetch_current", 0)
                        .u("scroll_total", 0)
                        .time("scroll_time", "scroll_time_in_millis", 0)
                        .u("scroll_current", 0)
                        .u("suggest_total", g.suggest_total)
                        .time(
                            "suggest_time",
                            "suggest_time_in_millis",
                            millis_of_nanos(g.suggest_nanos),
                        )
                        .u("suggest_current", 0)
                        .done(),
                );
            }
            o = o.j("groups", groups.done());
        }
        put("search", o.done());
    }
    if opts.want("merge") {
        put(
            "merges",
            Obj::new(h)
                .u("current", data.merge_current)
                .u("current_docs", data.merge_current_docs)
                .size(
                    "current_size",
                    "current_size_in_bytes",
                    data.merge_current_bytes,
                )
                .u("total", data.merge_total)
                .time("total_time", "total_time_in_millis", data.merge_millis)
                .u("total_docs", data.merge_docs)
                .size("total_size", "total_size_in_bytes", data.merge_bytes)
                .time("total_stopped_time", "total_stopped_time_in_millis", 0)
                .time("total_throttled_time", "total_throttled_time_in_millis", 0)
                .size(
                    "total_auto_throttle",
                    "total_auto_throttle_in_bytes",
                    20_971_520,
                )
                .u("unreferenced_file_cleanups_performed", 0)
                .j(
                    "warmer",
                    Obj::new(h)
                        .u("total_invocations_count", 0)
                        .time("total_time", "total_time_millis", 0)
                        .u("total_failure_count", 0)
                        .size("total_sent_size", "total_bytes_sent", 0)
                        .size("total_received_size", "total_bytes_received", 0)
                        .time("total_send_time", "total_send_time_millis", 0)
                        .time("total_receive_time", "total_receive_time_millis", 0)
                        .u("ongoing_count", 0)
                        .done(),
                )
                .done(),
        );
    }
    if opts.want("refresh") {
        put(
            "refresh",
            Obj::new(h)
                .u("total", data.refresh_total)
                .time("total_time", "total_time_in_millis", data.refresh_millis)
                .u("external_total", data.refresh_total)
                .time(
                    "external_total_time",
                    "external_total_time_in_millis",
                    data.refresh_millis,
                )
                .u("listeners", 0)
                .done(),
        );
    }
    if opts.want("flush") {
        put(
            "flush",
            Obj::new(h)
                .u("total", data.flush_total)
                .u("periodic", data.flush_periodic)
                .time("total_time", "total_time_in_millis", data.flush_millis)
                .done(),
        );
    }
    if opts.want("warmer") {
        put(
            "warmer",
            Obj::new(h)
                .u("current", 0)
                .u("total", data.warmer_total)
                .time("total_time", "total_time_in_millis", data.warmer_millis)
                .done(),
        );
    }
    if opts.want("query_cache") {
        let qc = data.query_cache;
        put(
            "query_cache",
            Obj::new(h)
                .size(
                    "memory_size",
                    "memory_size_in_bytes",
                    qc.memory_size_in_bytes,
                )
                .u("total_count", qc.total_count())
                .u("hit_count", qc.hit_count)
                .u("miss_count", qc.miss_count)
                .u("cache_size", qc.cache_size)
                .u("cache_count", qc.cache_count)
                .u("evictions", qc.evictions)
                .done(),
        );
    }
    if opts.want("fielddata") {
        let total: u64 = data.fielddata.values().sum();
        let mut o = Obj::new(h)
            .size("memory_size", "memory_size_in_bytes", total)
            .u("evictions", 0);
        if !opts.fielddata_fields.is_empty() {
            let mut fields = Obj::new(h);
            for (name, bytes) in &data.fielddata {
                if matches_any(&opts.fielddata_fields, name) {
                    fields = fields.j(
                        name,
                        Obj::new(h)
                            .size("memory_size", "memory_size_in_bytes", *bytes)
                            .done(),
                    );
                }
            }
            o = o.j("fields", fields.done());
        }
        put("fielddata", o.done());
    }
    if opts.want("completion") {
        let total: u64 = data.completion.values().sum();
        let mut o = Obj::new(h).size("size", "size_in_bytes", total);
        if !opts.completion_fields.is_empty() {
            let mut fields = Obj::new(h);
            for (name, bytes) in &data.completion {
                if matches_any(&opts.completion_fields, name) {
                    fields = fields.j(
                        name,
                        Obj::new(h).size("size", "size_in_bytes", *bytes).done(),
                    );
                }
            }
            o = o.j("fields", fields.done());
        }
        put("completion", o.done());
    }
    if opts.want("segments") {
        let mut o = Obj::new(h).u("count", data.segments_count);
        for (human_key, raw_key) in [
            ("memory", "memory_in_bytes"),
            ("terms_memory", "terms_memory_in_bytes"),
            ("stored_fields_memory", "stored_fields_memory_in_bytes"),
            ("term_vectors_memory", "term_vectors_memory_in_bytes"),
            ("norms_memory", "norms_memory_in_bytes"),
            ("points_memory", "points_memory_in_bytes"),
            ("doc_values_memory", "doc_values_memory_in_bytes"),
            ("index_writer_memory", "index_writer_memory_in_bytes"),
            ("version_map_memory", "version_map_memory_in_bytes"),
            ("fixed_bit_set", "fixed_bit_set_memory_in_bytes"),
        ] {
            o = o.size(human_key, raw_key, 0);
        }
        o = o.i("max_unsafe_auto_id_timestamp", -1);
        let mut files = Obj::new(h);
        if opts.include_file_sizes {
            for (name, file) in &data.file_sizes {
                files = files.j(
                    name,
                    Obj::new(h)
                        .size("size", "size_in_bytes", file.size_in_bytes)
                        .s("description", &file.description)
                        .done(),
                );
            }
        }
        o = o.j("file_sizes", files.done());
        put("segments", o.done());
    }
    if opts.want("translog") {
        let size = 55 + data.translog_bytes;
        put(
            "translog",
            Obj::new(h)
                .u("operations", data.translog_ops)
                .size("size", "size_in_bytes", size)
                .u("uncommitted_operations", data.translog_ops)
                .size("uncommitted_size", "uncommitted_size_in_bytes", size)
                .u("earliest_last_modified_age", data.translog_age_ms)
                .done(),
        );
    }
    if opts.want("request_cache") {
        put(
            "request_cache",
            Obj::new(h)
                .size(
                    "memory_size",
                    "memory_size_in_bytes",
                    data.request_cache_bytes,
                )
                .u("evictions", 0)
                .u("hit_count", data.request_cache_hits)
                .u("miss_count", data.request_cache_misses)
                .done(),
        );
    }
    if opts.want("recovery") {
        put(
            "recovery",
            Obj::new(h)
                .u("current_as_source", 0)
                .u("current_as_target", 0)
                .time("throttle_time", "throttle_time_in_millis", 0)
                .done(),
        );
    }
    out
}

/// The sections as one JSON object.
pub(crate) fn render_object(data: &StatsData, opts: &StatsOptions) -> Json {
    Json::Obj(render_sections(data, opts))
}

/// Edit distance of two names.
fn distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur.push((prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// The error for metrics that a path names but no section has, with the closest known names.
pub(crate) fn unrecognized_metrics(
    path: &str,
    given: &[&str],
    known: &[&str],
) -> Option<QuorixError> {
    let unknown: Vec<&str> = given
        .iter()
        .copied()
        .filter(|m| !known.contains(m))
        .collect();
    if unknown.is_empty() {
        return None;
    }
    let mut message = format!("request [{path}] contains unrecognized metric");
    message.push_str(if unknown.len() > 1 { "s: " } else { ": " });
    let mut parts = Vec::new();
    for bad in &unknown {
        let mut best: Vec<(f64, &str)> = known
            .iter()
            .map(|k| {
                let d = distance(bad, k) as f64;
                let longest = bad.chars().count().max(k.chars().count()).max(1) as f64;
                (1.0 - d / longest, *k)
            })
            .filter(|(similarity, _)| *similarity > 0.5)
            .collect();
        best.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let mut text = format!("[{bad}]");
        match best.as_slice() {
            [] => {}
            [(_, one)] => text.push_str(&format!(" -> did you mean [{one}]?")),
            many => {
                let names: Vec<String> = many.iter().map(|(_, k)| format!("[{k}]")).collect();
                text.push_str(&format!(" -> did you mean any of [{}]?", names.join(", ")));
            }
        }
        parts.push(text);
    }
    message.push_str(&parts.join(", "));
    Some(QuorixError::IllegalArgument { reason: message })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(json: &Json) -> String {
        let mut out = Vec::new();
        json.write(&mut out);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn a_misspelled_metric_names_the_closest_one() {
        let known = ["fielddata", "store", "docs"];
        let err = unrecognized_metrics("/_stats/fieldata", &["fieldata"], &known).unwrap();
        assert_eq!(
            err.to_string(),
            "illegal_argument_exception (400): request [/_stats/fieldata] contains unrecognized metric: [fieldata] -> did you mean [fielddata]?"
        );
        assert!(unrecognized_metrics("/_stats", &["docs"], &known).is_none());
    }

    #[test]
    fn human_values_come_before_the_raw_ones() {
        let data = StatsData {
            store_bytes: 2048,
            ..StatsData::default()
        };
        let opts = StatsOptions {
            human: true,
            metrics: Some(["store".to_owned()].into()),
            ..StatsOptions::default()
        };
        assert_eq!(
            text(&render_object(&data, &opts)),
            r#"{"store":{"size":"2kb","size_in_bytes":2048,"reserved":"0b","reserved_in_bytes":0}}"#
        );
    }

    #[test]
    fn sections_follow_the_requested_metrics_only() {
        let opts = StatsOptions {
            metrics: Some(["docs".to_owned(), "flush".to_owned()].into()),
            ..StatsOptions::default()
        };
        let names: Vec<String> = render_sections(&StatsData::default(), &opts)
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(names, ["docs", "flush"]);
    }

    #[test]
    fn adding_snapshots_sums_counters_and_keeps_the_latest_write() {
        let mut a = StatsData {
            docs_count: 2,
            last_index_ms: 5,
            local_checkpoint: 7,
            global_checkpoint: 4,
            ..StatsData::default()
        };
        let b = StatsData {
            docs_count: 3,
            last_index_ms: 9,
            local_checkpoint: 5,
            global_checkpoint: 2,
            ..StatsData::default()
        };
        a.add(&b);
        assert_eq!(
            (
                a.docs_count,
                a.last_index_ms,
                a.local_checkpoint,
                a.global_checkpoint
            ),
            (5, 9, 5, 2)
        );
    }
}
