//! The numbers of the statistics API for one local shard.

use super::*;
use crate::stats_model::{FileSize, StatsData};

/// Visits every field of a mapping with its dotted path.
fn visit_fields(
    prefix: &str,
    fields: &BTreeMap<String, FieldMapping>,
    visit: &mut dyn FnMut(&str, &FieldMapping),
) {
    for (name, field) in fields {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        visit(&path, field);
        if !field.sub_fields.is_empty() {
            visit_fields(&path, &field.sub_fields, visit);
        }
    }
}

/// Terms read per field and segment for the size of a field; keeps one request bounded.
const MAX_TERMS_SCANNED: u32 = 1_000_000;

/// Bytes of the terms of `field` over all segments.
fn term_bytes(readers: &[Arc<QsegSegmentReader>], field: &str) -> u64 {
    let sec = SecurityContext::unrestricted();
    let mut total = 0u64;
    for reader in readers {
        let Some(fid) = reader.field_id_by_name(field, &sec) else {
            continue;
        };
        let Some(dict) = reader.term_dict(fid, &sec) else {
            continue;
        };
        let mut iter = dict.iter_all();
        let mut seen = 0u32;
        while let Ok(Some((term, _))) = iter.next_ref() {
            total = total.saturating_add(term.len() as u64 + 8);
            seen += 1;
            if seen >= MAX_TERMS_SCANNED {
                break;
            }
        }
    }
    total
}

impl SingleNodeEngine {
    fn stats_data_of_shard(
        &self,
        shard: &Arc<IndexShard>,
        with_fields: bool,
        include_request_cache: bool,
    ) -> StatsData {
        let state = Self::lock(shard);
        let (docs_count, docs_deleted) = Self::searchable_docs(shard);
        let vmap = shard.pool.live_version_map();
        let c = &shard.stats;
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let ms = |a: &AtomicU64| load(a) / 1_000_000;
        let mut data = StatsData {
            docs_count,
            docs_deleted,
            store_bytes: state.store_size_bytes,
            index_total: load(&shard.index_total),
            index_millis: ms(&c.index_nanos),
            index_failed: load(&c.index_failed),
            delete_total: load(&shard.delete_total),
            delete_millis: ms(&c.delete_nanos),
            noop_update: load(&c.noop_update),
            last_index_ms: load(&c.last_index_ms),
            get_exists: load(&c.get_exists),
            get_exists_millis: ms(&c.get_exists_nanos),
            get_missing: load(&c.get_missing),
            get_missing_millis: ms(&c.get_missing_nanos),
            query_total: load(&shard.search_total),
            query_millis: ms(&c.query_nanos),
            query_failed: load(&c.query_failed),
            fetch_total: load(&c.fetch_total),
            fetch_millis: ms(&c.fetch_nanos),
            suggest_total: load(&c.suggest_total),
            suggest_millis: ms(&c.suggest_nanos),
            scroll_total: load(&c.scroll_total),
            scroll_millis: ms(&c.scroll_nanos),
            groups: c.group_snapshot(),
            refresh_total: load(&shard.refresh_total),
            refresh_millis: ms(&c.refresh_nanos),
            flush_total: load(&shard.flush_total),
            flush_periodic: load(&c.flush_periodic),
            flush_millis: ms(&c.flush_nanos),
            warmer_total: load(&c.warmer_total),
            warmer_millis: ms(&c.warmer_nanos),
            merge_total: load(&c.merge_total),
            merge_millis: ms(&c.merge_nanos),
            merge_docs: load(&c.merge_docs),
            merge_bytes: load(&c.merge_bytes),
            merge_current: load(&c.merge_current),
            merge_current_docs: load(&c.merge_current_docs),
            merge_current_bytes: load(&c.merge_current_bytes),
            request_cache_hits: load(&c.request_cache_hits),
            request_cache_misses: load(&c.request_cache_misses),
            request_cache_bytes: if include_request_cache {
                self.request_cache_bytes_of(shard.uuid)
            } else {
                0
            },
            segments_count: state.segments.len() as u64,
            translog_ops: load(&c.translog_ops),
            translog_bytes: load(&c.translog_bytes),
            translog_age_ms: c.translog_age_ms(),
            max_seq_no: vmap.max_seq_no().as_i64(),
            local_checkpoint: vmap.local_checkpoint().as_i64(),
            global_checkpoint: shard
                .repl
                .global()
                .unwrap_or_else(|| vmap.local_checkpoint().as_i64()),
            ..StatsData::default()
        };
        if !state.segments.is_empty() {
            data.file_sizes.insert(
                "qseg".to_owned(),
                FileSize {
                    size_in_bytes: state.store_size_bytes,
                    description: "Immutable segment file".to_owned(),
                },
            );
        }
        if with_fields {
            let readers = shard.readers.snapshot();
            let loaded = c.fielddata_field_names();
            let mut completion = Vec::new();
            visit_fields("", &state.metadata.mapping.fields, &mut |path, field| {
                if field.field_type == FieldType::Completion {
                    completion.push(path.to_owned());
                }
            });
            drop(state);
            for field in loaded {
                let bytes = term_bytes(&readers, &field);
                data.fielddata.insert(field, bytes);
            }
            for field in completion {
                let bytes = term_bytes(&readers, &field);
                data.completion.insert(field, bytes);
            }
        }
        data
    }

    /// Returns `(unit, stats)` for every local shard unit of `name`.
    pub(crate) fn stats_data_units(
        &self,
        name: &str,
        with_fields: bool,
    ) -> QuorixResult<Vec<(u32, StatsData)>> {
        let units = self.shard_units(name)?;
        Ok(units
            .iter()
            .enumerate()
            .map(|(idx, shard)| {
                (
                    shard.key.shard,
                    self.stats_data_of_shard(shard, with_fields, idx == 0),
                )
            })
            .collect())
    }

    /// Returns `(unit, docs_count, docs_deleted, store_bytes)` for every local shard unit of `name`.
    pub(crate) fn unit_copy_sizes(&self, name: &str) -> QuorixResult<Vec<(u32, u64, u64, u64)>> {
        let units = self.shard_units(name)?;
        Ok(units
            .iter()
            .map(|shard| {
                let state = Self::lock(shard);
                let (docs_count, docs_deleted) = Self::searchable_docs(shard);
                (
                    shard.key.shard,
                    docs_count,
                    docs_deleted,
                    state.store_size_bytes,
                )
            })
            .collect())
    }

    /// The statistics of all local shard units of `name`.
    pub(crate) fn stats_data(&self, name: &str, with_fields: bool) -> QuorixResult<StatsData> {
        let units = self.stats_data_units(name, with_fields)?;
        let mut total: Option<StatsData> = None;
        for (_, data) in units {
            match &mut total {
                Some(acc) => acc.add(&data),
                None => total = Some(data),
            }
        }
        Ok(total.unwrap_or_default())
    }
}

/// Counts a merge from its start until it is dropped; it counts as done when segments went away.
pub(super) struct MergeWatch<'a> {
    shard: &'a IndexShard,
    docs: u64,
    bytes: u64,
    segments: usize,
    started: Instant,
}

impl<'a> MergeWatch<'a> {
    pub(super) fn begin(shard: &'a IndexShard) -> Self {
        let (docs, bytes, segments) = {
            let state = SingleNodeEngine::lock(shard);
            (
                state.segments.iter().map(|s| u64::from(s.doc_count)).sum(),
                state.store_size_bytes,
                state.segments.len(),
            )
        };
        shard.stats.merge_started(docs, bytes);
        Self {
            shard,
            docs,
            bytes,
            segments,
            started: Instant::now(),
        }
    }
}

impl Drop for MergeWatch<'_> {
    fn drop(&mut self) {
        let now = SingleNodeEngine::lock(self.shard).segments.len();
        self.shard.stats.merge_ended(
            self.docs,
            self.bytes,
            self.started.elapsed(),
            now < self.segments,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_data_units_reports_tracked_global_checkpoint() {
        let engine = SingleNodeEngine::new().expect("engine");
        let uuid = engine
            .create_index(
                "cp_idx",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("index")
            .uuid;
        for i in 0..3 {
            let id = format!("d{i}");
            engine
                .index_doc("cp_idx", Some(&id), br#"{"n":1}"#, &WriteOptions::default())
                .expect("index doc");
        }
        engine
            .set_global_checkpoint_of(ShardKey::whole(uuid), 1)
            .expect("set global checkpoint");
        let rows = engine
            .stats_data_units("cp_idx", false)
            .expect("stats_data_units");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].1.local_checkpoint, 2);
        assert_eq!(rows[0].1.global_checkpoint, 1);
    }
}
