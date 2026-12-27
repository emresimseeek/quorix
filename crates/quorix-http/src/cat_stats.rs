//! The statistics columns of `_cat/indices`, `_cat/shards` and `_cat/nodes`, taken from the
//! counters of the local shards.

use crate::cat_list::ColumnDef;
use crate::cat_list::{ByteUnit, TimeUnit, format_bytes, format_time_ms};
use crate::cluster_alloc_handler::iso_utc;
use crate::stats_model::StatsData;

/// The description of the system index descriptor `name` matches, if it is a system index.
pub(crate) fn system_description(name: &str) -> Option<&'static str> {
    name.starts_with(".tasks").then_some("Task Result Index")
}

/// How the cells of one request are written.
#[derive(Clone, Copy)]
pub(crate) struct CellUnits {
    pub bytes: Option<ByteUnit>,
    pub time: Option<TimeUnit>,
}

/// The cell of statistics column `name` (without a `pri.` prefix); `None` for a column that is
/// not a statistics column.
fn stat_cell(name: &str, d: &StatsData, u: CellUnits) -> Option<String> {
    let ms = |v: u64| format_time_ms(v, u.time);
    let bytes = |v: u64| format_bytes(v, u.bytes);
    let n = |v: u64| v.to_string();
    let fielddata: u64 = d.fielddata.values().sum();
    let completion: u64 = d.completion.values().sum();
    let get_total = d.get_exists + d.get_missing;
    let get_millis = d.get_exists_millis + d.get_missing_millis;
    Some(match name {
        "completion.size" => bytes(completion),
        "fielddata.memory_size" => bytes(fielddata),
        "query_cache.evictions" => n(d.query_cache.evictions),
        "fielddata.evictions"
        | "request_cache.evictions"
        | "get.current"
        | "indexing.delete_current"
        | "indexing.index_current"
        | "refresh.listeners"
        | "search.fetch_current"
        | "search.open_contexts"
        | "search.query_current"
        | "search.concurrent_query_current"
        | "search.concurrent_query_total"
        | "search.startree_query_current"
        | "search.startree_query_total"
        | "search.startree_query_failed"
        | "search.scroll_current"
        | "search.point_in_time_current"
        | "search.point_in_time_total"
        | "search.search_idle_reactivate_count_total"
        | "merges.warmer.total_invocations"
        | "merges.warmer.ongoing_count"
        | "merges.warmer.total_failure_count"
        | "warmer.current"
        | "suggest.current" => "0".to_owned(),
        "query_cache.memory_size" => bytes(d.query_cache.memory_size_in_bytes),
        "request_cache.memory_size"
        | "merges.warmer.total_bytes_received"
        | "merges.warmer.total_bytes_sent"
        | "segments.memory"
        | "segments.index_writer_memory"
        | "segments.version_map_memory"
        | "segments.fixed_bitset_memory"
        | "memory.total" => bytes(0),
        "merges.warmer.total_time"
        | "merges.warmer.total_receive_time"
        | "merges.warmer.total_send_time"
        | "search.concurrent_query_time"
        | "search.startree_query_time"
        | "search.point_in_time_time" => ms(0),
        "search.concurrent_avg_slice_count" => "0.0".to_owned(),
        "search.throttled" => "false".to_owned(),
        "request_cache.hit_count" => n(d.request_cache_hits),
        "request_cache.miss_count" => n(d.request_cache_misses),
        "flush.total" => n(d.flush_total),
        "flush.total_time" => ms(d.flush_millis),
        "get.time" => ms(get_millis),
        "get.total" => n(get_total),
        "get.exists_time" => ms(d.get_exists_millis),
        "get.exists_total" => n(d.get_exists),
        "get.missing_time" => ms(d.get_missing_millis),
        "get.missing_total" => n(d.get_missing),
        "indexing.delete_time" => ms(d.delete_millis),
        "indexing.delete_total" => n(d.delete_total),
        "indexing.index_time" => ms(d.index_millis),
        "indexing.index_total" => n(d.index_total),
        "indexing.index_failed" => n(d.index_failed),
        "merges.current" => n(d.merge_current),
        "merges.current_docs" => n(d.merge_current_docs),
        "merges.current_size" => bytes(d.merge_current_bytes),
        "merges.total" => n(d.merge_total),
        "merges.total_docs" => n(d.merge_docs),
        "merges.total_size" => bytes(d.merge_bytes),
        "merges.total_time" => ms(d.merge_millis),
        "refresh.total" | "refresh.external_total" => n(d.refresh_total),
        "refresh.time" | "refresh.external_time" => ms(d.refresh_millis),
        "search.fetch_time" => ms(d.fetch_millis),
        "search.fetch_total" => n(d.fetch_total),
        "search.query_time" => ms(d.query_millis),
        "search.query_total" => n(d.query_total),
        "search.query_failed" => n(d.query_failed),
        "search.scroll_time" => ms(d.scroll_millis),
        "search.scroll_total" => n(d.scroll_total),
        "segments.count" => n(d.segments_count),
        "warmer.total" => n(d.warmer_total),
        "warmer.total_time" => ms(d.warmer_millis),
        "suggest.time" => ms(d.suggest_millis),
        "suggest.total" => n(d.suggest_total),
        "last_index_request_timestamp" if d.last_index_ms > 0 => n(d.last_index_ms),
        "last_index_request_timestamp_string" if d.last_index_ms > 0 => iso_utc(d.last_index_ms),
        "docs.deleted" => n(d.docs_deleted),
        "seq_no.max" => d.max_seq_no.to_string(),
        "seq_no.local_checkpoint" => d.local_checkpoint.to_string(),
        "seq_no.global_checkpoint" => d.global_checkpoint.to_string(),
        _ => return None,
    })
}

/// The statistics column a `pri.` column of `_cat/indices` repeats.
fn primary_base(name: &str) -> Option<String> {
    let base = name.strip_prefix("pri.")?;
    Some(match base {
        "search.startree.query_current" => "search.startree_query_current".to_owned(),
        "search.startree.query_time" => "search.startree_query_time".to_owned(),
        "search.startree.query_total" => "search.startree_query_total".to_owned(),
        other => other.to_owned(),
    })
}

/// Fills the statistics columns of an index row: the plain columns from `total`, the `pri.`
/// columns from `primary`. Columns that are not statistics stay as they are.
pub(crate) fn fill_index_row(
    columns: &[ColumnDef],
    row: &mut [String],
    total: &StatsData,
    primary: &StatsData,
    units: CellUnits,
) {
    for (at, column) in columns.iter().enumerate() {
        let cell = match primary_base(column.name) {
            Some(base) => stat_cell(&base, primary, units),
            None if column.name == "docs.deleted" => None,
            None => stat_cell(column.name, total, units),
        };
        if let Some(cell) = cell {
            row[at] = cell;
        }
    }
}

/// Fills the statistics columns of a shard or node row from `data`.
pub(crate) fn fill_row(
    columns: &[ColumnDef],
    row: &mut [String],
    data: &StatsData,
    units: CellUnits,
) {
    for (at, column) in columns.iter().enumerate() {
        if let Some(cell) = stat_cell(column.name, data, units) {
            row[at] = cell;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_and_primary_columns_come_from_their_own_data() {
        let columns = crate::cat_columns::COLS_CAT_INDICES;
        let mut row = vec![String::new(); columns.len()];
        let total = StatsData {
            index_total: 5,
            local_checkpoint: 9,
            global_checkpoint: 4,
            ..StatsData::default()
        };
        let primary = StatsData {
            index_total: 2,
            local_checkpoint: 9,
            global_checkpoint: 4,
            ..StatsData::default()
        };
        let units = CellUnits {
            bytes: None,
            time: None,
        };
        fill_index_row(columns, &mut row, &total, &primary, units);
        let cell = |name: &str| {
            let at = columns.iter().position(|c| c.name == name).unwrap();
            row[at].clone()
        };
        assert_eq!(cell("indexing.index_total"), "5");
        assert_eq!(cell("pri.indexing.index_total"), "2");
        assert_eq!(cell("pri.search.startree.query_total"), "0");
        assert_eq!(cell("last_index_request_timestamp"), "");
        assert_eq!(
            stat_cell("seq_no.global_checkpoint", &total, units).as_deref(),
            Some("4")
        );
        assert_eq!(
            stat_cell("seq_no.local_checkpoint", &total, units).as_deref(),
            Some("9")
        );
    }
}
