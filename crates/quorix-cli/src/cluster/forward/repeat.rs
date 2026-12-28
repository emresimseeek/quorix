//! What makes it safe to send a write a second time after the connection broke in the middle.
//!
//! The first try may have been executed. A document without an id would then be stored twice, so
//! the node that forwards it gives it an id first. A script is never run a second time.

use quorix_common::{ClusterState, IndexMetadata, QuorixError, QuorixResult};
use quorix_transport::NodeCallError;

use super::http_parts::{percent_encode, query_value};
use super::placement::write_index;

pub use quorix_http::cluster_service::{
    GENERATED_ID_HEADER, GENERATED_IDS_HEADER, PIPELINE_DONE_HEADER,
};

/// Checks mapping routing rules for a write to a split index, matching `routing_ops::check_write`.
pub fn check_split_write_routing(
    meta: &IndexMetadata,
    id: &str,
    routing: Option<&str>,
) -> QuorixResult<()> {
    if !meta.mapping.routing_required && meta.routing_partition_size() > 1 {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "mapping type [_doc] must have routing required for partitioned index [{}]",
                meta.name
            ),
        });
    }
    check_split_read_routing(meta, id, routing)
}

/// Checks mapping routing rules for a read, update, or delete on a split index, matching
/// `routing_ops::check_read`.
pub fn check_split_read_routing(
    meta: &IndexMetadata,
    id: &str,
    routing: Option<&str>,
) -> QuorixResult<()> {
    if meta.mapping.routing_required && routing.is_none() {
        return Err(QuorixError::RoutingMissing {
            index: meta.name.clone(),
            doc_id: id.to_owned(),
        });
    }
    Ok(())
}

/// Query parameters that the primary has to judge itself for a document without an id.
const NEEDS_THE_PRIMARY: [&str; 5] = [
    "version",
    "version_type",
    "if_seq_no",
    "if_primary_term",
    "pipeline",
];

/// Whether `err` is a connection that broke or a node that stopped, after the request was sent.
#[must_use]
pub fn is_unclear(err: &NodeCallError) -> bool {
    err.may_have_executed && (err.status >= 500 || err.error_type == "task_cancelled_exception")
}

/// Whether a document for `name` may get its id before the primary sees it. An append-only
/// index refuses ids from outside, and a pipeline can tell the difference.
#[must_use]
pub fn takes_ids(state: &ClusterState, name: &str) -> bool {
    let Some(Ok(index)) = write_index(state, name) else {
        return false;
    };
    let Some(meta) = state.index_by_name(&index) else {
        return false;
    };
    let setting = |short: &str| {
        let extra = &meta.settings.extra;
        extra
            .get(&format!("index.{short}"))
            .or_else(|| extra.get(short))
            .map(|value| value.trim())
    };
    setting("append_only.enabled") != Some("true")
        && ["default_pipeline", "final_pipeline"]
            .iter()
            .all(|key| setting(key).is_none_or(|pipeline| pipeline == "_none"))
}

/// Whether the query of a write without an id leaves room for one.
#[must_use]
pub fn query_takes_id(query: Option<&str>) -> bool {
    NEEDS_THE_PRIMARY
        .iter()
        .all(|key| query_value(query, key).is_none())
        && query_value(query, "op_type").is_none_or(|op| op == "create")
}

/// Like [`query_takes_id`], but allows `pipeline` because ingest pipelines already ran.
#[must_use]
pub fn query_takes_id_after_pipeline(query: Option<&str>) -> bool {
    NEEDS_THE_PRIMARY
        .iter()
        .filter(|key| **key != "pipeline")
        .all(|key| query_value(query, key).is_none())
        && query_value(query, "op_type").is_none_or(|op| op == "create")
}

/// The path of a write without an id, `/{index}/_doc`, for the document `id`. With `create` the
/// document must be new. `index` replaces the name in the path.
#[must_use]
pub fn path_with_id(
    path_and_query: &str,
    id: &str,
    create: bool,
    index: Option<&str>,
) -> Option<String> {
    let (path, query) = path_and_query
        .split_once('?')
        .unwrap_or((path_and_query, ""));
    let name = path.trim_end_matches('/').strip_suffix("/_doc")?;
    let mut out = match index {
        Some(index) => format!("/{}", percent_encode(index)),
        None => name.to_owned(),
    };
    out.push_str("/_doc/");
    out.push_str(&percent_encode(id));
    let mut separator = '?';
    let kept = query
        .split('&')
        .filter(|pair| !pair.is_empty() && pair.split('=').next() != Some("op_type"));
    for pair in kept.chain(create.then_some("op_type=create")) {
        out.push(separator);
        out.push_str(pair);
        separator = '&';
    }
    Some(out)
}

/// Whether the body of an update may run twice: JSON without a top-level `script`.
#[must_use]
pub fn update_repeats(body: &[u8]) -> bool {
    if body.trim_ascii_start().first() != Some(&b'{') {
        return false;
    }
    if body.windows(2).any(|w| w == b"\\u") {
        // Rare path: parse JSON so escaped keys like "\u0073cript" cannot bypass the check.
        return matches!(
            serde_json::from_slice::<serde_json::Value>(body),
            Ok(serde_json::Value::Object(map)) if !map.contains_key("script")
        );
    }
    let key = b"\"script\"";
    !body.windows(key.len()).any(|part| part == key)
}

/// Appends `if_seq_no` and `if_primary_term` preconditions to `path_and_query`, replacing any
/// existing values.
#[must_use]
pub fn path_with_if_seq_no(path_and_query: &str, seq_no: i64, primary_term: u64) -> String {
    let (path, query) = path_and_query
        .split_once('?')
        .unwrap_or((path_and_query, ""));
    let mut out = path.to_owned();
    let mut separator = '?';
    for pair in query.split('&').filter(|pair| {
        !pair.is_empty()
            && !matches!(
                pair.split('=').next(),
                Some("if_seq_no" | "if_primary_term")
            )
    }) {
        out.push(separator);
        out.push_str(pair);
        separator = '&';
    }
    out.push(separator);
    out.push_str(&format!(
        "if_seq_no={seq_no}&if_primary_term={primary_term}"
    ));
    out
}

/// The answer to a repeated write of a new document whose first try had arrived: for the client
/// the document is new.
#[must_use]
pub fn as_created(answer: &str) -> String {
    answer
        .replacen("\"result\":\"updated\"", "\"result\":\"created\"", 1)
        .replacen("\"status\":200", "\"status\":201", 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_broken_connection_is_unclear() {
        assert!(is_unclear(&NodeCallError::cut("gone")));
        assert!(is_unclear(&NodeCallError::cancelled("gone")));
        assert!(!is_unclear(&NodeCallError::unreachable("refused")));
        assert!(!is_unclear(&NodeCallError::timed_out(true)));
        assert!(!is_unclear(&NodeCallError::new(
            400,
            "illegal_argument_exception",
            "bad",
            true
        )));
    }

    #[test]
    fn a_path_gets_the_id_and_keeps_its_query() {
        assert_eq!(
            path_with_id("/logs/_doc?refresh=true&op_type=create", "x_1", true, None).as_deref(),
            Some("/logs/_doc/x_1?refresh=true&op_type=create")
        );
        assert_eq!(
            path_with_id("/a%2Bb/_doc/", "x", true, None).as_deref(),
            Some("/a%2Bb/_doc/x?op_type=create")
        );
        assert_eq!(
            path_with_id("/s/_doc?op_type=create", "x", false, Some(".ds-s-1")).as_deref(),
            Some("/.ds-s-1/_doc/x")
        );
        assert_eq!(path_with_id("/logs/_doc/1", "x", true, None), None);
    }

    #[test]
    fn conditions_and_pipelines_stay_with_the_primary() {
        assert!(query_takes_id(None));
        assert!(query_takes_id(Some("refresh=true&op_type=create")));
        for query in ["op_type=index", "version=3", "if_seq_no=1", "pipeline=p"] {
            assert!(!query_takes_id(Some(query)), "{query}");
        }
        assert!(query_takes_id_after_pipeline(Some("pipeline=p")));
        assert!(query_takes_id_after_pipeline(Some(
            "pipeline=p&op_type=create"
        )));
        for query in [
            "pipeline=p&op_type=index",
            "pipeline=p&version=3",
            "pipeline=p&version_type=external",
            "pipeline=p&if_seq_no=1",
            "pipeline=p&if_primary_term=2",
        ] {
            assert!(!query_takes_id_after_pipeline(Some(query)), "{query}");
        }
    }

    #[test]
    fn an_update_with_a_script_runs_once() {
        assert!(update_repeats(br#" {"doc":{"description":"a script"}}"#));
        assert!(!update_repeats(
            br#"{"script":{"source":"ctx._source.n++"}}"#
        ));
        assert!(!update_repeats(&[0xa1, 0x66]));
    }

    #[test]
    fn escaped_script_update_runs_once() {
        assert!(!update_repeats(
            br#"{"\u0073cript":{"source":"ctx._source.n++"}}"#
        ));
        assert!(!update_repeats(
            br#"{"\u0073\u0063ript":"ctx._source.n++"}"#
        ));
        assert!(update_repeats(br#"{"doc":{"msg":"caf\u00e9"}}"#));
    }

    #[test]
    fn a_document_that_had_arrived_is_answered_as_created() {
        assert_eq!(
            as_created(r#"{"_id":"x","_version":2,"result":"updated","status":200}"#),
            r#"{"_id":"x","_version":2,"result":"created","status":201}"#
        );
    }

    #[test]
    fn split_routing_checks_match_mapping_and_partition_rules() {
        use quorix_common::{IndexAllocation, IndexMapping, IndexSettings, IndexUuid};
        use std::sync::Arc;

        let mut meta = IndexMetadata {
            uuid: IndexUuid::from_bytes([4; 16]),
            name: "s".to_owned(),
            settings: IndexSettings::new(2, 0),
            mapping: IndexMapping {
                routing_required: true,
                ..IndexMapping::default()
            },
            shards: Arc::from([]),
            allocation: IndexAllocation::default(),
            shard_allocations: vec![IndexAllocation::default()],
        };
        assert!(matches!(
            check_split_write_routing(&meta, "doc1", None),
            Err(QuorixError::RoutingMissing { .. })
        ));
        assert!(matches!(
            check_split_read_routing(&meta, "doc1", None),
            Err(QuorixError::RoutingMissing { .. })
        ));
        assert!(check_split_write_routing(&meta, "doc1", Some("tenant")).is_ok());

        meta.mapping.routing_required = false;
        meta.settings
            .extra
            .insert("index.routing_partition_size".to_owned(), "2".to_owned());
        assert!(matches!(
            check_split_write_routing(&meta, "doc1", None),
            Err(QuorixError::IllegalArgument { .. })
        ));
        meta.settings.extra.clear();
        meta.settings
            .extra
            .insert("routing_partition_size".to_owned(), "2".to_owned());
        assert!(matches!(
            check_split_write_routing(&meta, "doc1", None),
            Err(QuorixError::IllegalArgument { .. })
        ));
    }
}
