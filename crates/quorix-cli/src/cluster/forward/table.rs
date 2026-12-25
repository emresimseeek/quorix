//! Which node runs which request. The table looks only at the route and the request line; the
//! state of the cluster decides later which node that is.

use super::cursor_ids::IdKind;

/// What the table knows of a request.
#[derive(Debug, Clone, Copy)]
pub struct RequestView<'a> {
    /// Operation group of the route.
    pub group: &'a str,
    /// HTTP method in capitals.
    pub method: &'a str,
    /// Value of the `index` path parameter, if the route has one.
    pub index: Option<&'a str>,
}

/// Where a request goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    /// This node answers.
    Local,
    /// The cluster manager answers: the request changes cluster metadata.
    Leader,
    /// The node holding the primary of the index answers.
    Primary {
        /// Index, alias or data stream named by the request.
        target: String,
    },
    /// A bulk request: its actions go to the primaries they belong to.
    Bulk,
    /// Every node holding a copy runs the request; the answers are added up.
    FanOut {
        /// Index expression, `None` for all indices.
        indices: Option<String>,
    },
    /// A node with an in-sync copy of every named index answers; this node if it can.
    Read {
        /// Index expression, `None` when the body or all indices decide.
        indices: Option<String>,
        /// Kind of cursor the answer may start.
        starts: Option<IdKind>,
    },
    /// The node named by the id in the request answers.
    Cursor {
        /// Kind of id.
        kind: IdKind,
    },
    /// The node named by the prefix of the task id answers.
    Task,
}

const DOC_WRITES: &[&str] = &["index", "create", "update", "delete"];
const BULKS: &[&str] = &["bulk", "bulk_stream"];
const DOC_READS: &[&str] = &[
    "get",
    "exists",
    "get_source",
    "exists_source",
    "explain",
    "termvectors",
];
const SEARCHES: &[&str] = &[
    "search",
    "count",
    "msearch",
    "msearch_template",
    "search_template",
    "field_caps",
    "rank_eval",
    "indices.validate_query",
    "mget",
    "mtermvectors",
];
const BY_QUERY: &[&str] = &["delete_by_query", "update_by_query", "reindex"];
const FAN_OUT: &[&str] = &[
    "indices.segments",
    "indices.recovery",
    "indices.stats",
    "indices.refresh",
    "indices.flush",
    "indices.forcemerge",
    "indices.clear_cache",
    "indices.upgrade",
    "indices.get_upgrade",
    "knn.warmup",
    "knn.clear_cache",
];
/// Requests that are not reads of documents and not changes of metadata, although they use POST
/// or PUT.
const LOCAL_ONLY: &[&str] = &[
    "indices.analyze",
    "render_search_template",
    "scripts_painless_execute",
    "ingest.simulate",
    "indices.simulate_template",
    "indices.simulate_index_template",
    "ml.predict",
    "ml.execute_algorithm",
    "ml.predict_model",
    "ml.predict_model_stream",
    "ml.execute_agent",
    "ml.execute_agent_stream",
    "ml.execute_tool",
    "ppl.explain",
    "sql.explain",
    "nodes.reload_secure_settings",
    "security.validate",
    "security.authtoken",
    "security.generate_user_token",
    "security.generate_user_token_legacy",
    "security.generate_obo_token",
    "security.who_am_i",
    "security.who_am_i_protected",
    "security.reload_http_certificates",
    "security.reload_transport_certificates",
    "security.health",
    "security.post_dashboards_info",
    "security.tenant_info",
    "ppl.post_stats",
    "sql.post_stats",
    "security.authinfo",
    "cluster.allocation_explain",
    "search_shards",
    "get_all_pits",
    "indices.get_field_mapping",
];

fn is_read_method(method: &str) -> bool {
    matches!(method, "GET" | "HEAD")
}

/// Decides where a request goes.
#[must_use]
pub fn decide(view: &RequestView<'_>) -> Plan {
    let group = view.group;
    let indices = view.index.map(str::to_owned);
    if DOC_WRITES.contains(&group) || group == "indices.convert_shards" {
        return match view.index {
            Some(target) => Plan::Primary {
                target: target.to_owned(),
            },
            None => Plan::Local,
        };
    }
    if BULKS.contains(&group) {
        return Plan::Bulk;
    }
    if FAN_OUT.contains(&group) {
        return Plan::FanOut { indices };
    }
    if DOC_READS.contains(&group) || SEARCHES.contains(&group) || BY_QUERY.contains(&group) {
        return Plan::Read {
            indices,
            starts: None,
        };
    }
    match group {
        "create_pit" => {
            return Plan::Read {
                indices,
                starts: Some(IdKind::Pit),
            };
        }
        "asynchronous_search.search" => {
            return Plan::Read {
                indices,
                starts: Some(IdKind::Async),
            };
        }
        "sql.query" | "ppl.query" => {
            return Plan::Read {
                indices: None,
                starts: Some(IdKind::Sql),
            };
        }
        "scroll" | "clear_scroll" => {
            return Plan::Cursor {
                kind: IdKind::Scroll,
            };
        }
        "delete_pit" | "delete_all_pits" => return Plan::Cursor { kind: IdKind::Pit },
        "asynchronous_search.get" | "asynchronous_search.delete" => {
            return Plan::Cursor {
                kind: IdKind::Async,
            };
        }
        "sql.close" => return Plan::Cursor { kind: IdKind::Sql },
        "tasks.get"
        | "tasks.cancel"
        | "reindex_rethrottle"
        | "delete_by_query_rethrottle"
        | "update_by_query_rethrottle" => return Plan::Task,
        _ => {}
    }
    if LOCAL_ONLY.contains(&group) || is_read_method(view.method) {
        return Plan::Local;
    }
    Plan::Leader
}

/// The kind of cursor the answer of `group` starts for a request with the given query.
#[must_use]
pub fn answer_cursor(group: &str, plan: &Plan, has_scroll_param: bool) -> Option<IdKind> {
    match plan {
        Plan::Read {
            starts: Some(kind), ..
        } => Some(*kind),
        Plan::Read { .. }
        | Plan::Cursor {
            kind: IdKind::Scroll,
        }
        | Plan::Local
            if has_scroll_param && matches!(group, "search" | "search_template" | "scroll") =>
        {
            Some(IdKind::Scroll)
        }
        Plan::Cursor {
            kind: IdKind::Scroll,
        } if group == "scroll" => Some(IdKind::Scroll),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view<'a>(group: &'a str, method: &'a str, index: Option<&'a str>) -> RequestView<'a> {
        RequestView {
            group,
            method,
            index,
        }
    }

    #[test]
    fn document_writes_go_to_the_primary() {
        assert_eq!(
            decide(&view("index", "PUT", Some("logs"))),
            Plan::Primary {
                target: "logs".to_owned()
            }
        );
        assert_eq!(
            decide(&view("delete", "DELETE", Some("logs"))),
            Plan::Primary {
                target: "logs".to_owned()
            }
        );
        assert_eq!(decide(&view("bulk", "POST", None)), Plan::Bulk);
    }

    #[test]
    fn metadata_changes_go_to_the_leader_and_reads_stay_here() {
        for group in [
            "indices.create",
            "indices.put_mapping",
            "ingest.put_pipeline",
            "security.create_user",
        ] {
            assert_eq!(
                decide(&view(group, "PUT", Some("x"))),
                Plan::Leader,
                "{group}"
            );
        }
        for group in [
            "indices.get_mapping",
            "cat.indices",
            "cluster.health",
            "info",
        ] {
            assert_eq!(decide(&view(group, "GET", None)), Plan::Local, "{group}");
        }
        assert_eq!(decide(&view("indices.analyze", "POST", None)), Plan::Local);
    }

    #[test]
    fn searches_and_by_query_need_a_node_with_the_copies() {
        assert_eq!(
            decide(&view("search", "POST", Some("a,b"))),
            Plan::Read {
                indices: Some("a,b".to_owned()),
                starts: None
            }
        );
        assert!(matches!(
            decide(&view("reindex", "POST", None)),
            Plan::Read { .. }
        ));
        assert!(matches!(
            decide(&view("get", "GET", Some("a"))),
            Plan::Read { .. }
        ));
    }

    #[test]
    fn refresh_and_friends_fan_out() {
        assert_eq!(
            decide(&view("indices.refresh", "POST", None)),
            Plan::FanOut { indices: None }
        );
        // Reports of copies are put together from every node that holds one.
        for group in ["indices.segments", "indices.recovery"] {
            assert_eq!(
                decide(&view(group, "GET", Some("x"))),
                Plan::FanOut {
                    indices: Some("x".to_owned())
                },
                "{group}"
            );
        }
    }

    #[test]
    fn cursors_and_tasks_follow_their_ids() {
        assert_eq!(
            decide(&view("scroll", "POST", None)),
            Plan::Cursor {
                kind: IdKind::Scroll
            }
        );
        assert_eq!(decide(&view("tasks.get", "GET", None)), Plan::Task);
        assert_eq!(
            decide(&view("reindex_rethrottle", "POST", None)),
            Plan::Task
        );
        assert_eq!(
            decide(&view("security.reload_http_certificates", "PUT", None)),
            Plan::Local
        );
        assert_eq!(
            decide(&view("delete_all_pits", "DELETE", None)),
            Plan::Cursor { kind: IdKind::Pit }
        );
        assert_eq!(
            decide(&view("create_pit", "POST", Some("a"))),
            Plan::Read {
                indices: Some("a".to_owned()),
                starts: Some(IdKind::Pit)
            }
        );
    }

    #[test]
    fn scroll_param_makes_the_answer_carry_a_scroll_id() {
        let plan = decide(&view("search", "POST", Some("a")));
        assert_eq!(answer_cursor("search", &plan, true), Some(IdKind::Scroll));
        assert_eq!(answer_cursor("search", &plan, false), None);
        let scroll = decide(&view("scroll", "POST", None));
        assert_eq!(
            answer_cursor("scroll", &scroll, false),
            Some(IdKind::Scroll)
        );
    }
}
