//! Health of the cluster and of its indices, computed from the copies in the cluster state, and
//! the waits of `_cluster/health` and index creation that are woken by changes of that state.

use std::collections::BTreeMap;
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult, ShardState};
use tokio::sync::watch;
use tokio::time::Instant;

use crate::cluster_view::{ClusterView, IndexView};
use crate::json_out::{write_bool, write_json_str, write_key, write_u64};

/// Longest wait; `timeout=-1` (wait forever) is capped here.
const MAX_WAIT: Duration = Duration::from_secs(3600);
/// Default `timeout` of the health request.
const DEFAULT_WAIT: Duration = Duration::from_secs(30);

/// Colour of a cluster, an index or a shard; the worse colour is the larger value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Status {
    Green,
    Yellow,
    Red,
}

impl Status {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Green => "green",
            Self::Yellow => "yellow",
            Self::Red => "red",
        }
    }
}

/// Copies of a set of shards by state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub active_primary: u64,
    pub active: u64,
    pub relocating: u64,
    pub initializing: u64,
    pub unassigned: u64,
}

impl Counts {
    fn add(&mut self, other: &Self) {
        self.active_primary += other.active_primary;
        self.active += other.active;
        self.relocating += other.relocating;
        self.initializing += other.initializing;
        self.unassigned += other.unassigned;
    }

    /// Share of copies that are active, in percent.
    pub(crate) fn active_percent(&self) -> f64 {
        let total = self.active + self.initializing + self.unassigned;
        if total == 0 {
            100.0
        } else {
            100.0 * self.active as f64 / total as f64
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ShardHealth {
    pub id: u32,
    pub status: Status,
    pub primary_active: bool,
    pub counts: Counts,
}

#[derive(Debug, Clone)]
pub(crate) struct IndexHealth {
    pub name: String,
    pub status: Status,
    pub number_of_shards: u32,
    pub number_of_replicas: u32,
    pub counts: Counts,
    pub shards: Vec<ShardHealth>,
}

/// Health of the cluster, restricted to some indices when asked.
#[derive(Debug, Clone)]
pub(crate) struct Health {
    pub status: Status,
    pub number_of_nodes: usize,
    pub number_of_data_nodes: usize,
    pub manager_discovered: bool,
    pub counts: Counts,
    /// Copies of every index, not only of the asked ones.
    pub overall: Counts,
    pub indices: Vec<IndexHealth>,
}

fn is_active(state: ShardState) -> bool {
    matches!(state, ShardState::Started | ShardState::Relocating)
}

/// The colour of one index.
pub(crate) fn index_status(index: &IndexView) -> Status {
    index_health(index).status
}

fn index_health(index: &IndexView) -> IndexHealth {
    let mut shards: BTreeMap<u32, ShardHealth> = BTreeMap::new();
    for routing in &index.routing {
        let shard = shards
            .entry(routing.shard_id.as_u32())
            .or_insert_with(|| ShardHealth {
                id: routing.shard_id.as_u32(),
                status: Status::Green,
                primary_active: false,
                counts: Counts::default(),
            });
        let active = is_active(routing.state);
        match routing.state {
            ShardState::Started => {}
            ShardState::Relocating => shard.counts.relocating += 1,
            ShardState::Initializing => shard.counts.initializing += 1,
            ShardState::Unassigned => shard.counts.unassigned += 1,
        }
        if active {
            shard.counts.active += 1;
        }
        if routing.primary {
            shard.primary_active = active;
            if active {
                shard.counts.active_primary += 1;
            }
        }
        let worse = match (routing.primary, active) {
            (_, true) => Status::Green,
            (true, false) => Status::Red,
            (false, false) => Status::Yellow,
        };
        shard.status = shard.status.max(worse);
    }
    let mut counts = Counts::default();
    let mut status = Status::Green;
    let shards: Vec<ShardHealth> = shards.into_values().collect();
    for shard in &shards {
        counts.add(&shard.counts);
        status = status.max(shard.status);
    }
    IndexHealth {
        name: index.name.clone(),
        status,
        number_of_shards: index.number_of_shards,
        number_of_replicas: index.number_of_replicas,
        counts,
        shards,
    }
}

impl ClusterView {
    /// Health of the indices called `names`, or of all indices for `None`.
    pub(crate) fn health(&self, names: Option<&[String]>) -> Health {
        let indices: Vec<IndexHealth> = self.select(names).into_iter().map(index_health).collect();
        let mut counts = Counts::default();
        let mut status = Status::Green;
        for index in &indices {
            counts.add(&index.counts);
            status = status.max(index.status);
        }
        let mut overall = Counts::default();
        for index in self.indices() {
            overall.add(&index_health(index).counts);
        }
        let manager_discovered = self.manager_node().is_some();
        if !manager_discovered {
            status = Status::Red;
        }
        Health {
            status,
            number_of_nodes: self.nodes().len(),
            number_of_data_nodes: self.data_node_count(),
            manager_discovered,
            counts,
            overall,
            indices,
        }
    }
}

impl Health {
    /// The answer for indices that do not exist: red, with nothing counted.
    pub(crate) fn for_missing_index(mut self) -> Self {
        self.status = Status::Red;
        self.overall = Counts::default();
        self
    }
}

/// How many active copies a wait asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActiveShards {
    All,
    Count(u64),
}

/// Condition on the number of nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodeCount {
    Eq(usize),
    Ge(usize),
    Le(usize),
    Gt(usize),
    Lt(usize),
}

impl NodeCount {
    fn parse(raw: &str) -> QuorixResult<Self> {
        let number = |text: &str| {
            text.trim()
                .parse::<usize>()
                .map_err(|_| QuorixError::IllegalArgument {
                    reason: format!("For input string: \"{text}\""),
                })
        };
        let inner = |prefix: &str| {
            raw.strip_prefix(prefix)
                .and_then(|rest| rest.strip_suffix(')'))
                .unwrap_or("")
        };
        if let Some(rest) = raw.strip_prefix(">=") {
            Ok(Self::Ge(number(rest)?))
        } else if raw.starts_with("ge(") {
            Ok(Self::Ge(number(inner("ge("))?))
        } else if let Some(rest) = raw.strip_prefix("<=") {
            Ok(Self::Le(number(rest)?))
        } else if raw.starts_with("le(") {
            Ok(Self::Le(number(inner("le("))?))
        } else if let Some(rest) = raw.strip_prefix('>') {
            Ok(Self::Gt(number(rest)?))
        } else if raw.starts_with("gt(") {
            Ok(Self::Gt(number(inner("gt("))?))
        } else if let Some(rest) = raw.strip_prefix('<') {
            Ok(Self::Lt(number(rest)?))
        } else if raw.starts_with("lt(") {
            Ok(Self::Lt(number(inner("lt("))?))
        } else {
            Ok(Self::Eq(number(raw)?))
        }
    }

    fn holds(self, nodes: usize) -> bool {
        match self {
            Self::Eq(n) => nodes == n,
            Self::Ge(n) => nodes >= n,
            Self::Le(n) => nodes <= n,
            Self::Gt(n) => nodes > n,
            Self::Lt(n) => nodes < n,
        }
    }
}

/// What a health request waits for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct HealthWait {
    status: Option<Status>,
    nodes: Option<NodeCount>,
    active_shards: Option<ActiveShards>,
    no_relocating: bool,
    no_initializing: bool,
    /// `None` when no wait condition is set.
    pub(crate) timeout: Option<Duration>,
}

impl HealthWait {
    /// Reads the `wait_for_*` and `timeout` parameters. A request that names indices waits for
    /// them to exist, as OpenSearch does.
    pub(crate) fn parse(
        params: &BTreeMap<String, String>,
        index_named: bool,
    ) -> QuorixResult<Self> {
        let mut wait = Self::default();
        if let Some(raw) = params.get("wait_for_status") {
            wait.status = Some(match raw.to_ascii_uppercase().as_str() {
                "GREEN" => Status::Green,
                "YELLOW" => Status::Yellow,
                "RED" => Status::Red,
                other => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "No enum constant org.opensearch.cluster.health.ClusterHealthStatus.{other}"
                        ),
                    });
                }
            });
        }
        wait.no_relocating = flag(params, "wait_for_no_relocating_shards")?;
        wait.no_initializing = flag(params, "wait_for_no_initializing_shards")?;
        if params.contains_key("wait_for_relocating_shards") {
            return Err(QuorixError::IllegalArgument {
                reason: "wait_for_relocating_shards has been removed, use wait_for_no_relocating_shards [true/false] instead".to_owned(),
            });
        }
        if let Some(raw) = params.get("wait_for_active_shards") {
            wait.active_shards = parse_active_shards(raw)?;
        }
        if let Some(raw) = params.get("wait_for_nodes")
            && !raw.is_empty()
        {
            wait.nodes = Some(NodeCount::parse(raw)?);
        }
        if let Some(raw) = params.get("wait_for_events") {
            let upper = raw.to_ascii_uppercase();
            if !["IMMEDIATE", "URGENT", "HIGH", "NORMAL", "LOW", "LANGUID"]
                .contains(&upper.as_str())
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("No enum constant org.opensearch.common.Priority.{upper}"),
                });
            }
        }
        let timeout = match params.get("timeout") {
            None => DEFAULT_WAIT,
            Some(raw) => {
                crate::search_dsl::parse_timeout(raw)?.map_or(MAX_WAIT, |t| t.min(MAX_WAIT))
            }
        };
        for key in ["master_timeout", "cluster_manager_timeout"] {
            if let Some(raw) = params.get(key) {
                crate::hot_threads::check_time(raw)?;
            }
        }
        if let Some(raw) = params.get("local")
            && !matches!(raw.as_str(), "true" | "false")
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Failed to parse value [{raw}] as only [true] or [false] are allowed."
                ),
            });
        }
        let waits = wait.status.is_some()
            || wait.nodes.is_some()
            || wait.active_shards.is_some()
            || wait.no_relocating
            || wait.no_initializing
            || index_named;
        if waits {
            wait.timeout = Some(timeout);
        }
        Ok(wait)
    }

    /// Whether `health` meets every condition.
    pub(crate) fn is_met(&self, health: &Health) -> bool {
        self.status.is_none_or(|status| health.status <= status)
            && self.nodes.is_none_or(|n| n.holds(health.number_of_nodes))
            && (!self.no_relocating || health.counts.relocating == 0)
            && (!self.no_initializing || health.counts.initializing == 0)
            && match self.active_shards {
                None => true,
                Some(ActiveShards::All) => {
                    health.counts.unassigned == 0 && health.counts.initializing == 0
                }
                Some(ActiveShards::Count(n)) => health.counts.active >= n,
            }
    }
}

fn flag(params: &BTreeMap<String, String>, key: &str) -> QuorixResult<bool> {
    match params.get(key).map(String::as_str) {
        None => Ok(false),
        Some("" | "true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{other}] as only [true] or [false] are allowed."
            ),
        }),
    }
}

/// Parses `all` or a count; a count of zero or one waits for nothing more than the default.
pub(crate) fn parse_active_shards(raw: &str) -> QuorixResult<Option<ActiveShards>> {
    if raw == "all" {
        return Ok(Some(ActiveShards::All));
    }
    let count: i64 = raw.parse().map_err(|_| QuorixError::IllegalArgument {
        reason: format!("cannot parse ActiveShardCount[{raw}]"),
    })?;
    if count < 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "shard count cannot be a negative value".to_owned(),
        });
    }
    Ok(Some(ActiveShards::Count(count as u64)))
}

/// Calls `check` until it returns `Ok`, after every change of the state version, and gives up
/// when `timeout` has passed. `Err` carries the latest result for the timeout answer.
///
/// Waits until `check` returns `Ok`, or `timeout` passes.
///
/// `versions` (and `open_watch`, when given) must be subscribed before the first `check`, so no
/// change is missed.
pub(crate) async fn wait_for_change<T>(
    versions: &mut watch::Receiver<u64>,
    mut open_watch: Option<&mut watch::Receiver<u64>>,
    timeout: Duration,
    mut check: impl FnMut() -> Result<T, T>,
) -> Result<T, T> {
    let deadline = Instant::now() + timeout;
    let mut counted = false;
    loop {
        let latest = match check() {
            Ok(done) => return Ok(done),
            Err(latest) => latest,
        };
        if !counted {
            crate::cluster_service::note_health_waiter();
            counted = true;
        }
        let waited = match open_watch.as_deref_mut() {
            Some(watch) => {
                tokio::time::timeout_at(deadline, async {
                    tokio::select! {
                        res = versions.changed() => res,
                        res = watch.changed() => res,
                    }
                })
                .await
            }
            None => tokio::time::timeout_at(deadline, versions.changed()).await,
        };
        match waited {
            Ok(Ok(())) => {}
            Ok(Err(_)) | Err(_) => return Err(latest),
        }
    }
}

/// Active copies per shard that an index needs before a request on it may go on.
fn enough_copies(index: &IndexView, wanted: ActiveShards) -> bool {
    // `wait_for_active_shards=0` asks for nothing, not even the primary.
    if wanted == ActiveShards::Count(0) {
        return true;
    }
    let health = index_health(index);
    if !health.shards.iter().all(|shard| shard.primary_active) {
        return false;
    }
    health.shards.iter().all(|shard| match wanted {
        ActiveShards::All => shard.counts.unassigned == 0 && shard.counts.initializing == 0,
        ActiveShards::Count(n) => shard.counts.active >= n,
    })
}

/// Whether an index has the active copies asked for by `wait_for_active_shards`.
/// An index that no longer exists counts as ready, as in OpenSearch.
pub(crate) fn index_is_active(view: &ClusterView, name: &str, wanted: ActiveShards) -> bool {
    view.index(name)
        .is_none_or(|index| enough_copies(index, wanted))
}

// ----- JSON ---------------------------------------------------------------------------------

/// Writes a double the way Java does (`100.0`, `66.66666666666667`).
pub(crate) fn write_percent(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(format!("{value:?}").as_bytes());
}

fn write_counts(out: &mut Vec<u8>, counts: &Counts) {
    out.extend_from_slice(b"\"active_primary_shards\":");
    write_u64(out, counts.active_primary);
    out.extend_from_slice(b",\"active_shards\":");
    write_u64(out, counts.active);
    out.extend_from_slice(b",\"relocating_shards\":");
    write_u64(out, counts.relocating);
    out.extend_from_slice(b",\"initializing_shards\":");
    write_u64(out, counts.initializing);
    out.extend_from_slice(b",\"unassigned_shards\":");
    write_u64(out, counts.unassigned);
}

impl Health {
    /// Body of `_cluster/health`; `level` is `cluster`, `indices` or `shards`.
    pub(crate) fn write_json(
        &self,
        out: &mut Vec<u8>,
        cluster_name: &str,
        level: &str,
        timed_out: bool,
    ) {
        out.push(b'{');
        write_key(out, "cluster_name");
        write_json_str(out, cluster_name);
        out.extend_from_slice(b",\"status\":");
        write_json_str(out, self.status.as_str());
        out.extend_from_slice(b",\"timed_out\":");
        write_bool(out, timed_out);
        out.extend_from_slice(b",\"number_of_nodes\":");
        write_u64(out, self.number_of_nodes as u64);
        out.extend_from_slice(b",\"number_of_data_nodes\":");
        write_u64(out, self.number_of_data_nodes as u64);
        out.extend_from_slice(b",\"discovered_master\":");
        write_bool(out, self.manager_discovered);
        out.extend_from_slice(b",\"discovered_cluster_manager\":");
        write_bool(out, self.manager_discovered);
        out.push(b',');
        write_counts(out, &self.counts);
        out.extend_from_slice(b",\"delayed_unassigned_shards\":0,\"number_of_pending_tasks\":0,\"number_of_in_flight_fetch\":0,\"task_max_waiting_in_queue_millis\":0,\"active_shards_percent_as_number\":");
        // Like `ClusterStateHealth`: green is 100, any other colour is the share of all copies.
        write_percent(
            out,
            if self.status == Status::Green {
                100.0
            } else {
                self.overall.active_percent()
            },
        );
        if matches!(level, "indices" | "shards") {
            out.extend_from_slice(b",\"indices\":{");
            for (i, index) in self.indices.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_key(out, &index.name);
                out.extend_from_slice(b"{\"status\":");
                write_json_str(out, index.status.as_str());
                out.extend_from_slice(b",\"number_of_shards\":");
                write_u64(out, u64::from(index.number_of_shards));
                out.extend_from_slice(b",\"number_of_replicas\":");
                write_u64(out, u64::from(index.number_of_replicas));
                out.push(b',');
                write_counts(out, &index.counts);
                if level == "shards" {
                    out.extend_from_slice(b",\"shards\":{");
                    for (j, shard) in index.shards.iter().enumerate() {
                        if j > 0 {
                            out.push(b',');
                        }
                        write_key(out, &shard.id.to_string());
                        out.extend_from_slice(b"{\"status\":");
                        write_json_str(out, shard.status.as_str());
                        out.extend_from_slice(b",\"primary_active\":");
                        write_bool(out, shard.primary_active);
                        out.extend_from_slice(b",\"active_shards\":");
                        write_u64(out, shard.counts.active);
                        out.extend_from_slice(b",\"relocating_shards\":");
                        write_u64(out, shard.counts.relocating);
                        out.extend_from_slice(b",\"initializing_shards\":");
                        write_u64(out, shard.counts.initializing);
                        out.extend_from_slice(b",\"unassigned_shards\":");
                        write_u64(out, shard.counts.unassigned);
                        out.push(b'}');
                    }
                    out.push(b'}');
                }
                out.push(b'}');
            }
            out.push(b'}');
        }
        out.push(b'}');
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use quorix_common::{ClusterNode, ClusterState, IndexUuid, NodeId};

    use super::*;
    use crate::cluster_view::tests::{create, data_roles, join, node};

    fn empty() -> Arc<ClusterState> {
        Arc::new(ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test"))
    }

    fn view_of(state: Arc<ClusterState>, local: &str) -> ClusterView {
        let local: Arc<ClusterNode> = Arc::clone(state.node(&NodeId::new(local).unwrap()).unwrap());
        let manager = Some(local.id.clone());
        ClusterView::from_parts(state, local, manager)
    }

    fn params(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    #[test]
    fn lone_node_with_a_replica_is_yellow() {
        let state = join(&empty(), node("n1", "n1", &data_roles(), 1));
        let state = create(&state, "logs", 1);
        let health = view_of(state, "n1").health(None);
        assert_eq!(health.status, Status::Yellow);
        assert_eq!(health.counts.active_primary, 2);
        assert_eq!(health.counts.active, 2);
        assert_eq!(health.counts.unassigned, 2);
        assert!((health.counts.active_percent() - 50.0).abs() < f64::EPSILON);
    }

    #[test]
    fn three_nodes_count_every_copy() {
        let mut state = empty();
        for i in 1..=3 {
            state = join(
                &state,
                node(&format!("n{i}"), &format!("n{i}"), &data_roles(), i),
            );
        }
        let state = create(&state, "logs", 1);
        let view = view_of(Arc::clone(&state), "n1");
        let health = view.health(None);
        assert_eq!(health.number_of_nodes, 3);
        assert_eq!(health.number_of_data_nodes, 3);
        // two shards, each with a primary and one replica that is still recovering
        assert_eq!(health.counts.active_primary, 2);
        assert_eq!(health.counts.active, 2);
        assert_eq!(health.counts.initializing, 2);
        assert_eq!(health.status, Status::Yellow);

        let uuid = state.indices_by_name.get("logs").copied().unwrap();
        let recovering = state.index_by_uuid(&uuid).unwrap().allocation.recovering[0].clone();
        let term = state.index_by_uuid(&uuid).unwrap().allocation.primary_term;
        let state = Arc::new(
            state
                .apply_delta_pure(quorix_common::ClusterStateDelta::CopyStarted {
                    index_uuid: uuid,
                    shard: 0,
                    node_id: recovering,
                    primary_term: term,
                    recovery_id: None,
                })
                .unwrap()
                .next_state,
        );
        let health = view_of(state, "n1").health(None);
        assert_eq!(health.status, Status::Green);
        assert_eq!(health.counts.active, 4);
        assert_eq!(health.counts.initializing, 0);
    }

    #[test]
    fn missing_primary_is_red_and_waits_are_parsed() {
        let state = join(&empty(), node("n1", "n1", &data_roles(), 1));
        let state = create(&state, "logs", 0);
        let state = Arc::new(
            state
                .apply_delta_pure(quorix_common::ClusterStateDelta::NodeLeft {
                    node_id: NodeId::new("n1").unwrap(),
                })
                .unwrap()
                .next_state,
        );
        let local = Arc::new(node("n1", "n1", &data_roles(), 1));
        let health =
            ClusterView::from_parts(state, Arc::clone(&local), Some(local.id.clone())).health(None);
        assert_eq!(health.status, Status::Red);
        assert_eq!(health.counts.unassigned, 2);
        let wait = HealthWait::parse(&params(&[("wait_for_status", "yellow")]), false).unwrap();
        assert!(!wait.is_met(&health));
        assert!(HealthWait::parse(&params(&[("wait_for_status", "blue")]), false).is_err());
        assert!(HealthWait::parse(&params(&[("wait_for_nodes", "x")]), false).is_err());
    }

    #[test]
    fn node_conditions_and_active_shards() {
        let state = join(&empty(), node("n1", "n1", &data_roles(), 1));
        let state = create(&state, "logs", 1);
        let health = view_of(state, "n1").health(None);
        let met = |pairs: &[(&str, &str)]| {
            HealthWait::parse(&params(pairs), false)
                .unwrap()
                .is_met(&health)
        };
        assert!(met(&[("wait_for_nodes", "1")]));
        assert!(met(&[("wait_for_nodes", ">=1")]));
        assert!(met(&[("wait_for_nodes", "ge(1)")]));
        assert!(met(&[("wait_for_nodes", "lt(2)")]));
        assert!(!met(&[("wait_for_nodes", ">1")]));
        assert!(!met(&[("wait_for_nodes", "gt(1)")]));
        assert!(met(&[("wait_for_active_shards", "2")]));
        assert!(!met(&[("wait_for_active_shards", "3")]));
        assert!(!met(&[("wait_for_active_shards", "all")]));
        assert!(met(&[("wait_for_no_relocating_shards", "true")]));
        assert!(met(&[("wait_for_status", "yellow")]));
        assert!(!met(&[("wait_for_status", "green")]));
        assert!(
            HealthWait::parse(&BTreeMap::new(), false)
                .unwrap()
                .timeout
                .is_none()
        );
        assert!(
            HealthWait::parse(&BTreeMap::new(), true)
                .unwrap()
                .timeout
                .is_some()
        );
    }

    #[tokio::test]
    async fn wait_wakes_on_a_state_change() {
        let (tx, mut rx) = watch::channel(0_u64);
        let current = Arc::new(Mutex::new(0_u64));
        let writer = Arc::clone(&current);
        let task = tokio::spawn(async move {
            *writer.lock().unwrap() = 5;
            tx.send(1).unwrap();
            tx
        });
        let reader = Arc::clone(&current);
        let result = wait_for_change(&mut rx, None, Duration::from_secs(60), || {
            let value = *reader.lock().unwrap();
            if value == 5 { Ok(value) } else { Err(value) }
        })
        .await;
        assert_eq!(result, Ok(5));
        drop(task.await.unwrap());
    }

    #[tokio::test]
    async fn wait_gives_up_with_the_latest_value() {
        let (_tx, mut rx) = watch::channel(0_u64);
        let result: Result<u64, u64> =
            wait_for_change(&mut rx, None, Duration::ZERO, || Err(7)).await;
        assert_eq!(result, Err(7));
    }

    #[tokio::test(start_paused = true)]
    async fn wait_wakes_on_open_watch_and_new_index_is_green_without_ping() {
        let (_vtx, mut vrx) = watch::channel(0_u64);
        let (otx, mut orx) = watch::channel(0_u64);
        let ready = Arc::new(Mutex::new(false));
        let w = Arc::clone(&ready);
        let notify = tokio::spawn(async move {
            tokio::task::yield_now().await;
            *w.lock().unwrap() = true;
            otx.send(1).unwrap();
            otx
        });
        let r = Arc::clone(&ready);
        let before = tokio::time::Instant::now();
        let res = wait_for_change(&mut vrx, Some(&mut orx), Duration::from_secs(60), || {
            if *r.lock().unwrap() { Ok(1) } else { Err(0) }
        })
        .await;
        assert_eq!(res, Ok(1));
        assert_eq!(
            tokio::time::Instant::now(),
            before,
            "open_watch wakeup must not wait for a timer tick"
        );
        drop(notify.await.unwrap());

        // A newly created index whose node already reported an empty list is green immediately.
        let mut n1 = node("n1", "n1", &data_roles(), 1);
        n1.process_id = "p1".to_owned();
        let state = join(&empty(), n1.clone());
        let state = create(&state, "fresh", 0);
        let mut reports = BTreeMap::new();
        reports.insert(
            n1.id.clone(),
            crate::cluster_service::PrimaryOpenReport {
                process_id: "p1".to_owned(),
                seq: 1,
                unopened: Some(BTreeMap::new()),
                truncated: false,
            },
        );
        let view = ClusterView::from_parts_with_reports(
            state,
            Arc::new(n1),
            Some(NodeId::new("n1").unwrap()),
            None,
            &reports,
        );
        let before = tokio::time::Instant::now();
        let res = wait_for_change(&mut vrx, Some(&mut orx), Duration::from_secs(30), || {
            let s = view.health(Some(&["fresh".to_owned()])).status;
            if s == Status::Green { Ok(s) } else { Err(s) }
        })
        .await;
        assert!(
            res.is_ok(),
            "fresh index must be green without waiting for a ping"
        );
        assert_eq!(tokio::time::Instant::now(), before);
    }

    #[test]
    fn active_shard_requirement_of_an_index() {
        let state = join(&empty(), node("n1", "n1", &data_roles(), 1));
        let state = create(&state, "logs", 1);
        let view = view_of(state, "n1");
        assert!(index_is_active(&view, "logs", ActiveShards::Count(1)));
        assert!(!index_is_active(&view, "logs", ActiveShards::Count(2)));
        assert!(!index_is_active(&view, "logs", ActiveShards::All));
        assert!(index_is_active(&view, "gone", ActiveShards::All));
    }
}
