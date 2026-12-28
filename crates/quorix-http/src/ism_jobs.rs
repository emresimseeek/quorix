//! What the background jobs of a node share: the engines they work with and the bridges to the
//! node (snapshots, notifications, time zones).

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_plugins::{SmEngine, SmHost, SmSnapshotInfo, SnapshotState};

use crate::engine::SingleNodeEngine;

/// Engines the live ISM backend and the job runner use besides the ISM engine itself.
pub(crate) struct LiveJobs {
    /// Snapshot management engine behind `/_plugins/_sm`.
    pub(crate) sm: Arc<SmEngine>,
    /// Rollup and transform engines.
    #[cfg(any(feature = "all-plugins", feature = "plugin-rollups"))]
    pub(crate) rollups: Arc<quorix_plugins::RollupsTransformsPluginRouter>,
    /// Notification channels.
    #[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
    pub(crate) notifications: Arc<quorix_plugins::NotificationsPluginRouter>,
}

impl LiveJobs {
    /// Sends `message` to the channel `channel_id`; the delivery itself is queued.
    pub(crate) fn notify(&self, channel_id: &str, message: &str) -> Result<(), String> {
        #[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
        {
            if self.notifications.store().get(channel_id).is_none() {
                return Err(format!(
                    "{{\"event_status_list\": [{{\"config_id\":\"{channel_id}\",\"config_type\":\"none\",\"config_name\":\"invalid-config\",\"email_recipient_status\":[],\"delivery_status\":{{\"status_code\":\"404\",\"status_text\":\"Channel {channel_id} not found\"}}}}]}}"
                ));
            }
            self.notifications
                .dispatcher()
                .enqueue(
                    channel_id,
                    quorix_plugins::NotificationMessage::new("Index State Management", message),
                )
                .map(|_| ())
                .map_err(|err| err.to_string())
        }
        #[cfg(not(any(feature = "all-plugins", feature = "plugin-alerting")))]
        {
            let _ = (channel_id, message);
            Ok(())
        }
    }
}

/// Offset of the time zone `zone` from UTC at `epoch_ms`.
pub(crate) fn zone_offset_ms(zone: &str, epoch_ms: u64) -> Option<i64> {
    let tz = jiff::tz::TimeZone::get(zone).ok()?;
    let at = jiff::Timestamp::from_millisecond(i64::try_from(epoch_ms).ok()?).ok()?;
    Some(i64::from(tz.to_offset(at).seconds()) * 1000)
}

/// Takes a snapshot of `indices` and returns when it is complete.
pub(crate) fn create_snapshot(
    engine: &Arc<SingleNodeEngine>,
    repository: &str,
    name: &str,
    indices: &str,
    include_global_state: bool,
    metadata_json: Option<&str>,
) -> Result<(), String> {
    let request = quorix_plugins::CreateSnapshotRequest {
        indices: indices
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::to_owned)
            .collect(),
        include_global_state,
        wait_for_completion: true,
        ignore_unavailable: true,
        metadata_json: metadata_json.map(str::to_owned),
        partial: false,
    };
    let backend = crate::snapshot_backend::EngineSnapshotBackend::for_job(Arc::clone(engine));
    let handle = tokio::runtime::Handle::try_current().map_err(|err| err.to_string())?;
    handle
        .block_on(
            engine
                .snapshot_engine()
                .create_snapshot(repository, name, &request, &backend),
        )
        .map(|_| ())
        .map_err(|err| err.to_string())
}

/// [`SmHost`] over the snapshot engine of the node.
pub(crate) struct LiveSmHost {
    engine: Arc<SingleNodeEngine>,
}

impl LiveSmHost {
    pub(crate) fn new(engine: Arc<SingleNodeEngine>) -> Self {
        Self { engine }
    }
}

impl SmHost for LiveSmHost {
    fn create_snapshot(
        &self,
        repository: &str,
        name: &str,
        indices: &str,
        include_global_state: bool,
        metadata_json: Option<&str>,
    ) -> Result<(), String> {
        crate::job_user::check_cluster(&self.engine, "cluster:admin/snapshot/create")?;
        create_snapshot(
            &self.engine,
            repository,
            name,
            indices,
            include_global_state,
            metadata_json,
        )
    }

    fn list_snapshots(&self, repository: &str) -> Result<Vec<SmSnapshotInfo>, String> {
        crate::job_user::check_cluster(&self.engine, "cluster:admin/snapshot/get")?;
        let handle = tokio::runtime::Handle::try_current().map_err(|err| err.to_string())?;
        let manifests = handle
            .block_on(
                self.engine
                    .snapshot_engine()
                    .get_snapshots(repository, "_all"),
            )
            .map_err(|err| err.to_string())?;
        Ok(manifests
            .into_iter()
            .map(|m| SmSnapshotInfo {
                name: m.snapshot,
                start_ms: m.start_time_in_millis,
                in_progress: m.state == SnapshotState::InProgress,
                sm_policy: m.metadata_json.as_deref().and_then(|raw| {
                    serde_json::from_str::<serde_json::Value>(raw)
                        .ok()
                        .and_then(|v| v.get("sm_policy")?.as_str().map(str::to_owned))
                }),
            })
            .collect())
    }

    fn delete_snapshots(&self, repository: &str, names: &[String]) -> Result<(), String> {
        crate::job_user::check_cluster(&self.engine, "cluster:admin/snapshot/delete")?;
        let handle = tokio::runtime::Handle::try_current().map_err(|err| err.to_string())?;
        for name in names {
            handle
                .block_on(
                    self.engine
                        .snapshot_engine()
                        .delete_snapshot(repository, name),
                )
                .map_err(|err| err.to_string())?;
        }
        Ok(())
    }

    fn zone_offset_ms(&self, zone: &str, epoch_ms: u64) -> Option<i64> {
        zone_offset_ms(zone, epoch_ms)
    }
}
