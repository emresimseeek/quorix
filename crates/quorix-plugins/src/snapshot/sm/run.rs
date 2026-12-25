//! Execution of snapshot management policies: creation and deletion fire on their schedules,
//! failures are retried and recorded, and `_explain` reports the state of both workflows.

use super::{ManagedSmRecord, SmEngine, SmPolicy, SmSchedule};

const RETRY_PAUSE_MS: u64 = 60_000;
const MAX_RETRIES: u32 = 3;
const HISTORY_LIMIT: usize = 10_000;

/// One snapshot as the host lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmSnapshotInfo {
    /// Snapshot name.
    pub name: String,
    /// Start time in Unix epoch milliseconds.
    pub start_ms: u64,
    /// Whether the snapshot is still being taken.
    pub in_progress: bool,
}

/// What the snapshot runner needs from the node.
pub trait SmHost {
    /// Takes a snapshot and returns when it is complete.
    ///
    /// # Errors
    ///
    /// Returns the reason when the snapshot cannot be taken.
    fn create_snapshot(
        &self,
        repository: &str,
        name: &str,
        indices: &str,
        include_global_state: bool,
    ) -> Result<(), String>;

    /// Lists the snapshots of a repository.
    ///
    /// # Errors
    ///
    /// Returns the reason when the repository cannot be read.
    fn list_snapshots(&self, repository: &str) -> Result<Vec<SmSnapshotInfo>, String>;

    /// Deletes snapshots.
    ///
    /// # Errors
    ///
    /// Returns the reason when a snapshot cannot be deleted.
    fn delete_snapshots(&self, repository: &str, names: &[String]) -> Result<(), String>;

    /// Offset of `zone` from UTC in milliseconds at `epoch_ms`.
    fn zone_offset_ms(&self, zone: &str, epoch_ms: u64) -> Option<i64>;
}

/// Outcome of one runner round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SmRunReport {
    /// Workflows that fired.
    pub fired: usize,
    /// Whether durable state changed.
    pub changed: bool,
}

#[derive(Debug, Clone)]
struct Exec {
    status: String,
    start_ms: u64,
    end_ms: Option<u64>,
    message: String,
    cause: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct Flow {
    trigger_ms: Option<u64>,
    retries: u32,
    retry_at_ms: u64,
    latest: Option<Exec>,
}

impl Flow {
    fn to_json(&self) -> serde_json::Value {
        let latest = self.latest.as_ref().map(|e| {
            serde_json::json!({"status": e.status, "start_ms": e.start_ms, "end_ms": e.end_ms,
                "message": e.message, "cause": e.cause})
        });
        serde_json::json!({"trigger_ms": self.trigger_ms, "retries": self.retries,
            "retry_at_ms": self.retry_at_ms, "latest": latest})
    }

    fn from_json(v: &serde_json::Value) -> Self {
        Self {
            trigger_ms: v.get("trigger_ms").and_then(serde_json::Value::as_u64),
            retries: v
                .get("retries")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as u32,
            retry_at_ms: v
                .get("retry_at_ms")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            latest: v.get("latest").filter(|l| l.is_object()).map(|l| Exec {
                status: l["status"].as_str().unwrap_or_default().to_owned(),
                start_ms: l["start_ms"].as_u64().unwrap_or(0),
                end_ms: l["end_ms"].as_u64(),
                message: l["message"].as_str().unwrap_or_default().to_owned(),
                cause: l["cause"].as_str().map(str::to_owned),
            }),
        }
    }

    fn explain(&self, start_state: &str, enabled: bool) -> serde_json::Value {
        let mut o = serde_json::Map::new();
        o.insert(
            "current_state".to_owned(),
            serde_json::Value::from(if enabled { start_state } else { "STOPPED" }),
        );
        if let Some(t) = self.trigger_ms {
            o.insert("trigger".to_owned(), serde_json::json!({ "time": t }));
        }
        if self.retries > 0 {
            o.insert(
                "retry".to_owned(),
                serde_json::json!({ "count": MAX_RETRIES.saturating_sub(self.retries) }),
            );
        }
        if let Some(e) = &self.latest {
            let mut info = serde_json::Map::new();
            info.insert(
                "message".to_owned(),
                serde_json::Value::from(e.message.clone()),
            );
            if let Some(c) = &e.cause {
                info.insert("cause".to_owned(), serde_json::Value::from(c.clone()));
            }
            let mut latest = serde_json::Map::new();
            latest.insert(
                "status".to_owned(),
                serde_json::Value::from(e.status.clone()),
            );
            latest.insert("start_time".to_owned(), serde_json::Value::from(e.start_ms));
            if let Some(end) = e.end_ms {
                latest.insert("end_time".to_owned(), serde_json::Value::from(end));
            }
            latest.insert("info".to_owned(), serde_json::Value::Object(info));
            o.insert(
                "latest_execution".to_owned(),
                serde_json::Value::Object(latest),
            );
        }
        serde_json::Value::Object(o)
    }
}

/// Runtime metadata of one policy.
#[derive(Debug, Clone, Default)]
pub(super) struct SmRuntime {
    creation: Flow,
    deletion: Flow,
    counter: u64,
}

impl SmRuntime {
    pub(super) fn to_json(&self) -> serde_json::Value {
        serde_json::json!({"creation": self.creation.to_json(),
            "deletion": self.deletion.to_json(), "counter": self.counter})
    }

    pub(super) fn from_json(v: &serde_json::Value) -> Self {
        Self {
            creation: v.get("creation").map(Flow::from_json).unwrap_or_default(),
            deletion: v.get("deletion").map(Flow::from_json).unwrap_or_default(),
            counter: v
                .get("counter")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
        }
    }
}

const fn days_to_civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Formats `local_ms` (already shifted into the wanted time zone) with a Java date pattern.
#[must_use]
pub fn format_java_date(pattern: &str, local_ms: i64) -> String {
    let ms = local_ms.max(0) as u64;
    let secs = ms / 1000;
    let days = (secs / 86_400) as i64;
    let (year, month, day) = days_to_civil(days);
    let hour = (secs / 3600) % 24;
    let minute = (secs / 60) % 60;
    let second = secs % 60;
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\'' {
            i += 1;
            if chars.get(i) == Some(&'\'') {
                out.push('\'');
                i += 1;
                continue;
            }
            while i < chars.len() && chars[i] != '\'' {
                out.push(chars[i]);
                i += 1;
            }
            i += 1;
            continue;
        }
        let mut run = 1;
        while chars.get(i + run) == Some(&c) {
            run += 1;
        }
        let number = |value: u64, width: usize| format!("{value:0width$}");
        match c {
            'y' | 'u' => {
                if run == 2 {
                    out.push_str(&number(year.unsigned_abs() % 100, 2));
                } else {
                    out.push_str(&number(year.unsigned_abs(), run));
                }
            }
            'M' => out.push_str(&number(u64::from(month), run)),
            'd' => out.push_str(&number(u64::from(day), run)),
            'H' => out.push_str(&number(hour, run)),
            'm' => out.push_str(&number(minute, run)),
            's' => out.push_str(&number(second, run)),
            'S' => out.push_str(&number(ms % 1000, run.min(3))),
            _ => out.extend(std::iter::repeat_n(c, run)),
        }
        i += run;
    }
    out
}

fn fnv(text: &str, salt: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ salt;
    for byte in text.bytes() {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn random_suffix(name: &str, now: u64, counter: u64) -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let mut h = fnv(name, now ^ counter.rotate_left(17));
    let mut out = String::with_capacity(8);
    for _ in 0..8 {
        out.push(ALPHABET[(h % ALPHABET.len() as u64) as usize] as char);
        h = h.rotate_left(7).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (h >> 31);
    }
    out
}

fn creation_schedule(policy: &SmPolicy) -> SmSchedule {
    policy.extra.creation.clone().unwrap_or(SmSchedule {
        cron: None,
        interval_ms: Some(policy.interval_ms),
        start_ms: policy.last_updated_time_ms,
    })
}

fn deletion_schedule(policy: &SmPolicy) -> SmSchedule {
    policy
        .extra
        .deletion
        .clone()
        .unwrap_or_else(|| creation_schedule(policy))
}

fn offset_of<'a>(host: &'a dyn SmHost, schedule: &'a SmSchedule) -> impl Fn(u64) -> i64 + 'a {
    move |at| {
        schedule
            .cron
            .as_ref()
            .and_then(|(_, zone)| host.zone_offset_ms(zone, at))
            .unwrap_or(0)
    }
}

impl SmEngine {
    /// Whether any policy is enabled; an idle node skips the runner.
    #[must_use]
    pub fn has_active_policies(&self) -> bool {
        self.policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .any(|r| r.policy.enabled)
    }

    /// Fires the workflows that are due at `now_ms`.
    pub fn run_due(&self, now_ms: u64, host: &dyn SmHost) -> SmRunReport {
        let names: Vec<String> = self
            .policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|(_, r)| r.policy.enabled)
            .map(|(n, _)| n.clone())
            .collect();
        let mut report = SmRunReport::default();
        for name in names {
            self.run_policy(&name, now_ms, host, &mut report);
        }
        report
    }

    fn run_policy(&self, name: &str, now: u64, host: &dyn SmHost, report: &mut SmRunReport) {
        let (policy, mut rt, mut history) = {
            let guard = self
                .policies
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(rec) = guard.get(name) else {
                return;
            };
            (rec.policy.clone(), rec.rt.clone(), rec.history.clone())
        };
        // Both workflows run with the rights of the user of the policy.
        let _acting = crate::job_user::act_as(policy.extra.user.as_ref());
        let before = (
            rt.creation.trigger_ms,
            rt.creation.retries,
            rt.deletion.trigger_ms,
        );
        let mut created = 0usize;
        let mut deleted = 0usize;

        // Creation.
        let cs = creation_schedule(&policy);
        let coffset = offset_of(host, &cs);
        match rt.creation.trigger_ms {
            None => rt.creation.trigger_ms = cs.next_after(now, &coffset),
            Some(trigger) if now >= trigger && now >= rt.creation.retry_at_ms => {
                report.fired += 1;
                rt.counter = rt.counter.wrapping_add(1);
                let snapshot = self.snapshot_name(&policy, now, rt.counter, host);
                let indices = policy.extra.indices_raw.clone();
                match host.create_snapshot(
                    &policy.repository,
                    &snapshot,
                    &indices,
                    policy.extra.include_global_state.unwrap_or(true),
                ) {
                    Ok(()) => {
                        created += 1;
                        history.push((snapshot.clone(), now));
                        if history.len() > HISTORY_LIMIT {
                            history.remove(0);
                        }
                        rt.creation.latest = Some(Exec {
                            status: "SUCCESS".to_owned(),
                            start_ms: trigger,
                            end_ms: Some(now),
                            message: format!("Snapshot {snapshot} has been created."),
                            cause: None,
                        });
                        rt.creation.retries = 0;
                        rt.creation.trigger_ms = cs.next_after(now.max(trigger), &coffset);
                    }
                    Err(reason) => {
                        rt.creation.retries += 1;
                        let exhausted = rt.creation.retries > MAX_RETRIES;
                        rt.creation.latest = Some(Exec {
                            status: if exhausted { "FAILED" } else { "RETRYING" }.to_owned(),
                            start_ms: trigger,
                            end_ms: exhausted.then_some(now),
                            message: format!(
                                "Caught exception while creating snapshot {snapshot}."
                            ),
                            cause: Some(reason),
                        });
                        if exhausted {
                            rt.creation.retries = 0;
                            rt.creation.trigger_ms = cs.next_after(now.max(trigger), &coffset);
                        } else {
                            rt.creation.retry_at_ms = now + RETRY_PAUSE_MS;
                        }
                    }
                }
            }
            Some(_) => {}
        }

        // Deletion.
        if policy.extra.has_deletion {
            let ds = deletion_schedule(&policy);
            let doffset = offset_of(host, &ds);
            match rt.deletion.trigger_ms {
                None => rt.deletion.trigger_ms = ds.next_after(now, &doffset),
                Some(trigger) if now >= trigger && now >= rt.deletion.retry_at_ms => {
                    report.fired += 1;
                    match self.delete_expired(&policy, now, host) {
                        Ok(victims) => {
                            deleted += victims.len();
                            history.retain(|(n, _)| !victims.contains(n));
                            rt.deletion.latest = Some(Exec {
                                status: "SUCCESS".to_owned(),
                                start_ms: trigger,
                                end_ms: Some(now),
                                message: if victims.is_empty() {
                                    "No snapshots to delete.".to_owned()
                                } else {
                                    format!("Snapshots {victims:?} have been deleted.")
                                },
                                cause: None,
                            });
                            rt.deletion.retries = 0;
                            rt.deletion.trigger_ms = ds.next_after(now.max(trigger), &doffset);
                        }
                        Err(reason) => {
                            rt.deletion.retries += 1;
                            let exhausted = rt.deletion.retries > MAX_RETRIES;
                            rt.deletion.latest = Some(Exec {
                                status: if exhausted { "FAILED" } else { "RETRYING" }.to_owned(),
                                start_ms: trigger,
                                end_ms: exhausted.then_some(now),
                                message: "Caught exception while deleting snapshots.".to_owned(),
                                cause: Some(reason),
                            });
                            if exhausted {
                                rt.deletion.retries = 0;
                                rt.deletion.trigger_ms = ds.next_after(now.max(trigger), &doffset);
                            } else {
                                rt.deletion.retry_at_ms = now + RETRY_PAUSE_MS;
                            }
                        }
                    }
                }
                Some(_) => {}
            }
        }

        let mut guard = self
            .policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(rec) = guard.get_mut(name)
            && rec.policy.seq_no == policy.seq_no
            && rec.policy.enabled
        {
            let changed = created > 0
                || deleted > 0
                || before
                    != (
                        rt.creation.trigger_ms,
                        rt.creation.retries,
                        rt.deletion.trigger_ms,
                    );
            rec.history = history;
            rec.deleted_count += deleted;
            if created > 0 {
                rec.last_creation_status = "CREATED".to_owned();
            }
            if deleted > 0 {
                rec.last_deletion_status = "DELETED".to_owned();
            }
            rec.rt = rt;
            report.changed |= changed;
        }
    }

    fn snapshot_name(
        &self,
        policy: &SmPolicy,
        now: u64,
        counter: u64,
        host: &dyn SmHost,
    ) -> String {
        let pattern = policy
            .extra
            .date_format
            .as_deref()
            .unwrap_or("yyyy-MM-dd'T'HH:mm:ss");
        let offset = policy
            .extra
            .date_format_timezone
            .as_deref()
            .and_then(|zone| host.zone_offset_ms(zone, now))
            .unwrap_or(0);
        let date = format_java_date(pattern, now as i64 + offset).to_lowercase();
        format!(
            "{}-{date}-{}",
            policy.name,
            random_suffix(&policy.name, now, counter)
        )
    }

    fn delete_expired(
        &self,
        policy: &SmPolicy,
        now: u64,
        host: &dyn SmHost,
    ) -> Result<Vec<String>, String> {
        let prefix = format!("{}-", policy.name);
        let mut snapshots: Vec<SmSnapshotInfo> = host
            .list_snapshots(&policy.repository)?
            .into_iter()
            .filter(|s| !s.in_progress && s.name.starts_with(&prefix))
            .collect();
        snapshots.sort_by(|a, b| a.start_ms.cmp(&b.start_ms).then(a.name.cmp(&b.name)));
        let min_count = policy.deletion.min_count.unwrap_or(1);
        let mut threshold = 0usize;
        if let Some(max_age) = policy.deletion.max_age_ms {
            let limit = now.saturating_sub(max_age);
            threshold = snapshots
                .iter()
                .rposition(|s| s.start_ms < limit)
                .map_or(0, |i| i + 1);
            if snapshots.len() - threshold < min_count {
                threshold = snapshots.len().saturating_sub(min_count);
            }
        }
        if let Some(max_count) = policy.deletion.max_count
            && snapshots.len() - threshold > max_count
        {
            threshold = snapshots.len() - max_count;
        }
        let victims: Vec<String> = snapshots[..threshold]
            .iter()
            .map(|s| s.name.clone())
            .collect();
        if !victims.is_empty() {
            host.delete_snapshots(&policy.repository, &victims)?;
        }
        Ok(victims)
    }

    /// `_explain` of the named policies in the format of OpenSearch.
    ///
    /// # Errors
    ///
    /// Returns [`super::SmError::NotFound`] when a policy does not exist.
    pub fn explain_json(&self, names: &str) -> Result<String, super::SmError> {
        let guard = self
            .policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut policies = Vec::new();
        for name in names.split(',').map(str::trim).filter(|n| !n.is_empty()) {
            let Some(rec): Option<&ManagedSmRecord> = guard.get(name) else {
                continue;
            };
            let mut entry = serde_json::Map::new();
            entry.insert("name".to_owned(), serde_json::Value::from(name));
            entry.insert(
                "enabled".to_owned(),
                serde_json::Value::from(rec.policy.enabled),
            );
            if rec.policy.enabled
                || rec.rt.creation.latest.is_some()
                || rec.rt.deletion.latest.is_some()
            {
                entry.insert(
                    "creation".to_owned(),
                    rec.rt
                        .creation
                        .explain("CREATION_START", rec.policy.enabled),
                );
                if rec.policy.extra.has_deletion {
                    entry.insert(
                        "deletion".to_owned(),
                        rec.rt
                            .deletion
                            .explain("DELETION_START", rec.policy.enabled),
                    );
                }
                entry.insert(
                    "policy_seq_no".to_owned(),
                    serde_json::Value::from(rec.policy.seq_no),
                );
                entry.insert(
                    "policy_primary_term".to_owned(),
                    serde_json::Value::from(rec.policy.primary_term),
                );
            }
            policies.push(serde_json::Value::Object(entry));
        }
        Ok(serde_json::json!({ "policies": policies }).to_string())
    }

    /// Serializes policies and their progress for durable storage.
    #[must_use]
    pub fn export_state(&self) -> String {
        let guard = self
            .policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut items: Vec<serde_json::Value> = guard
            .values()
            .map(|rec| {
                let body = serde_json::from_str::<serde_json::Value>(&rec.policy.to_json())
                    .ok()
                    .and_then(|v| v.get("sm_policy").cloned())
                    .unwrap_or_default();
                serde_json::json!({
                    "user": rec.policy.extra.user.as_ref().map(crate::job_user::JobUser::to_value),
                    "name": rec.policy.name,
                    "seq_no": rec.policy.seq_no,
                    "primary_term": rec.policy.primary_term,
                    "last_updated": rec.policy.last_updated_time_ms,
                    "enabled_time": rec.policy.extra.enabled_time_ms,
                    "prefix": rec.policy.snapshot_prefix,
                    "body": body.to_string(),
                    "rt": rec.rt.to_json(),
                    "history": rec.history,
                    "deleted_count": rec.deleted_count,
                })
            })
            .collect();
        for (raw_item, _) in self
            .unreadable_policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
        {
            items.push(raw_item.clone());
        }
        serde_json::json!({ "policies": items }).to_string()
    }

    /// Replaces all policies with state produced by [`Self::export_state`].
    ///
    /// # Errors
    ///
    /// Returns a message when the state envelope itself cannot be read; nothing changes then.
    /// Individual unreadable policies are kept raw and logged as warnings.
    pub fn import_state(&self, raw: &str) -> Result<(), String> {
        let root: serde_json::Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        let mut restored = std::collections::BTreeMap::new();
        let mut unreadable = std::collections::BTreeMap::new();
        for item in root
            .get("policies")
            .and_then(serde_json::Value::as_array)
            .ok_or("missing [policies]")?
        {
            let name = item["name"].as_str().ok_or("policy without name")?;
            let body = item["body"].as_str().ok_or("policy without body")?;
            let mut policy = match SmPolicy::from_json(
                name,
                body.as_bytes(),
                item["last_updated"].as_u64().unwrap_or(0),
            ) {
                Ok(p) => p,
                Err(err) => {
                    eprintln!(
                        "quorix: warning: SM policy [{name}] cannot be read by this version and was kept raw: {err}"
                    );
                    unreadable.insert(name.to_owned(), (item.clone(), err));
                    continue;
                }
            };
            policy.seq_no = item["seq_no"].as_u64().unwrap_or(0);
            policy.primary_term = item["primary_term"].as_u64().unwrap_or(1);
            policy.last_updated_time_ms = item["last_updated"].as_u64().unwrap_or(0);
            policy.extra.enabled_time_ms = item["enabled_time"].as_u64().unwrap_or(0);
            policy.extra.user = crate::job_user::JobUser::from_value(&item["user"]);
            if let Some(prefix) = item["prefix"].as_str() {
                prefix.clone_into(&mut policy.snapshot_prefix);
            }
            let status = if policy.enabled { "IDLE" } else { "STOPPED" };
            let history = item["history"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|h| Some((h[0].as_str()?.to_owned(), h[1].as_u64()?)))
                        .collect()
                })
                .unwrap_or_default();
            restored.insert(
                policy.name.clone(),
                ManagedSmRecord {
                    policy,
                    history,
                    deleted_count: item["deleted_count"].as_u64().unwrap_or(0) as usize,
                    fence_rejections: 0,
                    last_creation_status: status.to_owned(),
                    last_deletion_status: status.to_owned(),
                    rt: item.get("rt").map(SmRuntime::from_json).unwrap_or_default(),
                },
            );
        }
        *self
            .policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = restored;
        *self
            .unreadable_policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = unreadable;
        Ok(())
    }
}
