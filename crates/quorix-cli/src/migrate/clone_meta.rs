//! Idempotent metadata cloning from Blue (OpenSearch) to Green (Quorix)
//! (`quorix migrate clone-meta`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::deferred;
use super::http_client::{HttpClientConfig, MigrateHttpClient, MigrateHttpError, StatusCode};

/// System-managed index settings stripped during `clone-meta`.
const READ_ONLY_INDEX_SETTINGS: &[&str] = &[
    "uuid",
    "creation_date",
    "provided_name",
    "version",
    "history.uuid",
    "verified_before_close",
    "store.type",
    "resize.source",
];

const ISM_PAGE_SIZE: usize = 1000;

/// Parsed CLI flags for `quorix migrate clone-meta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloneMetaArgs {
    /// Source Blue OpenSearch URL (`--from <url>`).
    pub from: String,
    /// Target Green Quorix URL (`--to <url>`).
    pub to: String,
    /// Optional Basic Auth for Blue (`--from-user` or `--user`).
    pub from_user: Option<String>,
    /// Optional Basic Auth for Green (`--to-user` or `--user`).
    pub to_user: Option<String>,
    /// Optional PEM CA cert for Blue/Green (`--ca-cert`).
    pub ca_cert: Option<PathBuf>,
    /// Skip TLS verification (`--insecure`).
    pub insecure: bool,
    /// Report planned operations without mutating `--to` (`--dry-run`).
    pub dry_run: bool,
    /// Clone security RBAC roles / rolesmapping / internalusers (`--include-security`).
    pub include_security: bool,
    /// Clone ISM policies (`--include-ism`).
    pub include_ism: bool,
    /// Emit structured JSON output (`--json`).
    pub json: bool,
    /// Include OpenSearch Dashboards / Kibana saved-object indices (`--include-dashboards`).
    pub include_dashboards: bool,
    /// Optional explicit index allowlist (`--indices`); `None` selects all eligible indices.
    pub indices: Option<Vec<String>>,
}

/// Returns `true` for OpenSearch Dashboards / Kibana saved-object system indices.
#[must_use]
pub fn is_dashboard_index(name: &str) -> bool {
    name == ".opensearch-dashboards"
        || name.starts_with(".opensearch-dashboards")
        || name == ".kibana"
        || name.starts_with(".kibana")
}

fn should_clone_index(name: &str, args: &CloneMetaArgs) -> bool {
    if let Some(list) = &args.indices {
        return list.iter().any(|idx| idx == name);
    }
    if name.starts_with('.') {
        args.include_dashboards && is_dashboard_index(name)
    } else {
        true
    }
}

/// One planned or executed clone operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CloneOperation {
    /// Resource kind (`index_template`, `index`, `alias`, `ism_policy`, `security_role`, etc.).
    pub kind: String,
    /// Resource identifier.
    pub name: String,
    /// Action taken (`planned`, `created`, `updated`, `applied`, `skipped`, `failed`).
    pub action: String,
    /// Optional detail (never contains plaintext passwords or hashes).
    pub detail: String,
}

/// Summary report returned by [`run_clone_meta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CloneMetaReport {
    /// Source cluster URL.
    pub from: String,
    /// Target cluster URL.
    pub to: String,
    /// Whether `--dry-run` was active.
    pub dry_run: bool,
    /// Total operations recorded.
    pub total: usize,
    /// Count of failed operations.
    pub failed: usize,
    /// Ordered list of operations.
    pub operations: Vec<CloneOperation>,
}

impl CloneMetaReport {
    /// Returns exit code `0` if zero failures, `2` otherwise.
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        if self.failed > 0 { 2 } else { 0 }
    }
}

/// Clones cluster metadata from `--from` to `--to`.
pub async fn run_clone_meta(args: &CloneMetaArgs) -> Result<CloneMetaReport, MigrateHttpError> {
    let from_client = MigrateHttpClient::new(
        HttpClientConfig::new(&args.from)
            .with_basic_auth(args.from_user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    let to_client = MigrateHttpClient::new(
        HttpClientConfig::new(&args.to)
            .with_basic_auth(args.to_user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    run_clone_meta_with_clients(&from_client, &to_client, args).await
}

/// Clones cluster metadata using pre-built HTTP/HTTPS clients.
pub async fn run_clone_meta_with_clients(
    from: &MigrateHttpClient,
    to: &MigrateHttpClient,
    args: &CloneMetaArgs,
) -> Result<CloneMetaReport, MigrateHttpError> {
    clone_metadata(from, to, args, false).await
}

/// `documents_follow` creates each index without its pipelines and blocks, which the caller sets
/// once it has copied the documents.
pub(super) async fn clone_metadata(
    from: &MigrateHttpClient,
    to: &MigrateHttpClient,
    args: &CloneMetaArgs,
    documents_follow: bool,
) -> Result<CloneMetaReport, MigrateHttpError> {
    let mut ops = Vec::new();

    // 1. Composable `_index_template` definitions.
    let (tpl_status, tpl_json) = from.get_json("/_index_template").await?;
    if tpl_status.is_success()
        && let Some(arr) = tpl_json.get("index_templates").and_then(Value::as_array)
    {
        for entry in arr {
            let Some(name) = entry.get("name").and_then(Value::as_str) else {
                continue;
            };
            let Some(body) = entry.get("index_template") else {
                continue;
            };
            if args.dry_run {
                ops.push(CloneOperation {
                    kind: "index_template".to_owned(),
                    name: name.to_owned(),
                    action: "planned".to_owned(),
                    detail: format!("PUT /_index_template/{name}"),
                });
                continue;
            }
            let (st, resp) = to
                .put_json(&format!("/_index_template/{name}"), body)
                .await?;
            ops.push(CloneOperation {
                kind: "index_template".to_owned(),
                name: name.to_owned(),
                action: if st.is_success() { "applied" } else { "failed" }.to_owned(),
                detail: format!("HTTP {st}{}", err_suffix(st.is_success(), &resp)),
            });
        }
    }

    // 2. Index settings + mappings (stripping read-only system settings).
    let settings_path = if documents_follow {
        "/*/_settings?flat_settings=true"
    } else {
        "/*/_settings"
    };
    let (set_status, set_json) = from.get_json(settings_path).await?;
    let (map_status, map_json) = from.get_json("/*/_mapping").await?;
    let settings_map = if set_status.is_success() {
        set_json.as_object()
    } else {
        None
    };
    let mappings_map = if map_status.is_success() {
        map_json.as_object()
    } else {
        None
    };

    if let Some(smap) = settings_map {
        let mut indices: Vec<&String> = smap
            .keys()
            .filter(|k| should_clone_index(k, args))
            .collect();
        indices.sort();
        for idx in indices {
            let raw_settings = smap.get(idx).and_then(|v| v.get("settings"));
            let mut cleaned_settings = raw_settings.map(strip_readonly_settings);
            if documents_follow && let Some(Value::Object(settings)) = cleaned_settings.as_mut() {
                deferred::hold_back(settings);
            }
            let mappings = mappings_map
                .and_then(|m| m.get(idx))
                .and_then(|v| v.get("mappings"));

            let mut create_body = Map::new();
            if let Some(cs) = cleaned_settings {
                create_body.insert("settings".to_owned(), cs);
            }
            if let Some(mp) = mappings {
                create_body.insert("mappings".to_owned(), mp.clone());
            }
            let payload = Value::Object(create_body);

            if args.dry_run {
                ops.push(CloneOperation {
                    kind: "index".to_owned(),
                    name: idx.clone(),
                    action: "planned".to_owned(),
                    detail: format!("PUT /{idx} (settings + mappings, read-only keys stripped)"),
                });
                continue;
            }

            let exists = to.head_exists(&format!("/{idx}")).await.unwrap_or(false);
            if !exists {
                let (st, resp) = to.put_json(&format!("/{idx}"), &payload).await?;
                ops.push(CloneOperation {
                    kind: "index".to_owned(),
                    name: idx.clone(),
                    action: if st.is_success() { "created" } else { "failed" }.to_owned(),
                    detail: format!("HTTP {st}{}", err_suffix(st.is_success(), &resp)),
                });
            } else {
                // Idempotent update path: sync mapping if present.
                let (st, resp) = if let Some(mp) = mappings {
                    to.put_json(&format!("/{idx}/_mapping"), mp).await?
                } else {
                    (super::http_client::StatusCode(200), Value::Null)
                };
                ops.push(CloneOperation {
                    kind: "index".to_owned(),
                    name: idx.clone(),
                    action: if st.is_success() { "updated" } else { "failed" }.to_owned(),
                    detail: format!(
                        "index exists; mapping HTTP {st}{}",
                        err_suffix(st.is_success(), &resp)
                    ),
                });
            }
        }
    }

    // 3. Aliases (`POST /_aliases`).
    let (alias_status, alias_json) = from.get_json("/*/_alias").await?;
    if alias_status.is_success()
        && let Some(obj) = alias_json.as_object()
    {
        let mut actions = Vec::new();
        let mut indices: Vec<&String> =
            obj.keys().filter(|k| should_clone_index(k, args)).collect();
        indices.sort();
        for idx in indices {
            let Some(aliases) = obj
                .get(idx)
                .and_then(|v| v.get("aliases"))
                .and_then(Value::as_object)
            else {
                continue;
            };
            let mut alias_names: Vec<&String> = aliases.keys().collect();
            alias_names.sort();
            for alias_name in alias_names {
                let mut add_body = Map::new();
                add_body.insert("index".to_owned(), Value::String(idx.clone()));
                add_body.insert("alias".to_owned(), Value::String(alias_name.clone()));
                if let Some(cfg) = aliases.get(alias_name).and_then(Value::as_object) {
                    for (k, v) in cfg {
                        add_body.insert(k.clone(), v.clone());
                    }
                }
                actions.push(json!({ "add": Value::Object(add_body) }));
            }
        }

        if !actions.is_empty() {
            if args.dry_run {
                ops.push(CloneOperation {
                    kind: "alias".to_owned(),
                    name: format!("{} action(s)", actions.len()),
                    action: "planned".to_owned(),
                    detail: "POST /_aliases".to_owned(),
                });
            } else {
                let body = json!({ "actions": actions });
                let (st, resp) = to.post_json("/_aliases", &body).await?;
                ops.push(CloneOperation {
                    kind: "alias".to_owned(),
                    name: format!("{} action(s)", actions.len()),
                    action: if st.is_success() { "applied" } else { "failed" }.to_owned(),
                    detail: format!("HTTP {st}{}", err_suffix(st.is_success(), &resp)),
                });
            }
        }
    }

    // 4. ISM policies (`--include-ism`).
    if args.include_ism {
        let (ism_status, ism_json) = ism_policies(from).await?;
        if ism_status.is_success()
            && let Some(policies) = ism_json.get("policies").and_then(Value::as_array)
        {
            for entry in policies {
                let Some(id) = entry.get("_id").and_then(Value::as_str) else {
                    continue;
                };
                let Some(policy_body) = entry.get("policy") else {
                    continue;
                };
                let payload = json!({ "policy": policy_body });
                if args.dry_run {
                    ops.push(CloneOperation {
                        kind: "ism_policy".to_owned(),
                        name: id.to_owned(),
                        action: "planned".to_owned(),
                        detail: format!("PUT /_plugins/_ism/policies/{id}"),
                    });
                    continue;
                }
                let (st, resp) = to
                    .put_json(&format!("/_plugins/_ism/policies/{id}"), &payload)
                    .await?;
                ops.push(CloneOperation {
                    kind: "ism_policy".to_owned(),
                    name: id.to_owned(),
                    action: if st.is_success() { "applied" } else { "failed" }.to_owned(),
                    detail: format!("HTTP {st}{}", err_suffix(st.is_success(), &resp)),
                });
            }
        } else if ism_status.is_forbidden() || ism_status.is_not_found() {
            ops.push(CloneOperation {
                kind: "ism_policy".to_owned(),
                name: "*".to_owned(),
                action: "skipped".to_owned(),
                detail: format!("ISM API unavailable on source (HTTP {ism_status})"),
            });
        }
    }

    // 5. Security RBAC roles / rolesmapping / internalusers (`--include-security`).
    // Never logs plaintext passwords or password hashes.
    if args.include_security {
        clone_security_map(from, to, "roles", "security_role", args.dry_run, &mut ops).await?;
        clone_security_map(
            from,
            to,
            "rolesmapping",
            "security_rolesmapping",
            args.dry_run,
            &mut ops,
        )
        .await?;
        clone_security_map(
            from,
            to,
            "internalusers",
            "security_internaluser",
            args.dry_run,
            &mut ops,
        )
        .await?;
    }

    let failed = ops.iter().filter(|o| o.action == "failed").count();
    Ok(CloneMetaReport {
        from: from.base_url().to_owned(),
        to: to.base_url().to_owned(),
        dry_run: args.dry_run,
        total: ops.len(),
        failed,
        operations: ops,
    })
}

/// Every ISM policy of the cluster: the list gives 20 of them unless it is asked for page by page.
/// Returns the list as one answer, or the answer that was no list.
pub(super) async fn ism_policies(
    client: &MigrateHttpClient,
) -> Result<(StatusCode, Value), MigrateHttpError> {
    let mut all = Vec::new();
    loop {
        let path = format!(
            "/_plugins/_ism/policies?size={ISM_PAGE_SIZE}&from={}",
            all.len()
        );
        let (status, mut reply) = client.get_json(&path).await?;
        let page = match reply["policies"].take() {
            Value::Array(page) if status.is_success() => page,
            _ => return Ok((status, reply)),
        };
        let more = !page.is_empty();
        all.extend(page);
        let total = reply["total_policies"].as_u64().unwrap_or(0);
        if !more || all.len() as u64 >= total {
            return Ok((status, json!({ "policies": all })));
        }
    }
}

async fn clone_security_map(
    from: &MigrateHttpClient,
    to: &MigrateHttpClient,
    endpoint: &str,
    kind: &str,
    dry_run: bool,
    ops: &mut Vec<CloneOperation>,
) -> Result<(), MigrateHttpError> {
    let list_path = format!("/_plugins/_security/api/{endpoint}");
    let (status, json) = from.get_json(&list_path).await?;
    if status.is_forbidden() || status.is_not_found() {
        ops.push(CloneOperation {
            kind: kind.to_owned(),
            name: "*".to_owned(),
            action: "skipped".to_owned(),
            detail: format!("security API unavailable on source (HTTP {status})"),
        });
        return Ok(());
    }
    if !status.is_success() {
        ops.push(CloneOperation {
            kind: kind.to_owned(),
            name: "*".to_owned(),
            action: "failed".to_owned(),
            detail: format!("GET {list_path} returned HTTP {status}"),
        });
        return Ok(());
    }
    if let Some(obj) = json.as_object() {
        let mut names: Vec<&String> = obj.keys().collect();
        names.sort();
        for name in names {
            let Some(body) = obj.get(name) else {
                continue;
            };
            let target_path = format!("{list_path}/{name}");
            if dry_run {
                ops.push(CloneOperation {
                    kind: kind.to_owned(),
                    name: name.clone(),
                    action: "planned".to_owned(),
                    detail: format!("PUT {target_path} (credentials redacted)"),
                });
                continue;
            }
            let (st, resp) = to.put_json(&target_path, body).await?;
            ops.push(CloneOperation {
                kind: kind.to_owned(),
                name: name.clone(),
                action: if st.is_success() { "applied" } else { "failed" }.to_owned(),
                detail: format!(
                    "HTTP {st}{}",
                    if st.is_success() {
                        String::new()
                    } else {
                        err_suffix(false, &resp)
                    }
                ),
            });
        }
    }
    Ok(())
}

/// Strips read-only system-managed index settings recursively from `settings` or `settings.index`.
#[must_use]
pub fn strip_readonly_settings(settings: &Value) -> Value {
    let Some(root) = settings.as_object() else {
        return settings.clone();
    };
    let mut out = Map::new();
    for (k, v) in root {
        if k == "index"
            && let Some(idx_obj) = v.as_object()
        {
            out.insert("index".to_owned(), filter_setting_map(idx_obj));
        } else if !is_readonly_setting(k) {
            out.insert(k.clone(), v.clone());
        }
    }
    Value::Object(out)
}

fn filter_setting_map(map: &Map<String, Value>) -> Value {
    let mut cleaned = Map::new();
    for (k, v) in map {
        if is_readonly_setting(k) {
            continue;
        }
        if k == "history"
            && let Some(h) = v.as_object()
        {
            let mut nh = Map::new();
            for (hk, hv) in h {
                if hk != "uuid" {
                    nh.insert(hk.clone(), hv.clone());
                }
            }
            if !nh.is_empty() {
                cleaned.insert(k.clone(), Value::Object(nh));
            }
            continue;
        }
        cleaned.insert(k.clone(), v.clone());
    }
    Value::Object(cleaned)
}

fn is_readonly_setting(key: &str) -> bool {
    // A snapshot's metadata has flat keys, `index.uuid`.
    let key = key.strip_prefix("index.").unwrap_or(key);
    READ_ONLY_INDEX_SETTINGS.contains(&key)
        || READ_ONLY_INDEX_SETTINGS
            .iter()
            .any(|ro| key.starts_with(ro) && key.as_bytes().get(ro.len()) == Some(&b'.'))
}

fn err_suffix(ok: bool, resp: &Value) -> String {
    if ok {
        return String::new();
    }
    if let Some(reason) = resp.pointer("/error/reason").and_then(Value::as_str) {
        format!(": {reason}")
    } else if let Some(msg) = resp.get("message").and_then(Value::as_str) {
        format!(": {msg}")
    } else {
        String::new()
    }
}

/// Renders a concise human-readable report for [`CloneMetaReport`].
#[must_use]
pub fn format_clone_meta_report(report: &CloneMetaReport) -> String {
    let mode = if report.dry_run { "DRY-RUN" } else { "APPLY" };
    let mut out = format!(
        "Quorix Migrate clone-meta ({mode})\n\
         From: {} -> To: {}\n\
         Operations: {} total | {} failed\n\n",
        report.from, report.to, report.total, report.failed
    );
    out.push_str(&format!(
        "{:<22} {:<24} {:<10} {}\n",
        "KIND", "NAME", "ACTION", "DETAIL"
    ));
    out.push_str(&"-".repeat(88));
    out.push('\n');
    for op in &report.operations {
        out.push_str(&format!(
            "{:<22} {:<24} {:<10} {}\n",
            op.kind, op.name, op.action, op.detail
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_readonly_index_settings() {
        let raw = json!({
            "index": {
                "uuid": "abc-123",
                "creation_date": "1700000000000",
                "provided_name": "orders",
                "version": { "created": "136397827" },
                "history": { "uuid": "h-1" },
                "number_of_shards": "1",
                "refresh_interval": "5s"
            }
        });
        let cleaned = strip_readonly_settings(&raw);
        let idx = cleaned["index"].as_object().expect("index object");
        assert!(!idx.contains_key("uuid"));
        assert!(!idx.contains_key("creation_date"));
        assert!(!idx.contains_key("provided_name"));
        assert!(!idx.contains_key("version"));
        assert!(!idx.contains_key("history"));
        assert_eq!(idx["number_of_shards"], "1");
        assert_eq!(idx["refresh_interval"], "5s");
    }
}
