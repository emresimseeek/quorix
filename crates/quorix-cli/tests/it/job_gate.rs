//! Concurrency tests ensuring background jobs do not hold a plugin's writer gate across
//! webhooks, slow actions, or cluster failovers.

#![cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_cli::{QuorixNode, http_request};
use quorix_http::job_runner::run_jobs_once;
use serde_json::{Value, json};

use crate::cluster_support::{Ports, TempDir, addr, config, formed, seed_of, stop, wait_for};

const MINUTE: u64 = 60_000;
const OP_TIMEOUT: Duration = Duration::from_secs(5);

struct GatedWebhook {
    port: u16,
    entered_rx: mpsc::Receiver<()>,
    release_tx: mpsc::Sender<()>,
    hits: Arc<std::sync::atomic::AtomicUsize>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl GatedWebhook {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind webhook");
        let port = listener.local_addr().expect("local_addr").port();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);
        let thread = std::thread::spawn(move || {
            let mut first = true;
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut buf = [0u8; 4096];
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.read(&mut buf);
                if buf.is_empty() || buf[0] == 0 {
                    break;
                }
                hits_bg.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if first {
                    first = false;
                    let _ = entered_tx.send(());
                    let _ = release_rx
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(20));
                }
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                );
                let _ = stream.flush();
            }
        });
        Self {
            port,
            entered_rx,
            release_tx,
            hits,
            thread: Some(thread),
        }
    }

    fn wait_entered(&self) {
        self.entered_rx
            .recv_timeout(Duration::from_secs(15))
            .expect("webhook was entered");
    }

    fn release(&self) {
        let _ = self.release_tx.send(());
    }
}

impl Drop for GatedWebhook {
    fn drop(&mut self) {
        let _ = self.release_tx.send(());
        let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

async fn req_timeout(
    a: SocketAddr,
    method: &str,
    path: &str,
    body: &str,
) -> Result<quorix_cli::HttpReply, String> {
    tokio::time::timeout(OP_TIMEOUT, http_request(a, method, path, body))
        .await
        .map_err(|_| format!("{method} {path} timed out waiting for plugin gate"))?
        .map_err(|e| e.to_string())
}

async fn start_single_with_loopback_webhooks(label: &str) -> (TempDir, QuorixNode) {
    let dir = TempDir::new(label);
    let mut cfg = config("a", &dir, Vec::new(), Ports::default());
    cfg.initial_cluster_manager_nodes = vec!["a".to_owned()];
    cfg.outbound.notifications_allowed_private_hosts = vec!["127.0.0.1".to_owned()];
    let node = QuorixNode::start(cfg).await.expect("start single node");
    wait_for("single node ready", || async { formed(&node, 1) }).await;
    (dir, node)
}

async fn create_webhook_channel(a: SocketAddr, id: &str, port: u16) {
    let body = json!({
        "config_id": id,
        "config": {
            "name": id,
            "config_type": "webhook",
            "webhook": {"url": format!("http://127.0.0.1:{port}/hook"), "method": "POST"}
        }
    })
    .to_string();
    let r = http_request(a, "POST", "/_plugins/_notifications/configs", &body)
        .await
        .expect("create channel");
    assert!(r.status == 200 || r.status == 201, "{}", r.body);
}

fn monitor_json(name: &str, index: &str, dest_id: Option<&str>) -> Value {
    let actions = match dest_id {
        Some(id) => vec![json!({
            "name": "notify",
            "destination_id": id,
            "message_template": {"source": "alert"},
            "subject_template": {"source": "subject"}
        })],
        None => Vec::new(),
    };
    json!({
        "type": "monitor",
        "monitor_type": "query_level_monitor",
        "name": name,
        "enabled": true,
        "schedule": {"period": {"interval": 1, "unit": "MINUTES"}},
        "inputs": [{"search": {"indices": [index], "query": {"size": 0, "query": {"match_all": {}}}}}],
        "triggers": [{"query_level_trigger": {
            "name": "has-docs",
            "severity": "1",
            "condition": {"script": {"source": "ctx.results[0].hits.total.value > 0", "lang": "painless"}},
            "actions": actions
        }}]
    })
}

async fn seed_data_index(a: SocketAddr, index: &str) {
    let r = http_request(a, "PUT", &format!("/{index}"), "{}")
        .await
        .expect("create index");
    assert_eq!(r.status, 200, "{}", r.body);
    let r = http_request(
        a,
        "POST",
        &format!("/{index}/_doc/1?refresh=wait_for"),
        r#"{"n":1}"#,
    )
    .await
    .expect("index doc");
    assert!(r.status == 200 || r.status == 201, "{}", r.body);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn alerting_slow_webhook_does_not_block_other_monitor_or_put() {
    let (_dir, node) = start_single_with_loopback_webhooks("jg-alert-1").await;
    let a = addr(&node);
    let eng = Arc::clone(node.engine().expect("engine"));
    seed_data_index(a, "data0").await;

    let hook = GatedWebhook::start();
    create_webhook_channel(a, "wh-slow", hook.port).await;

    let c1 = http_request(
        a,
        "POST",
        "/_plugins/_alerting/monitors",
        &monitor_json("m-slow", "data0", Some("wh-slow")).to_string(),
    )
    .await
    .expect("create m1");
    assert!(c1.status == 200 || c1.status == 201, "{}", c1.body);
    let v1: Value = serde_json::from_str(&c1.body).expect("v1");
    let t1 = v1["monitor"]["enabled_time"].as_u64().expect("enabled1");

    let c2 = http_request(
        a,
        "POST",
        "/_plugins/_alerting/monitors",
        &monitor_json("m-fast", "data0", None).to_string(),
    )
    .await
    .expect("create m2");
    assert!(c2.status == 200 || c2.status == 201, "{}", c2.body);
    let v2: Value = serde_json::from_str(&c2.body).expect("v2");
    let m2_id = v2["_id"].as_str().expect("m2 id").to_owned();
    let t2 = v2["monitor"]["enabled_time"].as_u64().expect("enabled2");

    let c3 = http_request(
        a,
        "POST",
        "/_plugins/_alerting/monitors",
        &monitor_json("m-put", "data0", None).to_string(),
    )
    .await
    .expect("create m3");
    assert!(c3.status == 200 || c3.status == 201, "{}", c3.body);
    let v3: Value = serde_json::from_str(&c3.body).expect("v3");
    let m3_id = v3["_id"].as_str().expect("m3 id").to_owned();

    let run_ms = t1.max(t2) + MINUTE;
    let e_bg = Arc::clone(&eng);
    let bg = tokio::task::spawn_blocking(move || run_jobs_once(&e_bg, run_ms));

    hook.wait_entered();

    // While m-slow is blocked in its outbound webhook, PUT of m-put must answer promptly.
    let put_resp = req_timeout(
        a,
        "PUT",
        &format!("/_plugins/_alerting/monitors/{m3_id}"),
        &monitor_json("m-put-v2", "data0", None).to_string(),
    )
    .await
    .expect("PUT of third monitor must not block on slow webhook");
    assert_eq!(put_resp.status, 200, "{}", put_resp.body);

    // Meanwhile m-fast must already have created its ACTIVE alert (wait bounded as hang guard).
    wait_for(
        "m-fast alert created while m-slow webhook is blocked",
        || async {
            let Ok(resp) = req_timeout(a, "GET", "/_plugins/_alerting/monitors/alerts", "").await
            else {
                return false;
            };
            let Ok(val) = serde_json::from_str::<Value>(&resp.body) else {
                return false;
            };
            val["alerts"].as_array().is_some_and(|arr| {
                arr.iter()
                    .any(|al| al["monitor_id"].as_str() == Some(&m2_id) && al["state"] == "ACTIVE")
            })
        },
    )
    .await;

    hook.release();
    bg.await.expect("job round");
    stop(node).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn alerting_monitor_deleted_during_slow_webhook_stays_deleted_after_failover() {
    let dir = TempDir::new("jg-alert-del");
    let ports_a = Ports::default();
    let mut cfg_a = config("a", &dir, Vec::new(), ports_a);
    cfg_a.outbound.notifications_allowed_private_hosts = vec!["127.0.0.1".to_owned()];
    let a_node = QuorixNode::start(cfg_a).await.expect("start a");
    let seed = seed_of(&a_node);
    let mut cfg_b = config("b", &dir, vec![seed.clone()], Ports::default());
    cfg_b.outbound.notifications_allowed_private_hosts = vec!["127.0.0.1".to_owned()];
    let mut cfg_c = config("c", &dir, vec![seed], Ports::default());
    cfg_c.outbound.notifications_allowed_private_hosts = vec!["127.0.0.1".to_owned()];
    let b_node = QuorixNode::start(cfg_b).await.expect("start b");
    let c_node = QuorixNode::start(cfg_c).await.expect("start c");
    wait_for("3 nodes formed", || async {
        formed(&a_node, 3) && formed(&b_node, 3) && formed(&c_node, 3)
    })
    .await;
    let id_a = a_node.cluster_core().unwrap().node_id.clone();
    assert_eq!(
        a_node.cluster_core().unwrap().leader_id().as_ref(),
        Some(&id_a)
    );

    let a_addr = addr(&a_node);
    let r = http_request(
        a_addr,
        "PUT",
        "/data0",
        r#"{"settings":{"number_of_shards":1,"number_of_replicas":2}}"#,
    )
    .await
    .expect("create data0 with replicas");
    assert_eq!(r.status, 200, "{}", r.body);
    let r = http_request(
        a_addr,
        "POST",
        "/data0/_doc/1?refresh=wait_for",
        r#"{"n":1}"#,
    )
    .await
    .expect("index doc");
    assert!(r.status == 200 || r.status == 201, "{}", r.body);
    wait_for("data0 replicated to b and c", || async {
        let Ok(resp) = http_request(a_addr, "GET", "/_cluster/health/data0", "").await else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<Value>(&resp.body) else {
            return false;
        };
        resp.status == 200 && v["status"] == "green" && v["active_shards"].as_u64() == Some(3)
    })
    .await;
    let hook = GatedWebhook::start();
    create_webhook_channel(a_addr, "wh-del", hook.port).await;

    let created = http_request(
        a_addr,
        "POST",
        "/_plugins/_alerting/monitors",
        &monitor_json("m-del", "data0", Some("wh-del")).to_string(),
    )
    .await
    .expect("create m-del");
    assert!(
        created.status == 200 || created.status == 201,
        "{}",
        created.body
    );
    let cv: Value = serde_json::from_str(&created.body).expect("cv");
    let m_id = cv["_id"].as_str().expect("m_id").to_owned();
    let enabled = cv["monitor"]["enabled_time"].as_u64().expect("enabled");

    let e_bg = Arc::clone(a_node.engine().expect("engine a"));
    let bg = tokio::task::spawn_blocking(move || run_jobs_once(&e_bg, enabled + MINUTE));

    hook.wait_entered();

    let del = req_timeout(
        a_addr,
        "DELETE",
        &format!("/_plugins/_alerting/monitors/{m_id}"),
        "",
    )
    .await
    .expect("DELETE during slow webhook must not block on plugin gate");
    assert_eq!(del.status, 200, "{}", del.body);

    hook.release();
    bg.await.expect("job round");

    // Fail over the cluster manager from a to b/c.
    stop(a_node).await;
    wait_for("new manager elected", || async {
        b_node
            .cluster_core()
            .unwrap()
            .leader_id()
            .as_ref()
            .is_some_and(|l| l != &id_a)
    })
    .await;

    for n in [&b_node, &c_node] {
        let na = addr(n);
        let get_m = http_request(
            na,
            "GET",
            &format!("/_plugins/_alerting/monitors/{m_id}"),
            "",
        )
        .await
        .expect("get monitor");
        assert_eq!(
            get_m.status, 404,
            "deleted monitor must stay deleted: {}",
            get_m.body
        );
        let alerts = http_request(na, "GET", "/_plugins/_alerting/monitors/alerts", "")
            .await
            .expect("get alerts");
        assert_eq!(alerts.status, 200);
        let av: Value = serde_json::from_str(&alerts.body).expect("av");
        let active_for_m = av["alerts"].as_array().is_some_and(|arr| {
            arr.iter()
                .any(|al| al["monitor_id"].as_str() == Some(&m_id) && al["state"] == "ACTIVE")
        });
        assert!(!active_for_m, "deleted monitor must have no ACTIVE alert");
    }

    stop(b_node).await;
    stop(c_node).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn alerting_execute_with_slow_webhook_does_not_block_put() {
    let (_dir, node) = start_single_with_loopback_webhooks("jg-alert-exec").await;
    let a = addr(&node);
    seed_data_index(a, "data0").await;

    let hook = GatedWebhook::start();
    create_webhook_channel(a, "wh-exec", hook.port).await;

    let created = http_request(
        a,
        "POST",
        "/_plugins/_alerting/monitors",
        &monitor_json("m-exec", "data0", Some("wh-exec")).to_string(),
    )
    .await
    .expect("create m-exec");
    assert!(
        created.status == 200 || created.status == 201,
        "{}",
        created.body
    );
    let m_id = serde_json::from_str::<Value>(&created.body).expect("cv")["_id"]
        .as_str()
        .expect("m_id")
        .to_owned();

    let exec_task = tokio::spawn(async move {
        http_request(
            a,
            "POST",
            &format!("/_plugins/_alerting/monitors/{m_id}/_execute"),
            "",
        )
        .await
    });

    hook.wait_entered();

    let put_other = req_timeout(
        a,
        "POST",
        "/_plugins/_alerting/monitors",
        &monitor_json("m-other", "data0", None).to_string(),
    )
    .await
    .expect("PUT/POST during slow _execute must not block on plugin gate");
    assert!(
        put_other.status == 200 || put_other.status == 201,
        "{}",
        put_other.body
    );

    hook.release();
    let exec_resp = exec_task.await.expect("join exec").expect("exec reply");
    assert_eq!(exec_resp.status, 200, "{}", exec_resp.body);
    stop(node).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn alerting_leadership_failover_while_webhook_held_open() {
    let dir = TempDir::new("jg-alert-failover-open");
    let mut cfg_a = config("a", &dir, Vec::new(), Ports::default());
    cfg_a.outbound.notifications_allowed_private_hosts = vec!["127.0.0.1".to_owned()];
    let a_node = QuorixNode::start(cfg_a).await.expect("start a");
    let seed = seed_of(&a_node);
    let mut cfg_b = config("b", &dir, vec![seed.clone()], Ports::default());
    cfg_b.outbound.notifications_allowed_private_hosts = vec!["127.0.0.1".to_owned()];
    let mut cfg_c = config("c", &dir, vec![seed], Ports::default());
    cfg_c.outbound.notifications_allowed_private_hosts = vec!["127.0.0.1".to_owned()];
    let b_node = QuorixNode::start(cfg_b).await.expect("start b");
    let c_node = QuorixNode::start(cfg_c).await.expect("start c");
    wait_for("3 nodes formed", || async {
        formed(&a_node, 3) && formed(&b_node, 3) && formed(&c_node, 3)
    })
    .await;
    let id_a = a_node.cluster_core().unwrap().node_id.clone();
    assert_eq!(
        a_node.cluster_core().unwrap().leader_id().as_ref(),
        Some(&id_a)
    );

    let a_addr = addr(&a_node);
    let r = http_request(
        a_addr,
        "PUT",
        "/data0",
        r#"{"settings":{"number_of_shards":1,"number_of_replicas":2}}"#,
    )
    .await
    .expect("create data0 with replicas");
    assert_eq!(r.status, 200, "{}", r.body);
    let r = http_request(
        a_addr,
        "POST",
        "/data0/_doc/1?refresh=wait_for",
        r#"{"n":1}"#,
    )
    .await
    .expect("index doc");
    assert!(r.status == 200 || r.status == 201, "{}", r.body);
    wait_for("data0 replicated to b and c", || async {
        let Ok(resp) = http_request(a_addr, "GET", "/_cluster/health/data0", "").await else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<Value>(&resp.body) else {
            return false;
        };
        resp.status == 200 && v["status"] == "green" && v["active_shards"].as_u64() == Some(3)
    })
    .await;
    let hook = GatedWebhook::start();
    create_webhook_channel(a_addr, "wh-fo", hook.port).await;

    let created = http_request(
        a_addr,
        "POST",
        "/_plugins/_alerting/monitors",
        &monitor_json("m-fo", "data0", Some("wh-fo")).to_string(),
    )
    .await
    .expect("create m-fo");
    assert!(
        created.status == 200 || created.status == 201,
        "{}",
        created.body
    );
    let cv: Value = serde_json::from_str(&created.body).expect("cv");
    let m_id = cv["_id"].as_str().expect("m_id").to_owned();
    let enabled = cv["monitor"]["enabled_time"].as_u64().expect("enabled");

    let e_bg = Arc::clone(a_node.engine().expect("engine a"));
    let bg = tokio::task::spawn_blocking(move || run_jobs_once(&e_bg, enabled + MINUTE));

    hook.wait_entered();

    // Leadership moves from a to b/c WHILE the webhook is still held open.
    let stop_a = tokio::spawn(async move { stop(a_node).await });
    wait_for("new manager elected while webhook open", || async {
        b_node
            .cluster_core()
            .unwrap()
            .leader_id()
            .as_ref()
            .is_some_and(|l| l != &id_a)
    })
    .await;

    hook.release();
    bg.await.expect("old leader job finished");
    stop_a.await.expect("stop a");

    // Because leadership moved before final commit, the new manager must not have lost the slot:
    // running jobs on the new leader must still fire and persist an ACTIVE alert for m-fo.
    let leader_node = if b_node.cluster_core().unwrap().leader_id()
        == Some(b_node.cluster_core().unwrap().node_id.clone())
    {
        &b_node
    } else {
        &c_node
    };
    let na = addr(leader_node);
    wait_for("new leader sees monitor and data0", || async {
        let has_m = req_timeout(
            na,
            "GET",
            &format!("/_plugins/_alerting/monitors/{m_id}"),
            "",
        )
        .await
        .is_ok_and(|r| r.status == 200);
        let has_d = req_timeout(na, "GET", "/data0/_search", "")
            .await
            .is_ok_and(|r| r.status == 200 && r.body.contains(r#""value":1"#));
        has_m && has_d
    })
    .await;
    let e_new = Arc::clone(leader_node.engine().expect("new leader engine"));
    tokio::task::spawn_blocking(move || run_jobs_once(&e_new, enabled + MINUTE))
        .await
        .expect("new leader run");
    wait_for("new leader persists active alert", || async {
        let Ok(resp) = req_timeout(na, "GET", "/_plugins/_alerting/monitors/alerts", "").await
        else {
            return false;
        };
        let Ok(av) = serde_json::from_str::<Value>(&resp.body) else {
            return false;
        };
        av["alerts"].as_array().is_some_and(|arr| {
            arr.iter()
                .any(|al| al["monitor_id"].as_str() == Some(&m_id) && al["state"] == "ACTIVE")
        })
    })
    .await;
    assert!(
        hook.hits.load(std::sync::atomic::Ordering::SeqCst) >= 2,
        "failover while webhook was open must repeat delivery on new leader, never lose it"
    );

    stop(b_node).await;
    stop(c_node).await;
}
