//! The key for the credentials of model connectors over a restart of a single node.

#![cfg(not(miri))]

use std::net::SocketAddr;

use quorix_cli::http_request;
use serde_json::{Value, json};

use crate::server_process;

async fn create_connector(addr: SocketAddr, name: &str) -> (u16, Value) {
    let body = json!({
        "name": name, "version": 1, "protocol": "http", "parameters": {},
        "credential": {"key": "test-value"},
        "actions": [{
            "action_type": "predict", "method": "POST", "url": "http://127.0.0.1:9/predict",
            "headers": {"Authorization": "Bearer ${credential.key}"}, "request_body": "{}"
        }]
    });
    let path = "/_plugins/_ml/connectors/_create";
    let reply = http_request(addr, "POST", path, &body.to_string())
        .await
        .expect("create a connector");
    (reply.status, reply.json().unwrap_or(Value::Null))
}

/// The key comes from the environment, so the node has no key file and must not miss one.
#[tokio::test]
async fn a_key_from_the_environment_works_after_a_restart() {
    let dir = std::env::temp_dir().join(format!("quorix-ml-key-restart-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let config = dir.join("quorix.yml");
    std::fs::write(
        &config,
        format!(
            "network.host: 127.0.0.1\ndiscovery.type: single-node\npath.data: {}\n\
             plugins.ml_commons.connector.private_ip_enabled: true\n\
             plugins.ml_commons.trusted_connector_endpoints_regex: ['^http://127.0.0.1:.*$']\n{}",
            dir.join("data").display(),
            quorix_cli::config::TEST_DISK_WATERMARKS_YML
        ),
    )
    .expect("write the config");
    let key = "07".repeat(32);
    let env = [("QUORIX_ML_MASTER_KEY", key.as_str())];

    for name in ["before", "after"] {
        let (mut server, port) = server_process::start_with_env(&config, &env);
        let (status, answer) =
            create_connector(SocketAddr::from(([127, 0, 0, 1], port)), name).await;
        server.kill().expect("stop the server");
        server.wait().expect("the server ends");
        assert_eq!(status, 200, "{name} the restart: {answer}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
