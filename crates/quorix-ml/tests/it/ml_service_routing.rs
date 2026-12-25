use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{Principal, SecurityContext, Tenant};
use quorix_ml::{
    ActionType, AeadAlgorithm, AgentToolSpec, AgentType, Connector, ConnectorAction,
    ConnectorConfig, ConnectorCredentials, ConnectorProtocol, HttpMethod, InProcessMlTransport,
    LoadBalanceStrategy, MlNodeInfo, MlService, MockKmsProvider, ModelGroupAccessMode, ModelState,
    RateLimiterConfig, SecretRoleScope,
};
use serde_json::json;

fn user_ctx(name: &str, roles: &[&str], backend_roles: &[&str]) -> SecurityContext {
    SecurityContext::new(
        Principal::new(name)
            .with_roles(roles.iter().map(|s| (*s).to_owned()).collect())
            .with_backend_roles(backend_roles.iter().map(|s| (*s).to_owned()).collect()),
        Tenant::Global,
        1,
    )
}

#[test]
fn model_group_rbac_enforces_public_private_and_restricted_modes() {
    let svc = MlService::new("coord-1");
    let admin = user_ctx("admin", &["all_access"], &[]);
    let alice = user_ctx("alice", &["ml_admin"], &["team-ml"]);
    let bob = user_ctx("bob", &["ml_read_access"], &["team-ml"]);
    let eve = user_ctx("eve", &["ml_read_access"], &["team-other"]);

    let pub_g = svc
        .register_model_group(
            &alice,
            "pub-group",
            "open",
            ModelGroupAccessMode::Public,
            vec![],
        )
        .expect("public group");
    let priv_g = svc
        .register_model_group(
            &alice,
            "priv-group",
            "alice only",
            ModelGroupAccessMode::Private,
            vec![],
        )
        .expect("private group");
    let rest_g = svc
        .register_model_group(
            &alice,
            "rest-group",
            "team-ml only",
            ModelGroupAccessMode::Restricted,
            vec!["team-ml".to_owned()],
        )
        .expect("restricted group");

    assert!(svc.get_model_group(&eve, &pub_g.model_group_id).is_ok());
    assert!(svc.get_model_group(&bob, &rest_g.model_group_id).is_ok());
    assert!(svc.get_model_group(&eve, &rest_g.model_group_id).is_err());
    assert!(svc.get_model_group(&bob, &priv_g.model_group_id).is_err());
    assert!(svc.get_model_group(&alice, &priv_g.model_group_id).is_ok());
    assert!(svc.get_model_group(&admin, &priv_g.model_group_id).is_ok());
}

#[test]
fn connector_redacts_credentials_on_get_and_search() {
    let svc = MlService::new("coord-1");
    let admin = SecurityContext::unrestricted();
    let mut creds = ConnectorCredentials::new();
    creds.insert("openAI_key", "sk-super-secret-value");
    let kms = MockKmsProvider::new("kek-test-1", AeadAlgorithm::Aes256Gcm).expect("kms");
    let config = ConnectorConfig {
        name: "openai-embed".to_owned(),
        description: Some("remote embed".to_owned()),
        version: "1".to_owned(),
        protocol: ConnectorProtocol::Http,
        parameters: BTreeMap::new(),
        client_config: None,
        actions: vec![ConnectorAction {
            action_type: ActionType::Predict,
            method: HttpMethod::Post,
            url: "https://api.example.com/v1/embeddings".to_owned(),
            headers: BTreeMap::new(),
            request_body: Some(r#"{"input":"${parameters.input}"}"#.to_owned()),
            pre_process_function: None,
            post_process_function: None,
        }],
    };
    let connector = Connector::create(
        "conn-temp",
        config,
        &creds,
        SecretRoleScope::from_roles(false, false, true, true),
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("create encrypted connector");

    let created = svc
        .create_connector(&admin, connector)
        .expect("create connector");
    let cid = created["connector_id"].as_str().expect("connector_id");

    let fetched = svc.get_connector(&admin, cid).expect("get connector");
    let text = serde_json::to_string(&fetched).expect("json");
    assert!(!text.contains("sk-super-secret-value"));

    let list = svc.search_connectors(&admin).expect("search connectors");
    assert_eq!(list.len(), 1);
    assert!(
        !serde_json::to_string(&list)
            .expect("json")
            .contains("sk-super-secret-value")
    );
}

#[test]
fn full_model_controller_agent_memory_lifecycle() {
    let svc = MlService::new("ml-node-1");
    let admin = SecurityContext::unrestricted();

    let mg = svc
        .register_model_group(
            &admin,
            "embeddings",
            "desc",
            ModelGroupAccessMode::Public,
            vec![],
        )
        .expect("mg");
    let (model, reg_task) = svc
        .register_model(
            &admin,
            "mini-lm",
            Some(mg.model_group_id.clone()),
            "TEXT_EMBEDDING",
            "local test model",
            None,
            Some("CANDLE".to_owned()),
            json!({ "model_type": "bert", "embedding_dimension": 4 }),
        )
        .expect("register model");
    assert_eq!(reg_task.task_type, "REGISTER_MODEL");
    assert_eq!(
        svc.upload_chunk(&admin, &model.model_id, 0, vec![1, 2, 3])
            .expect("chunk"),
        1
    );

    let (deployed, deploy_task) = svc
        .deploy_model(&admin, &model.model_id, &[])
        .expect("deploy");
    assert_eq!(deployed.model_state, ModelState::Deployed);
    assert_eq!(deploy_task.task_type, "DEPLOY_MODEL");

    // Configure controller with ML rate limit = 1 per second.
    svc.upsert_controller(
        &admin,
        &model.model_id,
        BTreeMap::new(),
        Some(RateLimiterConfig {
            limit: 1,
            unit: "HOURS".to_owned(),
            window_start_ms: 0,
            used_in_window: 0,
        }),
    )
    .expect("controller");

    let pred = svc
        .predict_model(&admin, &model.model_id, &json!({ "text_docs": ["hello"] }))
        .expect("first predict");
    assert_eq!(pred["model_id"], model.model_id);
    assert!(
        svc.predict_model(&admin, &model.model_id, &json!({ "text_docs": ["second"] }))
            .is_err()
    );
    svc.delete_controller(&admin, &model.model_id)
        .expect("delete controller");

    // Agent execution records memory + traces.
    let agent = svc
        .register_agent(
            &admin,
            "rag-flow",
            AgentType::Flow,
            "test flow",
            vec![AgentToolSpec {
                tool_type: "SearchIndexTool".to_owned(),
                name: Some("search_step".to_owned()),
                description: None,
                parameters: json!({ "index": "docs" }),
            }],
            None,
            Some("rag".to_owned()),
        )
        .expect("agent");

    let exec = svc
        .execute_agent(
            &admin,
            &agent.agent_id,
            &json!({ "question": "what is quorix?" }),
            None,
        )
        .expect("execute agent");
    let msg_id = exec["message_id"].as_str().expect("message_id");
    let traces = svc.get_message_traces(&admin, msg_id).expect("traces");
    assert_eq!(traces.len(), 1);
    assert_eq!(traces[0].origin, "search_step");

    // Memory container + config.
    let mc = svc
        .create_memory_container(&admin, "agent-mc", "desc", json!({}))
        .expect("mc");
    let entry = svc
        .add_agentic_memory(
            &admin,
            &mc.memory_container_id,
            "working",
            json!({ "k": "v" }),
        )
        .expect("agentic memory");
    assert_eq!(entry.memory_type, "working");
    svc.set_config(&admin, "os_config", json!({ "enabled": true }))
        .expect("set config");
    assert_eq!(
        svc.get_config(&admin, "os_config").expect("get config")["enabled"],
        true
    );

    let removed = svc
        .undeploy_model(&admin, &model.model_id, &[])
        .expect("undeploy");
    assert_eq!(removed, vec!["ml-node-1".to_owned()]);
    svc.delete_model(&admin, &model.model_id)
        .expect("delete model");
    svc.delete_model_group(&admin, &mg.model_group_id)
        .expect("delete mg");
}

#[test]
fn coordinator_routes_predict_to_dedicated_ml_role_nodes_with_round_robin() {
    let svc = MlService::new("coord-1");
    let admin = SecurityContext::unrestricted();
    let transport = Arc::new(InProcessMlTransport::new());
    svc.set_transport(transport.clone());

    // Mark coordinator as non-ML role; register two dedicated healthy ML nodes.
    svc.router().register_node(MlNodeInfo {
        node_id: "coord-1".to_owned(),
        node_name: "coord-1".to_owned(),
        is_ml_role: false,
        healthy: true,
        inflight_requests: 0,
        completed_requests: 0,
    });
    svc.router().register_node(MlNodeInfo {
        node_id: "ml-1".to_owned(),
        node_name: "ml-1".to_owned(),
        is_ml_role: true,
        healthy: true,
        inflight_requests: 0,
        completed_requests: 0,
    });
    svc.router().register_node(MlNodeInfo {
        node_id: "ml-2".to_owned(),
        node_name: "ml-2".to_owned(),
        is_ml_role: true,
        healthy: true,
        inflight_requests: 0,
        completed_requests: 0,
    });

    let (model, _) = svc
        .register_model(
            &admin,
            "dist-model",
            None,
            "TEXT_EMBEDDING",
            "distributed",
            None,
            Some("ONNX".to_owned()),
            json!({}),
        )
        .expect("register");

    let (deployed, _) = svc
        .deploy_model(&admin, &model.model_id, &[])
        .expect("deploy");
    assert_eq!(
        deployed.deployed_nodes,
        vec!["ml-1".to_owned(), "ml-2".to_owned()]
    );

    svc.router().set_strategy(LoadBalanceStrategy::RoundRobin);
    let r1 = svc
        .predict_model(&admin, &model.model_id, &json!({ "text_docs": ["a"] }))
        .expect("r1");
    let r2 = svc
        .predict_model(&admin, &model.model_id, &json!({ "text_docs": ["b"] }))
        .expect("r2");
    let r3 = svc
        .predict_model(&admin, &model.model_id, &json!({ "text_docs": ["c"] }))
        .expect("r3");

    assert_eq!(r1["served_by_node"], "ml-1");
    assert_eq!(r2["served_by_node"], "ml-2");
    assert_eq!(r3["served_by_node"], "ml-1");

    // Coordinator must never receive inference dispatches.
    let dispatches = transport.recorded_dispatches();
    assert_eq!(dispatches.len(), 3);
    assert!(dispatches.iter().all(|(node, _)| node != "coord-1"));
}
