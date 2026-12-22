//! Integration tests: Flow Framework (12 REST ops), topological DAG provisioning,
//! parallel wave execution, previous-node output linkage, rollback, reverse dprovisioning,
//! allow_delete filtering, search APIs, and caller `SecurityContext` enforcement.

#![cfg(feature = "plugin-flow")]
#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::{Principal, SecurityContext, Tenant};
use quorix_plugins::flow::{
    AllowDeleteFilter, FlowError, FlowJson, FlowStepBackend, StepContext, parse_json,
};
use quorix_plugins::{
    FLOW_FRAMEWORK_API_OPERATIONS, FLOW_WORKFLOW_STEPS, FlowEngine, FlowFrameworkPluginRouter,
    InMemoryFlowBackend, OFFICIAL_PLUGIN_COUNT, PluginRegistry, PluginRequest, PluginResponse,
    ProvisioningState, WorkflowTemplate,
};

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn response_json(resp: &PluginResponse) -> FlowJson {
    let text = std::str::from_utf8(&resp.body).expect("utf8 response");
    parse_json(text).unwrap_or_else(|err| {
        panic!(
            "invalid JSON response (status {}): {err}; body={text}",
            resp.status
        )
    })
}

fn dispatch_with_query(
    registry: &PluginRegistry,
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    body: &str,
    sec: &SecurityContext,
) -> PluginResponse {
    let mut request = PluginRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        body: body.as_bytes().to_vec(),
        ..PluginRequest::default()
    };
    for (key, value) in query {
        request.query.insert((*key).to_owned(), (*value).to_owned());
    }
    block_on(async {
        registry
            .dispatch(request, sec)
            .await
            .expect("flow framework route must be registered")
            .expect("flow framework handler must not return Err")
    })
}

fn dispatch(
    registry: &PluginRegistry,
    method: &str,
    path: &str,
    body: &str,
    sec: &SecurityContext,
) -> PluginResponse {
    dispatch_with_query(registry, method, path, &[], body, sec)
}

struct Harness {
    backend: Arc<InMemoryFlowBackend>,
    engine: Arc<FlowEngine>,
    registry: PluginRegistry,
}

fn harness() -> Harness {
    let backend = Arc::new(InMemoryFlowBackend::new());
    let backend_trait: Arc<dyn FlowStepBackend> = backend.clone();
    let engine = Arc::new(FlowEngine::new(backend_trait));
    let router = Arc::new(FlowFrameworkPluginRouter::new(Arc::clone(&engine)));
    let registry = PluginRegistry::new();
    registry.register(router);
    Harness {
        backend,
        engine,
        registry,
    }
}

fn admin() -> SecurityContext {
    SecurityContext::unrestricted()
}

fn reader() -> SecurityContext {
    SecurityContext::new(
        Principal::new("alice").with_roles(vec!["read".to_owned()]),
        Tenant::Global,
        7,
    )
}

fn unidentified_principal() -> SecurityContext {
    SecurityContext::new(Principal::new("mallory"), Tenant::Global, 7)
}

const SEMANTIC_TEMPLATE: &str = r#"{
  "name": "Semantic search workflow",
  "description": "Six-step semantic search provisioning DAG",
  "use_case": "SEMANTIC_SEARCH",
  "version": {"template": "1.0.0", "compatibility": ["3.10.1"]},
  "workflows": {
    "provision": {
      "nodes": [
        {
          "id": "create_connector",
          "type": "create_connector",
          "user_inputs": {"name": "semantic-connector"}
        },
        {
          "id": "register_remote_model",
          "type": "register_remote_model",
          "previous_node_inputs": {"create_connector": "connector_id"},
          "user_inputs": {"name": "semantic-model"}
        },
        {
          "id": "deploy_model",
          "type": "deploy_model",
          "previous_node_inputs": {"register_remote_model": "model_id"},
          "user_inputs": {}
        },
        {
          "id": "create_ingest_pipeline",
          "type": "create_ingest_pipeline",
          "previous_node_inputs": {"deploy_model": "model_id"},
          "user_inputs": {"name": "semantic-ingest"}
        },
        {
          "id": "create_search_pipeline",
          "type": "create_search_pipeline",
          "previous_node_inputs": {"deploy_model": "model_id"},
          "user_inputs": {"name": "semantic-search"}
        },
        {
          "id": "create_index",
          "type": "create_index",
          "previous_node_inputs": {
            "create_ingest_pipeline": "ingest_pipeline_id",
            "create_search_pipeline": "search_pipeline_id"
          },
          "user_inputs": {"index_name": "semantic-index"}
        }
      ],
      "edges": [
        {"source": "create_connector", "dest": "register_remote_model"},
        {"source": "register_remote_model", "dest": "deploy_model"},
        {"source": "deploy_model", "dest": "create_ingest_pipeline"},
        {"source": "deploy_model", "dest": "create_search_pipeline"},
        {"source": "create_ingest_pipeline", "dest": "create_index"},
        {"source": "create_search_pipeline", "dest": "create_index"}
      ]
    }
  }
}"#;

const SIMPLE_TEMPLATE: &str = r#"{
  "name": "Simple connector workflow",
  "description": "Single-step connector workflow",
  "use_case": "CUSTOM",
  "version": "1.0.0",
  "workflows": {
    "provision": {
      "nodes": [
        {
          "id": "create_connector",
          "type": "create_connector",
          "user_inputs": {"name": "simple"}
        }
      ],
      "edges": []
    }
  }
}"#;

fn create_workflow(
    registry: &PluginRegistry,
    query: &[(&str, &str)],
    body: &str,
    sec: &SecurityContext,
) -> String {
    let resp = dispatch_with_query(
        registry,
        "POST",
        "/_plugins/_flow_framework/workflow",
        query,
        body,
        sec,
    );
    assert_eq!(
        resp.status,
        201,
        "create body: {}",
        String::from_utf8_lossy(&resp.body)
    );
    response_json(&resp)
        .get_str("workflow_id")
        .expect("workflow_id in create response")
        .to_owned()
}

fn resource_ids(resources: &FlowJson) -> Vec<String> {
    resources
        .as_array()
        .expect("resources_created array")
        .iter()
        .map(|resource| {
            resource
                .get_str("resource_id")
                .expect("resource_id")
                .to_owned()
        })
        .collect()
}

fn step_ids(resources: &FlowJson) -> Vec<String> {
    resources
        .as_array()
        .expect("resources_created array")
        .iter()
        .map(|resource| {
            resource
                .get_str("workflow_step_id")
                .expect("workflow_step_id")
                .to_owned()
        })
        .collect()
}

#[test]
fn all_12_flow_routes_registered_and_dispatch_without_501() {
    assert_eq!(FLOW_FRAMEWORK_API_OPERATIONS.len(), 12);
    let unique: BTreeSet<(&str, &str)> = FLOW_FRAMEWORK_API_OPERATIONS.iter().copied().collect();
    assert_eq!(
        unique.len(),
        12,
        "duplicate routes in FLOW_FRAMEWORK_API_OPERATIONS"
    );

    // Verify parity with the exact OpenSearch 3.10.1 route set.
    let expected: BTreeSet<(&str, &str)> = BTreeSet::from([
        ("POST", "/_plugins/_flow_framework/workflow"),
        ("GET", "/_plugins/_flow_framework/workflow/_search"),
        ("POST", "/_plugins/_flow_framework/workflow/_search"),
        ("GET", "/_plugins/_flow_framework/workflow/_steps"),
        ("GET", "/_plugins/_flow_framework/workflow/state/_search"),
        ("POST", "/_plugins/_flow_framework/workflow/state/_search"),
        ("GET", "/_plugins/_flow_framework/workflow/{workflow_id}"),
        ("PUT", "/_plugins/_flow_framework/workflow/{workflow_id}"),
        ("DELETE", "/_plugins/_flow_framework/workflow/{workflow_id}"),
        (
            "POST",
            "/_plugins/_flow_framework/workflow/{workflow_id}/_deprovision",
        ),
        (
            "POST",
            "/_plugins/_flow_framework/workflow/{workflow_id}/_provision",
        ),
        (
            "GET",
            "/_plugins/_flow_framework/workflow/{workflow_id}/_status",
        ),
    ]);
    assert_eq!(unique, expected);

    let registry = PluginRegistry::with_compiled_plugins();
    if cfg!(feature = "all-plugins") {
        assert_eq!(registry.plugin_count(), OFFICIAL_PLUGIN_COUNT);
    }
    assert!(
        registry
            .list_plugins()
            .iter()
            .any(|plugin| plugin.component == "opensearch-flow-framework"
                && plugin.kind == quorix_plugins::PluginKind::CompiledIn
                && plugin.feature_flag.as_deref() == Some("plugin-flow"))
    );
    let sec = admin();
    for &(method, template) in FLOW_FRAMEWORK_API_OPERATIONS {
        let path = template.replace("{workflow_id}", "flow-00000099");
        let body = if method == "POST" && template == "/_plugins/_flow_framework/workflow" {
            "{}"
        } else {
            ""
        };
        let resp = dispatch(&registry, method, &path, body, &sec);
        assert_ne!(
            resp.status, 501,
            "route {method} {template} ({path}) returned 501 scaffold"
        );
    }
}

#[test]
fn single_call_semantic_search_workflow_provision_and_deprovision() {
    let h = harness();
    let sec = admin();

    let resp = dispatch_with_query(
        &h.registry,
        "POST",
        "/_plugins/_flow_framework/workflow",
        &[("provision", "true")],
        SEMANTIC_TEMPLATE,
        &sec,
    );
    assert_eq!(
        resp.status,
        201,
        "create?provision=true body: {}",
        String::from_utf8_lossy(&resp.body)
    );
    let created = response_json(&resp);
    let workflow_id = created
        .get_str("workflow_id")
        .expect("workflow_id")
        .to_owned();
    assert_eq!(created.get_str("result"), Some("created"));
    assert_eq!(created.get_str("state"), Some("COMPLETED"));
    assert_eq!(created.get_bool("provisioned"), Some(true));
    assert_eq!(
        step_ids(created.get("resources_created").expect("resources")),
        [
            "create_connector",
            "register_remote_model",
            "deploy_model",
            "create_ingest_pipeline",
            "create_search_pipeline",
            "create_index",
        ]
    );
    assert!(
        h.backend.max_parallel_steps() >= 2,
        "parallel ingest/search wave must execute concurrently; observed max={}",
        h.backend.max_parallel_steps()
    );

    // `_status` reflects COMPLETED with all six resources in topological order.
    let status_resp = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_status"),
        "",
        &sec,
    );
    assert_eq!(status_resp.status, 200);
    let status = response_json(&status_resp);
    assert_eq!(status.get_str("workflow_id"), Some(workflow_id.as_str()));
    assert_eq!(status.get_str("state"), Some("COMPLETED"));
    assert_eq!(status.get_str("error"), Some(""));
    let resources = status.get("resources_created").expect("resources_created");
    let ids = resource_ids(resources);
    assert_eq!(
        ids,
        [
            "connector-semantic-connector",
            "model-semantic-model",
            "deployment-model-semantic-model",
            "ingest-pipeline-semantic-ingest",
            "search-pipeline-semantic-search",
            "semantic-index",
        ]
    );
    let resource_types: Vec<&str> = resources
        .as_array()
        .expect("array")
        .iter()
        .map(|resource| resource.get_str("resource_type").expect("resource_type"))
        .collect();
    assert_eq!(
        resource_types,
        [
            "connector",
            "model",
            "deployed_model",
            "ingest_pipeline",
            "search_pipeline",
            "index",
        ]
    );
    let step_names: Vec<&str> = resources
        .as_array()
        .expect("array")
        .iter()
        .map(|resource| {
            resource
                .get_str("workflow_step_name")
                .expect("workflow_step_name")
        })
        .collect();
    assert_eq!(
        step_names,
        [
            "create_connector",
            "register_remote_model",
            "deploy_model",
            "create_ingest_pipeline",
            "create_search_pipeline",
            "create_index",
        ]
    );
    assert_eq!(h.backend.resource_count(), 6);

    // Exact topological output linkage through `previous_node_inputs`.
    let connector = h
        .backend
        .resource("connector", "connector-semantic-connector")
        .expect("connector stored");
    let model = h
        .backend
        .resource("model", "model-semantic-model")
        .expect("model stored");
    assert_eq!(
        model.inputs.get("connector_id").and_then(FlowJson::as_str),
        Some(connector.resource_id.as_str())
    );
    assert_eq!(
        model.outputs.get("connector_id").and_then(FlowJson::as_str),
        Some(connector.resource_id.as_str())
    );

    let deployment = h
        .backend
        .resource("deployed_model", "deployment-model-semantic-model")
        .expect("deployed model stored");
    assert_eq!(
        deployment.inputs.get("model_id").and_then(FlowJson::as_str),
        Some(model.resource_id.as_str())
    );
    assert_eq!(
        deployment
            .outputs
            .get("model_id")
            .and_then(FlowJson::as_str),
        Some(model.resource_id.as_str())
    );
    assert_eq!(deployment.resource_id, "deployment-model-semantic-model");

    let ingest = h
        .backend
        .resource("ingest_pipeline", "ingest-pipeline-semantic-ingest")
        .expect("ingest pipeline stored");
    assert_eq!(
        ingest.inputs.get("model_id").and_then(FlowJson::as_str),
        deployment
            .outputs
            .get("model_id")
            .and_then(FlowJson::as_str)
    );
    assert_eq!(
        ingest.outputs.get("model_id").and_then(FlowJson::as_str),
        Some(model.resource_id.as_str())
    );

    let search = h
        .backend
        .resource("search_pipeline", "search-pipeline-semantic-search")
        .expect("search pipeline stored");
    assert_eq!(
        search.inputs.get("model_id").and_then(FlowJson::as_str),
        deployment
            .outputs
            .get("model_id")
            .and_then(FlowJson::as_str)
    );
    assert_eq!(
        search.outputs.get("model_id").and_then(FlowJson::as_str),
        Some(model.resource_id.as_str())
    );

    let index = h
        .backend
        .resource("index", "semantic-index")
        .expect("index stored");
    assert_eq!(
        index
            .inputs
            .get("ingest_pipeline_id")
            .and_then(FlowJson::as_str),
        Some(ingest.resource_id.as_str())
    );
    assert_eq!(
        index
            .inputs
            .get("search_pipeline_id")
            .and_then(FlowJson::as_str),
        Some(search.resource_id.as_str())
    );
    assert_eq!(
        index
            .outputs
            .get("ingest_pipeline_id")
            .and_then(FlowJson::as_str),
        Some(ingest.resource_id.as_str())
    );
    assert_eq!(
        index
            .outputs
            .get("search_pipeline_id")
            .and_then(FlowJson::as_str),
        Some(search.resource_id.as_str())
    );

    // Deprovision deletes every created resource in reverse dependency order.
    let dep_resp = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_deprovision"),
        "{}",
        &sec,
    );
    assert_eq!(
        dep_resp.status,
        200,
        "deprovision body: {}",
        String::from_utf8_lossy(&dep_resp.body)
    );
    let dep_state = response_json(&dep_resp);
    assert_eq!(dep_state.get_str("state"), Some("NOT_STARTED"));
    assert_eq!(
        resource_ids(dep_state.get("resources_created").expect("resources")).len(),
        0
    );
    assert_eq!(h.backend.resource_count(), 0);

    let log = h.backend.deletion_log();
    let deleted_ids: Vec<&str> = log.iter().map(|entry| entry.resource_id.as_str()).collect();
    assert_eq!(
        deleted_ids,
        [
            "semantic-index",
            "search-pipeline-semantic-search",
            "ingest-pipeline-semantic-ingest",
            "deployment-model-semantic-model",
            "model-semantic-model",
            "connector-semantic-connector",
        ]
    );
    let delete_steps: Vec<&str> = log.iter().map(|entry| entry.delete_step.as_str()).collect();
    assert_eq!(
        delete_steps,
        [
            "delete_index",
            "delete_search_pipeline",
            "delete_ingest_pipeline",
            "undeploy_model",
            "delete_model",
            "delete_connector",
        ]
    );
}

#[test]
fn template_crud_and_clear_status() {
    let h = harness();
    let sec = admin();
    let workflow_id = create_workflow(&h.registry, &[], SEMANTIC_TEMPLATE, &sec);

    let get_resp = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}"),
        "",
        &sec,
    );
    assert_eq!(get_resp.status, 200);
    let template_json = response_json(&get_resp);
    assert_eq!(
        template_json.get_str("workflow_id"),
        Some(workflow_id.as_str())
    );
    assert_eq!(
        template_json.get_str("name"),
        Some("Semantic search workflow")
    );
    assert_eq!(template_json.get_str("use_case"), Some("SEMANTIC_SEARCH"));
    assert_eq!(
        template_json
            .get("workflows")
            .and_then(|w| w.get("provision"))
            .and_then(|p| p.get("nodes"))
            .and_then(FlowJson::as_array)
            .map(<[FlowJson]>::len),
        Some(6)
    );

    let updated_template = SIMPLE_TEMPLATE
        .replace("Simple connector workflow", "Updated connector workflow")
        .replace("Single-step connector workflow", "Updated description");
    let put_resp = dispatch(
        &h.registry,
        "PUT",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}"),
        &updated_template,
        &sec,
    );
    assert_eq!(put_resp.status, 200);
    let put_json = response_json(&put_resp);
    assert_eq!(put_json.get_str("result"), Some("updated"));
    assert_eq!(put_json.get_str("workflow_id"), Some(workflow_id.as_str()));

    let get_resp = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}"),
        "",
        &sec,
    );
    let template_json = response_json(&get_resp);
    assert_eq!(
        template_json.get_str("name"),
        Some("Updated connector workflow")
    );
    assert_eq!(
        template_json.get_str("description"),
        Some("Updated description")
    );

    // Delete without clear_status preserves status document.
    let del_resp = dispatch(
        &h.registry,
        "DELETE",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}"),
        "",
        &sec,
    );
    assert_eq!(del_resp.status, 200);
    assert_eq!(response_json(&del_resp).get_str("result"), Some("deleted"));
    let get_resp = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}"),
        "",
        &sec,
    );
    assert_eq!(get_resp.status, 404);
    let status_resp = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_status"),
        "",
        &sec,
    );
    assert_eq!(status_resp.status, 200);
    assert_eq!(
        response_json(&status_resp).get_str("state"),
        Some("NOT_STARTED")
    );

    // Delete with clear_status=true removes both template and state.
    let second_id = create_workflow(&h.registry, &[], SIMPLE_TEMPLATE, &sec);
    let del_resp = dispatch_with_query(
        &h.registry,
        "DELETE",
        &format!("/_plugins/_flow_framework/workflow/{second_id}"),
        &[("clear_status", "true")],
        "",
        &sec,
    );
    assert_eq!(del_resp.status, 200);
    let del_json = response_json(&del_resp);
    assert_eq!(del_json.get_str("result"), Some("deleted"));
    assert_eq!(del_json.get_bool("cleared_status"), Some(true));
    let status_resp = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{second_id}/_status"),
        "",
        &sec,
    );
    assert_eq!(status_resp.status, 404);
    let get_resp = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{second_id}"),
        "",
        &sec,
    );
    assert_eq!(get_resp.status, 404);
}

#[test]
fn steps_catalog_lists_builtin_provisioning_steps() {
    let h = harness();
    let sec = admin();
    let resp = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_flow_framework/workflow/_steps",
        "",
        &sec,
    );
    assert_eq!(resp.status, 200);
    let body = response_json(&resp);
    let steps = body
        .get("workflow_steps")
        .and_then(FlowJson::as_object)
        .expect("workflow_steps object");
    for required in [
        "create_index",
        "delete_index",
        "create_connector",
        "delete_connector",
        "register_remote_model",
        "delete_model",
        "deploy_model",
        "undeploy_model",
        "create_ingest_pipeline",
        "delete_ingest_pipeline",
        "create_search_pipeline",
        "delete_search_pipeline",
        "register_agent",
        "delete_agent",
        "create_index_template",
        "delete_index_template",
        "noop",
    ] {
        assert!(steps.contains_key(required), "missing step {required}");
    }
    assert!(
        FLOW_WORKFLOW_STEPS.len() >= 17,
        "catalog should cover provisioning and deprovisioning steps"
    );
    let connector = steps.get("create_connector").expect("create_connector");
    assert_eq!(
        connector.get_str("deprovision_step"),
        Some("delete_connector")
    );
    assert!(
        connector
            .get("inputs")
            .and_then(FlowJson::as_array)
            .is_some_and(|inputs| !inputs.is_empty())
    );
}

#[test]
fn search_workflows_and_states_get_and_post() {
    let h = harness();
    let sec = admin();
    let semantic_id = create_workflow(&h.registry, &[], SEMANTIC_TEMPLATE, &sec);
    let simple_id = create_workflow(&h.registry, &[], SIMPLE_TEMPLATE, &sec);
    let rag_template = r#"{
      "name": "RAG pipeline workflow",
      "description": "Retrieval augmented generation",
      "use_case": "RAG",
      "workflows": {
        "provision": {
          "nodes": [
            {"id": "create_agent", "type": "register_agent", "user_inputs": {"name": "rag-agent"}}
          ],
          "edges": []
        }
      }
    }"#;
    let rag_id = create_workflow(&h.registry, &[], rag_template, &sec);

    // Provision the semantic workflow so state search has mixed states.
    let prov = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{semantic_id}/_provision"),
        "",
        &sec,
    );
    assert_eq!(prov.status, 200);
    assert_eq!(response_json(&prov).get_str("state"), Some("COMPLETED"));

    let search_get = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_flow_framework/workflow/_search",
        "",
        &sec,
    );
    assert_eq!(search_get.status, 200);
    let body = response_json(&search_get);
    let hits = body
        .get("hits")
        .and_then(|hits| hits.get("hits"))
        .and_then(FlowJson::as_array)
        .expect("hits array");
    assert_eq!(hits.len(), 3);
    assert_eq!(
        body.get("hits")
            .and_then(|hits| hits.get("total"))
            .and_then(|total| total.get_u64("value")),
        Some(3)
    );

    let match_resp = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_flow_framework/workflow/_search",
        r#"{"query":{"match":{"name":"Semantic search"}}}"#,
        &sec,
    );
    assert_eq!(match_resp.status, 200);
    let match_body = response_json(&match_resp);
    let match_hits = match_body
        .get("hits")
        .and_then(|hits| hits.get("hits"))
        .and_then(FlowJson::as_array)
        .expect("hits");
    assert_eq!(match_hits.len(), 1);
    assert_eq!(
        match_hits[0]
            .get("_source")
            .and_then(|source| source.get_str("workflow_id")),
        Some(semantic_id.as_str())
    );

    let term_resp = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_flow_framework/workflow/_search",
        r#"{"query":{"term":{"use_case":"RAG"}}}"#,
        &sec,
    );
    let term_body = response_json(&term_resp);
    let term_hits = term_body
        .get("hits")
        .and_then(|hits| hits.get("hits"))
        .and_then(FlowJson::as_array)
        .expect("hits");
    assert_eq!(term_hits.len(), 1);
    assert_eq!(
        term_hits[0]
            .get("_source")
            .and_then(|source| source.get_str("workflow_id")),
        Some(rag_id.as_str())
    );

    let paged_resp = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_flow_framework/workflow/_search",
        r#"{"from":1,"size":1,"query":{"match_all":{}}}"#,
        &sec,
    );
    let paged_body = response_json(&paged_resp);
    let paged_hits = paged_body
        .get("hits")
        .and_then(|hits| hits.get("hits"))
        .and_then(FlowJson::as_array)
        .expect("hits");
    assert_eq!(paged_hits.len(), 1);
    assert_eq!(
        paged_body
            .get("hits")
            .and_then(|hits| hits.get("total"))
            .and_then(|total| total.get_u64("value")),
        Some(3)
    );
    assert_eq!(
        paged_hits[0].get("_id").and_then(FlowJson::as_str),
        Some(simple_id.as_str())
    );

    // state/_search GET and POST.
    let state_get = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_flow_framework/workflow/state/_search",
        "",
        &sec,
    );
    assert_eq!(state_get.status, 200);
    let state_body = response_json(&state_get);
    assert_eq!(
        state_body
            .get("hits")
            .and_then(|hits| hits.get("total"))
            .and_then(|total| total.get_u64("value")),
        Some(3)
    );
    let state_term = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_flow_framework/workflow/state/_search",
        r#"{"query":{"term":{"state":"COMPLETED"}}}"#,
        &sec,
    );
    assert_eq!(state_term.status, 200);
    let state_term_body = response_json(&state_term);
    let state_hits = state_term_body
        .get("hits")
        .and_then(|hits| hits.get("hits"))
        .and_then(FlowJson::as_array)
        .expect("state hits");
    assert_eq!(state_hits.len(), 1);
    assert_eq!(
        state_hits[0]
            .get("_source")
            .and_then(|source| source.get_str("workflow_id")),
        Some(semantic_id.as_str())
    );
    assert_eq!(
        state_hits[0]
            .get("_source")
            .and_then(|source| source.get_str("state")),
        Some("COMPLETED")
    );
    let state_bool = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_flow_framework/workflow/state/_search",
        "{not-valid-json",
        &sec,
    );
    // Invalid JSON must return 400 parsing_exception rather than panicking.
    assert_eq!(state_bool.status, 400);
    assert_eq!(
        response_json(&state_bool)
            .get("status")
            .and_then(FlowJson::as_u64),
        Some(400)
    );

    let state_param = dispatch_with_query(
        &h.registry,
        "GET",
        "/_plugins/_flow_framework/workflow/state/_search",
        &[("state", "NOT_STARTED")],
        "",
        &sec,
    );
    let state_param_body = response_json(&state_param);
    assert_eq!(
        state_param_body
            .get("hits")
            .and_then(|hits| hits.get("hits"))
            .and_then(FlowJson::as_array)
            .map(<[FlowJson]>::len),
        Some(2)
    );
}

#[test]
fn cyclic_dag_rejected_with_400_illegal_argument() {
    let h = harness();
    let sec = admin();
    let cyclic = r#"{
      "name": "Cyclic workflow",
      "description": "Invalid cycle",
      "use_case": "CUSTOM",
      "workflows": {
        "provision": {
          "nodes": [
            {"id": "a", "type": "create_connector", "user_inputs": {"name": "a"}},
            {"id": "b", "type": "register_remote_model", "user_inputs": {"name": "b"}},
            {"id": "c", "type": "deploy_model", "user_inputs": {}}
          ],
          "edges": [
            {"source": "a", "dest": "b"},
            {"source": "b", "dest": "c"},
            {"source": "c", "dest": "a"}
          ]
        }
      }
    }"#;
    let resp = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_flow_framework/workflow",
        cyclic,
        &sec,
    );
    assert_eq!(resp.status, 400);
    let body = response_json(&resp);
    assert_eq!(
        body.get("error").and_then(|e| e.get_str("type")),
        Some("illegal_argument_exception")
    );
    assert_eq!(
        body.get("error")
            .and_then(|e| e.get_str("reason"))
            .map(|reason| reason.to_ascii_lowercase().contains("cycle")),
        Some(true)
    );
    assert_eq!(h.engine.workflow_count(), 0);

    // Implicit cycle through previous_node_inputs without edges is also rejected.
    let implicit_cycle = r#"{
      "name": "Implicit cycle workflow",
      "use_case": "CUSTOM",
      "workflows": {
        "provision": {
          "nodes": [
            {"id": "a", "type": "noop", "previous_node_inputs": {"b": "resource_id"}},
            {"id": "b", "type": "noop", "previous_node_inputs": {"a": "resource_id"}}
          ],
          "edges": []
        }
      }
    }"#;
    let resp = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_flow_framework/workflow",
        implicit_cycle,
        &sec,
    );
    assert_eq!(resp.status, 400);
    assert_eq!(
        response_json(&resp)
            .get("error")
            .and_then(|e| e.get_str("type")),
        Some("illegal_argument_exception")
    );

    // Updating an existing template with a cyclic workflow is rejected too.
    let id = create_workflow(&h.registry, &[], SIMPLE_TEMPLATE, &sec);
    let put_resp = dispatch(
        &h.registry,
        "PUT",
        &format!("/_plugins/_flow_framework/workflow/{id}"),
        cyclic,
        &sec,
    );
    assert_eq!(put_resp.status, 400);
    let get_resp = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{id}"),
        "",
        &sec,
    );
    assert_eq!(
        response_json(&get_resp).get_str("name"),
        Some("Simple connector workflow")
    );
}

#[test]
fn partial_failure_rolls_back_created_resources_and_allows_retry() {
    let h = harness();
    let sec = admin();
    let workflow_id = create_workflow(&h.registry, &[], SEMANTIC_TEMPLATE, &sec);
    h.backend
        .fail_on_create_step("create_search_pipeline", true);

    let prov_resp = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_provision"),
        "",
        &sec,
    );
    assert_eq!(prov_resp.status, 500);
    let err_json = response_json(&prov_resp);
    assert_eq!(
        err_json.get("error").and_then(|e| e.get_str("type")),
        Some("flow_framework_exception")
    );
    assert!(
        err_json
            .get("error")
            .and_then(|e| e.get_str("reason"))
            .is_some_and(|reason| reason.contains("create_search_pipeline"))
    );

    let status_resp = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_status"),
        "",
        &sec,
    );
    let status = response_json(&status_resp);
    assert_eq!(status.get_str("state"), Some("FAILED"));
    assert!(
        status
            .get_str("error")
            .is_some_and(|error| error.contains("create_search_pipeline"))
    );
    assert!(resource_ids(status.get("resources_created").expect("resources")).is_empty());
    assert_eq!(h.backend.resource_count(), 0);
    let log = h.backend.deletion_log();
    let deleted_ids: Vec<&str> = log.iter().map(|entry| entry.resource_id.as_str()).collect();
    assert_eq!(
        deleted_ids,
        [
            "ingest-pipeline-semantic-ingest",
            "deployment-model-semantic-model",
            "model-semantic-model",
            "connector-semantic-connector",
        ]
    );
    let delete_steps: Vec<&str> = log.iter().map(|entry| entry.delete_step.as_str()).collect();
    assert_eq!(
        delete_steps,
        [
            "delete_ingest_pipeline",
            "undeploy_model",
            "delete_model",
            "delete_connector",
        ]
    );

    // Disarm failure and retry from FAILED state.
    h.backend
        .fail_on_create_step("create_search_pipeline", false);
    let retry = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_provision"),
        "",
        &sec,
    );
    assert_eq!(
        retry.status,
        200,
        "retry body: {}",
        String::from_utf8_lossy(&retry.body)
    );
    let retry_state = response_json(&retry);
    assert_eq!(retry_state.get_str("state"), Some("COMPLETED"));
    assert_eq!(
        resource_ids(retry_state.get("resources_created").expect("resources")).len(),
        6
    );
    assert_eq!(h.backend.resource_count(), 6);
}

#[test]
fn deprovision_allow_delete_filter_and_direct_backend_authorization() {
    let h = harness();
    let sec = admin();
    let workflow_id = create_workflow(&h.registry, &[], SEMANTIC_TEMPLATE, &sec);
    let prov_resp = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_provision"),
        "",
        &sec,
    );
    assert_eq!(prov_resp.status, 200);
    assert_eq!(h.backend.resource_count(), 6);

    // Delete only the index via body allow_delete.
    let dep = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_deprovision"),
        r#"{"allow_delete":["index"]}"#,
        &sec,
    );
    assert_eq!(dep.status, 200);
    let dep_json = response_json(&dep);
    assert_eq!(dep_json.get_str("state"), Some("NOT_STARTED"));
    assert_eq!(h.backend.resource_count(), 5);
    assert!(!h.backend.has_resource("index", "semantic-index"));
    assert_eq!(h.backend.deletion_log().len(), 1);
    assert_eq!(h.backend.deletion_log()[0].delete_step, "delete_index");

    // Delete only connector via query parameter.
    let dep2 = dispatch_with_query(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_deprovision"),
        &[("allow_delete", "connector")],
        "",
        &sec,
    );
    assert_eq!(dep2.status, 200);
    assert_eq!(h.backend.resource_count(), 4);
    assert!(
        !h.backend
            .has_resource("connector", "connector-semantic-connector")
    );

    // Delete remaining resources with allow_delete=all query parameter.
    let dep3 = dispatch_with_query(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_deprovision"),
        &[("allow_delete", "all")],
        "",
        &sec,
    );
    assert_eq!(dep3.status, 200);
    let dep3_json = response_json(&dep3);
    assert_eq!(dep3_json.get_str("state"), Some("NOT_STARTED"));
    assert!(resource_ids(dep3_json.get("resources_created").expect("resources")).is_empty());
    assert_eq!(h.backend.resource_count(), 0);
    assert_eq!(h.backend.deletion_log().len(), 6);

    // A partial deletion failure keeps remaining resources and FAILED state for retry.
    let second = create_workflow(&h.registry, &[], SEMANTIC_TEMPLATE, &sec);
    let prov = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{second}/_provision"),
        "",
        &sec,
    );
    assert_eq!(prov.status, 200);
    h.backend.fail_on_delete_step("undeploy_model", true);
    let failed_dep = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{second}/_deprovision"),
        "{}",
        &sec,
    );
    assert_eq!(failed_dep.status, 500);
    let status_resp = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{second}/_status"),
        "",
        &sec,
    );
    let status = response_json(&status_resp);
    assert_eq!(status.get_str("state"), Some("FAILED"));
    // Index, search pipeline, ingest pipeline were deleted before deploy failed.
    assert_eq!(h.backend.resource_count(), 3);
    assert_eq!(
        resource_ids(status.get("resources_created").expect("resources")),
        [
            "connector-semantic-connector",
            "model-semantic-model",
            "deployment-model-semantic-model",
        ]
    );
    // Retry deprovision after disarming failure cleans up remaining resources.
    h.backend.fail_on_delete_step("undeploy_model", false);
    let retry_dep = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{second}/_deprovision"),
        "{}",
        &sec,
    );
    assert_eq!(retry_dep.status, 200);
    assert_eq!(h.backend.resource_count(), 0);

    // Direct backend call with an unauthorized captured SecurityContext is denied.
    let direct_backend = InMemoryFlowBackend::new();
    let unauthorized_ctx = StepContext {
        workflow_id: "flow-direct".to_owned(),
        step_id: "create_connector".to_owned(),
        step_type: "create_connector".to_owned(),
        target_resource_id: None,
        inputs: BTreeMap::from([("name".to_owned(), FlowJson::string("should-not-create"))]),
        sec: reader(),
    };
    let direct_result = block_on(direct_backend.create_connector(unauthorized_ctx));
    assert!(matches!(direct_result, Err(FlowError::Forbidden(_))));
    assert_eq!(direct_backend.resource_count(), 0);
}

#[test]
fn caller_security_context_enforced_across_requests_and_engine() {
    let h = harness();
    let admin_sec = admin();
    let reader_sec = reader();
    let mallory_sec = unidentified_principal();

    let workflow_id = create_workflow(&h.registry, &[], SEMANTIC_TEMPLATE, &admin_sec);

    // Reader cannot create templates.
    let create_resp = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_flow_framework/workflow",
        SIMPLE_TEMPLATE,
        &reader_sec,
    );
    assert_eq!(create_resp.status, 403);
    assert_eq!(
        response_json(&create_resp)
            .get("error")
            .and_then(|e| e.get_str("type")),
        Some("security_exception")
    );
    assert_eq!(h.engine.workflow_count(), 1);

    // Reader cannot provision.
    let prov_resp = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_provision"),
        "",
        &reader_sec,
    );
    assert_eq!(prov_resp.status, 403);
    assert_eq!(h.backend.resource_count(), 0);
    assert_eq!(
        h.engine.get_state(&workflow_id).expect("state").state,
        ProvisioningState::NotStarted
    );

    // Direct engine provision also rejects the captured unauthorized context.
    let direct_prov = block_on(h.engine.provision_workflow(&workflow_id, &reader_sec));
    assert!(matches!(direct_prov, Err(FlowError::Forbidden(_))));
    assert_eq!(h.backend.resource_count(), 0);

    // Reader cannot deprovision an admin-provisioned workflow (no privilege escalation).
    let admin_prov = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_provision"),
        "",
        &admin_sec,
    );
    assert_eq!(admin_prov.status, 200);
    assert_eq!(h.backend.resource_count(), 6);
    let dep_resp = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_deprovision"),
        "{}",
        &reader_sec,
    );
    assert_eq!(dep_resp.status, 403);
    assert_eq!(h.backend.resource_count(), 6);
    assert_eq!(
        h.engine.get_state(&workflow_id).expect("state").state,
        ProvisioningState::Completed
    );
    let direct_dep = block_on(h.engine.deprovision_workflow(
        &workflow_id,
        AllowDeleteFilter::All,
        &reader_sec,
    ));
    assert!(matches!(direct_dep, Err(FlowError::Forbidden(_))));
    assert_eq!(h.backend.resource_count(), 6);

    // Reader may perform read-only status/search calls.
    let status = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_status"),
        "",
        &reader_sec,
    );
    assert_eq!(status.status, 200);
    assert_eq!(response_json(&status).get_str("state"), Some("COMPLETED"));
    let search = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_flow_framework/workflow/state/_search",
        "",
        &reader_sec,
    );
    assert_eq!(search.status, 200);

    // A principal with no recognized Flow Framework roles is denied reads too.
    let mallory_status = dispatch(
        &h.registry,
        "GET",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_status"),
        "",
        &mallory_sec,
    );
    assert_eq!(mallory_status.status, 403);
    let mallory_prov = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_provision"),
        "",
        &mallory_sec,
    );
    assert_eq!(mallory_prov.status, 403);

    // Admin can cleanly deprovision.
    let admin_dep = dispatch(
        &h.registry,
        "POST",
        &format!("/_plugins/_flow_framework/workflow/{workflow_id}/_deprovision"),
        "{}",
        &admin_sec,
    );
    assert_eq!(admin_dep.status, 200);
    assert_eq!(h.backend.resource_count(), 0);
}

#[test]
fn workflow_template_json_roundtrip_and_dag_waves() {
    let parsed = parse_json(SEMANTIC_TEMPLATE).expect("valid json");
    let template = WorkflowTemplate::from_json(&parsed).expect("valid template");
    template.validate().expect("valid DAG");
    let graph = template.workflow("provision").expect("provision");
    let waves = graph.topological_waves().expect("acyclic");
    assert_eq!(
        waves,
        vec![
            vec!["create_connector".to_owned()],
            vec!["register_remote_model".to_owned()],
            vec!["deploy_model".to_owned()],
            vec![
                "create_ingest_pipeline".to_owned(),
                "create_search_pipeline".to_owned(),
            ],
            vec!["create_index".to_owned()],
        ]
    );
    assert_eq!(
        graph.topological_order().expect("topo"),
        [
            "create_connector",
            "register_remote_model",
            "deploy_model",
            "create_ingest_pipeline",
            "create_search_pipeline",
            "create_index",
        ]
    );
    let roundtrip = WorkflowTemplate::from_json(&template.to_json()).expect("roundtrip");
    assert_eq!(roundtrip, template);
}
