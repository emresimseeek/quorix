//! First-class OpenSearch-compatible blueprints for major remote ML/LLM providers.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::connector::{
    ActionType, ConnectorAction, ConnectorConfig, ConnectorProtocol, HttpMethod,
};

/// OpenAI Embeddings API blueprint (`POST /v1/embeddings`).
///
/// Expected parameters: `model` (default `"text-embedding-3-small"`), `input`.
/// Expected credential: `openai_key`.
#[must_use]
pub fn openai_embeddings(base_url: Option<&str>) -> ConnectorConfig {
    let url = format!(
        "{}/v1/embeddings",
        base_url
            .unwrap_or("https://api.openai.com")
            .trim_end_matches('/')
    );
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    headers.insert(
        "authorization".to_owned(),
        "Bearer ${credential.openai_key}".to_owned(),
    );

    let mut parameters = BTreeMap::new();
    parameters.insert("model".to_owned(), json!("text-embedding-3-small"));

    ConnectorConfig {
        name: "OpenAI Embeddings".to_owned(),
        description: Some("OpenAI text embeddings blueprint".to_owned()),
        version: "1".to_owned(),
        protocol: ConnectorProtocol::Http,
        parameters,
        client_config: None,
        actions: vec![ConnectorAction {
            action_type: ActionType::Predict,
            method: HttpMethod::Post,
            url,
            headers,
            request_body: Some(
                r#"{"model":"${parameters.model}","input":"${parameters.input}"}"#.to_owned(),
            ),
            pre_process_function: None,
            post_process_function: Some("$.data[*].embedding".to_owned()),
        }],
    }
}

/// OpenAI Chat Completions API blueprint (`POST /v1/chat/completions`).
///
/// Expected parameters: `model` (default `"gpt-4o-mini"`), `prompt`.
/// Expected credential: `openai_key`.
#[must_use]
pub fn openai_chat_completions(base_url: Option<&str>) -> ConnectorConfig {
    let url = format!(
        "{}/v1/chat/completions",
        base_url
            .unwrap_or("https://api.openai.com")
            .trim_end_matches('/')
    );
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    headers.insert(
        "authorization".to_owned(),
        "Bearer ${credential.openai_key}".to_owned(),
    );

    let mut parameters = BTreeMap::new();
    parameters.insert("model".to_owned(), json!("gpt-4o-mini"));

    ConnectorConfig {
        name: "OpenAI Chat Completions".to_owned(),
        description: Some("OpenAI chat completions blueprint".to_owned()),
        version: "1".to_owned(),
        protocol: ConnectorProtocol::Http,
        parameters,
        client_config: None,
        actions: vec![ConnectorAction {
            action_type: ActionType::Predict,
            method: HttpMethod::Post,
            url,
            headers,
            request_body: Some(
                r#"{"model":"${parameters.model}","messages":[{"role":"user","content":"${parameters.prompt}"}]}"#.to_owned(),
            ),
            pre_process_function: None,
            post_process_function: Some("$.choices[0].message.content".to_owned()),
        }],
    }
}

/// Amazon Bedrock Titan Embeddings blueprint (`aws_sig_v4`, service `"bedrock"`).
///
/// Expected parameters: `region`, `model` (default `"amazon.titan-embed-text-v2:0"`), `inputText`.
/// Expected credentials: `access_key`, `secret_key`, optional `session_token`.
#[must_use]
pub fn bedrock_titan_embeddings(region: &str, base_url: Option<&str>) -> ConnectorConfig {
    let default_base = format!("https://bedrock-runtime.{region}.amazonaws.com");
    let url = format!(
        "{}/model/${{parameters.model}}/invoke",
        base_url.unwrap_or(&default_base).trim_end_matches('/')
    );
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());

    let mut parameters = BTreeMap::new();
    parameters.insert("region".to_owned(), json!(region));
    parameters.insert("model".to_owned(), json!("amazon.titan-embed-text-v2:0"));

    ConnectorConfig {
        name: "Amazon Bedrock Titan Embeddings".to_owned(),
        description: Some("Bedrock Titan embeddings via AWS SigV4".to_owned()),
        version: "1".to_owned(),
        protocol: ConnectorProtocol::AwsSigV4 {
            service: "bedrock".to_owned(),
            region: region.to_owned(),
        },
        parameters,
        client_config: None,
        actions: vec![ConnectorAction {
            action_type: ActionType::Predict,
            method: HttpMethod::Post,
            url,
            headers,
            request_body: Some(r#"{"inputText":"${parameters.inputText}"}"#.to_owned()),
            pre_process_function: None,
            post_process_function: Some("$.embedding".to_owned()),
        }],
    }
}

/// Amazon SageMaker endpoint invocation blueprint (`aws_sig_v4`, service `"sagemaker"`).
///
/// Expected parameters: `endpoint_name`, `input`.
/// Expected credentials: `access_key`, `secret_key`, optional `session_token`.
#[must_use]
pub fn sagemaker_invoke(region: &str, base_url: Option<&str>) -> ConnectorConfig {
    let default_base = format!("https://runtime.sagemaker.{region}.amazonaws.com");
    let url = format!(
        "{}/endpoints/${{parameters.endpoint_name}}/invocations",
        base_url.unwrap_or(&default_base).trim_end_matches('/')
    );
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());

    let mut parameters = BTreeMap::new();
    parameters.insert("region".to_owned(), json!(region));

    ConnectorConfig {
        name: "Amazon SageMaker".to_owned(),
        description: Some("SageMaker runtime invocation via AWS SigV4".to_owned()),
        version: "1".to_owned(),
        protocol: ConnectorProtocol::AwsSigV4 {
            service: "sagemaker".to_owned(),
            region: region.to_owned(),
        },
        parameters,
        client_config: None,
        actions: vec![ConnectorAction {
            action_type: ActionType::Predict,
            method: HttpMethod::Post,
            url,
            headers,
            request_body: Some(r#"${parameters.input}"#.to_owned()),
            pre_process_function: None,
            post_process_function: Some("$.embeddings".to_owned()),
        }],
    }
}

/// Cohere Embed API blueprint (`POST /v1/embed`).
///
/// Expected parameters: `model` (default `"embed-english-v3.0"`), `input_type`, `text`.
/// Expected credential: `cohere_key`.
#[must_use]
pub fn cohere_embed(base_url: Option<&str>) -> ConnectorConfig {
    let url = format!(
        "{}/v1/embed",
        base_url
            .unwrap_or("https://api.cohere.ai")
            .trim_end_matches('/')
    );
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    headers.insert(
        "authorization".to_owned(),
        "Bearer ${credential.cohere_key}".to_owned(),
    );

    let mut parameters = BTreeMap::new();
    parameters.insert("model".to_owned(), json!("embed-english-v3.0"));
    parameters.insert("input_type".to_owned(), json!("search_document"));

    ConnectorConfig {
        name: "Cohere Embed".to_owned(),
        description: Some("Cohere dense embeddings blueprint".to_owned()),
        version: "1".to_owned(),
        protocol: ConnectorProtocol::Http,
        parameters,
        client_config: None,
        actions: vec![ConnectorAction {
            action_type: ActionType::Predict,
            method: HttpMethod::Post,
            url,
            headers,
            request_body: Some(
                r#"{"model":"${parameters.model}","input_type":"${parameters.input_type}","texts":["${parameters.text}"]}"#.to_owned(),
            ),
            pre_process_function: None,
            post_process_function: Some("$.embeddings".to_owned()),
        }],
    }
}

/// Cohere Rerank API blueprint (`POST /v1/rerank`).
///
/// Expected parameters: `model` (default `"rerank-english-v3.0"`), `query`, `documents_json`.
/// Expected credential: `cohere_key`.
#[must_use]
pub fn cohere_rerank(base_url: Option<&str>) -> ConnectorConfig {
    let url = format!(
        "{}/v1/rerank",
        base_url
            .unwrap_or("https://api.cohere.ai")
            .trim_end_matches('/')
    );
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    headers.insert(
        "authorization".to_owned(),
        "Bearer ${credential.cohere_key}".to_owned(),
    );

    let mut parameters = BTreeMap::new();
    parameters.insert("model".to_owned(), json!("rerank-english-v3.0"));

    ConnectorConfig {
        name: "Cohere Rerank".to_owned(),
        description: Some("Cohere cross-encoder rerank blueprint".to_owned()),
        version: "1".to_owned(),
        protocol: ConnectorProtocol::Http,
        parameters,
        client_config: None,
        actions: vec![ConnectorAction {
            action_type: ActionType::Predict,
            method: HttpMethod::Post,
            url,
            headers,
            request_body: Some(
                r#"{"model":"${parameters.model}","query":"${parameters.query}","documents":${parameters.documents_json}}"#.to_owned(),
            ),
            pre_process_function: None,
            post_process_function: Some("$.results[*].relevance_score".to_owned()),
        }],
    }
}

/// Custom HTTP connector blueprint for arbitrary REST ML/LLM endpoints.
#[must_use]
pub fn custom_http_predict(
    name: impl Into<String>,
    method: HttpMethod,
    url: impl Into<String>,
    headers: BTreeMap<String, String>,
    request_body: Option<String>,
    parameters: BTreeMap<String, Value>,
    post_process_function: Option<String>,
) -> ConnectorConfig {
    ConnectorConfig {
        name: name.into(),
        description: Some("Custom HTTP ML/LLM connector".to_owned()),
        version: "1".to_owned(),
        protocol: ConnectorProtocol::Http,
        parameters,
        client_config: None,
        actions: vec![ConnectorAction {
            action_type: ActionType::Predict,
            method,
            url: url.into(),
            headers,
            request_body,
            pre_process_function: None,
            post_process_function,
        }],
    }
}
