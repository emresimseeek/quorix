use opensearch::auth::Credentials;
use opensearch::http::transport::{SingleNodeConnectionPool, TransportBuilder};
use opensearch::{BulkParts, OpenSearch, SearchParts};
use serde_json::{Value, json};
use url::Url;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base = std::env::var("QUORIX_URL").unwrap_or_else(|_| "https://quorix:9200".into());
    let user = std::env::var("QUORIX_USER").unwrap_or_else(|_| "admin".into());
    let pass = std::env::var("QUORIX_PASSWORD").unwrap_or_else(|_| "QuorixTest!123".into());

    let url = Url::parse(&base)?;
    let conn_pool = SingleNodeConnectionPool::new(url);
    let transport = TransportBuilder::new(conn_pool)
        .auth(Credentials::Basic(user, pass))
        .cert_validation(opensearch::cert::CertificateValidation::None)
        .disable_proxy()
        .build()?;
    let client = OpenSearch::new(transport);

    let info: Value = client.info().send().await?.json().await?;
    assert_eq!(info["version"]["distribution"], "opensearch");
    assert_eq!(info["version"]["number"], "3.10.1");
    assert_eq!(info["version"]["lucene_version"], "10.6.0");

    let index = "ci-client-rs";
    let body = vec![
        json!({"index": {"_index": index, "_id": "1"}}),
        json!({"service": "api", "latency_ms": 15}),
        json!({"create": {"_index": index, "_id": "2"}}),
        json!({"service": "web", "latency_ms": 30}),
    ];
    let bulk: Value = client
        .bulk(BulkParts::Index(index))
        .refresh(opensearch::params::Refresh::WaitFor)
        .body(body)
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(bulk["errors"], false);

    let search: Value = client
        .search(SearchParts::Index(&[index]))
        .body(json!({
            "query": {"match_all": {}},
            "aggs": {
                "by_service": {"terms": {"field": "service.keyword", "size": 5}},
                "avg_latency": {"avg": {"field": "latency_ms"}}
            }
        }))
        .send()
        .await?
        .json()
        .await?;
    assert!(search["hits"]["total"]["value"].as_u64().unwrap_or(0) >= 2);

    let missing = client
        .search(SearchParts::Index(&["nonexistent-ci-client-rs"]))
        .send()
        .await?;
    assert_eq!(missing.status_code().as_u16(), 404);

    println!("opensearch-rs E2E PASSED");
    Ok(())
}
