//! Seeded random twin-index equivalence test.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use quorix_common::{BreakerLimits, CircuitBreakerRegistry, MaskingAlgorithm, QuorixResult};
use quorix_http::{
    HttpSecurityMode, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_search::NeuralInferenceProvider;
use quorix_search::source_filter::doc_value_mask;
use quorix_security::{SecurityConfigStore, base64_encode};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use super::twin_paths;

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.usize(i + 1);
            items.swap(i, j);
        }
    }
}

struct StubNeural;

impl NeuralInferenceProvider for StubNeural {
    fn embed_dense(&self, _model_id: &str, texts: &[String]) -> QuorixResult<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                if t.to_lowercase().contains("rust") {
                    vec![1.0, 0.0, 0.0, 0.0]
                } else {
                    vec![0.0, 1.0, 0.0, 0.0]
                }
            })
            .collect())
    }

    fn embed_text_image(
        &self,
        _model_id: &str,
        _text: Option<&str>,
        _image_b64: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        Ok(vec![1.0, 0.0, 0.0, 0.0])
    }

    fn encode_sparse(
        &self,
        _model_id: &str,
        texts: &[String],
    ) -> QuorixResult<Vec<std::collections::HashMap<String, f32>>> {
        Ok(texts
            .iter()
            .map(|_| std::collections::HashMap::from([("k".to_owned(), 1.0)]))
            .collect())
    }

    fn rerank(&self, _model_id: &str, _q: &str, docs: &[String]) -> QuorixResult<Vec<f32>> {
        Ok(vec![1.0; docs.len()])
    }

    fn generate_rag(&self, _model_id: &str, prompt: &str, _ctx: &[String]) -> QuorixResult<String> {
        Ok(prompt.to_owned())
    }
}

struct GenServer {
    addr: SocketAddr,
    engine: Arc<SingleNodeEngine>,
    store: Arc<SecurityConfigStore>,
    handle: Option<ServerHandle>,
}

impl GenServer {
    async fn start() -> Self {
        let limit = 64 * 1024 * 1024;
        let breakers = CircuitBreakerRegistry::with_batch_size(
            BreakerLimits {
                parent: limit,
                request: limit,
                in_flight_requests: limit,
                fielddata: limit,
                knn: limit,
                script: limit,
            },
            0,
        );
        let engine = quorix_http::new_engine().expect("engine");
        engine.set_neural_provider(Arc::new(StubNeural));
        let store = Arc::clone(engine.security_config_store());
        store
            .upsert_resource(
                "internalusers",
                "admin",
                json!({"password": "pw", "roles": ["all_access"], "backend_roles": ["all_access"]}),
                "system",
            )
            .expect("seed admin");
        let handshake = NodeHandshakeInfo::default();
        let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), handshake));
        let server = QuorixHttpServer::bind(
            HttpServerConfig::default()
                .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
                .with_security_mode(HttpSecurityMode::Enforced),
            breakers,
        )
        .await
        .expect("bind")
        .with_security_store(Arc::clone(&store));
        let addr = server.local_addr();
        let handle = server.start(handler);
        Self {
            addr,
            engine,
            store,
            handle: Some(handle),
        }
    }

    fn add_user(&self, name: &str, role: Value) {
        self.store
            .upsert_resource("roles", name, role, "system")
            .expect("seed role");
        self.store
            .upsert_resource(
                "internalusers",
                name,
                json!({"password": "pw", "roles": [name], "backend_roles": [name]}),
                "system",
            )
            .expect("seed user");
    }

    async fn call(&self, user: &str, method: &str, target: &str, body: &str) -> (u16, Value) {
        let auth = format!("Basic {}", base64_encode(format!("{user}:pw").as_bytes()));
        let req = format!(
            "{method} {target} HTTP/1.1\r\nHost: localhost\r\nAuthorization: {auth}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let mut stream = TcpStream::connect(self.addr).await.expect("connect");
        stream.write_all(req.as_bytes()).await.expect("write");
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.expect("read");
        let split = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("http headers");
        let status: u16 = std::str::from_utf8(&resp[..split])
            .expect("utf8 headers")
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .expect("status");
        let raw = &resp[split + 4..];
        let val = if raw.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(raw)
                .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(raw).into_owned()))
        };
        (status, val)
    }

    async fn register_model(&self) -> String {
        let body = json!({
            "name": "twin-gen-dense",
            "function_name": "TEXT_EMBEDDING",
            "model_config": {
                "embedding_dimension": 4,
                "additional_config": { "space_type": "l2" }
            }
        });
        let (st, reg) = self
            .call(
                "admin",
                "POST",
                "/_plugins/_ml/models/_register",
                &body.to_string(),
            )
            .await;
        assert_eq!(st, 200, "{reg}");
        let id = reg["model_id"].as_str().expect("model_id").to_owned();
        let (st, dep) = self
            .call(
                "admin",
                "POST",
                &format!("/_plugins/_ml/models/{id}/_deploy"),
                "",
            )
            .await;
        assert_eq!(st, 200, "{dep}");
        id
    }

    async fn stop(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_and_wait().await.expect("shutdown");
        }
        let _ = self.engine;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Profile {
    Unrestricted,
    OtherIndexOnly,
    FlsOtherField,
    FlsExact,
    FlsWildcard,
    FlsRegexOptional,
    MaskOnly,
    MaskAliasWeaker,
    MaskAliasStricter,
    MaskAllKinds,
    DlsFlsMask,
    FlsInclude,
}

const ALL_RESTRICTED_PROFILES: &[Profile] = &[
    Profile::OtherIndexOnly,
    Profile::FlsOtherField,
    Profile::FlsExact,
    Profile::FlsWildcard,
    Profile::FlsRegexOptional,
    Profile::MaskOnly,
    Profile::MaskAliasWeaker,
    Profile::MaskAliasStricter,
    Profile::MaskAllKinds,
    Profile::DlsFlsMask,
    Profile::FlsInclude,
];

fn normalize(val: &mut Value, index_name: &str, open_idx: &str) {
    match val {
        Value::String(s) => {
            if s.contains(index_name) {
                *s = s.replace(index_name, "TWIN");
            }
            if s.contains(open_idx) {
                *s = s.replace(open_idx, "OPEN");
            }
            if let Some(pos) = s.find("weight(title:rust in ") {
                let start = pos + "weight(title:rust in ".len();
                if let Some(end) = s[start..].find(')') {
                    s.replace_range(start..start + end, "DOC");
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                normalize(item, index_name, open_idx);
            }
        }
        Value::Object(map) => {
            let old = std::mem::take(map);
            for (k, mut v) in old {
                if matches!(
                    k.as_str(),
                    "took"
                        | "index_uuid"
                        | "time_in_nanos"
                        | "avg_slice_time_in_nanos"
                        | "min_slice_time_in_nanos"
                        | "max_slice_time_in_nanos"
                        | "rewrite_time"
                        | "expiration_time_in_millis"
                        | "start_time_in_millis"
                        | "terminated_early"
                ) {
                    continue;
                }
                let nk = if k == index_name {
                    "TWIN".to_owned()
                } else if k == open_idx {
                    "OPEN".to_owned()
                } else {
                    k
                };
                normalize(&mut v, index_name, open_idx);
                map.insert(nk, v);
            }
            if let Some(Value::Object(bd)) = map.get_mut("breakdown") {
                for v in bd.values_mut() {
                    if v.is_number() {
                        *v = json!(0);
                    }
                }
            }
            if let Some(Value::Array(failed)) = map.get_mut("failed_shards") {
                for entry in failed {
                    if let Some(obj) = entry.as_object_mut()
                        && obj.contains_key("node")
                    {
                        obj.insert("node".to_owned(), json!("NODE"));
                    }
                }
            }
        }
        _ => {}
    }
}

fn first_diffs(path: &str, a: &Value, b: &Value, out: &mut Vec<String>) {
    if out.len() >= 4 || a == b {
        return;
    }
    match (a, b) {
        (Value::Object(ma), Value::Object(mb)) => {
            for (k, va) in ma {
                let p = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                match mb.get(k) {
                    Some(vb) => first_diffs(&p, va, vb, out),
                    None if out.len() < 4 => out.push(format!("{p}: A={va} vs <absent>")),
                    None => {}
                }
            }
            for (k, vb) in mb {
                if !ma.contains_key(k) && out.len() < 4 {
                    let p = if path.is_empty() {
                        k.clone()
                    } else {
                        format!("{path}.{k}")
                    };
                    out.push(format!("{p}: <absent> vs {vb}"));
                }
            }
        }
        (Value::Array(aa), Value::Array(ab)) if aa.len() == ab.len() => {
            for (i, (va, vb)) in aa.iter().zip(ab).enumerate() {
                first_diffs(&format!("{path}[{i}]"), va, vb, out);
            }
        }
        _ => out.push(format!("{path}: A={a} vs B={b}")),
    }
}

/// Allowed 400 refusal reasons for operations intentionally rejected under rules.
fn is_allowed_refusal(status: u16, resp: &Value) -> bool {
    if status != 400 {
        return false;
    }
    let text = resp.to_string();
    text.contains("collapse with inner_hits is not supported on a masked field")
}

fn role_for(profile: Profile, ga: &str, other: &str, gp: &str) -> Value {
    let perms = json!([
        "read",
        "indices:admin/validate/query",
        "indices:admin/mappings/get",
        "indices:admin/analyze",
        "indices:data/read/field_caps",
        "indices:data/read/tv",
        "indices:data/read/pit",
        "indices:data/read/scroll"
    ]);
    let mut ip = match profile {
        Profile::Unrestricted => vec![json!({"index_patterns": [ga], "allowed_actions": perms})],
        Profile::OtherIndexOnly => vec![
            json!({"index_patterns": [ga], "allowed_actions": perms}),
            json!({"index_patterns": [other], "fls": ["~secret_*"], "allowed_actions": perms}),
        ],
        Profile::FlsOtherField => vec![json!({
            "index_patterns": [ga],
            "fls": ["~obj.priv_val"],
            "allowed_actions": perms
        })],
        Profile::FlsExact => vec![json!({
            "index_patterns": [ga],
            "fls": ["~secret_kw", "~secret_num", "~obj.priv_val", "~nested_items.secret", "~labels.iban", "~bio"],
            "allowed_actions": perms
        })],
        Profile::FlsWildcard => vec![json!({
            "index_patterns": [ga],
            "fls": ["~secret_*", "~labels.*", "~obj.priv_val", "~nested_items.secret"],
            "allowed_actions": perms
        })],
        Profile::FlsRegexOptional => vec![json!({
            "index_patterns": [ga],
            "fls": ["~/x?labels\\.iban/"],
            "allowed_actions": perms
        })],
        Profile::MaskOnly => vec![json!({
            "index_patterns": [ga],
            "masked_fields": ["code::redact", "bio::redact", "labels.iban::redact"],
            "allowed_actions": perms
        })],
        Profile::MaskAliasWeaker => vec![json!({
            "index_patterns": [ga],
            "masked_fields": ["card_alias::/^\\d{4}-/::XXXX-", "card::redact"],
            "allowed_actions": perms
        })],
        Profile::MaskAliasStricter => vec![json!({
            "index_patterns": [ga],
            "masked_fields": ["card::/^\\d{4}-/::XXXX-", "card_alias::redact"],
            "allowed_actions": perms
        })],
        Profile::MaskAllKinds => vec![json!({
            "index_patterns": [ga],
            "masked_fields": ["code::redact", "card::/^\\d{4}-/::XXXX-", "secret_kw::sha256", "secret_num::redact", "labels.iban::blake2b", "bio::redact"],
            "allowed_actions": perms
        })],
        Profile::DlsFlsMask => vec![json!({
            "index_patterns": [ga],
            "dls": "{\"term\":{\"visible\":\"yes\"}}",
            "fls": ["~secret_*", "~obj.priv_val", "~nested_items.secret"],
            "masked_fields": ["code::redact"],
            "allowed_actions": perms
        })],
        Profile::FlsInclude => vec![json!({
            "index_patterns": [ga],
            "fls": ["title", "tag", "code", "amount", "visible"],
            "allowed_actions": perms
        })],
    };
    ip.push(json!({"index_patterns": [gp], "allowed_actions": perms}));
    json!({
        "cluster_permissions": ["cluster_composite_ops", "cluster:admin/opensearch/ppl"],
        "index_permissions": ip
    })
}

fn twin_mapping(profile: Profile, model_id: &str) -> Value {
    let mut props = Map::new();
    props.insert(
        "title".into(),
        json!({"type": "text", "term_vector": "yes", "fields": {"raw": {"type": "keyword"}}}),
    );
    props.insert("body".into(), json!({"type": "text", "term_vector": "yes"}));
    props.insert("tag".into(), json!({"type": "keyword"}));
    props.insert("code".into(), json!({"type": "keyword"}));
    props.insert(
        "code_alias".into(),
        json!({"type": "alias", "path": "code"}),
    );
    props.insert("card".into(), json!({"type": "keyword"}));
    props.insert(
        "card_alias".into(),
        json!({"type": "alias", "path": "card"}),
    );
    props.insert("secret_kw".into(), json!({"type": "keyword"}));
    props.insert(
        "pub_alias".into(),
        json!({"type": "alias", "path": "secret_kw"}),
    );
    props.insert("secret_num".into(), json!({"type": "long"}));
    props.insert("amount".into(), json!({"type": "long"}));
    props.insert("ts".into(), json!({"type": "date"}));
    props.insert("ip".into(), json!({"type": "ip"}));
    props.insert("loc".into(), json!({"type": "geo_point"}));
    props.insert("gs".into(), json!({"type": "geo_shape"}));
    props.insert("xs".into(), json!({"type": "xy_shape"}));
    props.insert("vec".into(), json!({"type": "knn_vector", "dimension": 2}));
    props.insert(
        "const_kw".into(),
        json!({"type": "constant_keyword", "value": "prod"}),
    );
    props.insert("labels".into(), json!({"type": "flat_object"}));
    props.insert(
        "nested_items".into(),
        json!({"type": "nested", "properties": {"name": {"type": "text"}, "secret": {"type": "keyword"}}}),
    );
    props.insert("name".into(), json!({"type": "text", "term_vector": "yes"}));
    props.insert(
        "obj".into(),
        json!({"properties": {"pub_val": {"type": "keyword"}, "priv_val": {"type": "keyword"}}}),
    );
    props.insert("comp".into(), json!({"type": "completion"}));
    props.insert(
        "bio".into(),
        json!({
            "type": "semantic",
            "model_id": model_id,
            "chunking": [{
                "algorithm": "fixed_token_length",
                "parameters": {"token_limit": 2, "overlap_rate": 0.0}
            }]
        }),
    );
    props.insert("visible".into(), json!({"type": "keyword"}));
    props.insert("query".into(), json!({"type": "percolator"}));

    match profile {
        Profile::Unrestricted | Profile::OtherIndexOnly => {}
        Profile::FlsOtherField => {
            props.insert(
                "obj".into(),
                json!({"properties": {"pub_val": {"type": "keyword"}}}),
            );
        }
        Profile::FlsExact => {
            for k in ["secret_kw", "pub_alias", "secret_num", "bio"] {
                props.remove(k);
            }
            props.remove("labels");
            props.insert(
                "nested_items".into(),
                json!({"type": "nested", "properties": {"name": {"type": "text"}}}),
            );
            props.insert(
                "obj".into(),
                json!({"properties": {"pub_val": {"type": "keyword"}}}),
            );
        }
        Profile::FlsWildcard => {
            for k in ["secret_kw", "pub_alias", "secret_num", "labels"] {
                props.remove(k);
            }
            props.insert(
                "nested_items".into(),
                json!({"type": "nested", "properties": {"name": {"type": "text"}}}),
            );
            props.insert(
                "obj".into(),
                json!({"properties": {"pub_val": {"type": "keyword"}}}),
            );
        }
        Profile::FlsRegexOptional => {
            props.remove("labels");
        }
        Profile::MaskAliasWeaker | Profile::MaskAliasStricter => {
            // Different masking rules on alias and target hide the alias.
            props.remove("card_alias");
        }
        Profile::MaskAllKinds => {
            props.remove("labels");
            props.remove("bio");
            props.remove("card_alias");
            props.remove("code_alias");
            props.remove("pub_alias");
        }
        Profile::MaskOnly => {
            props.remove("labels");
            props.remove("bio");
            props.remove("code_alias");
        }
        Profile::DlsFlsMask => {
            for k in ["secret_kw", "pub_alias", "secret_num", "code_alias"] {
                props.remove(k);
            }
            props.insert(
                "nested_items".into(),
                json!({"type": "nested", "properties": {"name": {"type": "text"}}}),
            );
            props.insert(
                "obj".into(),
                json!({"properties": {"pub_val": {"type": "keyword"}}}),
            );
        }
        Profile::FlsInclude => {
            props.retain(|k, _| {
                matches!(k.as_str(), "title" | "tag" | "code" | "amount" | "visible")
            });
        }
    }

    let mappings = if profile == Profile::Unrestricted {
        json!({"properties": props})
    } else {
        json!({"dynamic": false, "properties": props})
    };
    json!({
        "settings": {"index": {"knn": true, "number_of_shards": 1, "number_of_replicas": 0}},
        "mappings": mappings
    })
}

fn twin_doc(raw: &Value, profile: Profile) -> Option<Value> {
    if profile == Profile::DlsFlsMask && raw["visible"] != "yes" {
        return None;
    }
    let sha = doc_value_mask(&MaskingAlgorithm::Sha256Hash).expect("sha256");
    let blake = doc_value_mask(&MaskingAlgorithm::Blake2bHash).expect("blake2b");
    let mask_sha = |s: &str| String::from_utf8(sha(s.as_bytes())).expect("utf8");
    let mask_blake = |s: &str| String::from_utf8(blake(s.as_bytes())).expect("utf8");
    let regex_card = |s: &str| format!("XXXX-{}", &s[5..]);

    let mut d = raw.as_object().cloned().expect("doc object");
    match profile {
        Profile::Unrestricted | Profile::OtherIndexOnly => {}
        Profile::FlsOtherField => {
            if let Some(o) = d.get_mut("obj").and_then(Value::as_object_mut) {
                o.remove("priv_val");
            }
        }
        Profile::FlsExact => {
            for k in ["secret_kw", "secret_num", "bio"] {
                d.remove(k);
            }
            if let Some(l) = d.get_mut("labels").and_then(Value::as_object_mut) {
                l.remove("iban");
            }
            if let Some(items) = d.get_mut("nested_items").and_then(Value::as_array_mut) {
                for item in items {
                    if let Some(o) = item.as_object_mut() {
                        o.remove("secret");
                    }
                }
            }
            if let Some(o) = d.get_mut("obj").and_then(Value::as_object_mut) {
                o.remove("priv_val");
            }
        }
        Profile::FlsWildcard => {
            for k in ["secret_kw", "secret_num", "labels"] {
                d.remove(k);
            }
            if let Some(items) = d.get_mut("nested_items").and_then(Value::as_array_mut) {
                for item in items {
                    if let Some(o) = item.as_object_mut() {
                        o.remove("secret");
                    }
                }
            }
            if let Some(o) = d.get_mut("obj").and_then(Value::as_object_mut) {
                o.remove("priv_val");
            }
        }
        Profile::FlsRegexOptional => {
            if let Some(l) = d.get_mut("labels").and_then(Value::as_object_mut) {
                l.remove("iban");
            }
        }
        Profile::MaskOnly => {
            d.insert("code".into(), json!("[REDACTED]"));
            d.remove("bio");
            if let Some(l) = d.get_mut("labels").and_then(Value::as_object_mut) {
                l.insert("iban".into(), json!("[REDACTED]"));
            }
        }
        Profile::MaskAliasWeaker => {
            d.insert("card".into(), json!("[REDACTED]"));
        }
        Profile::MaskAliasStricter => {
            if let Some(c) = d.get("card").and_then(Value::as_str).map(regex_card) {
                d.insert("card".into(), json!(c));
            }
        }
        Profile::MaskAllKinds => {
            d.insert("code".into(), json!("[REDACTED]"));
            if let Some(c) = d.get("card").and_then(Value::as_str).map(regex_card) {
                d.insert("card".into(), json!(c));
            }
            if let Some(s) = d.get("secret_kw").and_then(Value::as_str).map(mask_sha) {
                d.insert("secret_kw".into(), json!(s));
            }
            d.remove("secret_num");
            if let Some(l) = d.get_mut("labels").and_then(Value::as_object_mut)
                && let Some(ib) = l.get("iban").and_then(Value::as_str).map(mask_blake)
            {
                l.insert("iban".into(), json!(ib));
            }
            d.remove("bio");
        }
        Profile::DlsFlsMask => {
            for k in ["secret_kw", "secret_num"] {
                d.remove(k);
            }
            d.insert("code".into(), json!("[REDACTED]"));
            if let Some(items) = d.get_mut("nested_items").and_then(Value::as_array_mut) {
                for item in items {
                    if let Some(o) = item.as_object_mut() {
                        o.remove("secret");
                    }
                }
            }
            if let Some(o) = d.get_mut("obj").and_then(Value::as_object_mut) {
                o.remove("priv_val");
            }
        }
        Profile::FlsInclude => {
            d.retain(|k, _| matches!(k.as_str(), "title" | "tag" | "code" | "amount" | "visible"));
        }
    }
    Some(Value::Object(d))
}

fn gen_requests(
    rng: &mut Rng,
    secret_val: &str,
    secret_num: i64,
    open_idx: &str,
) -> Vec<(&'static str, &'static str, String, Value, bool)> {
    // (tag, method, suffix, body, target_open_idx)
    let mut pool = vec![
        (
            "filter_cache",
            "POST",
            "/_search".to_owned(),
            json!({"size": 0, "query": {"bool": {"filter": [{"term": {"secret_kw": secret_val}}, {"range": {"secret_num": {"gte": secret_num - 10}}}]}}}),
            false,
        ),
        (
            "semantic_doc",
            "GET",
            "/_doc/1".to_owned(),
            Value::Null,
            false,
        ),
        (
            "semantic_fields",
            "POST",
            "/_search".to_owned(),
            json!({"fields": ["bio", "bio_semantic_info"], "sort": [{"amount": "asc"}]}),
            false,
        ),
        (
            "flat_object_root",
            "POST",
            "/_search".to_owned(),
            json!({"size": 0, "query": {"term": {"labels": "DE89-SECRET"}}}),
            false,
        ),
        (
            "alias_mask_pair",
            "POST",
            "/_search".to_owned(),
            json!({"size": 0, "aggs": {"t": {"terms": {"field": "card_alias"}}}}),
            false,
        ),
        (
            "collapse_inner_card",
            "POST",
            "/_search".to_owned(),
            json!({"collapse": {"field": "card", "inner_hits": {"name": "g", "size": 5}}, "sort": [{"amount": "asc"}]}),
            false,
        ),
        (
            "collapse_inner_code",
            "POST",
            "/_search".to_owned(),
            json!({"collapse": {"field": "code", "inner_hits": {"name": "g", "size": 5}}, "sort": [{"amount": "asc"}]}),
            false,
        ),
        (
            "percolate_open",
            "POST",
            format!("/{open_idx}/_search"),
            json!({"query": {"percolate": {"field": "query", "document": {"title": "rust"}}}}),
            true,
        ),
        (
            "percolate_hidden",
            "POST",
            "/_search".to_owned(),
            json!({"query": {"percolate": {"field": "secret_kw", "document": {"title": "rust"}}}}),
            false,
        ),
        ("mapping", "GET", "/_mapping".to_owned(), Value::Null, false),
        (
            "analyze_hidden",
            "POST",
            "/_analyze".to_owned(),
            json!({"field": "secret_kw", "text": "hello world"}),
            false,
        ),
        (
            "agg_geo_centroid_hidden",
            "POST",
            "/_search".to_owned(),
            json!({"size": 0, "aggs": {"a": {"geo_centroid": {"field": "secret_kw"}}}}),
            false,
        ),
        (
            "typed_keys_hidden",
            "POST",
            "/_search?typed_keys=true".to_owned(),
            json!({"size": 0, "aggs": {"t": {"terms": {"field": "secret_num"}}}}),
            false,
        ),
        (
            "profile_agg_hidden",
            "POST",
            "/_search".to_owned(),
            json!({"size": 0, "profile": true, "aggs": {"t": {"terms": {"field": "secret_num"}}}}),
            false,
        ),
        (
            "slice_hidden",
            "POST",
            "/_search".to_owned(),
            json!({"slice": {"id": 0, "max": 2, "field": "secret_num"}}),
            false,
        ),
        (
            "script_fields_hidden",
            "POST",
            "/_search".to_owned(),
            json!({"script_fields": {"x": {"script": "doc['secret_kw'].size()"}}, "sort": [{"amount": "asc"}]}),
            false,
        ),
        (
            "termvectors_nested",
            "POST",
            "/_termvectors/1".to_owned(),
            json!({"fields": ["name"], "term_statistics": true, "field_statistics": true}),
            false,
        ),
        (
            "field_caps",
            "GET",
            "/_field_caps?fields=*".to_owned(),
            Value::Null,
            false,
        ),
        (
            "highlight_all",
            "POST",
            "/_search".to_owned(),
            json!({"query": {"match": {"title": "rust"}}, "highlight": {"fields": {"*": {}}}, "sort": [{"amount": "asc"}]}),
            false,
        ),
        (
            "suggest_hidden",
            "POST",
            "/_search".to_owned(),
            json!({"suggest": {"s": {"text": secret_val, "term": {"field": "secret_kw"}}}}),
            false,
        ),
        (
            "explain_match",
            "POST",
            "/_search".to_owned(),
            json!({"query": {"match": {"title": "rust"}}, "explain": true, "sort": [{"amount": "asc"}]}),
            false,
        ),
        (
            "exists_pub_alias",
            "POST",
            "/_search".to_owned(),
            json!({"query": {"exists": {"field": "pub_alias"}}}),
            false,
        ),
        (
            "sort_pub_alias",
            "POST",
            "/_search".to_owned(),
            json!({"sort": [{"pub_alias": "asc"}]}),
            false,
        ),
        (
            "sql_select",
            "POST",
            "/_plugins/_sql".to_owned(),
            json!({"query": "SELECT title, amount FROM PLACEHOLDER ORDER BY amount ASC"}),
            false,
        ),
        (
            "ppl_search",
            "POST",
            "/_plugins/_ppl".to_owned(),
            json!({"query": "source=PLACEHOLDER | fields title, amount | sort amount"}),
            false,
        ),
    ];
    rng.shuffle(&mut pool);
    let take = 6 + rng.usize(pool.len() - 5);
    pool.truncate(take);
    pool
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn seeded_twin_generator_single_node() {
    let seed_count: u64 = std::env::var("TWIN_GEN_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let start_seed: u64 = std::env::var("TWIN_GEN_START")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let report_mode = std::env::var("TWIN_GEN_REPORT").is_ok_and(|v| v == "1");

    let workers = seed_count.clamp(1, 4) as usize;
    let mut handles = Vec::with_capacity(workers);
    let per_worker = seed_count.div_ceil(workers as u64);

    for w in 0..workers {
        let w_start = start_seed.saturating_add((w as u64).saturating_mul(per_worker));
        let w_end = w_start
            .saturating_add(per_worker)
            .min(start_seed.saturating_add(seed_count));
        if w_start >= w_end {
            continue;
        }
        handles.push(tokio::spawn(async move {
            let server = GenServer::start().await;
            let model_id = server.register_model().await;
            let all_profiles = [
                Profile::Unrestricted,
                Profile::OtherIndexOnly,
                Profile::FlsOtherField,
                Profile::FlsExact,
                Profile::FlsWildcard,
                Profile::FlsRegexOptional,
                Profile::MaskOnly,
                Profile::MaskAliasWeaker,
                Profile::MaskAliasStricter,
                Profile::MaskAllKinds,
                Profile::DlsFlsMask,
                Profile::FlsInclude,
            ];
            let profile_user = |p: Profile| format!("u_{p:?}");
            for p in all_profiles {
                server.add_user(&profile_user(p), role_for(p, "ga_*", "go_*", "gp_*"));
            }
            let mut first_diff: BTreeMap<String, (u64, String)> = BTreeMap::new();
            let mut unexpected = Vec::new();
            for seed in w_start..w_end {
        let mut rng = Rng(seed);
        let ga = format!("ga_{seed}");
        let gp = format!("gp_{seed}");

        let (st, v) = server
            .call(
                "admin",
                "PUT",
                &format!("/{ga}"),
                &twin_mapping(Profile::Unrestricted, &model_id).to_string(),
            )
            .await;
        assert_eq!(st, 200, "create {ga}: {v}");
        let (st, v) = server
            .call(
                "admin",
                "PUT",
                &format!("/{gp}"),
                &json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}, "mappings": {"properties": {"title": {"type": "text"}, "query": {"type": "percolator"}}}}).to_string(),
            )
            .await;
        assert_eq!(st, 200, "create {gp}: {v}");
        let (st, v) = server
            .call(
                "admin",
                "PUT",
                &format!("/{gp}/_doc/q1?refresh=true"),
                &json!({"query": {"match": {"title": "rust"}}}).to_string(),
            )
            .await;
        assert_eq!(st, 201, "perc doc: {v}");

        let secret_val = format!("s{}_1", seed % 100);
        let secret_num = 900 + (rng.usize(50) as i64);
        let docs = [
            json!({
                "title": "rust search engine", "body": "alpha beta", "tag": ["one", "two"],
                "code": "G1", "card": "4111-1111", "secret_kw": secret_val, "secret_num": secret_num,
                "amount": 10, "ts": "2024-01-01T00:00:00Z", "ip": "10.0.0.1",
                "loc": {"lat": 41.0, "lon": 29.0},
                "gs": {"type": "point", "coordinates": [29.0, 41.0]},
                "xs": {"type": "point", "coordinates": [5.0, 5.0]},
                "vec": [1.0, 0.0], "const_kw": "prod",
                "labels": {"env": "prod", "iban": "DE89-SECRET"},
                "nested_items": [{"name": "alpha", "secret": "ns1"}, {"name": "beta", "secret": "ns2"}],
                "name": "alpha", "obj": {"pub_val": "p1", "priv_val": "x1"},
                "comp": {"input": ["rust"]},
                "bio": "Patient Jane Doe SSN 123-45-6789 rust",
                "visible": "yes"
            }),
            json!({
                "title": "query distributed index", "body": "gamma delta", "tag": ["two"],
                "code": "G2", "card": "4222-2222", "secret_kw": "s_other", "secret_num": 500,
                "amount": 20, "ts": "2024-01-02T00:00:00Z", "ip": "10.0.0.2",
                "loc": {"lat": 41.1, "lon": 29.1},
                "gs": {"type": "point", "coordinates": [29.0, 41.0]},
                "xs": {"type": "point", "coordinates": [5.0, 5.0]},
                "vec": [0.0, 1.0], "const_kw": "prod",
                "labels": {"env": "dev", "iban": "DE00-OTHER"},
                "nested_items": [{"name": "gamma", "secret": "ns3"}],
                "name": "gamma", "obj": {"pub_val": "p2", "priv_val": "x2"},
                "comp": {"input": ["query"]},
                "bio": "Routine checkup text rust",
                "visible": "no"
            }),
        ];
        for (i, d) in docs.iter().enumerate() {
            let (st, v) = server
                .call(
                    "admin",
                    "PUT",
                    &format!("/{ga}/_doc/{}?refresh=true", i + 1),
                    &d.to_string(),
                )
                .await;
            assert_eq!(st, 201, "doc {}: {v}", i + 1);
        }

        // Always pick a non-DLS warmer (FlsOtherField or OtherIndexOnly) + 2-3 restricted users.
        let mut users = Vec::new();
        let n_users = 2 + rng.usize(3);
        users.push(if rng.bool() {
            Profile::FlsOtherField
        } else {
            Profile::OtherIndexOnly
        });
        for _ in 1..n_users {
            let idx = rng.usize(ALL_RESTRICTED_PROFILES.len());
            users.push(ALL_RESTRICTED_PROFILES[idx]);
        }
        // Keep warmer first half of the time to warm shared caches deterministically.
        if rng.bool() {
            rng.shuffle(&mut users);
        } else {
            let tail = &mut users[1..];
            rng.shuffle(tail);
        }

        let reqs = gen_requests(&mut rng, &secret_val, secret_num, &gp);

        // Build each user's physical twin index using the pre-seeded profile users.
        let mut twins = Vec::new();
        for (ui, &profile) in users.iter().enumerate() {
            let uname = profile_user(profile);
            let gb = format!("gb_{seed}_{ui}");
            let (st, v) = server
                .call(
                    "admin",
                    "PUT",
                    &format!("/{gb}"),
                    &twin_mapping(profile, &model_id).to_string(),
                )
                .await;
            assert_eq!(st, 200, "create {gb}: {v}");
            for (di, raw) in docs.iter().enumerate() {
                if let Some(td) = twin_doc(raw, profile) {
                    let (st, v) = server
                        .call(
                            "admin",
                            "PUT",
                            &format!("/{gb}/_doc/{}?refresh=true", di + 1),
                            &td.to_string(),
                        )
                        .await;
                    assert_eq!(st, 201, "twin doc {gb}/{}: {v}", di + 1);
                }
            }
            twins.push((uname, gb, profile));
        }

        // Send the exact same request sequence across users in order so shared caches are hit.
        for (tag, method, suffix, body, is_open) in &reqs {
            let body_str = if body.is_null() {
                String::new()
            } else {
                body.to_string()
            };
            for (uname, gb, profile) in &twins {
                let (path_a, path_b, body_a, body_b) = if *is_open {
                    (suffix.clone(), suffix.clone(), body_str.clone(), body_str.clone())
                } else if matches!(*tag, "sql_select" | "ppl_search") {
                    (
                        suffix.clone(),
                        suffix.clone(),
                        body_str.replace("PLACEHOLDER", &ga),
                        body_str.replace("PLACEHOLDER", gb),
                    )
                } else {
                    (
                        format!("/{ga}{suffix}"),
                        format!("/{gb}{suffix}"),
                        body_str.clone(),
                        body_str.clone(),
                    )
                };
                let (sa, mut ra) = server.call(uname, method, &path_a, &body_a).await;
                if is_allowed_refusal(sa, &ra) {
                    continue;
                }
                let (sb, mut rb) = server.call("admin", method, &path_b, &body_b).await;
                normalize(&mut ra, &ga, &gp);
                normalize(&mut rb, gb, &gp);
                if *tag == "mapping" {
                    // Remove twin-only `dynamic: false` used to prevent re-creating hidden `labels`.
                    if let Some(m) = rb
                        .get_mut("TWIN")
                        .and_then(|t| t.get_mut("mappings"))
                        .and_then(Value::as_object_mut)
                    {
                        m.remove("dynamic");
                    }
                }
                if *profile == Profile::DlsFlsMask && *tag == "explain_match" {
                    // BM25 N/idf in _explanation includes DLS-filtered docs, matching OpenSearch.
                    continue;
                }
                if *profile == Profile::MaskAllKinds {
                    // Numeric masked field holds "[REDACTED]" in _source while physical twin omits it.
                    if let Some(src) = ra.get_mut("_source").and_then(Value::as_object_mut) {
                        src.remove("secret_num");
                    }
                    if let Some(hits) = ra
                        .get_mut("hits")
                        .and_then(|h| h.get_mut("hits"))
                        .and_then(Value::as_array_mut)
                    {
                        for h in hits {
                            if let Some(src) = h.get_mut("_source").and_then(Value::as_object_mut) {
                                src.remove("secret_num");
                            }
                        }
                    }
                }
                if sa != sb || ra != rb {
                    let key = format!("{tag}:{profile:?}");
                    let mut paths = Vec::new();
                    first_diffs("", &ra, &rb, &mut paths);
                    let detail = format!("status {sa} vs {sb} | {}", paths.join(" ; "));
                    if report_mode {
                        first_diff.entry(key).or_insert((seed, detail));
                    } else {
                        unexpected.push(format!("seed={seed} [{key}] {detail}"));
                    }
                }
            }
        }

        let mut to_del = vec![ga, gp];
        for (_, gb, _) in twins {
            to_del.push(gb);
        }
        let _ = server
            .call("admin", "DELETE", &format!("/{}", to_del.join(",")), "")
            .await;
            }
            server.stop().await;
            (first_diff, unexpected)
        }));
    }

    let mut first_diff: BTreeMap<String, (u64, String)> = BTreeMap::new();
    let mut unexpected = Vec::new();
    for handle in handles {
        let (fd, un) = handle.await.expect("twin worker");
        for (k, v) in fd {
            first_diff.entry(k).or_insert(v);
        }
        unexpected.extend(un);
    }

    if report_mode {
        let mut lines = Vec::new();
        for (k, (seed, detail)) in &first_diff {
            let short = if detail.len() > 600 {
                &detail[..600]
            } else {
                detail
            };
            lines.push(format!("seed={seed} [{k}] {short}"));
        }
        eprintln!(
            "=== TWIN_GEN_REPORT ({} distinct diffs across {seed_count} seeds) ===\n{}",
            first_diff.len(),
            lines.join("\n")
        );
        return;
    }

    assert!(
        unexpected.is_empty(),
        "seeded_twin_generator_single_node failed ({} diffs across {seed_count} seeds):\n{}",
        unexpected.len(),
        unexpected
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Creates `index` from `mapping` and fills it with `docs`, one segment for each chunk.
async fn fill(server: &GenServer, index: &str, mapping: Value, docs: &[(usize, Value)]) {
    let (st, v) = server
        .call("admin", "PUT", &format!("/{index}"), &mapping.to_string())
        .await;
    assert_eq!(st, 200, "create {index}: {v}");
    for chunk in docs.chunks(twin_paths::SEGMENT_DOCS) {
        let mut body = String::new();
        for (id, doc) in chunk {
            body.push_str(&format!("{{\"index\":{{\"_id\":\"{id}\"}}}}\n{doc}\n"));
        }
        let (st, v) = server
            .call(
                "admin",
                "POST",
                &format!("/{index}/_bulk?refresh=true"),
                &body,
            )
            .await;
        assert!(st == 200 && v["errors"] == false, "bulk {index}: {v}");
    }
}

/// The documents of the index, or of its twin under `rules`.
fn path_docs(rules: Option<&twin_paths::Rules>) -> Vec<(usize, Value)> {
    (0..twin_paths::DOCS)
        .filter_map(|i| {
            let doc = twin_paths::doc(i);
            match rules {
                Some(rules) => twin_paths::twin_doc(doc, rules).map(|doc| (i, doc)),
                None => Some((i, doc)),
            }
        })
        .collect()
}

/// Bucket trees, pattern queries, nested queries and percolation under random rules.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn seeded_twin_paths_single_node() {
    let env = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    };
    let seed_count = env("TWIN_GEN_SEEDS", 6);
    let start_seed = env("TWIN_GEN_START", 1);
    let workers = seed_count.clamp(1, 4);
    let mut handles = Vec::new();
    for worker in 0..workers {
        handles.push(tokio::spawn(async move {
            let server = GenServer::start().await;
            let ga = "pa".to_owned();
            fill(&server, &ga, twin_paths::mapping(None), &path_docs(None)).await;
            let mut diffs = BTreeMap::new();
            for seed in (start_seed + worker..start_seed + seed_count).step_by(workers as usize) {
                let mut rng = twin_paths::Rng(seed);
                let rules = twin_paths::Rules::random(&mut rng);
                let user = format!("paths_{seed}");
                let gp = format!("pp_{seed}");
                server.add_user(
                    &user,
                    json!({
                        "cluster_permissions": ["cluster_composite_ops"],
                        "index_permissions": [rules.index_permission(&[&ga, &gp], &json!(["read"]))]
                    }),
                );
                let (gb, gq) = (format!("pb_{seed}"), format!("pq_{seed}"));
                fill(
                    &server,
                    &gb,
                    twin_paths::mapping(Some(&rules)),
                    &path_docs(Some(&rules)),
                )
                .await;
                let stored = twin_paths::stored_queries(&rules, false);
                fill(&server, &gp, twin_paths::percolator_mapping(None), &stored).await;
                let stored = twin_paths::stored_queries(&rules, true);
                let twin_mapping = twin_paths::percolator_mapping(Some(&rules));
                fill(&server, &gq, twin_mapping, &stored).await;
                for request in twin_paths::requests(&mut rng, &rules) {
                    let (index, twin) = if request.percolator {
                        (&gp, &gq)
                    } else {
                        (&ga, &gb)
                    };
                    let body = request.body.to_string();
                    let search = format!("/{index}/_search");
                    // The unrestricted answer goes first, so that anything kept from it is there.
                    server.call("admin", "POST", &search, &body).await;
                    let (sa, mut a) = server.call(&user, "POST", &search, &body).await;
                    let twin_body = twin_paths::twin_body(&request.body, &rules).to_string();
                    let (sb, mut b) = server
                        .call("admin", "POST", &format!("/{twin}/_search"), &twin_body)
                        .await;
                    twin_paths::normalize(&mut a, index, &rules);
                    twin_paths::normalize(&mut b, twin, &rules);
                    if sa != sb || (sa == 200 && a != b) {
                        let mut at = Vec::new();
                        twin_paths::differences("", &a, &b, &mut at);
                        diffs.entry((seed, request.tag)).or_insert_with(|| {
                            format!(
                                "seed={seed} [{}] {sa} vs {sb} | {at:?} | {rules:?} | {body}",
                                request.tag
                            )
                        });
                    }
                }
                let _ = server
                    .call("admin", "DELETE", &format!("/{gb},{gp},{gq}"), "")
                    .await;
            }
            server.stop().await;
            diffs.into_values().collect::<Vec<_>>()
        }));
    }
    let mut diffs = Vec::new();
    for handle in handles {
        diffs.extend(handle.await.expect("twin worker"));
    }
    let shown = env("TWIN_GEN_SHOWN", 12) as usize;
    assert!(
        diffs.is_empty(),
        "{} differences across {seed_count} seeds:\n{}",
        diffs.len(),
        diffs
            .iter()
            .take(shown)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
