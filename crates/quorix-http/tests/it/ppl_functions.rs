//! OpenSearch 3.10.1 PPL function behavior and error handling over HTTP.
//!
//! Expected values and types were recorded from OpenSearch 3.10.1 (`plugins.calcite.enabled=true`).

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

struct Node {
    addr: SocketAddr,
    handle: Option<ServerHandle>,
}

impl Node {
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
        let engine = SingleNodeEngine::new().expect("engine");
        let handler = Arc::new(UnifiedHttpHandler::new(
            engine,
            NodeHandshakeInfo::default(),
        ));
        let server = QuorixHttpServer::bind(
            HttpServerConfig::default()
                .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)),
            breakers,
        )
        .await
        .expect("bind");
        let addr = server.local_addr();
        let handle = server.start(handler);
        Self {
            addr,
            handle: Some(handle),
        }
    }

    async fn call(&self, method: &str, target: &str, body: &str) -> (u16, Value) {
        let mut stream = TcpStream::connect(self.addr).await.expect("connect");
        let mut req = format!(
            "{method} {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
             Content-Type: application/json\r\n"
        );
        if !body.is_empty() || matches!(method, "POST" | "PUT") {
            req.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).await.expect("write head");
        if !body.is_empty() {
            stream.write_all(body.as_bytes()).await.expect("write body");
        }
        stream.flush().await.expect("flush");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.expect("read");
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("http separator");
        let head = String::from_utf8_lossy(&raw[..split]);
        let status: u16 = head
            .lines()
            .next()
            .expect("status line")
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("numeric status");
        let value = serde_json::from_slice(&raw[split + 4..]).unwrap_or(Value::Null);
        (status, value)
    }

    async fn stop(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

#[tokio::test]
async fn ppl_functions_and_empty_mapped_fields_table() {
    let node = Node::start().await;
    let mapping = json!({
        "mappings": {
            "properties": {
                "a": {"type": "keyword"},
                "b": {"type": "keyword"},
                "s": {"type": "keyword"},
                "v": {"type": "double"},
                "n": {"type": "long"},
                "ts": {"type": "date"},
                "ip": {"type": "ip"},
                "js": {"type": "keyword"}
            }
        }
    });
    let (st, v) = node.call("PUT", "/t", &mapping.to_string()).await;
    assert_eq!(st, 200, "{v}");
    let docs = [
        (
            "1",
            json!({
                "a": "x",
                "s": "  Hello World  ",
                "v": -1.75,
                "n": 10,
                "ts": "2025-03-15T14:30:45Z",
                "ip": "10.0.0.42",
                "js": r#"{"k":"val","arr":[1,2,3]}"#
            }),
        ),
        (
            "2",
            json!({
                "a": "y",
                "s": "foo,bar,baz",
                "v": 2.25,
                "n": 20,
                "ts": "2025-03-17T08:00:00Z",
                "ip": "192.168.1.5",
                "js": "not-json"
            }),
        ),
    ];
    for (id, doc) in docs {
        let (st, v) = node
            .call(
                "PUT",
                &format!("/t/_doc/{id}?refresh=true"),
                &doc.to_string(),
            )
            .await;
        assert_eq!(st, 201, "{v}");
    }

    let (st, v) = node.call("PUT", "/t_empty", &mapping.to_string()).await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = node.call("PUT", "/t_2", &mapping.to_string()).await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = node
        .call("PUT", "/t_2/_doc/1?refresh=true", r#"{"a":"z","n":5}"#)
        .await;
    assert_eq!(st, 201, "{v}");

    // Mapped field with no values reads as null on single-index and wildcard queries.
    let (st, res) = node
        .call(
            "POST",
            "/_plugins/_ppl",
            &json!({"query": "source=t | where isnull(b) | fields a, b | sort + a"}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    assert_eq!(res["datarows"], json!([["x", null], ["y", null]]), "{res}");

    let (st, res) = node
        .call(
            "POST",
            "/_plugins/_ppl",
            &json!({"query": "source=t* | where isnull(b) | fields a, b | sort + a"}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    assert_eq!(
        res["datarows"],
        json!([["x", null], ["y", null], ["z", null]]),
        "{res}"
    );

    let cases: &[(&str, &str, Value)] = &[
        // Math (values and OpenSearch 3.10.1 schema types)
        (
            "source=t | where a = 'x' | eval r = abs(v) | fields r",
            "double",
            json!([[1.75]]),
        ),
        (
            "source=t | where a = 'x' | eval r = abs('abc') | fields r",
            "double",
            json!([[null]]),
        ),
        (
            "source=t | where a = 'x' | eval r = round(v) | fields r",
            "double",
            json!([[-2.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = round(v, 1) | fields r",
            "double",
            json!([[-1.8]]),
        ),
        (
            "source=t | where a = 'x' | eval r = ceil(v) | fields r",
            "double",
            json!([[-1.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = ceil(n) | fields r",
            "bigint",
            json!([[10]]),
        ),
        (
            "source=t | where a = 'x' | eval r = floor(v) | fields r",
            "double",
            json!([[-2.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = floor(n) | fields r",
            "bigint",
            json!([[10]]),
        ),
        (
            "source=t | where a = 'x' | eval r = sqrt(16) | fields r",
            "double",
            json!([[4.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = pow(2, 3) | fields r",
            "double",
            json!([[8.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = mod(n, 4) | fields r",
            "bigint",
            json!([[2]]),
        ),
        (
            "source=t | where a = 'x' | eval r = sign(v) | fields r",
            "double",
            json!([[-1.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = sign(n) | fields r",
            "bigint",
            json!([[1]]),
        ),
        (
            "source=t | where a = 'x' | eval r = log10(100) | fields r",
            "double",
            json!([[2.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = log2(8) | fields r",
            "double",
            json!([[3.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = log2(-1) | fields r",
            "double",
            json!([[null]]),
        ),
        (
            "source=t | where a = 'x' | eval r = log(1, 10) | fields r",
            "double",
            json!([[null]]),
        ),
        (
            "source=t | where a = 'x' | eval r = exp(0) | fields r",
            "double",
            json!([[1.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = atan(1, 2) | fields r",
            "double",
            json!([[0.4636476090008061]]),
        ),
        (
            "source=t | where a = 'x' | eval r = conv('ff', 16, 10) | fields r",
            "string",
            json!([["255"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = crc32('hello') | fields r",
            "bigint",
            json!([[907060870]]),
        ),
        (
            "source=t | where a = 'x' | eval r = md5('hello') | fields r",
            "string",
            json!([["5d41402abc4b2a76b9719d911017c592"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = sha1('hello') | fields r",
            "string",
            json!([["aaf4c61ddcc5e8a2dabede0f3b482cd9aea9434d"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = sha2('hello', 256) | fields r",
            "string",
            json!([["2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"]]),
        ),
        // String
        (
            "source=t | where a = 'x' | eval r = lower(trim(s)) | fields r",
            "string",
            json!([["hello world"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = upper(trim(s)) | fields r",
            "string",
            json!([["HELLO WORLD"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = ltrim('  hi') | fields r",
            "string",
            json!([["hi"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = rtrim('hi  ') | fields r",
            "string",
            json!([["hi"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = length('abc') | fields r",
            "int",
            json!([[3]]),
        ),
        (
            "source=t | where a = 'x' | eval r = concat('a', b) | fields r",
            "string",
            json!([[null]]),
        ),
        (
            "source=t | where a = 'x' | eval r = concat_ws('-', 'a', b, 'c') | fields r",
            "string",
            json!([["a-c"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = substring('abcdef', 0, 2) | fields r",
            "string",
            json!([["a"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = substring('abcdef', -2, 2) | fields r",
            "string",
            json!([[""]]),
        ),
        (
            "source=t | where a = 'x' | eval r = left('abcdef', 3) | fields r",
            "string",
            json!([["abc"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = right('abcdef', 3) | fields r",
            "string",
            json!([["def"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = reverse('abc') | fields r",
            "string",
            json!([["cba"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = locate('o', 'hello') | fields r",
            "int",
            json!([[5]]),
        ),
        (
            "source=t | where a = 'x' | eval r = position('lo', 'hello') | fields r",
            "int",
            json!([[4]]),
        ),
        (
            "source=t | where a = 'x' | eval r = strcmp('a', 'b') | fields r",
            "int",
            json!([[-1]]),
        ),
        (
            "source=t | where a = 'x' | eval r = ascii('A') | fields r",
            "int",
            json!([[65]]),
        ),
        (
            "source=t | where a = 'y' | eval r = split(s, ',') | fields r",
            "array",
            json!([[["foo", "bar", "baz"]]]),
        ),
        (
            "source=t | where a = 'x' | eval r = split('ab', '') | fields r",
            "array",
            json!([[["a", "b"]]]),
        ),
        (
            "source=t | where a = 'x' | eval r = regexp_replace('a1b2', '[0-9]', '#') | fields r",
            "string",
            json!([["a#b#"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = regexp_match('abc123', '^abc[0-9]+$') | fields r",
            "boolean",
            json!([[true]]),
        ),
        // Date & time
        (
            "source=t | where a = 'x' | eval r = date(ts) | fields r",
            "date",
            json!([["2025-03-15"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = year(ts) | fields r",
            "int",
            json!([[2025]]),
        ),
        (
            "source=t | where a = 'x' | eval r = month(ts) | fields r",
            "int",
            json!([[3]]),
        ),
        (
            "source=t | where a = 'x' | eval r = day(ts) | fields r",
            "int",
            json!([[15]]),
        ),
        (
            "source=t | where a = 'x' | eval r = week(ts) | fields r",
            "int",
            json!([[10]]),
        ),
        (
            "source=t | where a = 'x' | eval r = dayname(ts) | fields r",
            "string",
            json!([["Saturday"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = datediff('2025-03-17', ts) | fields r",
            "bigint",
            json!([[2]]),
        ),
        (
            "source=t | where a = 'x' | eval r = date_format(ts, '%Y/%m/%d') | fields r",
            "string",
            json!([["2025/03/15"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = last_day(ts) | fields r",
            "date",
            json!([["2025-03-31"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = from_unixtime(0) | fields r",
            "timestamp",
            json!([["1970-01-01 00:00:00"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = from_days(739690) | fields r",
            "date",
            json!([["2025-03-15"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = sec_to_time(3661) | fields r",
            "time",
            json!([["01:01:01"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = unix_timestamp('2025-03-15 14:30:45') | fields r",
            "double",
            json!([[1742049045.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = timestampdiff(DAY, '2025-03-15', '2025-03-17') | fields r",
            "bigint",
            json!([[2]]),
        ),
        (
            "source=t | where a = 'x' | eval r = isnotnull(now()) | fields r",
            "boolean",
            json!([[true]]),
        ),
        // Conditional / type / JSON / IP
        (
            "source=t | where a = 'x' | eval r = ifnull(b, 'fallback') | fields r",
            "string",
            json!([["fallback"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = nullif(a, 'x') | fields r",
            "string",
            json!([[null]]),
        ),
        (
            "source=t | where a = 'x' | eval r = isblank('   ') | fields r",
            "boolean",
            json!([[true]]),
        ),
        (
            "source=t | where a = 'x' | eval r = isblank('\t') | fields r",
            "boolean",
            json!([[false]]),
        ),
        (
            "source=t | where a = 'x' | eval r = isempty('') | fields r",
            "boolean",
            json!([[true]]),
        ),
        (
            "source=t | where a = 'x' | eval r = ispresent(a) | fields r",
            "boolean",
            json!([[true]]),
        ),
        (
            "source=t | where a = 'x' | eval r = typeof(n) | fields r",
            "string",
            json!([["BIGINT"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = typeof(b) | fields r",
            "string",
            json!([["STRING"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = tonumber('ff', 16) | fields r",
            "double",
            json!([[255.0]]),
        ),
        (
            "source=t | where a = 'x' | eval r = json_valid(js) | fields r",
            "boolean",
            json!([[true]]),
        ),
        (
            "source=t | where a = 'y' | eval r = json_valid(js) | fields r",
            "boolean",
            json!([[false]]),
        ),
        (
            "source=t | where a = 'x' | eval r = json_extract(js, '$.k') | fields r",
            "string",
            json!([["val"]]),
        ),
        (
            "source=t | where a = 'x' | eval r = json_keys(js) | fields r",
            "string",
            json!([[r#"["k","arr"]"#]]),
        ),
        (
            "source=t | where a = 'x' | eval r = json_array_length(json_extract(js, '$.arr')) | fields r",
            "int",
            json!([[3]]),
        ),
        (
            "source=t | where a = 'x' | eval r = cidrmatch(ip, '10.0.0.0/8') | fields r",
            "boolean",
            json!([[true]]),
        ),
        (
            "source=t | where a = 'y' | eval r = cidrmatch(ip, '10.0.0.0/8') | fields r",
            "boolean",
            json!([[false]]),
        ),
        // Aggregates & empty input
        ("source=t | stats c() as cnt", "bigint", json!([[2]])),
        (
            "source=t | stats var_pop(n) as vp",
            "double",
            json!([[25.0]]),
        ),
        (
            "source=t | stats var_samp(n) as vs",
            "double",
            json!([[50.0]]),
        ),
        (
            "source=t | stats stddev_pop(n) as sp",
            "double",
            json!([[5.0]]),
        ),
        ("source=t | stats median(n) as m", "bigint", json!([[20]])),
        (
            "source=t | stats percentile(n, 50) as p",
            "bigint",
            json!([[20]]),
        ),
        (
            "source=t | stats values(a) as vals",
            "array",
            json!([[["x", "y"]]]),
        ),
        (
            "source=t_empty | stats count() as cnt",
            "bigint",
            json!([[0]]),
        ),
        ("source=t_empty | stats sum(n) as s", "bigint", json!([[0]])),
        (
            "source=t_empty | stats avg(n) as av",
            "double",
            json!([[null]]),
        ),
        (
            "source=t_empty | stats median(n) as m",
            "bigint",
            json!([[0]]),
        ),
        (
            "source=t_empty | stats list(a) as l",
            "array",
            json!([[null]]),
        ),
        (
            "source=t_empty | stats values(a) as vs",
            "array",
            json!([[null]]),
        ),
    ];

    for (query, want_type, want_rows) in cases {
        let (st, res) = node
            .call(
                "POST",
                "/_plugins/_ppl",
                &json!({"query": query}).to_string(),
            )
            .await;
        assert_eq!(st, 200, "query [{query}] failed: {res}");
        assert_eq!(
            res["schema"][0]["type"], *want_type,
            "query [{query}] type mismatch: {res}"
        );
        assert_eq!(
            res["datarows"], *want_rows,
            "query [{query}] mismatch: {res}"
        );
    }

    // eventstats sum preserves integral type
    let (st, res) = node
        .call(
            "POST",
            "/_plugins/_ppl",
            &json!({"query": "source=t | sort + a | eventstats sum(n) as e | fields a, e"})
                .to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    assert_eq!(res["schema"][1]["type"], "bigint", "{res}");
    assert_eq!(res["datarows"], json!([["x", 30], ["y", 30]]), "{res}");

    node.stop().await;
}

#[tokio::test]
async fn unknown_or_invalid_functions_return_error_on_ppl_and_sql() {
    let node = Node::start().await;
    let mapping = json!({
        "mappings": {
            "properties": {
                "a": {"type": "keyword"},
                "n": {"type": "long"}
            }
        }
    });
    let (st, v) = node.call("PUT", "/t", &mapping.to_string()).await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = node
        .call("PUT", "/t/_doc/1?refresh=true", r#"{"a":"hello","n":5}"#)
        .await;
    assert_eq!(st, 201, "{v}");

    let ppl_errors: &[(&str, &str, &str)] = &[
        (
            "source=t | eval x = nosuchfunction(n) | fields x",
            "SemanticCheckException",
            "nosuchfunction",
        ),
        (
            "source=t | where nosuchfunction(n) | fields a",
            "SemanticCheckException",
            "nosuchfunction",
        ),
        (
            "source=t | eval x = abs(1, 2) | fields x",
            "SemanticCheckException",
            "abs",
        ),
        (
            "source=t | eval x = round(1, 2, 3) | fields x",
            "SemanticCheckException",
            "round",
        ),
        (
            "source=t | eval x = now(1) | fields x",
            "SemanticCheckException",
            "now",
        ),
        (
            "source=t | eval x = ln(-1) | fields x",
            "IllegalArgumentException",
            "logarithm",
        ),
        (
            "source=t | eval x = conv('ff', 1, 10) | fields x",
            "NumberFormatException",
            "radix",
        ),
        (
            "source=t | eval x = ceil('abc') | fields x",
            "NumberFormatException",
            "abc",
        ),
        (
            "source=t | eval x = cidrmatch('not-ip', '10.0.0.0/8') | fields x",
            "SemanticCheckException",
            "IP address",
        ),
        (
            "source=t | eval x = if(a, 'yes', 'no') | fields x",
            "ExpressionEvaluationException",
            "BOOLEAN",
        ),
        (
            "source=t | stats bogus_agg(n)",
            "SemanticCheckException",
            "bogus_agg",
        ),
        (
            "source=t | stats percentile(n)",
            "SemanticCheckException",
            "percentile",
        ),
        (
            "source=t | stats percentile(n, 150)",
            "SemanticCheckException",
            "percentile",
        ),
    ];
    for (query, want_type, needle) in ppl_errors {
        let (st, res) = node
            .call(
                "POST",
                "/_plugins/_ppl",
                &json!({"query": query}).to_string(),
            )
            .await;
        assert_eq!(st, 400, "ppl [{query}]: {res}");
        assert_eq!(res["status"], 400, "ppl [{query}]: {res}");
        assert_eq!(res["error"]["type"], *want_type, "ppl [{query}]: {res}");
        let reason = res["error"]["reason"].as_str().unwrap_or("");
        assert!(
            reason
                .to_ascii_lowercase()
                .contains(&needle.to_ascii_lowercase()),
            "ppl [{query}] missing [{needle}]: {res}"
        );
    }

    let sql_errors = [
        ("SELECT nosuchfunction(n) FROM t", "nosuchfunction"),
        ("SELECT abs(1, 2) FROM t", "abs"),
    ];
    for (query, needle) in sql_errors {
        let (st, res) = node
            .call(
                "POST",
                "/_plugins/_sql",
                &json!({"query": query}).to_string(),
            )
            .await;
        assert_eq!(st, 400, "sql [{query}]: {res}");
        assert_eq!(res["status"], 400, "sql [{query}]: {res}");
        let reason = res["error"]["reason"].as_str().unwrap_or("");
        assert!(
            reason
                .to_ascii_lowercase()
                .contains(&needle.to_ascii_lowercase()),
            "sql [{query}] missing [{needle}]: {res}"
        );
    }

    node.stop().await;
}
