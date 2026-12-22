//! Integration tests for `PluginRouter`, `PluginRegistry`, lifecycle hooks, WASM descriptor
//! registration, and compile-time feature-flag counts.

#![deny(unsafe_code)]

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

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

use quorix_common::{BoxFuture, QuorixError, SecurityContext};
use quorix_plugins::{
    OFFICIAL_PLUGIN_COUNT, OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRegistry,
    PluginRequest, PluginResponse, PluginRoute, PluginRouter,
};

struct TestPlugin {
    meta: PluginMetadata,
    routes: Vec<PluginRoute>,
    started: AtomicBool,
    stopped: AtomicBool,
    restored: Mutex<Vec<String>>,
}

impl TestPlugin {
    fn new(name: &str, component: &str, route_pattern: &str) -> Self {
        Self {
            meta: PluginMetadata {
                name: name.to_owned(),
                component: component.to_owned(),
                version: OPENSEARCH_COMPAT_VERSION.to_owned(),
                description: format!("{name} test plugin"),
                kind: PluginKind::CompiledIn,
                feature_flag: Some(format!("plugin-{name}")),
                namespaces: vec!["/_plugins/_custom".to_owned()],
                classname: format!("io.quorix.test.{name}"),
                extended_plugins: Vec::new(),
                has_native_controller: false,
            },
            routes: vec![PluginRoute::new(
                "GET",
                route_pattern,
                format!("{name}.get"),
            )],
            started: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
            restored: Mutex::new(Vec::new()),
        }
    }
}

impl PluginRouter for TestPlugin {
    fn metadata(&self) -> PluginMetadata {
        self.meta.clone()
    }

    fn routes(&self) -> Vec<PluginRoute> {
        self.routes.clone()
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        _sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move {
            let id = req
                .path_params
                .get("id")
                .map_or("none", String::as_str)
                .to_owned();
            let body = format!("{{\"plugin\":\"{}\",\"id\":\"{id}\"}}", self.meta.name);
            Ok(PluginResponse::json(200, body.into_bytes()))
        })
    }

    fn on_start(&self) -> BoxFuture<'_, Result<(), QuorixError>> {
        self.started.store(true, Ordering::SeqCst);
        Box::pin(async { Ok(()) })
    }

    fn on_shutdown(&self) -> BoxFuture<'_, Result<(), QuorixError>> {
        self.stopped.store(true, Ordering::SeqCst);
        Box::pin(async { Ok(()) })
    }

    fn post_restore_hook<'a>(
        &'a self,
        index_name: &'a str,
    ) -> BoxFuture<'a, Result<(), QuorixError>> {
        let mut restored = self
            .restored
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        restored.push(index_name.to_owned());
        Box::pin(async { Ok(()) })
    }
}

fn expected_compiled_plugin_count() -> usize {
    let mut count = 0usize;
    if cfg!(feature = "plugin-ism") {
        count += 1;
    }
    if cfg!(feature = "plugin-alerting") {
        // Registers both opensearch-alerting and opensearch-notifications.
        count += 2;
    }
    if cfg!(feature = "plugin-ad") {
        count += 1;
    }
    if cfg!(feature = "plugin-rollups") {
        count += 1;
    }
    if cfg!(feature = "plugin-ltr") {
        count += 1;
    }
    if cfg!(feature = "plugin-relevance") {
        count += 1;
    }
    if cfg!(feature = "plugin-flow") {
        count += 1;
    }
    if cfg!(feature = "plugin-geo") {
        count += 1;
    }
    if cfg!(feature = "plugin-obs") {
        count += 1;
    }
    if cfg!(feature = "plugin-secana") {
        count += 1;
    }
    if cfg!(feature = "plugin-wasm") {
        count += 1;
    }
    count
}

#[test]
fn compiled_plugins_match_enabled_feature_flags() {
    let registry = PluginRegistry::with_compiled_plugins();
    let expected = expected_compiled_plugin_count();
    assert_eq!(registry.plugin_count(), expected);
    if cfg!(feature = "all-plugins") {
        assert_eq!(registry.plugin_count(), OFFICIAL_PLUGIN_COUNT);
        let components: Vec<String> = registry
            .list_plugins()
            .into_iter()
            .map(|m| m.component)
            .collect();
        for required in [
            "opensearch-index-management",
            "opensearch-alerting",
            "opensearch-notifications",
            "opensearch-anomaly-detection",
            "opensearch-rollup",
            "opensearch-ltr",
            "opensearch-search-relevance",
            "opensearch-flow-framework",
            "opensearch-geospatial",
            "opensearch-observability",
            "opensearch-security-analytics",
            "quorix-wasm-host",
        ] {
            assert!(
                components.iter().any(|c| c == required),
                "missing component {required} in {components:?}"
            );
        }
    }
}

#[test]
fn route_dispatch_priority_and_lifecycle_hooks() {
    block_on(async {
        let registry = PluginRegistry::new();
        let exact = Arc::new(TestPlugin::new(
            "exact",
            "custom-exact",
            "/_plugins/_custom/items/special",
        ));
        let param = Arc::new(TestPlugin::new(
            "param",
            "custom-param",
            "/_plugins/_custom/items/{id}",
        ));
        let wildcard = Arc::new(TestPlugin::new(
            "wild",
            "custom-wild",
            "/_plugins/_custom/*",
        ));

        registry.register(Arc::clone(&wildcard) as Arc<dyn PluginRouter>);
        registry.register(Arc::clone(&param) as Arc<dyn PluginRouter>);
        registry.register(Arc::clone(&exact) as Arc<dyn PluginRouter>);

        registry.start_all().await.expect("start_all");
        assert!(exact.started.load(Ordering::SeqCst));
        assert!(param.started.load(Ordering::SeqCst));
        assert!(wildcard.started.load(Ordering::SeqCst));

        registry
            .run_post_restore_hooks("logs-2026")
            .await
            .expect("post_restore_hook");
        assert_eq!(
            exact
                .restored
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_slice(),
            ["logs-2026"]
        );

        let sec = SecurityContext::unrestricted();

        // Exact route wins over parameterized and wildcard.
        let resp = registry
            .dispatch(
                PluginRequest {
                    method: "GET".to_owned(),
                    path: "/_plugins/_custom/items/special".to_owned(),
                    ..PluginRequest::default()
                },
                &sec,
            )
            .await
            .expect("matched exact")
            .expect("ok exact");
        assert_eq!(resp.status, 200);
        assert_eq!(
            std::str::from_utf8(&resp.body).expect("utf8"),
            r#"{"plugin":"exact","id":"none"}"#
        );

        // Parameterized route wins over wildcard and captures path param.
        let resp = registry
            .dispatch(
                PluginRequest {
                    method: "GET".to_owned(),
                    path: "/_plugins/_custom/items/alpha".to_owned(),
                    ..PluginRequest::default()
                },
                &sec,
            )
            .await
            .expect("matched param")
            .expect("ok param");
        assert_eq!(resp.status, 200);
        assert_eq!(
            std::str::from_utf8(&resp.body).expect("utf8"),
            r#"{"plugin":"param","id":"alpha"}"#
        );

        // Wildcard catches other subpaths.
        let resp = registry
            .dispatch(
                PluginRequest {
                    method: "GET".to_owned(),
                    path: "/_plugins/_custom/other/subpath".to_owned(),
                    ..PluginRequest::default()
                },
                &sec,
            )
            .await
            .expect("matched wild")
            .expect("ok wild");
        assert_eq!(resp.status, 200);
        assert!(
            std::str::from_utf8(&resp.body)
                .expect("utf8")
                .contains("wild")
        );

        // Unmatched route returns None.
        assert!(
            registry
                .dispatch(
                    PluginRequest {
                        method: "GET".to_owned(),
                        path: "/_plugins/_unknown/path".to_owned(),
                        ..PluginRequest::default()
                    },
                    &sec,
                )
                .await
                .is_none()
        );

        registry.shutdown_all().await.expect("shutdown_all");
        assert!(exact.stopped.load(Ordering::SeqCst));
        assert!(param.stopped.load(Ordering::SeqCst));
        assert!(wildcard.stopped.load(Ordering::SeqCst));
    });
}

#[test]
fn wasm_descriptor_registration_and_scaffold_response() {
    block_on(async {
        let registry = PluginRegistry::new();
        registry.register_wasm_descriptor(
            PluginMetadata {
                name: "my-wasm".to_owned(),
                component: "quorix-wasm-example".to_owned(),
                version: "0.1.0".to_owned(),
                description: "Example WASM plugin".to_owned(),
                kind: PluginKind::CompiledIn, // overridden to Wasm by register_wasm_descriptor
                feature_flag: None,
                namespaces: vec!["/_plugins/_wasm_example".to_owned()],
                classname: "io.quorix.wasm.Example".to_owned(),
                extended_plugins: Vec::new(),
                has_native_controller: false,
            },
            vec![PluginRoute::new(
                "POST",
                "/_plugins/_wasm_example/run",
                "wasm.example.run",
            )],
        );

        let list = registry.list_plugins();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].kind, PluginKind::Wasm);
        assert_eq!(list[0].feature_flag.as_deref(), Some("plugin-wasm"));

        let sec = SecurityContext::unrestricted();
        let resp = registry
            .dispatch(
                PluginRequest {
                    method: "POST".to_owned(),
                    path: "/_plugins/_wasm_example/run".to_owned(),
                    ..PluginRequest::default()
                },
                &sec,
            )
            .await
            .expect("matched wasm route")
            .expect("ok");
        assert_eq!(resp.status, 501);
        let body = std::str::from_utf8(&resp.body).expect("utf8");
        assert!(body.contains("not_implemented_exception"));
        assert!(body.contains("quorix-wasm-example"));
    });
}
