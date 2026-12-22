//! `GeospatialPluginRouter` implementing all 8 OpenSearch 3.10.1 Geospatial REST routes.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{BoxFuture, QuorixError, SecurityContext};

use super::ip2geo::{GeoIpRecord, GeospatialEngine, Ip2GeoTable};
use super::json::{GeoJson, parse_json};
use crate::router::{
    OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest, PluginResponse,
    PluginRoute, PluginRouter,
};

/// All 8 OpenSearch 3.10.1 Geospatial REST operations matching `routes_table.rs`.
pub const GEOSPATIAL_API_OPERATIONS: &[(&str, &str, &str)] = &[
    (
        "GET",
        "/_plugins/geospatial/_upload/stats",
        "geospatial.get_upload_stats.0",
    ),
    (
        "POST",
        "/_plugins/geospatial/geojson/_upload",
        "geospatial.geojson_upload_post.0",
    ),
    (
        "PUT",
        "/_plugins/geospatial/geojson/_upload",
        "geospatial.geojson_upload_put.0",
    ),
    (
        "GET",
        "/_plugins/geospatial/ip2geo/datasource",
        "geospatial.get_ip2geo_datasource.0",
    ),
    (
        "GET",
        "/_plugins/geospatial/ip2geo/datasource/{name}",
        "geospatial.get_ip2geo_datasource.1",
    ),
    (
        "PUT",
        "/_plugins/geospatial/ip2geo/datasource/{name}",
        "geospatial.put_ip2geo_datasource.0",
    ),
    (
        "DELETE",
        "/_plugins/geospatial/ip2geo/datasource/{name}",
        "geospatial.delete_ip2geo_datasource.0",
    ),
    (
        "PUT",
        "/_plugins/geospatial/ip2geo/datasource/{name}/_settings",
        "geospatial.put_ip2geo_datasource_settings.0",
    ),
];

/// [`PluginRouter`] implementation for `opensearch-geospatial`.
pub struct GeospatialPluginRouter {
    engine: Arc<GeospatialEngine>,
}

impl Default for GeospatialPluginRouter {
    fn default() -> Self {
        Self::new(Arc::new(GeospatialEngine::with_default_datasource()))
    }
}

impl GeospatialPluginRouter {
    /// Creates a [`GeospatialPluginRouter`] backed by `engine`.
    #[must_use]
    pub fn new(engine: Arc<GeospatialEngine>) -> Self {
        Self { engine }
    }

    /// Returns the underlying [`GeospatialEngine`].
    #[must_use]
    pub fn engine(&self) -> &Arc<GeospatialEngine> {
        &self.engine
    }

    fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let is_read = req.method.eq_ignore_ascii_case("GET");
        if let Err(reason) = authorize(sec, is_read) {
            return error_response(403, "security_exception", &reason);
        }

        let path = req.path.trim_end_matches('/');
        let method = req.method.to_ascii_uppercase();

        match (method.as_str(), path) {
            ("GET", "/_plugins/geospatial/_upload/stats") => {
                let stats = self.engine.upload_stats();
                PluginResponse::json(200, stats.to_json().to_json_bytes())
            }
            ("POST", "/_plugins/geospatial/geojson/_upload")
            | ("PUT", "/_plugins/geospatial/geojson/_upload") => {
                self.handle_geojson_upload(&method, &req.body)
            }
            ("GET", "/_plugins/geospatial/ip2geo/datasource") => {
                let list = self.engine.list_datasources();
                let mut out = GeoJson::object();
                out.insert(
                    "datasources",
                    GeoJson::Array(list.into_iter().map(|d| d.to_json()).collect()),
                );
                PluginResponse::json(200, out.to_json_bytes())
            }
            _ => {
                let Some(name) = req.path_params.get("name").cloned() else {
                    return error_response(
                        404,
                        "resource_not_found_exception",
                        &format!("No geospatial handler for {method} {path}"),
                    );
                };
                if path.ends_with("/_settings") && method == "PUT" {
                    self.handle_put_settings(&name, &req.body)
                } else {
                    match method.as_str() {
                        "GET" => self.handle_get_datasource(&name),
                        "PUT" => self.handle_put_datasource(&name, &req.body),
                        "DELETE" => self.handle_delete_datasource(&name),
                        _ => error_response(
                            405,
                            "method_not_allowed",
                            &format!("Method {method} not allowed for {path}"),
                        ),
                    }
                }
            }
        }
    }

    fn handle_get_datasource(&self, name: &str) -> PluginResponse {
        match self.engine.get_datasource(name) {
            Some(ds) => {
                let mut out = GeoJson::object();
                out.insert("datasources", GeoJson::Array(vec![ds.to_json()]));
                PluginResponse::json(200, out.to_json_bytes())
            }
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("Datasource [{name}] does not exist"),
            ),
        }
    }

    fn handle_put_datasource(&self, name: &str, body: &[u8]) -> PluginResponse {
        let json = match parse_json(body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parse_exception", &e),
        };
        let endpoint = json
            .get_str("endpoint")
            .unwrap_or("https://geoip.maps.opensearch.org/v1/geolite2-city/manifest.json")
            .to_owned();
        let update_interval_in_days = json
            .get("update_interval_in_days")
            .and_then(GeoJson::as_u64)
            .unwrap_or(3);
        if update_interval_in_days == 0 {
            return error_response(
                400,
                "illegal_argument_exception",
                "update_interval_in_days must be >= 1",
            );
        }

        let mut table = Ip2GeoTable::with_builtin_sample();
        if let Some(entries) = json.get("entries").and_then(GeoJson::as_array) {
            table = Ip2GeoTable::new();
            for entry in entries {
                let Some(cidr) = entry.get_str("cidr").or_else(|| entry.get_str("network")) else {
                    return error_response(
                        400,
                        "illegal_argument_exception",
                        "each entry must include [cidr] or [network]",
                    );
                };
                let rec = parse_geo_record(entry);
                if let Err(e) = table.insert_cidr(cidr, rec) {
                    return error_response(400, "illegal_argument_exception", &e);
                }
            }
        }

        match self
            .engine
            .put_datasource(name, endpoint, update_interval_in_days, table)
        {
            Ok(ds) => {
                let mut out = GeoJson::object();
                out.insert("acknowledged", GeoJson::Bool(true));
                out.insert("datasource", ds.to_json());
                PluginResponse::json(200, out.to_json_bytes())
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_put_settings(&self, name: &str, body: &[u8]) -> PluginResponse {
        let json = match parse_json(body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parse_exception", &e),
        };
        let endpoint = json.get_str("endpoint").map(str::to_owned);
        let interval = json
            .get("update_interval_in_days")
            .and_then(GeoJson::as_u64);
        match self
            .engine
            .update_datasource_settings(name, endpoint, interval)
        {
            Ok(ds) => {
                let mut out = GeoJson::object();
                out.insert("acknowledged", GeoJson::Bool(true));
                out.insert("datasource", ds.to_json());
                PluginResponse::json(200, out.to_json_bytes())
            }
            Err(msg) if msg.contains("does not exist") => {
                error_response(404, "resource_not_found_exception", &msg)
            }
            Err(msg) => error_response(400, "illegal_argument_exception", &msg),
        }
    }

    fn handle_delete_datasource(&self, name: &str) -> PluginResponse {
        if self.engine.delete_datasource(name) {
            let mut out = GeoJson::object();
            out.insert("acknowledged", GeoJson::Bool(true));
            PluginResponse::json(200, out.to_json_bytes())
        } else {
            error_response(
                404,
                "resource_not_found_exception",
                &format!("Datasource [{name}] does not exist"),
            )
        }
    }

    fn handle_geojson_upload(&self, method: &str, body: &[u8]) -> PluginResponse {
        let json = match parse_json(body) {
            Ok(v) => v,
            Err(e) => {
                self.engine.record_geojson_upload_failure();
                return error_response(400, "parse_exception", &e);
            }
        };
        let Some(index_name) = json.get_str("index") else {
            self.engine.record_geojson_upload_failure();
            return error_response(
                400,
                "illegal_argument_exception",
                "GeoJSON upload requires [index] field",
            );
        };
        let field_name = json.get_str("field").unwrap_or("location").to_owned();
        let features = json
            .get("data")
            .and_then(|d| d.get("features"))
            .and_then(GeoJson::as_array)
            .or_else(|| json.get("features").and_then(GeoJson::as_array));
        let Some(features) = features else {
            self.engine.record_geojson_upload_failure();
            return error_response(
                400,
                "illegal_argument_exception",
                "GeoJSON upload requires [data.features] or [features] array",
            );
        };

        let rec =
            self.engine
                .record_geojson_upload(index_name.to_owned(), field_name, features, method);
        let mut out = GeoJson::object();
        out.insert("total", GeoJson::u64(rec.feature_count as u64));
        out.insert("failed", GeoJson::u64(0));
        out.insert("index", GeoJson::string(rec.index_name));
        out.insert("field", GeoJson::string(rec.field_name));
        PluginResponse::json(200, out.to_json_bytes())
    }
}

impl PluginRouter for GeospatialPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "geospatial".to_owned(),
            component: "opensearch-geospatial".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch Geospatial IP2Geo and GeoJSON upload plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-geo".to_owned()),
            namespaces: vec!["/_plugins/geospatial".to_owned()],
            classname: "org.opensearch.geospatial.plugin.GeospatialPlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn routes(&self) -> Vec<PluginRoute> {
        GEOSPATIAL_API_OPERATIONS
            .iter()
            .map(|(method, path, op)| PluginRoute::new(*method, *path, *op))
            .collect()
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        let resp = self.dispatch_request(req, sec);
        Box::pin(async move { Ok(resp) })
    }
}

fn parse_geo_record(entry: &GeoJson) -> GeoIpRecord {
    let location = entry.get("location").and_then(|loc| {
        if let Some(arr) = loc.as_array()
            && arr.len() == 2
        {
            Some((arr[0].as_f64()?, arr[1].as_f64()?))
        } else {
            Some((loc.get("lat")?.as_f64()?, loc.get("lon")?.as_f64()?))
        }
    });
    GeoIpRecord {
        country_iso_code: entry.get_str("country_iso_code").map(str::to_owned),
        country_name: entry.get_str("country_name").map(str::to_owned),
        city_name: entry.get_str("city_name").map(str::to_owned),
        continent_name: entry.get_str("continent_name").map(str::to_owned),
        location,
        time_zone: entry.get_str("time_zone").map(str::to_owned),
        asn: entry.get("asn").and_then(GeoJson::as_u64).map(|v| v as u32),
        org: entry.get_str("org").map(str::to_owned),
    }
}

fn authorize(sec: &SecurityContext, read_only: bool) -> Result<(), String> {
    if sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && sec.principal.backend_roles.is_empty()
        && sec.is_unrestricted()
    {
        return Ok(());
    }
    let roles: Vec<String> = sec
        .principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .map(|r| r.to_ascii_lowercase())
        .collect();
    let admin = [
        "all_access",
        "admin",
        "security_manager",
        "geospatial_full_access",
        "cluster_manager",
    ];
    if roles.iter().any(|r| admin.contains(&r.as_str())) {
        return Ok(());
    }
    if read_only {
        let readers = [
            "read",
            "viewer",
            "geospatial_read_access",
            "readonly",
            "read_only",
        ];
        if roles.iter().any(|r| readers.contains(&r.as_str())) {
            return Ok(());
        }
    }
    Err(format!(
        "principal [{}] is not authorized for Geospatial operations with roles {:?}",
        sec.principal.username, roles
    ))
}

fn error_response(status: u16, error_type: &str, reason: &str) -> PluginResponse {
    let mut root_cause_item = GeoJson::object();
    root_cause_item.insert("type", GeoJson::string(error_type));
    root_cause_item.insert("reason", GeoJson::string(reason));
    let mut err = GeoJson::object();
    err.insert("root_cause", GeoJson::Array(vec![root_cause_item]));
    err.insert("type", GeoJson::string(error_type));
    err.insert("reason", GeoJson::string(reason));
    let mut body = GeoJson::object();
    body.insert("error", err);
    body.insert("status", GeoJson::u64(u64::from(status)));
    PluginResponse::json(status, body.to_json_bytes())
}
