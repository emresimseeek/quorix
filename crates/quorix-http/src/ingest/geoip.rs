//! The `geoip` processor: looks IP addresses up in the `.mmdb` files of the config directory
//! `ingest-geoip`. No database ships with the node.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use quorix_common::{QuorixError, QuorixResult};

use crate::ingest::doc::{IngestDoc, IngestValue};
use crate::ingest::mmdb::{MmdbReader, MmdbValue};

const DEFAULT_DATABASE: &str = "GeoLite2-City.mmdb";
/// Databases larger than this are refused.
const MAX_DATABASE_BYTES: u64 = 512 * 1024 * 1024;

static DATABASE_DIR: OnceLock<PathBuf> = OnceLock::new();
static LOADED: LazyLock<Mutex<HashMap<String, Arc<MmdbReader>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Sets the directory that holds the databases.
pub fn set_database_dir(dir: PathBuf) {
    let _ = DATABASE_DIR.set(dir);
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

/// Names of the files in the database directory.
fn plain_file_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains(['/', '\\', '\0'])
        && name != "."
        && name != ".."
        && name.ends_with(".mmdb")
}

fn load(name: &str) -> QuorixResult<Arc<MmdbReader>> {
    if !plain_file_name(name) {
        return Err(illegal(format!("database file [{name}] doesn't exist")));
    }
    if let Ok(map) = LOADED.lock()
        && let Some(db) = map.get(name)
    {
        return Ok(db.clone());
    }
    let dir = DATABASE_DIR
        .get()
        .cloned()
        .unwrap_or_else(|| PathBuf::from("config").join("ingest-geoip"));
    let path = dir.join(name);
    let meta = std::fs::metadata(&path)
        .map_err(|_| illegal(format!("database file [{name}] doesn't exist")))?;
    if !meta.is_file() || meta.len() > MAX_DATABASE_BYTES {
        return Err(illegal(format!("database file [{name}] cannot be used")));
    }
    let bytes =
        std::fs::read(&path).map_err(|e| illegal(format!("database file [{name}]: {e}")))?;
    let db = Arc::new(
        MmdbReader::from_bytes(bytes)
            .map_err(|e| illegal(format!("database file [{name}]: {e}")))?,
    );
    if let Ok(mut map) = LOADED.lock() {
        map.insert(name.to_owned(), db.clone());
    }
    Ok(db)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    City,
    Country,
    Asn,
}

fn kind_of(database_type: &str) -> Option<Kind> {
    if database_type.ends_with("City") {
        Some(Kind::City)
    } else if database_type.ends_with("Country") {
        Some(Kind::Country)
    } else if database_type.ends_with("ASN") {
        Some(Kind::Asn)
    } else {
        None
    }
}

fn all_properties(kind: Kind) -> &'static [&'static str] {
    match kind {
        Kind::City => &[
            "ip",
            "country_iso_code",
            "country_name",
            "continent_name",
            "region_iso_code",
            "region_name",
            "city_name",
            "timezone",
            "location",
        ],
        Kind::Country => &["ip", "continent_name", "country_name", "country_iso_code"],
        Kind::Asn => &["ip", "asn", "organization_name", "network"],
    }
}

fn default_properties(kind: Kind) -> &'static [&'static str] {
    match kind {
        Kind::City => &[
            "continent_name",
            "country_name",
            "country_iso_code",
            "region_iso_code",
            "region_name",
            "city_name",
            "location",
        ],
        Kind::Country => &["continent_name", "country_name", "country_iso_code"],
        Kind::Asn => &["ip", "asn", "organization_name", "network"],
    }
}

/// Checks the options of a `geoip` processor when a pipeline is stored.
///
/// # Errors
///
/// Returns `(property, reason)` for the first invalid option.
pub fn validate(params: &BTreeMap<String, IngestValue>) -> Result<(), (String, String)> {
    let name = match params.get("database_file") {
        Some(IngestValue::Str(s)) => s.as_str(),
        _ => DEFAULT_DATABASE,
    };
    let db = load(name).map_err(|_| {
        (
            "database_file".to_owned(),
            format!("database file [{name}] doesn't exist"),
        )
    })?;
    let kind = kind_of(db.database_type()).ok_or_else(|| {
        (
            "database_file".to_owned(),
            format!("Unsupported database type [{}]", db.database_type()),
        )
    })?;
    if let Some(IngestValue::Array(props)) = params.get("properties") {
        let valid = all_properties(kind);
        for p in props {
            let text = p.to_string_value();
            if !valid.contains(&text.to_ascii_lowercase().as_str()) {
                return Err((
                    "properties".to_owned(),
                    format!(
                        "illegal property value [{text}]. valid values are [{}]",
                        valid
                            .iter()
                            .map(|v| v.to_ascii_uppercase())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn english_name(v: Option<&MmdbValue>) -> Option<String> {
    v?.get("names")?.get("en")?.as_str().map(str::to_owned)
}

fn string_of(v: Option<&MmdbValue>) -> Option<String> {
    v?.as_str().map(str::to_owned)
}

fn lookup_data(
    db: &MmdbReader,
    kind: Kind,
    props: &[String],
    ip: IpAddr,
) -> BTreeMap<String, IngestValue> {
    let mut out = BTreeMap::new();
    let Some((rec, prefix)) = db.lookup(ip) else {
        return out;
    };
    let s = |v: String| IngestValue::Str(v);
    for prop in props {
        match (kind, prop.as_str()) {
            (_, "ip") => {
                out.insert("ip".to_owned(), s(ip.to_string()));
            }
            (Kind::City | Kind::Country, "country_iso_code") => {
                if let Some(v) = string_of(rec.get("country").and_then(|c| c.get("iso_code"))) {
                    out.insert(prop.clone(), s(v));
                }
            }
            (Kind::City | Kind::Country, "country_name") => {
                if let Some(v) = english_name(rec.get("country")) {
                    out.insert(prop.clone(), s(v));
                }
            }
            (Kind::City | Kind::Country, "continent_name") => {
                if let Some(v) = english_name(rec.get("continent")) {
                    out.insert(prop.clone(), s(v));
                }
            }
            (Kind::City, "region_iso_code") => {
                let sub = match rec.get("subdivisions") {
                    Some(MmdbValue::Array(a)) => a.last(),
                    _ => None,
                };
                let country = string_of(rec.get("country").and_then(|c| c.get("iso_code")));
                let sub_iso = string_of(sub.and_then(|c| c.get("iso_code")));
                if let (Some(c), Some(r)) = (country, sub_iso) {
                    out.insert(prop.clone(), s(format!("{c}-{r}")));
                }
            }
            (Kind::City, "region_name") => {
                let sub = match rec.get("subdivisions") {
                    Some(MmdbValue::Array(a)) => a.last(),
                    _ => None,
                };
                if let Some(v) = english_name(sub) {
                    out.insert(prop.clone(), s(v));
                }
            }
            (Kind::City, "city_name") => {
                if let Some(v) = english_name(rec.get("city")) {
                    out.insert(prop.clone(), s(v));
                }
            }
            (Kind::City, "timezone") => {
                if let Some(v) = string_of(rec.get("location").and_then(|c| c.get("time_zone"))) {
                    out.insert(prop.clone(), s(v));
                }
            }
            (Kind::City, "location") => {
                let loc = rec.get("location");
                if let (Some(MmdbValue::Float(lat)), Some(MmdbValue::Float(lon))) = (
                    loc.and_then(|l| l.get("latitude")),
                    loc.and_then(|l| l.get("longitude")),
                ) {
                    let mut m = BTreeMap::new();
                    m.insert("lat".to_owned(), IngestValue::Float(*lat));
                    m.insert("lon".to_owned(), IngestValue::Float(*lon));
                    out.insert(prop.clone(), IngestValue::Object(m));
                }
            }
            (Kind::Asn, "asn") => {
                if let Some(MmdbValue::Uint(n)) = rec.get("autonomous_system_number") {
                    out.insert(
                        prop.clone(),
                        IngestValue::Int(i64::try_from(*n).unwrap_or(i64::MAX)),
                    );
                }
            }
            (Kind::Asn, "organization_name") => {
                if let Some(v) = string_of(rec.get("autonomous_system_organization")) {
                    out.insert(prop.clone(), s(v));
                }
            }
            (Kind::Asn, "network") => {
                out.insert(prop.clone(), s(network_string(ip, prefix)));
            }
            _ => {}
        }
    }
    out
}

fn network_string(ip: IpAddr, prefix: u32) -> String {
    match ip {
        IpAddr::V4(v4) => {
            let bits = u32::from(v4);
            let mask = if prefix == 0 {
                0
            } else {
                u32::MAX << (32 - prefix.min(32))
            };
            format!("{}/{prefix}", std::net::Ipv4Addr::from(bits & mask))
        }
        IpAddr::V6(v6) => {
            let bits = u128::from(v6);
            let mask = if prefix == 0 {
                0
            } else {
                u128::MAX << (128 - prefix.min(128))
            };
            format!("{}/{prefix}", std::net::Ipv6Addr::from(bits & mask))
        }
    }
}

fn geo_for(
    db: &MmdbReader,
    kind: Kind,
    props: &[String],
    ip: &str,
) -> QuorixResult<BTreeMap<String, IngestValue>> {
    let addr: IpAddr = ip
        .parse()
        .map_err(|_| illegal(format!("'{ip}' is not an IP string literal.")))?;
    Ok(lookup_data(db, kind, props, addr))
}

/// Runs the `geoip` processor on `doc`.
///
/// # Errors
///
/// Returns the failure of the processor.
pub fn execute(params: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = match params.get("field") {
        Some(IngestValue::Str(s)) => doc.render_template(s),
        _ => return Err(illegal("[field] required property is missing")),
    };
    let target = match params.get("target_field") {
        Some(IngestValue::Str(s)) => doc.render_template(s),
        _ => "geoip".to_owned(),
    };
    let ignore_missing = matches!(params.get("ignore_missing"), Some(IngestValue::Bool(true)));
    let first_only = !matches!(params.get("first_only"), Some(IngestValue::Bool(false)));
    let db_name = match params.get("database_file") {
        Some(IngestValue::Str(s)) => s.as_str(),
        _ => DEFAULT_DATABASE,
    };
    let db = load(db_name)?;
    let kind = kind_of(db.database_type()).ok_or_else(|| {
        illegal(format!(
            "Unsupported database type [{}]",
            db.database_type()
        ))
    })?;
    let props: Vec<String> = match params.get("properties") {
        Some(IngestValue::Array(a)) => a
            .iter()
            .map(|p| p.to_string_value().to_ascii_lowercase())
            .collect(),
        _ => default_properties(kind)
            .iter()
            .map(|p| (*p).to_owned())
            .collect(),
    };
    let value = match doc.get_field_owned(&field) {
        Some(IngestValue::Null) | None if ignore_missing => return Ok(()),
        None => return Err(super::extra::missing_field(&field)),
        Some(IngestValue::Null) => {
            return Err(illegal(format!(
                "field [{field}] is null, cannot extract geoip information."
            )));
        }
        Some(v) => v,
    };
    match value {
        IngestValue::Str(ip) => {
            let data = geo_for(&db, kind, &props, &ip)?;
            if !data.is_empty() {
                doc.set_field(&target, IngestValue::Object(data))?;
            }
        }
        IngestValue::Array(ips) => {
            let mut list = Vec::with_capacity(ips.len());
            let mut matched = false;
            for item in &ips {
                let IngestValue::Str(ip) = item else {
                    return Err(illegal(format!(
                        "array in field [{field}] should only contain strings"
                    )));
                };
                let data = geo_for(&db, kind, &props, ip)?;
                if data.is_empty() {
                    list.push(IngestValue::Null);
                    continue;
                }
                if first_only {
                    return doc.set_field(&target, IngestValue::Object(data));
                }
                matched = true;
                list.push(IngestValue::Object(data));
            }
            if matched {
                doc.set_field(&target, IngestValue::Array(list))?;
            }
        }
        _ => {
            return Err(illegal(format!(
                "field [{field}] should contain only string or array of strings"
            )));
        }
    }
    Ok(())
}
