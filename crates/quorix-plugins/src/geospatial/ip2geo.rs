//! High-throughput IPv4/IPv6 CIDR longest-prefix-match lookup table (`Ip2GeoTable`)
//! and in-memory Geospatial datasource & GeoJSON upload engine.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`), zero external dependencies.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use super::json::GeoJson;

const NO_RECORD: u32 = u32::MAX;
const NO_CHILD: u32 = u32::MAX;

/// Geographic and network metadata returned by an IP2Geo lookup.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoIpRecord {
    pub country_iso_code: Option<String>,
    pub country_name: Option<String>,
    pub city_name: Option<String>,
    pub continent_name: Option<String>,
    /// `(latitude, longitude)` in WGS84 degrees.
    pub location: Option<(f64, f64)>,
    pub time_zone: Option<String>,
    pub asn: Option<u32>,
    pub org: Option<String>,
}

impl GeoIpRecord {
    /// Serializes this record as a JSON object filtered to optional `properties`.
    /// When `properties` is `None` or empty, all populated properties are included.
    #[must_use]
    pub fn to_json(&self, properties: Option<&[String]>) -> GeoJson {
        let include = |name: &str| -> bool {
            match properties {
                None | Some([]) => true,
                Some(list) => list.iter().any(|p| p == name),
            }
        };
        let mut obj = GeoJson::object();
        if include("country_iso_code")
            && let Some(ref v) = self.country_iso_code
        {
            obj.insert("country_iso_code", GeoJson::string(v.as_str()));
        }
        if include("country_name")
            && let Some(ref v) = self.country_name
        {
            obj.insert("country_name", GeoJson::string(v.as_str()));
        }
        if include("city_name")
            && let Some(ref v) = self.city_name
        {
            obj.insert("city_name", GeoJson::string(v.as_str()));
        }
        if include("continent_name")
            && let Some(ref v) = self.continent_name
        {
            obj.insert("continent_name", GeoJson::string(v.as_str()));
        }
        if include("location")
            && let Some((lat, lon)) = self.location
        {
            let mut loc = GeoJson::object();
            loc.insert("lat", GeoJson::f64(lat));
            loc.insert("lon", GeoJson::f64(lon));
            obj.insert("location", loc);
        }
        if include("time_zone")
            && let Some(ref v) = self.time_zone
        {
            obj.insert("time_zone", GeoJson::string(v.as_str()));
        }
        if include("asn")
            && let Some(asn) = self.asn
        {
            obj.insert("asn", GeoJson::u64(u64::from(asn)));
        }
        if include("org")
            && let Some(ref v) = self.org
        {
            obj.insert("org", GeoJson::string(v.as_str()));
        }
        obj
    }
}

/// Compact 4-bit (nibble) trie node supporting O(1)-depth LPM for both IPv4 (max 8 hops)
/// and IPv6 (max 32 hops) with zero heap allocations on lookup.
#[derive(Debug, Clone)]
struct NibbleNode {
    children: [u32; 16],
    /// Best record attached at this exact nibble boundary (from prefix length multiple of 4).
    record_idx: u32,
    /// Prefix length of `record_idx` (for overwrite precedence when shorter/equal prefix inserted).
    record_prefix_len: u8,
}

impl NibbleNode {
    const fn empty() -> Self {
        Self {
            children: [NO_CHILD; 16],
            record_idx: NO_RECORD,
            record_prefix_len: 0,
        }
    }
}

/// High-throughput IPv4/IPv6 CIDR longest-prefix-match lookup table.
///
/// Uses compact 16-way nibble tries (max depth 8 for IPv4, 32 for IPv6) backed by contiguous
/// `Vec` storage so every lookup performs zero allocations and completes in nanoseconds.
#[derive(Debug, Clone)]
pub struct Ip2GeoTable {
    records: Vec<GeoIpRecord>,
    v4_nodes: Vec<NibbleNode>,
    v6_nodes: Vec<NibbleNode>,
    v4_count: usize,
    v6_count: usize,
}

impl Default for Ip2GeoTable {
    fn default() -> Self {
        Self::new()
    }
}

impl Ip2GeoTable {
    /// Creates an empty [`Ip2GeoTable`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
            v4_nodes: vec![NibbleNode::empty()],
            v6_nodes: vec![NibbleNode::empty()],
            v4_count: 0,
            v6_count: 0,
        }
    }

    /// Creates a table pre-populated with representative public/private IPv4 and IPv6 ranges
    /// useful for smoke testing and default `ip2geo` ingest processor operation.
    #[must_use]
    pub fn with_builtin_sample() -> Self {
        let mut table = Self::new();
        let _ = table.insert_cidr(
            "1.1.1.0/24",
            GeoIpRecord {
                country_iso_code: Some("AU".to_owned()),
                country_name: Some("Australia".to_owned()),
                city_name: Some("Sydney".to_owned()),
                continent_name: Some("Oceania".to_owned()),
                location: Some((-33.8688, 151.2093)),
                time_zone: Some("Australia/Sydney".to_owned()),
                asn: Some(13335),
                org: Some("Cloudflare, Inc.".to_owned()),
            },
        );
        let _ = table.insert_cidr(
            "8.8.8.0/24",
            GeoIpRecord {
                country_iso_code: Some("US".to_owned()),
                country_name: Some("United States".to_owned()),
                city_name: Some("Mountain View".to_owned()),
                continent_name: Some("North America".to_owned()),
                location: Some((37.4056, -122.0775)),
                time_zone: Some("America/Los_Angeles".to_owned()),
                asn: Some(15169),
                org: Some("Google LLC".to_owned()),
            },
        );
        let _ = table.insert_cidr(
            "192.0.2.0/24",
            GeoIpRecord {
                country_iso_code: Some("US".to_owned()),
                country_name: Some("United States".to_owned()),
                city_name: Some("San Francisco".to_owned()),
                continent_name: Some("North America".to_owned()),
                location: Some((37.7749, -122.4194)),
                time_zone: Some("America/Los_Angeles".to_owned()),
                asn: Some(64496),
                org: Some("TEST-NET-1".to_owned()),
            },
        );
        let _ = table.insert_cidr(
            "198.51.100.0/24",
            GeoIpRecord {
                country_iso_code: Some("DE".to_owned()),
                country_name: Some("Germany".to_owned()),
                city_name: Some("Frankfurt".to_owned()),
                continent_name: Some("Europe".to_owned()),
                location: Some((50.1109, 8.6821)),
                time_zone: Some("Europe/Berlin".to_owned()),
                asn: Some(64497),
                org: Some("TEST-NET-2".to_owned()),
            },
        );
        let _ = table.insert_cidr(
            "203.0.113.0/24",
            GeoIpRecord {
                country_iso_code: Some("TR".to_owned()),
                country_name: Some("Turkey".to_owned()),
                city_name: Some("Istanbul".to_owned()),
                continent_name: Some("Asia".to_owned()),
                location: Some((41.0082, 28.9784)),
                time_zone: Some("Europe/Istanbul".to_owned()),
                asn: Some(64498),
                org: Some("TEST-NET-3".to_owned()),
            },
        );
        let _ = table.insert_cidr(
            "10.0.0.0/8",
            GeoIpRecord {
                country_iso_code: Some("ZZ".to_owned()),
                country_name: Some("Private Network".to_owned()),
                city_name: None,
                continent_name: None,
                location: Some((0.0, 0.0)),
                time_zone: Some("UTC".to_owned()),
                asn: None,
                org: Some("RFC1918".to_owned()),
            },
        );
        let _ = table.insert_cidr(
            "2001:db8::/32",
            GeoIpRecord {
                country_iso_code: Some("GB".to_owned()),
                country_name: Some("United Kingdom".to_owned()),
                city_name: Some("London".to_owned()),
                continent_name: Some("Europe".to_owned()),
                location: Some((51.5072, -0.1276)),
                time_zone: Some("Europe/London".to_owned()),
                asn: Some(64500),
                org: Some("Documentation IPv6".to_owned()),
            },
        );
        let _ = table.insert_cidr(
            "2606:4700:4700::/48",
            GeoIpRecord {
                country_iso_code: Some("US".to_owned()),
                country_name: Some("United States".to_owned()),
                city_name: Some("Austin".to_owned()),
                continent_name: Some("North America".to_owned()),
                location: Some((30.2672, -97.7431)),
                time_zone: Some("America/Chicago".to_owned()),
                asn: Some(13335),
                org: Some("Cloudflare, Inc.".to_owned()),
            },
        );
        table
    }

    /// Number of IPv4 CIDR insertions performed.
    #[must_use]
    pub fn ipv4_entry_count(&self) -> usize {
        self.v4_count
    }

    /// Number of IPv6 CIDR insertions performed.
    #[must_use]
    pub fn ipv6_entry_count(&self) -> usize {
        self.v6_count
    }

    /// Total number of stored [`GeoIpRecord`] entries.
    #[must_use]
    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    /// Parses a CIDR string (`"192.0.2.0/24"`, `"2001:db8::/32"`, or bare IP) and inserts it.
    pub fn insert_cidr(&mut self, cidr: &str, record: GeoIpRecord) -> Result<(), String> {
        let trimmed = cidr.trim();
        let (addr_str, prefix_opt) = match trimmed.split_once('/') {
            Some((a, p)) => (a, Some(p)),
            None => (trimmed, None),
        };
        let ip: IpAddr = addr_str
            .parse()
            .map_err(|e| format!("invalid IP address [{addr_str}]: {e}"))?;
        match ip {
            IpAddr::V4(v4) => {
                let prefix_len = match prefix_opt {
                    Some(p) => p
                        .parse::<u8>()
                        .map_err(|_| format!("invalid IPv4 prefix length [{p}]"))?,
                    None => 32,
                };
                if prefix_len > 32 {
                    return Err(format!("IPv4 prefix length [{prefix_len}] exceeds 32"));
                }
                self.insert_ipv4(u32::from(v4), prefix_len, record);
            }
            IpAddr::V6(v6) => {
                let prefix_len = match prefix_opt {
                    Some(p) => p
                        .parse::<u8>()
                        .map_err(|_| format!("invalid IPv6 prefix length [{p}]"))?,
                    None => 128,
                };
                if prefix_len > 128 {
                    return Err(format!("IPv6 prefix length [{prefix_len}] exceeds 128"));
                }
                self.insert_ipv6(u128::from(v6), prefix_len, record);
            }
        }
        Ok(())
    }

    /// Inserts an IPv4 network prefix (`0..=32`) into the nibble trie.
    pub fn insert_ipv4(&mut self, addr: u32, prefix_len: u8, record: GeoIpRecord) {
        debug_assert!(prefix_len <= 32);
        let mask = if prefix_len == 0 {
            0
        } else {
            u32::MAX << (32 - prefix_len)
        };
        let network = addr & mask;
        let rec_idx = self.push_record(record);
        let full_nibbles = (prefix_len / 4) as usize;
        let rem_bits = prefix_len % 4;

        let mut node_idx = 0usize;
        for i in 0..full_nibbles {
            let shift = 28 - i * 4;
            let nib = ((network >> shift) & 0xF) as usize;
            let next = self.v4_nodes[node_idx].children[nib];
            if next == NO_CHILD {
                let new_idx = self.v4_nodes.len() as u32;
                self.v4_nodes.push(NibbleNode::empty());
                self.v4_nodes[node_idx].children[nib] = new_idx;
                node_idx = new_idx as usize;
            } else {
                node_idx = next as usize;
            }
        }

        if rem_bits == 0 {
            Self::assign_record(&mut self.v4_nodes[node_idx], rec_idx, prefix_len);
        } else {
            let shift = 28 - full_nibbles * 4;
            let base = ((network >> shift) & 0xF) as usize;
            let span = 1usize << (4 - rem_bits);
            let start = base & !(span - 1);
            for nib in start..(start + span) {
                let next = self.v4_nodes[node_idx].children[nib];
                let child_idx = if next == NO_CHILD {
                    let new_idx = self.v4_nodes.len() as u32;
                    self.v4_nodes.push(NibbleNode::empty());
                    self.v4_nodes[node_idx].children[nib] = new_idx;
                    new_idx as usize
                } else {
                    next as usize
                };
                Self::assign_record(&mut self.v4_nodes[child_idx], rec_idx, prefix_len);
            }
        }
        self.v4_count += 1;
    }

    /// Inserts an IPv6 network prefix (`0..=128`) into the nibble trie.
    pub fn insert_ipv6(&mut self, addr: u128, prefix_len: u8, record: GeoIpRecord) {
        debug_assert!(prefix_len <= 128);
        let mask = if prefix_len == 0 {
            0
        } else {
            u128::MAX << (128 - prefix_len)
        };
        let network = addr & mask;
        let rec_idx = self.push_record(record);
        let full_nibbles = (prefix_len / 4) as usize;
        let rem_bits = prefix_len % 4;

        let mut node_idx = 0usize;
        for i in 0..full_nibbles {
            let shift = 124 - i * 4;
            let nib = ((network >> shift) & 0xF) as usize;
            let next = self.v6_nodes[node_idx].children[nib];
            if next == NO_CHILD {
                let new_idx = self.v6_nodes.len() as u32;
                self.v6_nodes.push(NibbleNode::empty());
                self.v6_nodes[node_idx].children[nib] = new_idx;
                node_idx = new_idx as usize;
            } else {
                node_idx = next as usize;
            }
        }

        if rem_bits == 0 {
            Self::assign_record(&mut self.v6_nodes[node_idx], rec_idx, prefix_len);
        } else {
            let shift = 124 - full_nibbles * 4;
            let base = ((network >> shift) & 0xF) as usize;
            let span = 1usize << (4 - rem_bits);
            let start = base & !(span - 1);
            for nib in start..(start + span) {
                let next = self.v6_nodes[node_idx].children[nib];
                let child_idx = if next == NO_CHILD {
                    let new_idx = self.v6_nodes.len() as u32;
                    self.v6_nodes.push(NibbleNode::empty());
                    self.v6_nodes[node_idx].children[nib] = new_idx;
                    new_idx as usize
                } else {
                    next as usize
                };
                Self::assign_record(&mut self.v6_nodes[child_idx], rec_idx, prefix_len);
            }
        }
        self.v6_count += 1;
    }

    #[inline]
    fn assign_record(node: &mut NibbleNode, rec_idx: u32, prefix_len: u8) {
        if node.record_idx == NO_RECORD || prefix_len >= node.record_prefix_len {
            node.record_idx = rec_idx;
            node.record_prefix_len = prefix_len;
        }
    }

    fn push_record(&mut self, record: GeoIpRecord) -> u32 {
        let idx = self.records.len() as u32;
        self.records.push(record);
        idx
    }

    /// Performs a longest-prefix match for an IPv4 or IPv6 address string.
    #[inline]
    #[must_use]
    pub fn lookup_str(&self, ip_str: &str) -> Option<&GeoIpRecord> {
        let ip: IpAddr = ip_str.parse().ok()?;
        self.lookup(ip)
    }

    /// Performs a longest-prefix match for an [`IpAddr`].
    #[inline]
    #[must_use]
    pub fn lookup(&self, ip: IpAddr) -> Option<&GeoIpRecord> {
        match ip {
            IpAddr::V4(v4) => self.lookup_v4(v4),
            IpAddr::V6(v6) => {
                if let Some(mapped) = v6.to_ipv4_mapped()
                    && let Some(rec) = self.lookup_v4(mapped)
                {
                    return Some(rec);
                }
                self.lookup_v6(v6)
            }
        }
    }

    /// Performs a longest-prefix match for an [`Ipv4Addr`].
    #[inline]
    #[must_use]
    pub fn lookup_v4(&self, ip: Ipv4Addr) -> Option<&GeoIpRecord> {
        self.lookup_v4_u32(u32::from(ip))
    }

    /// Performs a longest-prefix match for a host-order IPv4 `u32`.
    #[inline]
    #[must_use]
    pub fn lookup_v4_u32(&self, addr: u32) -> Option<&GeoIpRecord> {
        let mut node_idx = 0usize;
        let mut best = self.v4_nodes[0].record_idx;
        let mut i = 0usize;
        while i < 8 {
            let shift = 28 - i * 4;
            let nib = ((addr >> shift) & 0xF) as usize;
            let next = self.v4_nodes[node_idx].children[nib];
            if next == NO_CHILD {
                break;
            }
            node_idx = next as usize;
            let rec = self.v4_nodes[node_idx].record_idx;
            if rec != NO_RECORD {
                best = rec;
            }
            i += 1;
        }
        if best == NO_RECORD {
            None
        } else {
            self.records.get(best as usize)
        }
    }

    /// Performs a longest-prefix match for an [`Ipv6Addr`].
    #[inline]
    #[must_use]
    pub fn lookup_v6(&self, ip: Ipv6Addr) -> Option<&GeoIpRecord> {
        self.lookup_v6_u128(u128::from(ip))
    }

    /// Performs a longest-prefix match for a host-order IPv6 `u128`.
    #[inline]
    #[must_use]
    pub fn lookup_v6_u128(&self, addr: u128) -> Option<&GeoIpRecord> {
        let mut node_idx = 0usize;
        let mut best = self.v6_nodes[0].record_idx;
        let mut i = 0usize;
        while i < 32 {
            let shift = 124 - i * 4;
            let nib = ((addr >> shift) & 0xF) as usize;
            let next = self.v6_nodes[node_idx].children[nib];
            if next == NO_CHILD {
                break;
            }
            node_idx = next as usize;
            let rec = self.v6_nodes[node_idx].record_idx;
            if rec != NO_RECORD {
                best = rec;
            }
            i += 1;
        }
        if best == NO_RECORD {
            None
        } else {
            self.records.get(best as usize)
        }
    }
}

/// Lifecycle state of an IP2Geo datasource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasourceState {
    Creating,
    Available,
    CreateFailed,
    Deleting,
}

impl DatasourceState {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Creating => "CREATING",
            Self::Available => "AVAILABLE",
            Self::CreateFailed => "CREATE_FAILED",
            Self::Deleting => "DELETING",
        }
    }
}

/// Stored IP2Geo datasource metadata and compiled [`Ip2GeoTable`].
#[derive(Debug, Clone)]
pub struct Ip2GeoDatasource {
    pub name: String,
    pub endpoint: String,
    pub update_interval_in_days: u64,
    pub state: DatasourceState,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub table: Arc<Ip2GeoTable>,
    pub total_lookups: u64,
}

impl Ip2GeoDatasource {
    #[must_use]
    pub fn to_json(&self) -> GeoJson {
        let mut obj = GeoJson::object();
        obj.insert("name", GeoJson::string(self.name.as_str()));
        obj.insert("state", GeoJson::string(self.state.as_str()));
        obj.insert("endpoint", GeoJson::string(self.endpoint.as_str()));
        obj.insert(
            "update_interval_in_days",
            GeoJson::u64(self.update_interval_in_days),
        );
        obj.insert("created_at", GeoJson::u64(self.created_at_ms));
        obj.insert("updated_at", GeoJson::u64(self.updated_at_ms));
        let mut stats = GeoJson::object();
        stats.insert(
            "ipv4_entries",
            GeoJson::u64(self.table.ipv4_entry_count() as u64),
        );
        stats.insert(
            "ipv6_entries",
            GeoJson::u64(self.table.ipv6_entry_count() as u64),
        );
        stats.insert("total_lookups", GeoJson::u64(self.total_lookups));
        obj.insert("database_stats", stats);
        obj
    }
}

/// Record of an uploaded GeoJSON dataset.
#[derive(Debug, Clone)]
pub struct GeoJsonUploadRecord {
    pub index_name: String,
    pub field_name: String,
    pub feature_count: usize,
    pub uploaded_at_ms: u64,
    pub method: String,
}

/// Upload statistics reported by `GET /_plugins/geospatial/_upload/stats`.
#[derive(Debug, Clone, Default)]
pub struct GeoUploadStats {
    pub total_uploads: u64,
    pub successful_uploads: u64,
    pub failed_uploads: u64,
    pub total_features_uploaded: u64,
    pub uploads: Vec<GeoJsonUploadRecord>,
}

impl GeoUploadStats {
    #[must_use]
    pub fn to_json(&self) -> GeoJson {
        let mut obj = GeoJson::object();
        obj.insert("total_uploads", GeoJson::u64(self.total_uploads));
        obj.insert("successful_uploads", GeoJson::u64(self.successful_uploads));
        obj.insert("failed_uploads", GeoJson::u64(self.failed_uploads));
        obj.insert(
            "total_features_uploaded",
            GeoJson::u64(self.total_features_uploaded),
        );
        let items: Vec<GeoJson> = self
            .uploads
            .iter()
            .map(|u| {
                let mut item = GeoJson::object();
                item.insert("index", GeoJson::string(u.index_name.as_str()));
                item.insert("field", GeoJson::string(u.field_name.as_str()));
                item.insert("features", GeoJson::u64(u.feature_count as u64));
                item.insert("uploaded_at", GeoJson::u64(u.uploaded_at_ms));
                item.insert("method", GeoJson::string(u.method.as_str()));
                item
            })
            .collect();
        obj.insert("uploads", GeoJson::Array(items));
        obj
    }
}

#[derive(Default)]
struct GeospatialState {
    datasources: BTreeMap<String, Ip2GeoDatasource>,
    upload_stats: GeoUploadStats,
}

/// Thread-safe in-memory engine backing Geospatial IP2Geo datasources and GeoJSON uploads.
#[derive(Default)]
pub struct GeospatialEngine {
    state: RwLock<GeospatialState>,
}

impl GeospatialEngine {
    /// Creates an empty [`GeospatialEngine`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`GeospatialEngine`] pre-seeded with a `default` sample IP2Geo datasource.
    #[must_use]
    pub fn with_default_datasource() -> Self {
        let engine = Self::new();
        let now = now_ms();
        let mut state = engine
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.datasources.insert(
            "default".to_owned(),
            Ip2GeoDatasource {
                name: "default".to_owned(),
                endpoint: "builtin://quorix-ip2geo-sample".to_owned(),
                update_interval_in_days: 3,
                state: DatasourceState::Available,
                created_at_ms: now,
                updated_at_ms: now,
                table: Arc::new(Ip2GeoTable::with_builtin_sample()),
                total_lookups: 0,
            },
        );
        drop(state);
        engine
    }

    /// Creates or replaces an IP2Geo datasource.
    pub fn put_datasource(
        &self,
        name: &str,
        endpoint: String,
        update_interval_in_days: u64,
        table: Ip2GeoTable,
    ) -> Result<Ip2GeoDatasource, String> {
        if name.trim().is_empty() {
            return Err("datasource name must not be empty".to_owned());
        }
        let now = now_ms();
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let created_at_ms = state
            .datasources
            .get(name)
            .map_or(now, |existing| existing.created_at_ms);
        let ds = Ip2GeoDatasource {
            name: name.to_owned(),
            endpoint,
            update_interval_in_days,
            state: DatasourceState::Available,
            created_at_ms,
            updated_at_ms: now,
            table: Arc::new(table),
            total_lookups: 0,
        };
        state.datasources.insert(name.to_owned(), ds.clone());
        Ok(ds)
    }

    /// Returns a single datasource by name.
    #[must_use]
    pub fn get_datasource(&self, name: &str) -> Option<Ip2GeoDatasource> {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.datasources.get(name).cloned()
    }

    /// Returns all datasources sorted by name.
    #[must_use]
    pub fn list_datasources(&self) -> Vec<Ip2GeoDatasource> {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.datasources.values().cloned().collect()
    }

    /// Updates datasource settings (`endpoint` and/or `update_interval_in_days`).
    pub fn update_datasource_settings(
        &self,
        name: &str,
        endpoint: Option<String>,
        update_interval_in_days: Option<u64>,
    ) -> Result<Ip2GeoDatasource, String> {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(ds) = state.datasources.get_mut(name) else {
            return Err(format!("Datasource [{name}] does not exist"));
        };
        if let Some(ep) = endpoint {
            ds.endpoint = ep;
        }
        if let Some(interval) = update_interval_in_days {
            if interval == 0 {
                return Err("update_interval_in_days must be >= 1".to_owned());
            }
            ds.update_interval_in_days = interval;
        }
        ds.updated_at_ms = now_ms();
        Ok(ds.clone())
    }

    /// Deletes a datasource by name. Returns `true` if it existed.
    pub fn delete_datasource(&self, name: &str) -> bool {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.datasources.remove(name).is_some()
    }

    /// Looks up an IP address in a named datasource.
    #[must_use]
    pub fn lookup(&self, datasource: &str, ip: IpAddr) -> Option<GeoIpRecord> {
        let table = {
            let state = self
                .state
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Arc::clone(&state.datasources.get(datasource)?.table)
        };
        table.lookup(ip).cloned()
    }

    /// Records a GeoJSON upload payload and updates upload statistics.
    pub fn record_geojson_upload(
        &self,
        index_name: String,
        field_name: String,
        features: &[GeoJson],
        method: &str,
    ) -> GeoJsonUploadRecord {
        let rec = GeoJsonUploadRecord {
            index_name,
            field_name,
            feature_count: features.len(),
            uploaded_at_ms: now_ms(),
            method: method.to_owned(),
        };
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.upload_stats.total_uploads += 1;
        state.upload_stats.successful_uploads += 1;
        state.upload_stats.total_features_uploaded += features.len() as u64;
        state.upload_stats.uploads.push(rec.clone());
        rec
    }

    /// Records a failed GeoJSON upload attempt.
    pub fn record_geojson_upload_failure(&self) {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.upload_stats.total_uploads += 1;
        state.upload_stats.failed_uploads += 1;
    }

    /// Returns a snapshot of upload statistics.
    #[must_use]
    pub fn upload_stats(&self) -> GeoUploadStats {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.upload_stats.clone()
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}
