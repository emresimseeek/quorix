//! Reader of the MaxMind DB (`.mmdb`) format: binary search tree plus a typed data section.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::net::IpAddr;

const METADATA_MARKER: &[u8] = b"\xAB\xCD\xEFMaxMind.com";
/// The metadata block is at most 128 KiB.
const METADATA_WINDOW: usize = 128 * 1024;
const MAX_DEPTH: usize = 32;
const MAX_ITEMS: usize = 4096;

/// A decoded value of the data section.
#[derive(Debug, Clone, PartialEq)]
pub enum MmdbValue {
    Str(String),
    Float(f64),
    Uint(u64),
    Int(i64),
    Bool(bool),
    Bytes(Vec<u8>),
    Map(BTreeMap<String, MmdbValue>),
    Array(Vec<MmdbValue>),
}

impl MmdbValue {
    /// The entry `key` of a map.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&MmdbValue> {
        match self {
            Self::Map(m) => m.get(key),
            _ => None,
        }
    }

    /// The string of a string value.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// An opened database.
#[derive(Debug)]
pub struct MmdbReader {
    data: Vec<u8>,
    node_count: usize,
    record_size: usize,
    ipv6: bool,
    tree_size: usize,
    ipv4_start: usize,
    database_type: String,
}

impl MmdbReader {
    /// Parses `data` as a database.
    ///
    /// # Errors
    ///
    /// Returns a message when the file is not a valid database.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> {
        let from = data.len().saturating_sub(METADATA_WINDOW);
        let at = data[from..]
            .windows(METADATA_MARKER.len())
            .rposition(|w| w == METADATA_MARKER)
            .map(|p| from + p + METADATA_MARKER.len())
            .ok_or_else(|| "could not find the metadata of the database".to_owned())?;
        let meta = decode(&data[at..], 0, 0, 0)
            .map(|(v, _)| v)
            .ok_or_else(|| "the metadata of the database is invalid".to_owned())?;
        let uint = |k: &str| match meta.get(k) {
            Some(MmdbValue::Uint(n)) => usize::try_from(*n).ok(),
            _ => None,
        };
        let node_count = uint("node_count").ok_or("metadata lacks node_count")?;
        let record_size = uint("record_size").ok_or("metadata lacks record_size")?;
        if !matches!(record_size, 24 | 28 | 32) {
            return Err(format!("unsupported record size [{record_size}]"));
        }
        let ipv6 = match uint("ip_version") {
            Some(4) => false,
            Some(6) => true,
            _ => return Err("metadata has no valid ip_version".to_owned()),
        };
        let database_type = meta
            .get("database_type")
            .and_then(MmdbValue::as_str)
            .ok_or("metadata lacks database_type")?
            .to_owned();
        let tree_size = node_count
            .checked_mul(record_size / 4)
            .ok_or("node count is too large")?;
        let marker_start = at - METADATA_MARKER.len();
        if tree_size + 16 > marker_start {
            return Err("the search tree exceeds the file".to_owned());
        }
        let mut reader = Self {
            data,
            node_count,
            record_size,
            ipv6,
            tree_size,
            ipv4_start: 0,
            database_type,
        };
        if ipv6 {
            let mut node = 0;
            for _ in 0..96 {
                if node >= reader.node_count {
                    break;
                }
                node = reader.record(node, 0).ok_or("the search tree is damaged")?;
            }
            reader.ipv4_start = node;
        }
        Ok(reader)
    }

    /// The `database_type` of the metadata, such as `GeoLite2-City`.
    #[must_use]
    pub fn database_type(&self) -> &str {
        &self.database_type
    }

    fn record(&self, node: usize, side: usize) -> Option<usize> {
        let base = node * (self.record_size / 4);
        let b = self.data.get(base..base + self.record_size / 4)?;
        Some(match self.record_size {
            24 => {
                let o = side * 3;
                (usize::from(b[o]) << 16) | (usize::from(b[o + 1]) << 8) | usize::from(b[o + 2])
            }
            28 => {
                if side == 0 {
                    ((usize::from(b[3]) >> 4) << 24)
                        | (usize::from(b[0]) << 16)
                        | (usize::from(b[1]) << 8)
                        | usize::from(b[2])
                } else {
                    ((usize::from(b[3]) & 0x0f) << 24)
                        | (usize::from(b[4]) << 16)
                        | (usize::from(b[5]) << 8)
                        | usize::from(b[6])
                }
            }
            _ => {
                let o = side * 4;
                (usize::from(b[o]) << 24)
                    | (usize::from(b[o + 1]) << 16)
                    | (usize::from(b[o + 2]) << 8)
                    | usize::from(b[o + 3])
            }
        })
    }

    /// Looks `ip` up. Returns the record and the length of the matching network prefix in the
    /// bits of the address family of `ip`.
    #[must_use]
    pub fn lookup(&self, ip: IpAddr) -> Option<(MmdbValue, u32)> {
        let (bytes, mut node): (Vec<u8>, usize) = match ip {
            IpAddr::V4(v4) if self.ipv6 => (v4.octets().to_vec(), self.ipv4_start),
            IpAddr::V4(v4) => (v4.octets().to_vec(), 0),
            IpAddr::V6(v6) if self.ipv6 => (v6.octets().to_vec(), 0),
            IpAddr::V6(_) => return None,
        };
        let bits = u32::try_from(bytes.len() * 8).ok()?;
        let mut depth = 0;
        while depth < bits && node < self.node_count {
            let bit = (bytes[(depth / 8) as usize] >> (7 - depth % 8)) & 1;
            node = self.record(node, usize::from(bit))?;
            depth += 1;
        }
        if node <= self.node_count {
            return None;
        }
        let offset_in_data = node - self.node_count - 16;
        let start = self.tree_size + 16;
        let section = self.data.get(start..)?;
        let value = decode(section, offset_in_data, 0, 0).map(|(v, _)| v)?;
        Some((value, depth))
    }
}

fn be_uint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0u64, |acc, b| (acc << 8) | u64::from(*b))
}

/// Decodes the value at `pos`; pointers are resolved against the start of `section`.
fn decode(section: &[u8], pos: usize, depth: usize, budget: usize) -> Option<(MmdbValue, usize)> {
    if depth > MAX_DEPTH || budget > MAX_ITEMS {
        return None;
    }
    let ctrl = *section.get(pos)?;
    let mut at = pos + 1;
    let mut kind = ctrl >> 5;
    if kind == 1 {
        let ss = (ctrl >> 3) & 3;
        let vvv = usize::from(ctrl & 7);
        let (target, used) = match ss {
            0 => ((vvv << 8) | usize::from(*section.get(at)?), 1),
            1 => (
                ((vvv << 16) | be_uint(section.get(at..at + 2)?) as usize) + 2048,
                2,
            ),
            2 => (
                ((vvv << 24) | be_uint(section.get(at..at + 3)?) as usize) + 526_336,
                3,
            ),
            _ => (be_uint(section.get(at..at + 4)?) as usize, 4),
        };
        let (value, _) = decode(section, target, depth + 1, budget + 1)?;
        return Some((value, at + used));
    }
    if kind == 0 {
        kind = 7u8.checked_add(*section.get(at)?)?;
        at += 1;
    }
    let mut size = usize::from(ctrl & 0x1f);
    if size >= 29 {
        let extra = size - 28;
        let raw = be_uint(section.get(at..at + extra)?) as usize;
        at += extra;
        size = match extra {
            1 => 29 + raw,
            2 => 285 + raw,
            _ => 65_821 + raw,
        };
    }
    match kind {
        2 => {
            let s = section.get(at..at.checked_add(size)?)?;
            Some((
                MmdbValue::Str(String::from_utf8_lossy(s).into_owned()),
                at + size,
            ))
        }
        3 => {
            let b: [u8; 8] = section.get(at..at + 8)?.try_into().ok()?;
            Some((MmdbValue::Float(f64::from_be_bytes(b)), at + 8))
        }
        4 => {
            let s = section.get(at..at.checked_add(size)?)?;
            Some((MmdbValue::Bytes(s.to_vec()), at + size))
        }
        5 | 6 | 9 => {
            if size > 8 {
                return None;
            }
            let s = section.get(at..at + size)?;
            Some((MmdbValue::Uint(be_uint(s)), at + size))
        }
        8 => {
            if size > 4 {
                return None;
            }
            let s = section.get(at..at + size)?;
            let raw = be_uint(s) as u32;
            Some((MmdbValue::Int(i64::from(raw as i32)), at + size))
        }
        10 => {
            let s = section.get(at..at.checked_add(size)?)?;
            Some((MmdbValue::Bytes(s.to_vec()), at + size))
        }
        7 => {
            if size > MAX_ITEMS {
                return None;
            }
            let mut map = BTreeMap::new();
            for _ in 0..size {
                let (key, next) = decode(section, at, depth + 1, budget + 1)?;
                let (value, after) = decode(section, next, depth + 1, budget + 1)?;
                let MmdbValue::Str(key) = key else {
                    return None;
                };
                map.insert(key, value);
                at = after;
            }
            Some((MmdbValue::Map(map), at))
        }
        11 => {
            if size > MAX_ITEMS {
                return None;
            }
            let mut items = Vec::with_capacity(size.min(64));
            for _ in 0..size {
                let (value, after) = decode(section, at, depth + 1, budget + 1)?;
                items.push(value);
                at = after;
            }
            Some((MmdbValue::Array(items), at))
        }
        14 => Some((MmdbValue::Bool(size != 0), at)),
        15 => {
            let b: [u8; 4] = section.get(at..at + 4)?.try_into().ok()?;
            Some((MmdbValue::Float(f64::from(f32::from_be_bytes(b))), at + 4))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.push(0x40 | u8::try_from(s.len()).unwrap());
        out.extend_from_slice(s.as_bytes());
    }

    /// A tiny IPv4 database of 24 bit records: 1.0.0.0/8 maps to one record.
    fn tiny_db() -> Vec<u8> {
        // Tree of 8 levels along the bits of 1.x.x.x: node i has the left record pointing to
        // the next node for bit 0 and the right record to "no data" (= node_count).
        let node_count = 8usize;
        let mut tree = Vec::new();
        let data_ref = node_count + 16;
        for level in 0..node_count {
            // 1 = 00000001: bits 0000000 then 1
            let (left, right) = if level < 7 {
                (level + 1, node_count)
            } else {
                (node_count, data_ref)
            };
            for rec in [left, right] {
                tree.extend_from_slice(&[(rec >> 16) as u8, (rec >> 8) as u8, rec as u8]);
            }
        }
        let mut data = Vec::new();
        data.push(0xe1); // map of one entry
        put_str(&mut data, "k");
        put_str(&mut data, "v");
        let mut meta = Vec::new();
        meta.push(0xe4); // map of four
        put_str(&mut meta, "node_count");
        meta.extend_from_slice(&[0xa1, node_count as u8]); // u16 size 1
        put_str(&mut meta, "record_size");
        meta.extend_from_slice(&[0xa1, 24]);
        put_str(&mut meta, "ip_version");
        meta.extend_from_slice(&[0xa1, 4]);
        put_str(&mut meta, "database_type");
        put_str(&mut meta, "Test-City");
        let mut file = tree;
        file.extend_from_slice(&[0; 16]);
        file.extend_from_slice(&data);
        file.extend_from_slice(METADATA_MARKER);
        file.extend_from_slice(&meta);
        file
    }

    #[test]
    fn looks_up_a_network_and_reports_its_prefix() {
        let db = MmdbReader::from_bytes(tiny_db()).unwrap();
        assert_eq!(db.database_type(), "Test-City");
        let (value, prefix) = db.lookup("1.2.3.4".parse().unwrap()).unwrap();
        assert_eq!(prefix, 8);
        assert_eq!(value.get("k").and_then(MmdbValue::as_str), Some("v"));
        assert!(db.lookup("9.9.9.9".parse().unwrap()).is_none());
        assert!(db.lookup("::1".parse().unwrap()).is_none());
    }

    #[test]
    fn damaged_input_is_an_error_not_a_crash() {
        assert!(MmdbReader::from_bytes(Vec::new()).is_err());
        let mut db = tiny_db();
        db.truncate(db.len() - 5);
        assert!(MmdbReader::from_bytes(db).is_err());
    }
}
