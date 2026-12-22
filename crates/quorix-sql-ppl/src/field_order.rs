//! Column order of OpenSearch SQL/PPL schemas.
//!
//! OpenSearch iterates the index mapping through `java.util.HashMap`s, so the order of
//! columns is the bucket order of `String.hashCode()` under the table size that the number of
//! entries produces. Entries that share a bucket keep their insertion (alphabetical) order.
//!
//! - [`tree_order`] mirrors the SQL/PPL schema and `describe`: every object level is one map,
//!   and the children of a field follow it directly.
//! - [`flat_order`] mirrors `DESCRIBE TABLES`: all dotted paths live in one map.

use std::collections::BTreeMap;

/// Java `String.hashCode()` spread as `HashMap.hash` does.
fn java_spread_hash(s: &str) -> u32 {
    let mut h: u32 = 0;
    for unit in s.encode_utf16() {
        h = h.wrapping_mul(31).wrapping_add(u32::from(unit));
    }
    h ^ (h >> 16)
}

/// Table size of a default-constructed `HashMap` after `count` insertions.
fn table_size(count: usize) -> usize {
    let mut cap = 16_usize;
    while count * 4 > cap * 3 {
        cap *= 2;
    }
    cap
}

/// Orders `keys` (alphabetical on entry) by `HashMap` bucket.
fn bucket_order(keys: &mut [String]) {
    let mask = (table_size(keys.len()) - 1) as u32;
    keys.sort_by_key(|k| java_spread_hash(k) & mask);
}

/// Orders flat dotted `names` the way one `HashMap` holding every path iterates.
#[must_use]
pub fn flat_order(names: &[String]) -> Vec<String> {
    let mut keys: Vec<String> = names.to_vec();
    keys.sort();
    keys.dedup();
    bucket_order(&mut keys);
    keys
}

#[derive(Default)]
struct Node {
    exists: bool,
    children: BTreeMap<String, Node>,
}

fn emit(prefix: &str, level: &BTreeMap<String, Node>, out: &mut Vec<String>) {
    let mut keys: Vec<String> = level.keys().cloned().collect();
    bucket_order(&mut keys);
    for key in keys {
        let node = &level[&key];
        let path = if prefix.is_empty() {
            key
        } else {
            format!("{prefix}.{key}")
        };
        if node.exists {
            out.push(path.clone());
        }
        emit(&path, &node.children, out);
    }
}

/// Orders dotted `names` level by level, each level as one `HashMap`, children right after
/// their parent.
#[must_use]
pub fn tree_order(names: &[String]) -> Vec<String> {
    let mut root: BTreeMap<String, Node> = BTreeMap::new();
    for name in names {
        let mut level = &mut root;
        let mut parts = name.split('.').peekable();
        while let Some(part) = parts.next() {
            let node = level.entry(part.to_owned()).or_default();
            if parts.peek().is_none() {
                node.exists = true;
            }
            level = &mut node.children;
        }
    }
    let mut out = Vec::with_capacity(names.len());
    emit("", &root, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn flat_scalar_mapping_order_matches_opensearch() {
        let got = tree_order(&names(&["k", "t", "sf", "hf", "f", "d", "i", "dt"]));
        assert_eq!(got, ["dt", "sf", "d", "t", "f", "i", "k", "hf"]);
    }

    #[test]
    fn nested_levels_follow_their_parent() {
        let got = tree_order(&names(&[
            "title",
            "body",
            "all_text",
            "category",
            "brand",
            "tags",
            "price",
            "qty",
            "rating",
            "big",
            "in_stock",
            "created",
            "ip",
            "loc",
            "comments",
            "comments.author",
            "comments.stars",
            "comments.text",
            "meta",
        ]));
        assert_eq!(
            &got[..9],
            [
                "big",
                "loc",
                "comments",
                "comments.author",
                "comments.stars",
                "comments.text",
                "all_text",
                "created",
                "ip"
            ]
        );
    }

    #[test]
    fn describe_tables_uses_one_map() {
        let got = flat_order(&names(&[
            "all_text",
            "big",
            "body",
            "brand",
            "category",
            "comments",
            "comments.author",
            "comments.stars",
            "comments.text",
            "created",
            "in_stock",
            "ip",
            "loc",
            "meta",
            "meta.a",
            "meta.b",
            "price",
            "qty",
            "rating",
            "tags",
            "title",
        ]));
        assert_eq!(
            &got[..11],
            [
                "comments.text",
                "big",
                "loc",
                "comments",
                "all_text",
                "created",
                "ip",
                "rating",
                "body",
                "in_stock",
                "title"
            ]
        );
    }
}
