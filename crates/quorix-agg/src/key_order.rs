//! JSON rewriting that keeps the order of the keys, which carries the order of keyed buckets
//! and which [`serde_json::Value`] forgets.

use crate::ast::{AggKind, AggTree};

/// The order of the object keys of a JSON text; a parsed [`serde_json::Value`] forgets it.
enum KeyOrder {
    Object(Vec<(String, KeyOrder)>),
    Array(Vec<KeyOrder>),
    Other,
}

impl<'de> serde::Deserialize<'de> for KeyOrder {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = KeyOrder;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON value")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<KeyOrder, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(KeyOrder::Object(entries))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<KeyOrder, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(KeyOrder::Array(items))
            }

            fn visit_bool<E>(self, _: bool) -> Result<KeyOrder, E> {
                Ok(KeyOrder::Other)
            }

            fn visit_i64<E>(self, _: i64) -> Result<KeyOrder, E> {
                Ok(KeyOrder::Other)
            }

            fn visit_u64<E>(self, _: u64) -> Result<KeyOrder, E> {
                Ok(KeyOrder::Other)
            }

            fn visit_f64<E>(self, _: f64) -> Result<KeyOrder, E> {
                Ok(KeyOrder::Other)
            }

            fn visit_str<E>(self, _: &str) -> Result<KeyOrder, E> {
                Ok(KeyOrder::Other)
            }

            fn visit_unit<E>(self) -> Result<KeyOrder, E> {
                Ok(KeyOrder::Other)
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

/// `value` with its object keys in the order `order` has them; new keys follow.
struct Ordered<'a>(&'a serde_json::Value, &'a KeyOrder);

impl serde::Serialize for Ordered<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match (self.0, self.1) {
            (serde_json::Value::Object(object), KeyOrder::Object(entries)) => {
                let mut map = serializer.serialize_map(Some(object.len()))?;
                let mut written = std::collections::HashSet::new();
                for (key, order) in entries {
                    // `typed_keys` renames `name` to `type#name` after the text was written.
                    let found = object.get_key_value(key).or_else(|| {
                        object.iter().find(|(renamed, _)| {
                            renamed.split_once('#').is_some_and(|(_, name)| name == key)
                        })
                    });
                    if let Some((name, value)) = found
                        && written.insert(name.as_str())
                    {
                        map.serialize_entry(name, &Ordered(value, order))?;
                    }
                }
                for (key, value) in object {
                    if !written.contains(key.as_str()) {
                        map.serialize_entry(key, value)?;
                    }
                }
                map.end()
            }
            (serde_json::Value::Array(items), KeyOrder::Array(orders)) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for (at, value) in items.iter().enumerate() {
                    seq.serialize_element(&Ordered(
                        value,
                        orders.get(at).unwrap_or(&KeyOrder::Other),
                    ))?;
                }
                seq.end()
            }
            (value, _) => value.serialize(serializer),
        }
    }
}

/// Writes `value`, read from `text` and changed since, without sorting keyed buckets.
///
/// # Errors
/// When `text` is no JSON or `value` cannot be serialized.
pub fn write_in_order_of(text: &str, value: &serde_json::Value) -> serde_json::Result<String> {
    let order: KeyOrder = serde_json::from_str(text)?;
    serde_json::to_string(&Ordered(value, &order))
}

/// [`write_in_order_of`] for the results of `tree`. Only keyed buckets have an order that sorted
/// keys lose, so without them the text is not read a second time.
///
/// # Errors
/// When `text` is no JSON or `value` cannot be serialized.
pub fn write_aggregations_in_order(
    text: &str,
    value: &serde_json::Value,
    tree: &AggTree,
) -> serde_json::Result<String> {
    if has_keyed_buckets(tree) {
        write_in_order_of(text, value)
    } else {
        serde_json::to_string(value)
    }
}

fn has_keyed_buckets(tree: &AggTree) -> bool {
    tree.iter().any(|(_, spec)| {
        (match &spec.kind {
            AggKind::Histogram(histogram) => histogram.keyed,
            AggKind::DateHistogram(histogram) => histogram.keyed,
            AggKind::Range(range) => range.keyed,
            AggKind::DateRange(range) => range.keyed,
            AggKind::IpRange(range) => range.keyed,
            AggKind::GeoDistance(distance) => distance.keyed,
            _ => false,
        }) || has_keyed_buckets(&spec.sub_aggs)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyed_buckets_below_other_aggregations_keep_their_order() {
        let text = r#"{"t":{"buckets":[{"h":{"buckets":{"5.0":1,"10.0":2}}}]}}"#;
        let value = serde_json::from_str(text).unwrap();
        let tree = |keyed: bool| {
            let body = format!(
                r#"{{"t":{{"terms":{{"field":"a"}},"aggs":{{"h":{{"histogram":{{"field":"n","interval":5,"keyed":{keyed}}}}}}}}}}}"#
            );
            crate::parse_aggs_bytes(body.as_bytes()).unwrap()
        };
        assert_eq!(
            write_aggregations_in_order(text, &value, &tree(true)).unwrap(),
            text
        );
        assert!(!has_keyed_buckets(&tree(false)));
    }
}
