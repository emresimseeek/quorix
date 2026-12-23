//! Mapping side of the `join` field type: the `relations` parameter, the rules for changing it
//! and the check that an index holds one join field only.

use std::collections::BTreeMap;
use std::fmt;

use quorix_common::{FieldMapping, FieldType, JoinConfig, QuorixError, QuorixResult};
use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde_json::Value;

use super::text_params::RawParam;

/// `relations` of a join field as sent: parents in request order, children as listed.
#[derive(Debug)]
pub(super) struct RawRelations(pub Vec<(String, Vec<String>)>);

fn scalar_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

impl<'de> Deserialize<'de> for RawRelations {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Rel;
        impl<'de> Visitor<'de> for Rel {
            type Value = RawRelations;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object of relations")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<RawRelations, A::Error> {
                let mut out: Vec<(String, Vec<String>)> = Vec::new();
                while let Some((parent, value)) = map.next_entry::<String, Value>()? {
                    let children = match &value {
                        Value::Array(items) => items.iter().map(scalar_text).collect(),
                        other => vec![scalar_text(other)],
                    };
                    if let Some(slot) = out.iter_mut().find(|(p, _)| *p == parent) {
                        slot.1 = children;
                    } else {
                        out.push((parent, children));
                    }
                }
                Ok(RawRelations(out))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<RawRelations, E> {
                Err(E::custom(format!(
                    "relations should be a hash but was of type: class java.lang.String ({v})"
                )))
            }
        }
        deserializer.deserialize_any(Rel)
    }
}

/// Java `String.hashCode` over UTF-16 code units.
fn java_hash(text: &str) -> i32 {
    text.encode_utf16().fold(0_i32, |h, unit| {
        h.wrapping_mul(31).wrapping_add(i32::from(unit))
    })
}

/// The order in which a Java `HashSet` built from `names` lists its members.
pub(super) fn java_set_order(names: &[String]) -> Vec<String> {
    let mut distinct: Vec<&String> = Vec::with_capacity(names.len());
    for name in names {
        if !distinct.contains(&name) {
            distinct.push(name);
        }
    }
    if names.len() <= 1 {
        return distinct.into_iter().cloned().collect();
    }
    let wanted = (names.len() * 4 / 3 + 1).max(16);
    let table = wanted.next_power_of_two();
    let mut keyed: Vec<(usize, usize, &String)> = distinct
        .into_iter()
        .enumerate()
        .map(|(pos, name)| {
            let h = java_hash(name).cast_unsigned();
            let spread = h ^ (h >> 16);
            ((spread as usize) & (table - 1), pos, name)
        })
        .collect();
    keyed.sort_by_key(|(bucket, pos, _)| (*bucket, *pos));
    keyed.into_iter().map(|(_, _, n)| n.clone()).collect()
}

fn parse_eager(index: &str, value: &RawParam) -> QuorixResult<bool> {
    match value {
        RawParam::Bool(b) => Ok(*b),
        RawParam::Str(s) if s == "true" => Ok(true),
        RawParam::Str(s) if s == "false" => Ok(false),
        other => Err(QuorixError::MapperParsing {
            reason: format!(
                "Failed to parse value [{}] as only [true] or [false] are allowed.",
                other.java_string()
            ),
            index: Some(index.to_owned()),
            caused_by: None,
        }),
    }
}

fn conflicts_error(path: &str, conflicts: &[String]) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!(
            "Mapper for [{path}] conflicts with existing mapping:\n[{}]",
            conflicts.join(", ")
        ),
    }
}

/// Builds the join configuration of `path` from the parameters of the request and checks it
/// against the configuration that exists.
pub(super) fn build_join_config(
    index: &str,
    path: &str,
    relations: Option<RawRelations>,
    eager: Option<&RawParam>,
    existing: Option<&JoinConfig>,
) -> QuorixResult<JoinConfig> {
    let eager_global_ordinals = match eager {
        Some(value) => parse_eager(index, value)?,
        None => true,
    };
    let relations: Vec<(String, Vec<String>)> = relations
        .map(|r| r.0)
        .unwrap_or_default()
        .into_iter()
        .map(|(parent, children)| {
            let ordered = java_set_order(&children);
            (parent, ordered)
        })
        .collect();

    let mut seen: Vec<&str> = Vec::new();
    let mut conflicts = Vec::new();
    for (_, children) in &relations {
        for child in children {
            if seen.contains(&child.as_str()) {
                conflicts.push(format!("[{child}] cannot have multiple parents"));
            } else {
                seen.push(child);
            }
        }
    }
    if !conflicts.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "invalid definition for join field [{path}]:\n[{}]",
                conflicts.join(", ")
            ),
        });
    }

    let config = JoinConfig {
        eager_global_ordinals,
        relations,
    };
    if let Some(old) = existing {
        let mut conflicts = Vec::new();
        for (parent, _) in &old.relations {
            if config.children_of(parent).is_none() {
                conflicts.push(format!(
                    "cannot remove parent [{parent}] in join field [{path}]"
                ));
            }
        }
        for (parent, children) in &config.relations {
            match old.children_of(parent) {
                None => {
                    if old.parent_of(parent).is_some() {
                        conflicts.push(format!(
                            "cannot create parent [{parent}] from an existing child"
                        ));
                    }
                    for child in children {
                        if old.children_of(child).is_some() {
                            conflicts.push(format!(
                                "cannot create child [{child}] from an existing parent"
                            ));
                        }
                    }
                }
                Some(old_children) => {
                    for child in old_children {
                        if !children.contains(child) {
                            conflicts.push(format!(
                                "cannot remove child [{child}] in join field [{path}]"
                            ));
                        }
                    }
                }
            }
        }
        if !conflicts.is_empty() {
            return Err(conflicts_error(path, &conflicts));
        }
    }
    Ok(config)
}

/// Checks that the join fields among `staged` stay top level and that the index ends up with one.
pub(super) fn validate_join_fields(
    index: &str,
    staged: &BTreeMap<String, FieldMapping>,
    existing: &BTreeMap<String, FieldMapping>,
) -> QuorixResult<()> {
    fn walk(prefix: &str, fields: &BTreeMap<String, FieldMapping>, out: &mut Vec<String>) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if field.field_type == FieldType::Join {
                out.push(path.clone());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut incoming = Vec::new();
    walk("", staged, &mut incoming);
    if incoming.is_empty() {
        return Ok(());
    }
    if let Some(nested) = incoming.iter().find(|p| p.contains('.')) {
        return Err(QuorixError::MapperParsing {
            reason: format!(
                "Failed to parse mapping [_doc]: join field [{nested}] cannot be added inside an object or in a multi-field"
            ),
            index: Some(index.to_owned()),
            caused_by: None,
        });
    }
    let mut current = Vec::new();
    walk("", existing, &mut current);
    let mut all = current;
    for path in incoming {
        if !all.contains(&path) {
            all.push(path);
        }
    }
    if all.len() > 1 {
        return Err(QuorixError::MapperParsing {
            reason: "Field [_parent_join] is defined more than once".to_owned(),
            index: Some(index.to_owned()),
            caused_by: None,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn java_set_order_follows_bucket_order() {
        // "a" and "c" hash to buckets 1 and 3, "n" to 14.
        assert_eq!(
            java_set_order(&names(&["n", "c", "a"])),
            names(&["a", "c", "n"])
        );
        assert_eq!(java_set_order(&names(&["x", "x"])), names(&["x"]));
    }

    #[test]
    fn existing_relations_cannot_be_removed() {
        let old = JoinConfig {
            eager_global_ordinals: true,
            relations: vec![("q".to_owned(), names(&["a", "c"]))],
        };
        let rels = RawRelations(vec![("q".to_owned(), names(&["a"]))]);
        let err = build_join_config("i", "j", Some(rels), None, Some(&old)).unwrap_err();
        assert!(err.to_string().contains("cannot remove child [c]"));
    }
}
