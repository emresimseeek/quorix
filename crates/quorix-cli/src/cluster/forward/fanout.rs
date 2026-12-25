//! Adding up the answers of nodes that ran the same request on their own shards.

use serde_json::Value;

const COUNTS: [&str; 4] = ["total", "successful", "skipped", "failed"];

/// Merges answers that carry `_shards` and `indices`: shard counts are added, per-index shard maps
/// (as in `_segments` and `_stats?level=shards`) and per-index recovery shard lists (as in
/// `_recovery`) are merged by shard/node so split indices across nodes keep every unit, and
/// everything else comes from the first answer. `None` when the first answer is not a JSON object.
#[must_use]
pub fn merge_shards(bodies: &[&[u8]]) -> Option<Vec<u8>> {
    let (first, rest) = bodies.split_first()?;
    let mut merged: Value = serde_json::from_slice(first).ok()?;
    let root = merged.as_object_mut()?;
    root.entry("_shards")
        .or_insert_with(|| Value::Object(serde_json::Map::new()))
        .as_object_mut()?;
    for body in rest {
        let Ok(Value::Object(other)) = serde_json::from_slice::<Value>(body) else {
            continue;
        };
        if let Some(Value::Object(counts)) = other.get("_shards")
            && let Some(Value::Object(shards)) = root.get_mut("_shards")
        {
            for key in COUNTS {
                let add = counts.get(key).and_then(Value::as_u64).unwrap_or(0);
                if add == 0 {
                    continue;
                }
                let have = shards.get(key).and_then(Value::as_u64).unwrap_or(0);
                shards.insert(key.to_owned(), Value::from(have.saturating_add(add)));
            }
        }
        for (name, value) in &other {
            let Value::Object(theirs) = value else {
                continue;
            };
            match name.as_str() {
                "_shards" => {}
                // Objects that name the indices one level down.
                "indices" | "upgraded_indices" => {
                    if let Value::Object(mine) = root
                        .entry(name.clone())
                        .or_insert_with(|| Value::Object(serde_json::Map::new()))
                    {
                        for (index, entry) in theirs {
                            match mine.get_mut(index) {
                                Some(existing) => merge_index_entry(existing, entry),
                                None => {
                                    mine.insert(index.clone(), entry.clone());
                                }
                            }
                        }
                    }
                }
                // `_recovery` and `GET _upgrade` name the indices at the top level.
                _ => match root.get_mut(name) {
                    Some(existing) => merge_index_entry(existing, value),
                    None => {
                        root.insert(name.clone(), value.clone());
                    }
                },
            }
        }
    }
    if root
        .get("_shards")
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty)
    {
        root.remove("_shards");
    }
    serde_json::to_vec(&merged).ok()
}

fn merge_index_entry(mine: &mut Value, theirs: &Value) {
    let (Some(mine_obj), Some(theirs_obj)) = (mine.as_object_mut(), theirs.as_object()) else {
        return;
    };
    let Some(their_shards) = theirs_obj.get("shards") else {
        return;
    };
    match (mine_obj.get_mut("shards"), their_shards) {
        // `_segments` and `_stats?level=shards`: `{ "<shard>": [ copy, ... ] }`.
        (Some(Value::Object(my_map)), Value::Object(their_map)) => {
            for (shard_id, their_copies) in their_map {
                match (my_map.get_mut(shard_id), their_copies) {
                    (Some(Value::Array(my_copies)), Value::Array(copies)) => {
                        for copy in copies {
                            let node_key = shard_copy_key(copy);
                            let exists = node_key.is_some()
                                && my_copies.iter().any(|m| shard_copy_key(m) == node_key);
                            if !exists {
                                my_copies.push(copy.clone());
                            }
                        }
                    }
                    (None, _) => {
                        my_map.insert(shard_id.clone(), their_copies.clone());
                    }
                    _ => {}
                }
            }
        }
        // `_recovery`: `{ "shards": [ { "id": 0, "target": { "id": "n1" }, ... } ] }`.
        (Some(Value::Array(my_list)), Value::Array(their_list)) => {
            for entry in their_list {
                let key = recovery_entry_key(entry);
                let exists = key.is_some() && my_list.iter().any(|m| recovery_entry_key(m) == key);
                if !exists {
                    my_list.push(entry.clone());
                }
            }
        }
        (None, _) => {
            mine_obj.insert("shards".to_owned(), their_shards.clone());
        }
        _ => {}
    }
}

fn shard_copy_key(copy: &Value) -> Option<(&str, bool)> {
    let routing = copy.get("routing")?;
    Some((
        routing.get("node")?.as_str()?,
        routing
            .get("primary")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    ))
}

fn recovery_entry_key(entry: &Value) -> Option<(u64, &str)> {
    Some((
        entry.get("id")?.as_u64()?,
        entry.get("target")?.get("id")?.as_str()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_named_at_the_top_level_are_put_together() {
        let a = br#"{"one":{"shards":[]}}"#;
        let b = br#"{"two":{"shards":[]}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(
            value,
            serde_json::json!({"one":{"shards":[]},"two":{"shards":[]}})
        );
    }

    #[test]
    fn upgraded_indices_are_put_together() {
        let a = br#"{"_shards":{"total":2},"upgraded_indices":{"x":{}}}"#;
        let b = br#"{"_shards":{"total":2},"upgraded_indices":{"y":{}}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(
            value["upgraded_indices"],
            serde_json::json!({"x":{},"y":{}})
        );
        assert_eq!(value["_shards"]["total"], 4);
    }

    #[test]
    fn shard_counts_add_up() {
        let a = br#"{"_shards":{"total":2,"successful":2,"failed":0}}"#;
        let b = br#"{"_shards":{"total":4,"successful":3,"failed":1}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(value["_shards"]["total"], 6);
        assert_eq!(value["_shards"]["successful"], 5);
        assert_eq!(value["_shards"]["failed"], 1);
    }

    #[test]
    fn the_indices_of_all_answers_are_put_together() {
        let a = br#"{"_shards":{"total":1},"indices":{"x":{"n":1}}}"#;
        let b = br#"{"_shards":{"total":1},"indices":{"x":{"n":2},"y":{"n":3}}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(value["indices"]["x"]["n"], 1);
        assert_eq!(value["indices"]["y"]["n"], 3);
        assert_eq!(value["_shards"]["total"], 2);
    }

    #[test]
    fn an_answer_that_is_not_an_object_gives_none() {
        assert!(merge_shards(&[b"[1]"]).is_none());
        assert!(merge_shards(&[]).is_none());
    }

    #[test]
    fn merge_shards_combines_split_units_across_nodes_for_segments_and_recovery() {
        let seg_a = br#"{"_shards":{"total":1,"successful":1,"failed":0},"indices":{"s":{"shards":{"0":[{"routing":{"state":"STARTED","primary":true,"node":"n1"},"segments":{}}]}}}}"#;
        let seg_b = br#"{"_shards":{"total":1,"successful":1,"failed":0},"indices":{"s":{"shards":{"1":[{"routing":{"state":"STARTED","primary":true,"node":"n2"},"segments":{}}]}}}}"#;
        let seg_b_dup = br#"{"_shards":{"total":0,"successful":0,"failed":0},"indices":{"s":{"shards":{"1":[{"routing":{"state":"STARTED","primary":true,"node":"n2"},"segments":{}}]}}}}"#;
        let merged = merge_shards(&[seg_a, seg_b, seg_b_dup]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(value["_shards"]["total"], 2);
        assert_eq!(value["_shards"]["successful"], 2);
        assert_eq!(
            value["indices"]["s"]["shards"]["0"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            value["indices"]["s"]["shards"]["1"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        let rec_a = br#"{"s":{"shards":[{"id":0,"target":{"id":"n1"}}]}}"#;
        let rec_b =
            br#"{"s":{"shards":[{"id":0,"target":{"id":"n1"}},{"id":1,"target":{"id":"n2"}}]}}"#;
        let merged_rec = merge_shards(&[rec_a, rec_b]).expect("merged recovery");
        let rec: Value = serde_json::from_slice(&merged_rec).expect("json");
        assert_eq!(rec["s"]["shards"].as_array().unwrap().len(), 2);
    }
}
