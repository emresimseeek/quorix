//! Adding up the answers of nodes that ran the same request on their own shards.

use serde_json::Value;

const COUNTS: [&str; 4] = ["total", "successful", "skipped", "failed"];

/// Merges answers that carry `_shards`: the counts are added, everything else comes from the
/// first answer. `None` when the first answer is not a JSON object.
#[must_use]
pub fn merge_shards(bodies: &[&[u8]]) -> Option<Vec<u8>> {
    let (first, rest) = bodies.split_first()?;
    let mut merged: Value = serde_json::from_slice(first).ok()?;
    let root = merged.as_object_mut()?;
    let shards = root
        .entry("_shards")
        .or_insert_with(|| Value::Object(serde_json::Map::new()))
        .as_object_mut()?;
    for body in rest {
        let Ok(Value::Object(other)) = serde_json::from_slice::<Value>(body) else {
            continue;
        };
        let Some(Value::Object(counts)) = other.get("_shards") else {
            continue;
        };
        for key in COUNTS {
            let add = counts.get(key).and_then(Value::as_u64).unwrap_or(0);
            if add == 0 {
                continue;
            }
            let have = shards.get(key).and_then(Value::as_u64).unwrap_or(0);
            shards.insert(key.to_owned(), Value::from(have.saturating_add(add)));
        }
    }
    serde_json::to_vec(&merged).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn an_answer_that_is_not_an_object_gives_none() {
        assert!(merge_shards(&[b"[1]"]).is_none());
        assert!(merge_shards(&[]).is_none());
    }
}
