//! The index settings that wait until the documents of a migration are written: a final pipeline
//! would change them a second time, and a block would refuse them. The default pipeline is there
//! from the start: a migration's own requests pass it by, and other writers get it.

use serde_json::{Map, Value};

use super::http_client::MigrateHttpClient;
use super::opensearch::url_name;

const DEFAULT: &str = "index.default_pipeline";
const FINAL: &str = "index.final_pipeline";
const PIPELINES: [&str; 2] = [DEFAULT, FINAL];

/// Takes what waits out of the flat settings of an index that is about to be created. A pipeline
/// that the source does not set, and the final one for now, are `_none`, so that an index template
/// of the target gives the index none.
pub fn hold_back(settings: &mut Map<String, Value>) {
    settings.retain(|key, _| key != FINAL && !key.starts_with("index.blocks."));
    let none = || Value::String("_none".to_owned());
    settings.insert(FINAL.to_owned(), none());
    settings.entry(DEFAULT).or_insert_with(none);
}

/// The settings the index has, by their flat keys; `None` when there is no such index.
pub async fn settings_of(
    client: &MigrateHttpClient,
    index: &str,
) -> Result<Option<Map<String, Value>>, String> {
    let (status, reply) = client
        .get_json(&format!("/{index}/_settings?flat_settings=true"))
        .await
        .map_err(|err| err.to_string())?;
    if status.is_not_found() {
        return Ok(None);
    }
    match reply[index]["settings"].as_object() {
        Some(settings) if status.is_success() => Ok(Some(settings.clone())),
        // A name that stands for other indices, such as an alias, has no settings of its own.
        None if status.is_success() => Ok(None),
        _ => Err(format!(
            "reading the settings of [{index}] failed with HTTP {status}: {reply}"
        )),
    }
}

/// Whether documents can be written to the index as they were stored.
pub async fn writable(target: &MigrateHttpClient, index: &str) -> Result<(), String> {
    let Some(settings) = settings_of(target, index).await? else {
        return Ok(());
    };
    let text = |key: &str| settings.get(key).and_then(Value::as_str);
    if let Some(pipeline) = text("index.final_pipeline").filter(|p| *p != "_none") {
        return Err(format!(
            "it has the final pipeline [{pipeline}], which no request can pass by and which would \
             run over the stored documents again; remove `index.final_pipeline` for the copy and \
             set it again"
        ));
    }
    for block in ["write", "read_only", "read_only_allow_delete"] {
        let key = format!("index.blocks.{block}");
        if text(&key) == Some("true") {
            return Err(format!(
                "it has `{key}`; remove it for the copy and set it again"
            ));
        }
    }
    Ok(())
}

/// Gives the index the pipelines of the source, `source` being its flat settings, now that the
/// documents are there. A pipeline that the target does not have is set all the same and named in
/// `warnings`: writes are refused until it exists, and none passes it by.
pub async fn set_pipelines(
    target: &MigrateHttpClient,
    index: &str,
    source: &Map<String, Value>,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let Some(have) = settings_of(target, index).await? else {
        return Ok(());
    };
    let mut wanted = Map::new();
    for key in PIPELINES {
        let want = source
            .get(key)
            .and_then(Value::as_str)
            .filter(|p| *p != "_none");
        let has = have.get(key).and_then(Value::as_str);
        let Some(pipeline) = want else {
            if has == Some("_none") {
                wanted.insert(key.to_owned(), Value::Null);
            }
            continue;
        };
        let found = match url_name(pipeline) {
            Ok(id) => target
                .get_json(&format!("/_ingest/pipeline/{id}"))
                .await
                .map_err(|err| err.to_string())?
                .0
                .is_success(),
            Err(_) => false,
        };
        if !found {
            warnings.push(format!(
                "index [{index}]: `{key}` names the pipeline [{pipeline}], which the target does \
                 not have; create it before anything else writes to the index"
            ));
        }
        if has.is_none_or(|has| has == "_none") {
            if key == FINAL {
                warnings.push(format!(
                    "index [{index}]: writes of others during the copy went without the final \
                     pipeline [{pipeline}]"
                ));
            }
            wanted.insert(key.to_owned(), Value::String(pipeline.to_owned()));
        }
    }
    put_settings(target, index, wanted, warnings).await
}

/// Gives the index the blocks of the source. They come last: a block can refuse everything else.
pub async fn set_blocks(
    target: &MigrateHttpClient,
    index: &str,
    source: &Map<String, Value>,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let Some(have) = settings_of(target, index).await? else {
        return Ok(());
    };
    let wanted = source
        .iter()
        .filter(|(key, _)| key.starts_with("index.blocks.") && !have.contains_key(*key))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    put_settings(target, index, wanted, warnings).await
}

async fn put_settings(
    target: &MigrateHttpClient,
    index: &str,
    settings: Map<String, Value>,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    if settings.is_empty() {
        return Ok(());
    }
    let keys = settings.keys().cloned().collect::<Vec<_>>().join(", ");
    let (status, reply) = target
        .put_json(&format!("/{index}/_settings"), &Value::Object(settings))
        .await
        .map_err(|err| err.to_string())?;
    if !status.is_success() {
        warnings.push(format!(
            "index [{index}]: setting {keys} failed with HTTP {status}: {reply}"
        ));
    }
    Ok(())
}
