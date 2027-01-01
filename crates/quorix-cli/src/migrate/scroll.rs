//! Every document of an index, once: a scroll sees each of them as it was when the scroll was
//! opened, on every shard. Paging with `search_after` without a point in time does not.

use serde_json::{Value, json};

use super::http_client::MigrateHttpClient;

/// How long the cluster keeps the cursor between two pages.
const KEEP_ALIVE: &str = "5m";

pub struct Scroll<'a> {
    client: &'a MigrateHttpClient,
    path: String,
    request: Value,
    id: Option<String>,
    total: Option<u64>,
}

impl<'a> Scroll<'a> {
    /// `slice` is the number of this slice and of all of them.
    pub fn new(
        client: &'a MigrateHttpClient,
        index: &str,
        page: usize,
        slice: Option<(usize, usize)>,
    ) -> Self {
        let mut request = json!({
            "size": page,
            "sort": ["_doc"],
            "track_total_hits": true,
            "query": { "match_all": {} }
        });
        if let Some((id, max)) = slice.filter(|(_, max)| *max > 1) {
            request["slice"] = json!({ "id": id, "max": max });
        }
        Self {
            client,
            path: format!("/{index}/_search?scroll={KEEP_ALIVE}"),
            request,
            id: None,
            total: None,
        }
    }

    /// The documents the scroll has in all, known after its first page.
    pub fn total(&self) -> u64 {
        self.total.unwrap_or(0)
    }

    /// The next documents, `None` behind the last one.
    pub async fn next(&mut self) -> Result<Option<Vec<Value>>, String> {
        let (status, mut reply) = self
            .client
            .post_json(&self.path, &self.request)
            .await
            .map_err(|err| err.to_string())?;
        if !status.is_success() {
            return Err(format!(
                "reading the documents returned HTTP {status}: {reply}"
            ));
        }
        if let Some(id) = reply["_scroll_id"].as_str() {
            self.id = Some(id.to_owned());
        }
        // A page without some shard's documents would look like the end of that shard.
        if reply["_shards"]["failed"].as_u64() != Some(0) || reply["timed_out"] == true {
            return Err(format!(
                "the cluster answered in part: {}",
                reply["_shards"]
            ));
        }
        if self.total.is_none() {
            let total = reply["hits"]["total"]["value"].as_u64();
            self.total = Some(total.ok_or("the cluster gave no count of the documents")?);
        }
        let hits = match reply["hits"]["hits"].take() {
            Value::Array(hits) => hits,
            _ => return Err("the cluster gave no list of documents".to_owned()),
        };
        if hits.is_empty() {
            return Ok(None);
        }
        let id = self.id.as_ref().ok_or("the cluster opened no scroll")?;
        self.path = "/_search/scroll".to_owned();
        self.request = json!({ "scroll": KEEP_ALIVE, "scroll_id": id });
        Ok(Some(hits))
    }

    /// Frees the cursor, at the end and after an error.
    pub async fn close(self) {
        let Some(id) = self.id else { return };
        let body = json!({ "scroll_id": [id] });
        if let Err(err) = self
            .client
            .delete_json("/_search/scroll", Some(&body))
            .await
        {
            eprintln!(
                "warning: a scroll on {} stays open: {err}",
                self.client.base_url()
            );
        }
    }
}
