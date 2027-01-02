use super::*;

/// Engine-backed [`quorix_cluster::PullIngestionSink`] that canonicalizes NDJSON document
/// payloads with the zero-DOM arena parser and indexes them through [`SingleNodeEngine`].
#[derive(Debug)]
pub(super) struct EngineIngestSink {
    pub(super) engine: std::sync::Weak<SingleNodeEngine>,
}

impl EngineIngestSink {
    fn new(engine: &Arc<SingleNodeEngine>) -> Self {
        Self {
            engine: Arc::downgrade(engine),
        }
    }
}

pub(super) fn engine_ingest_sink(
    engine: &Arc<SingleNodeEngine>,
) -> Arc<dyn quorix_cluster::PullIngestionSink> {
    Arc::new(EngineIngestSink::new(engine))
}

impl quorix_cluster::PullIngestionSink for EngineIngestSink {
    fn ingest_document<'a>(
        &'a self,
        index_name: &'a str,
        _shard_id: u32,
        payload: &'a [u8],
    ) -> BoxFuture<'a, QuorixResult<()>> {
        Box::pin(async move {
            let engine = self.engine.upgrade().ok_or_else(|| QuorixError::Internal {
                reason: "pull ingestion engine has been dropped".to_owned(),
                caused_by: None,
            })?;
            let mut pool = DocArenaPool::new();
            let parsed = parse_document_dedup(payload, &mut pool)?;
            let id = parsed
                .root
                .get("_id")
                .or_else(|| parsed.root.get("id"))
                .and_then(ArenaValue::as_str)
                .map(str::to_owned);
            let canonical = match parsed.codec_path {
                SourceCodecPath::RawUtf8ZeroReencode { bytes, .. } => bytes.to_vec(),
                SourceCodecPath::ReencodeRequired { .. } => {
                    let mut out = Vec::with_capacity(payload.len());
                    crate::json_out::write_dedup_object(&mut out, &parsed.root);
                    out
                }
            };
            let opts = WriteOptions::default();
            engine.index_doc_canonical_by_name(index_name, id.as_deref(), &canonical, &opts)?;
            Ok(())
        })
    }
}
