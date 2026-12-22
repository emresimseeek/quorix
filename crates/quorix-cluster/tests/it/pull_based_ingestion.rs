//! Integration tests: OpenSearch 3.10 pull-based ingestion from object storage.
//!
//! Covers zero-duplicate pause/resume + primary failover recovery from durable
//! `pull_offset_<gen>.qmeta` checkpoints, backpressure throttling/resumption, and Drop vs Block
//! malformed-record handling.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use quorix_cluster::remote_segments::{
    PutCasMode, QuorixObjectStore, SimObjectStore, SimStorageIo, StorageIo,
};
use quorix_cluster::{
    BackpressureSignal, IngestionErrorStrategy, ObjectStorePullSource, PointerInitReset,
    PollOutcome, PollerState, PullIngestionConfig, PullIngestionSink, PullIngestionSource,
    ShardPullPoller,
};
use quorix_common::{BoxFuture, QuorixClock, QuorixResult, SimClock};

#[derive(Debug)]
struct CountingSink {
    seen: Mutex<BTreeMap<Vec<u8>, u64>>,
    total: AtomicU64,
}

impl CountingSink {
    fn new() -> Self {
        Self {
            seen: Mutex::new(BTreeMap::new()),
            total: AtomicU64::new(0),
        }
    }

    fn total(&self) -> u64 {
        self.total.load(Ordering::SeqCst)
    }

    fn duplicates(&self) -> usize {
        self.seen
            .lock()
            .expect("seen mutex")
            .values()
            .filter(|count| **count > 1)
            .count()
    }

    fn unique(&self) -> usize {
        self.seen.lock().expect("seen mutex").len()
    }
}

impl PullIngestionSink for CountingSink {
    fn ingest_document<'a>(
        &'a self,
        _index_name: &'a str,
        _shard_id: u32,
        payload: &'a [u8],
    ) -> BoxFuture<'a, QuorixResult<()>> {
        Box::pin(async move {
            let mut seen = self.seen.lock().expect("seen mutex");
            let count = seen.entry(payload.to_vec()).or_insert(0);
            *count += 1;
            if *count > 1 {
                drop(seen);
                return Err(quorix_common::QuorixError::Internal {
                    reason: "duplicate document observed".to_owned(),
                    caused_by: None,
                });
            }
            self.total.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
    }
}

async fn put_ndjson_objects(
    store: &Arc<dyn QuorixObjectStore>,
    prefix: &str,
    shard_id: u32,
    total_docs: usize,
    objects: usize,
) -> Vec<String> {
    let per_object = total_docs / objects;
    let mut keys = Vec::with_capacity(objects);
    for object_idx in 0..objects {
        let start = object_idx * per_object;
        let end = if object_idx + 1 == objects {
            total_docs
        } else {
            start + per_object
        };
        let mut data = String::new();
        for doc in start..end {
            data.push_str(&format!(
                "{{\"id\":\"doc-{doc:07}\",\"seq\":{doc},\"payload\":\"value-{doc}\"}}\n"
            ));
        }
        let key = format!("{prefix}/shard_{shard_id}/part-{object_idx:05}.ndjson");
        store
            .put_bytes(&key, data.into_bytes(), PutCasMode::Overwrite)
            .await
            .expect("put ndjson object");
        keys.push(key);
    }
    keys
}

async fn poll_to_end<S: StorageIo>(
    poller: &ShardPullPoller<S>,
    max_steps: usize,
) -> Vec<PollOutcome> {
    let mut outcomes = Vec::new();
    for _ in 0..max_steps {
        let outcome = poller
            .poll_once(BackpressureSignal::default())
            .await
            .expect("poll once");
        let done = match &outcome {
            PollOutcome::Polled {
                docs_ingested,
                docs_failed,
                at_end,
                ..
            } => *at_end && *docs_ingested == 0 && *docs_failed == 0,
            PollOutcome::Backpressured
            | PollOutcome::Paused
            | PollOutcome::Stopped
            | PollOutcome::Failed => true,
        };
        outcomes.push(outcome);
        if done {
            return outcomes;
        }
    }
    panic!("poller did not reach idle end within {max_steps} steps");
}

async fn run_zero_duplicate_failover(total_docs: usize, objects: usize, batch_size: usize) {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(Arc::clone(&clock), 152));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;
    put_ndjson_objects(&store, "logs", 0, total_docs, objects).await;

    let io = Arc::new(SimStorageIo::new());
    let shard_dir = PathBuf::from("/shards/logs/0");
    io.create_dir_all(&shard_dir).expect("create shard dir");

    let config = PullIngestionConfig::new("logs", 0)
        .with_prefix("logs")
        .with_poll_batch_size(batch_size)
        .with_error_strategy(IngestionErrorStrategy::Drop);
    let source: Arc<dyn PullIngestionSource> = Arc::new(ObjectStorePullSource::from_config(
        Arc::clone(&store),
        &config,
    ));
    let sink = Arc::new(CountingSink::new());
    let sink_handle: Arc<dyn PullIngestionSink> = Arc::clone(&sink) as Arc<dyn PullIngestionSink>;

    let primary = ShardPullPoller::open(
        Arc::clone(&io),
        shard_dir.clone(),
        config.clone(),
        Arc::clone(&source),
        Arc::clone(&sink_handle),
    )
    .await
    .expect("open primary poller")
    .with_primary_term(1);

    // Pause mid-stream after a handful of batches.
    let mut paused_mid_stream = false;
    for _ in 0..500 {
        match primary
            .poll_once(BackpressureSignal::default())
            .await
            .expect("poll")
        {
            PollOutcome::Polled { docs_ingested, .. } if docs_ingested > 0 => {}
            _ => break,
        }
        if sink.total() as usize > total_docs / 4 {
            paused_mid_stream = true;
            break;
        }
    }
    assert!(paused_mid_stream, "must pause mid-stream before completion");
    let ingested_before_pause = sink.total();
    assert!(ingested_before_pause > 0 && ingested_before_pause < total_docs as u64);

    primary.pause().await.expect("pause primary");
    let snapshot = primary.state_snapshot();
    assert_eq!(snapshot.poller_state, PollerState::Paused);
    assert!(snapshot.poller_paused);
    assert_eq!(snapshot.ingested_docs, ingested_before_pause);

    let durable = primary
        .durable_checkpoint()
        .await
        .expect("read durable checkpoint")
        .expect("checkpoint exists");
    assert!(durable.paused, "paused flag must be durable");
    assert!(durable.has_pointer);
    assert_eq!(durable.total_ingested, ingested_before_pause);
    assert_eq!(durable.primary_term, 1);

    // Simulate primary failover: brand-new poller on the same durable storage directory.
    let recovered = ShardPullPoller::open(
        Arc::clone(&io),
        shard_dir.clone(),
        config.clone(),
        Arc::clone(&source),
        sink_handle,
    )
    .await
    .expect("recover poller")
    .with_primary_term(2);
    let recovered_snapshot = recovered.state_snapshot();
    assert_eq!(
        recovered_snapshot.poller_state,
        PollerState::Paused,
        "paused state must be preserved across failover"
    );
    assert!(recovered_snapshot.poller_paused);
    assert_eq!(recovered_snapshot.ingested_docs, ingested_before_pause);
    assert_eq!(
        recovered.current_pointer(),
        durable.pointer(),
        "new primary must resume at exact committed pointer"
    );
    assert_eq!(
        recovered
            .poll_once(BackpressureSignal::default())
            .await
            .expect("poll while paused"),
        PollOutcome::Paused
    );
    assert_eq!(sink.total(), ingested_before_pause);

    recovered.resume(None).await.expect("resume recovered");
    assert!(!recovered.state_snapshot().poller_paused);
    assert_eq!(
        recovered.state_snapshot().poller_state,
        PollerState::Polling
    );

    let outcomes = poll_to_end(&recovered, 1000).await;
    assert!(
        outcomes
            .iter()
            .any(|outcome| matches!(outcome, PollOutcome::Polled { at_end: true, .. })),
        "must observe end-of-source"
    );

    let final_snapshot = recovered.state_snapshot();
    assert_eq!(final_snapshot.ingested_docs, total_docs as u64);
    assert_eq!(final_snapshot.failed_docs, 0);
    assert_eq!(sink.total(), total_docs as u64);
    assert_eq!(sink.unique(), total_docs);
    assert_eq!(
        sink.duplicates(),
        0,
        "zero duplicates after failover resume"
    );

    let final_cp = recovered
        .durable_checkpoint()
        .await
        .expect("read final checkpoint")
        .expect("final checkpoint exists");
    assert!(!final_cp.paused);
    assert_eq!(final_cp.total_ingested, total_docs as u64);
    assert_eq!(final_cp.primary_term, 2);
    assert_eq!(final_cp.record_offset, (total_docs / objects) as u64);
}

#[tokio::test]
async fn pause_resume_and_primary_failover_resume_with_zero_duplicates() {
    run_zero_duplicate_failover(10_000, 5, 333).await;
}

#[tokio::test]
#[ignore = "100K document scale validation test"]
async fn scale_100k_docs_pause_failover_zero_duplicates() {
    run_zero_duplicate_failover(100_000, 10, 2_000).await;
}

#[tokio::test]
async fn backpressure_throttles_and_resumes_without_losing_offsets() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(clock, 153));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;
    put_ndjson_objects(&store, "bp", 0, 200, 1).await;
    let io = Arc::new(SimStorageIo::new());
    let shard_dir = PathBuf::from("/shards/bp/0");
    io.create_dir_all(&shard_dir).expect("shard dir");
    let config = PullIngestionConfig::new("bp", 0)
        .with_prefix("bp")
        .with_poll_batch_size(50)
        .with_max_buffer_ratio(0.80)
        .with_high_watermark_ratio(0.90);
    let source: Arc<dyn PullIngestionSource> = Arc::new(ObjectStorePullSource::from_config(
        Arc::clone(&store),
        &config,
    ));
    let sink = Arc::new(CountingSink::new());
    let poller = ShardPullPoller::open(io, shard_dir, config, source, sink.clone())
        .await
        .expect("open poller");

    // DWPT buffer ratio reaches max_buffer_ratio -> throttle.
    assert_eq!(
        poller
            .poll_once(BackpressureSignal::new(0.85, 0.10))
            .await
            .expect("poll under dwpt pressure"),
        PollOutcome::Backpressured
    );
    let snap = poller.state_snapshot();
    assert_eq!(snap.poller_state, PollerState::PollingPausedByBackpressure);
    assert_eq!(snap.ingested_docs, 0);
    assert!(poller.current_pointer().is_none());

    // Disk usage ratio reaches high_watermark_ratio -> throttle.
    assert_eq!(
        poller
            .poll_once(BackpressureSignal::new(0.10, 0.95))
            .await
            .expect("poll under disk pressure"),
        PollOutcome::Backpressured
    );
    assert_eq!(sink.total(), 0);

    // Pressure drops -> automatically resumes at the same pointer with no skipped batches.
    match poller
        .poll_once(BackpressureSignal::default())
        .await
        .expect("poll after pressure drops")
    {
        PollOutcome::Polled { docs_ingested, .. } => assert_eq!(docs_ingested, 50),
        other => panic!("expected Polled, got {other:?}"),
    }
    assert_eq!(poller.state_snapshot().poller_state, PollerState::Polling);
    poll_to_end(&poller, 100).await;
    assert_eq!(sink.total(), 200);
    assert_eq!(sink.duplicates(), 0);
}

#[tokio::test]
async fn drop_skips_malformed_while_block_halts_polling() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(clock, 154));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;
    let data = concat!(
        "{\"id\":\"a\"}\n",
        "{broken json line\n",
        "{\"id\":\"b\"}\n",
        "{\"id\":\"c\"}\n"
    );
    store
        .put_bytes(
            "err/shard_0/part-0.ndjson",
            data.as_bytes().to_vec(),
            PutCasMode::Overwrite,
        )
        .await
        .expect("put");

    let io = Arc::new(SimStorageIo::new());
    let drop_dir = PathBuf::from("/shards/err_drop/0");
    io.create_dir_all(&drop_dir).expect("dir");
    let drop_cfg = PullIngestionConfig::new("err-drop", 0)
        .with_prefix("err")
        .with_poll_batch_size(10)
        .with_error_strategy(IngestionErrorStrategy::Drop);
    let drop_source: Arc<dyn PullIngestionSource> = Arc::new(ObjectStorePullSource::from_config(
        Arc::clone(&store),
        &drop_cfg,
    ));
    let drop_sink = Arc::new(CountingSink::new());
    let drop_poller = ShardPullPoller::open(
        Arc::clone(&io),
        drop_dir,
        drop_cfg,
        drop_source,
        drop_sink.clone(),
    )
    .await
    .expect("open drop poller");
    poll_to_end(&drop_poller, 20).await;
    let drop_state = drop_poller.state_snapshot();
    assert_eq!(drop_state.ingested_docs, 3);
    assert_eq!(drop_state.failed_docs, 1);
    assert_eq!(drop_state.poller_state, PollerState::Polling);
    assert_eq!(drop_sink.total(), 3);

    let block_dir = PathBuf::from("/shards/err_block/0");
    io.create_dir_all(&block_dir).expect("dir");
    let block_cfg = PullIngestionConfig::new("err-block", 0)
        .with_prefix("err")
        .with_poll_batch_size(10)
        .with_error_strategy(IngestionErrorStrategy::Block);
    let block_source: Arc<dyn PullIngestionSource> = Arc::new(ObjectStorePullSource::from_config(
        Arc::clone(&store),
        &block_cfg,
    ));
    let block_sink = Arc::new(CountingSink::new());
    let block_poller = ShardPullPoller::open(
        Arc::clone(&io),
        block_dir,
        block_cfg,
        block_source,
        block_sink.clone(),
    )
    .await
    .expect("open block poller");
    assert_eq!(
        block_poller
            .poll_once(BackpressureSignal::default())
            .await
            .expect("poll block"),
        PollOutcome::Failed
    );
    let block_state = block_poller.state_snapshot();
    assert_eq!(block_state.poller_state, PollerState::Failed);
    assert!(block_state.write_block_enabled);
    assert_eq!(block_state.ingested_docs, 1);
    assert_eq!(block_state.failed_docs, 1);
    assert!(
        block_state.poller_message.contains("malformed"),
        "poller_message should surface malformed record error, got {}",
        block_state.poller_message
    );
    assert_eq!(block_sink.total(), 1);
    // Subsequent poll stays halted and does not skip the malformed line.
    assert_eq!(
        block_poller
            .poll_once(BackpressureSignal::default())
            .await
            .expect("poll again"),
        PollOutcome::Failed
    );
    assert_eq!(block_sink.total(), 1);

    // Resume with an explicit offset reset past the malformed line recovers cleanly.
    block_poller
        .resume(Some(PointerInitReset::ResetByOffset(2)))
        .await
        .expect("resume reset");
    assert_eq!(
        block_poller.state_snapshot().poller_state,
        PollerState::Polling
    );
    assert!(!block_poller.state_snapshot().write_block_enabled);
    poll_to_end(&block_poller, 20).await;
    assert_eq!(block_sink.total(), 3);
}
