use super::*;

impl SingleNodeEngine {
    /// Real-time (or refreshed-only) document fetch.
    pub fn get_doc(
        &self,
        index: &str,
        id: &str,
        realtime: bool,
        refresh: bool,
    ) -> QuorixResult<Option<DocSnapshot>> {
        let unrestricted = SecurityContext::unrestricted();
        self.get_doc_with_security(index, id, realtime, refresh, &unrestricted)
    }

    /// Batch-loads the current stored `_source` of each `(id, routing)` pair under `sec` for
    /// `skip_existing_embedding: true` reuse checks.
    ///
    /// Documents the caller cannot read (missing read permission, DLS filter, or `Forbidden`)
    /// or that are not held locally on this node are returned as `None` so callers cannot infer
    /// equality from errors or model call counts, and the text is embedded again.
    pub(crate) fn load_semantic_existing_sources(
        &self,
        index: &str,
        keys: &[(String, Option<String>)],
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<Option<Bytes>>> {
        let mut out: Vec<Option<Bytes>> = (0..keys.len()).map(|_| None).collect();
        if keys.is_empty() {
            return Ok(out);
        }
        let names = self.access_names(index);
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        if sec
            .check_index("indices:data/read/get", &name_refs)
            .is_err()
        {
            return Ok(out);
        }
        let scoped = self.index_security(sec, index);
        let scoped = scoped.as_ref();
        for (slot, (id, routing)) in keys.iter().enumerate() {
            match self.get_doc_with_routing(index, id, routing.as_deref(), true, false, scoped) {
                Ok(Some(snap)) => out[slot] = Some(snap.source),
                Ok(None)
                | Err(
                    QuorixError::Forbidden { .. }
                    | QuorixError::Unauthorized { .. }
                    | QuorixError::NoLocalCopy { .. }
                    | QuorixError::NoShardAvailable { .. },
                ) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(out)
    }

    pub fn get_doc_with_security(
        &self,
        index: &str,
        id: &str,
        realtime: bool,
        refresh: bool,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<DocSnapshot>> {
        self.get_doc_with_routing(index, id, None, realtime, refresh, sec)
    }

    /// Real-time (or refreshed-only) document fetch after verifying `indices:data/read/get`.
    pub(crate) fn get_doc_for_read(
        &self,
        index: &str,
        id: &str,
        realtime: bool,
        refresh: bool,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<DocSnapshot>> {
        check_access_expression(self, sec, index, &[ACCESS_GET])?;
        self.get_doc_with_security(index, id, realtime, refresh, sec)
    }

    /// Real-time (or refreshed-only) document fetch routed to the shard unit of `(id, routing)`.
    pub fn get_doc_with_routing(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
        realtime: bool,
        refresh: bool,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<DocSnapshot>> {
        let started = std::time::Instant::now();
        let shard = self.shard_for_doc(index, id, routing)?;
        let sec = self.index_security(sec, &shard.name);
        let limited = sec.access.is_some() && !crate::field_rules::hides_nothing_raw(&sec);
        let (doc, needs_compaction) = {
            // Acquire `refresh_lock` before `shard.state` so `GET ?refresh=true` never starts a
            // second cut while another refresh is between `cut()` and `finish_refresh_at_cut()`.
            let refresh_guard = refresh.then(|| shard.lock_refresh());
            let mut guard = Self::lock(&shard);
            crate::indices_ops::check_read_allowed(&guard.metadata)?;
            if self.placement().none_active(guard.metadata.uuid) {
                return Err(QuorixError::NoShardAvailable {
                    reason: format!(
                        "No shard available for [get [{}][{id}]: routing [null]]",
                        guard.metadata.name
                    ),
                });
            }
            let needs = if let Some(refresh_guard) = refresh_guard.as_ref() {
                Self::refresh_locked(
                    &shard,
                    refresh_guard,
                    &mut guard,
                    self.persistence.as_deref(),
                )?;
                Self::background_merge_wanted(&guard)
            } else {
                false
            };
            let doc = if limited {
                None
            } else {
                Self::read_locked(&shard, &mut guard, id, realtime, &sec)?
            };
            (doc, needs)
        };
        if needs_compaction {
            self.maybe_spawn_background_compaction(&shard);
        }
        if limited {
            return self.get_limited_doc_with_routing(&shard.name, id, routing, &sec);
        }
        shard.stats.on_get(doc.is_some(), started.elapsed());
        self.pools().pool(PoolKind::Get).note_inline();
        Ok(doc)
    }

    pub(crate) fn read_locked(
        shard: &IndexShard,
        state: &mut ShardState,
        id: &str,
        realtime: bool,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<DocSnapshot>> {
        let vmap = shard.pool.live_version_map();
        let deadline = Instant::now() + READ_REALTIME_DEADLINE;
        let make_snapshot =
            |entry: &quorix_index::LiveVersionEntry, source: Bytes, routing: Option<String>| {
                DocSnapshot {
                    index: shard.name.clone(),
                    id: id.to_owned(),
                    version: entry.version,
                    seq_no: entry.seq_no.as_i64(),
                    primary_term: entry.primary_term.as_u64(),
                    source,
                    routing,
                }
            };
        let fetch_located =
            |entry: quorix_index::LiveVersionEntry| -> QuorixResult<Option<DocSnapshot>> {
                let (Some(ulid), Some(doc_id)) = (entry.segment_ulid, entry.doc_id) else {
                    return Err(internal(format!(
                        "located version entry for [{id}] missing segment location"
                    )));
                };
                let reader = if let Some(segment) = state.segments.iter().find(|s| s.ulid == ulid) {
                    Arc::clone(&segment.reader)
                } else {
                    // The document sits in a segment a DWPT auto-flush wrote that no refresh has
                    // registered yet: only a realtime read may see it.
                    if !realtime {
                        return Ok(None);
                    }
                    if let Some(existing) = shard.readers.flushed_reader(ulid) {
                        existing
                    } else {
                        let Some(flushed) = state.sink.reader(ulid) else {
                            return Err(internal(format!(
                                "segment [{ulid}] for [{id}] missing from engine and sink"
                            )));
                        };
                        Arc::new(QsegSegmentReader::from_qseg_with_breakers(
                            flushed,
                            None,
                            None,
                            shard.readers.breakers().as_ref(),
                        )?)
                    }
                };
                let ids = [doc_id];
                let fetched = block_on_ready(reader.fetch_stored_sources(&ids, sec))?;
                let routing = crate::join_field::routing_of(&*reader, doc_id, sec);
                Ok(fetched
                    .into_iter()
                    .next()
                    .flatten()
                    .map(|source| make_snapshot(&entry, source, routing)))
            };
        for _ in 0..4 {
            let Some(entry) = vmap.get_or_published(id) else {
                return Ok(None);
            };
            if entry.deleted {
                return Ok(None);
            }
            if let Some(pending) = state.pending.get(id)
                && pending.seq_no == entry.seq_no.as_i64()
            {
                return Ok(realtime.then(|| {
                    make_snapshot(&entry, pending.source.clone(), pending.routing.clone())
                }));
            }
            if entry.segment_ulid.is_none() {
                if !realtime {
                    return Ok(None);
                }
                #[cfg(test)]
                tests::run_before_read_unflushed(id);
                if let Some(raw) =
                    shard
                        .pool
                        .read_unflushed_source_until(id, entry.seq_no, deadline)
                {
                    return Ok(Some(make_snapshot(&entry, Bytes::from(raw), None)));
                }
                if Instant::now() >= deadline {
                    return Err(QuorixError::ServiceUnavailable {
                        reason: format!("timed out waiting for realtime read of [{id}]"),
                    });
                }
                continue;
            }
            return fetch_located(entry);
        }
        if !realtime {
            let Some(entry) = vmap.get_or_published(id) else {
                return Ok(None);
            };
            if entry.deleted || entry.segment_ulid.is_none() {
                return Ok(None);
            }
            return fetch_located(entry);
        }
        // Final authoritative resolution under `pool_state` and the id's stripe read lock so
        // concurrent flushes, retirements, or overwrites can never cause a false 404.
        match shard.pool.resolve_realtime_read(id, deadline, |seq_no| {
            state
                .pending
                .get(id)
                .filter(|p| p.seq_no == seq_no.as_i64())
                .map(|p| (p.source.clone(), p.routing.clone()))
        })? {
            quorix_index::ResolvedRealtimeRead::Missing => Ok(None),
            quorix_index::ResolvedRealtimeRead::Located(entry) => fetch_located(entry),
            quorix_index::ResolvedRealtimeRead::Pending(entry, (source, routing)) => {
                Ok(Some(make_snapshot(&entry, source, routing)))
            }
            quorix_index::ResolvedRealtimeRead::Inline(entry, raw) => {
                Ok(Some(make_snapshot(&entry, Bytes::from(raw), None)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    pub(super) use super::run_before_read_unflushed;
    use super::*;

    #[test]
    fn realtime_get_reads_documents_of_an_auto_flushed_unregistered_segment() {
        let engine = small_buffer_engine();
        engine
            .index_doc(
                "t",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed registers the dynamic fields");
        let target = engine
            .prepare_bulk_targets("t")
            .expect("target")
            .expect("index exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let bodies: Vec<Vec<u8>> = (0..6_000)
            .map(|i| {
                format!(
                    r#"{{"title":"document number {i} {}","n":{i}}}"#,
                    "x".repeat(400)
                )
                .into_bytes()
            })
            .collect();
        let inputs: Vec<BulkIndexInput<'_>> = bodies
            .iter()
            .enumerate()
            .map(|(i, body)| BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(format!("d-{i}"))),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            })
            .collect();
        let outcomes = engine.bulk_index_documents(&target, &inputs, None);
        assert!(
            outcomes
                .iter()
                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_)))
        );
        let shard = engine.shard("t").expect("shard");
        assert!(
            shard.pool.stats().auto_flushes > 0,
            "the 1 MiB buffer must have flushed during the bulk"
        );
        for i in 0..6_000 {
            let id = format!("d-{i}");
            let got = engine
                .get_doc("t", &id, true, false)
                .expect("get")
                .unwrap_or_else(|| panic!("realtime get of acknowledged [{id}] must find it"));
            assert_eq!(got.id, id);
        }
        // Pick a document already flushed and retired from the version map before refresh.
        let vmap = shard.pool.live_version_map();
        let flushed_readers = shard.readers.flushed_snapshot();
        assert!(
            !flushed_readers.is_empty(),
            "at least one auto-flushed segment must be registered in flushed_snapshot"
        );
        let flushed_id = (0..6_000)
            .map(|i| format!("d-{i}"))
            .find(|id| {
                vmap.get_or_published(id).is_some_and(|e| {
                    e.segment_ulid
                        .is_some_and(|u| flushed_readers.iter().any(|r| r.segment_ulid() == u))
                })
            })
            .expect("at least one auto-flushed doc must be visible via flushed_snapshot");
        assert!(
            vmap.live_len() < 6_000,
            "auto-flushed entries must have retired from LiveVersionMap"
        );
        assert!(
            engine
                .get_doc("t", &flushed_id, false, false)
                .expect("non-realtime get")
                .is_none(),
            "unregistered flushed doc must stay hidden from realtime=false"
        );
        let create = WriteOptions {
            create_only: true,
            ..WriteOptions::default()
        };
        let err = engine
            .index_doc("t", Some(&flushed_id), br#"{"title":"dup","n":0}"#, &create)
            .expect_err("create over a flushed-and-retired doc must conflict");
        assert_eq!(err.status_code(), 409);
        engine
            .delete_doc("t", &flushed_id, &WriteOptions::default())
            .expect("delete flushed-and-retired doc");
        assert!(
            engine
                .get_doc("t", &flushed_id, true, false)
                .expect("realtime get after delete")
                .is_none()
        );
        engine.refresh_index("t").expect("refresh");
        assert_eq!(count_hits(&engine, "t", r#"{"match_all":{}}"#), 6_000);
    }

    #[test]
    fn get_with_refresh_waits_for_refresh_lock_so_sealed_since_cut_is_not_cleared() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "getcut",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let imm = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("getcut", Some("x"), br#"{"v":1}"#, &imm)
            .expect("x v1");
        engine
            .index_doc("getcut", Some("y"), br#"{"v":1}"#, &imm)
            .expect("y v1");
        engine
            .index_doc("getcut", Some("a"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("a");

        let (paused_tx, paused_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let rel = Arc::clone(&release_rx);
        p.state().on_write = Some(Arc::new(move |_| {
            paused_tx.send(()).ok();
            rel.lock()
                .unwrap_or_else(|e| e.into_inner())
                .recv_timeout(Duration::from_secs(30))
                .expect("release refresh A");
        }));

        let eng_a = Arc::clone(&engine);
        let refresh_a = std::thread::spawn(move || eng_a.refresh_index("getcut"));
        paused_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("refresh A paused inside write_segment after cut");
        p.state().on_write = None;

        // Post-cut overwrite x -> v2 is auto-flushed while refresh A is paused after its cut.
        let shard = engine.shard("getcut").expect("shard");
        engine
            .index_doc("getcut", Some("x"), br#"{"v":2}"#, &WriteOptions::default())
            .expect("x v2");
        shard
            .pool
            .flush_largest()
            .expect("flush x v2")
            .expect("flushed segment");
        // Put another doc in the buffer and make subsequent writes fail so if GET ?refresh=true
        // bypasses `refresh_lock`, it clears `sealed_since_cut` and exits on flush failure.
        engine
            .index_doc(
                "getcut",
                Some("faildoc"),
                br#"{"v":1}"#,
                &WriteOptions::default(),
            )
            .expect("faildoc");
        p.state().fail_write_all = true;

        let (get_done_tx, get_done_rx) = std::sync::mpsc::channel();
        let eng_b = Arc::clone(&engine);
        let get_b = std::thread::spawn(move || {
            let res = eng_b.get_doc("getcut", "y", true, true);
            get_done_tx.send(res).ok();
        });
        let early = get_done_rx.recv_timeout(Duration::from_millis(500));
        release_tx.send(()).ok();
        refresh_a.join().expect("refresh A").expect("refresh A ok");
        let get_res = match early {
            Ok(res) => res,
            Err(_) => get_done_rx
                .recv_timeout(Duration::from_secs(30))
                .expect("get B finished"),
        };
        get_b.join().expect("get B");
        assert!(get_res.is_err(), "get B must still fail on faildoc");

        // Refresh A must NOT have published x:v2 without x:v1's tombstone (would show 4 hits).
        // Because get B ran after A, x:v2's segment could still be unregistered until we retry.
        assert_eq!(
            count_hits(&engine, "getcut", r#"{"match_all":{}}"#),
            3,
            "refresh A must keep x:v2 held back (x:v1, y:v1, a:v1 only)"
        );

        p.state().fail_write_all = false;
        engine.refresh_index("getcut").expect("final refresh");
        assert_eq!(count_hits(&engine, "getcut", r#"{"match_all":{}}"#), 4);
        assert_eq!(
            engine
                .get_doc("getcut", "x", false, false)
                .expect("get x")
                .expect("x present")
                .source
                .as_ref(),
            br#"{"v":2}"#
        );
    }
}
