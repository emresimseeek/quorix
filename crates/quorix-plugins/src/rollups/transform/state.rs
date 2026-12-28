//! Durable form of the transform jobs: definitions, started flags and checkpoints.

use super::{TransformCheckpoint, TransformEngine, TransformJob, transform_checkpoint_key};
use crate::creator_state::{creator_from_text, creator_to_text};
use crate::rollups::json::JsonValue;
use std::collections::BTreeMap;

impl TransformEngine {
    /// Serializes every job with its creator, started flag and checkpoint.
    #[must_use]
    pub fn export_state_json(&self) -> JsonValue {
        let jobs = self.list_jobs();
        let mut items = Vec::with_capacity(jobs.len());
        for job in &jobs {
            let mut config = job.to_config_json();
            config.insert("id", JsonValue::string(&job.id));
            config.insert("started", JsonValue::Bool(job.started));
            let mut entry = JsonValue::object();
            entry.insert("config", config);
            entry.insert("creator", JsonValue::string(creator_to_text(&job.creator)));
            entry.insert("seq_no", JsonValue::u64(job.seq_no));
            entry.insert("primary_term", JsonValue::u64(job.primary_term));
            entry.insert(
                "last_updated_time_ms",
                JsonValue::u64(job.last_updated_time_ms),
            );
            if let Some(checkpoint) = self.checkpoint_of(&job.id) {
                entry.insert("checkpoint", checkpoint.to_json());
            }
            items.push(entry);
        }
        JsonValue::Array(items)
    }

    /// Replaces all jobs and checkpoints with state produced by [`Self::export_state_json`].
    /// Nothing is changed when the input is invalid.
    ///
    /// # Errors
    ///
    /// Returns a description of the first invalid entry.
    pub fn import_state_json(&self, items: &JsonValue) -> Result<(), String> {
        let items = items.as_array().ok_or("transform state must be an array")?;
        let mut jobs = BTreeMap::new();
        let mut checkpoints = BTreeMap::new();
        for entry in items {
            let config = entry
                .get("config")
                .ok_or("transform entry without [config]")?;
            let creator = creator_from_text(entry.get_str("creator").unwrap_or_default())?;
            let mut job: TransformJob = TransformJob::from_json_with_id(
                config,
                config.get_str("id"),
                &creator,
                entry.get_u64("last_updated_time_ms").unwrap_or(0),
            )?;
            job.seq_no = entry.get_u64("seq_no").unwrap_or(0);
            job.primary_term = entry.get_u64("primary_term").unwrap_or(1);
            if let Some(checkpoint) = entry.get("checkpoint") {
                checkpoints.insert(job.id.clone(), TransformCheckpoint::from_json(checkpoint));
            }
            jobs.insert(job.id.clone(), job);
        }
        let mut state = self.lock_state();
        for old in state.jobs.keys() {
            self.backend
                .remove_checkpoint(&transform_checkpoint_key(old));
        }
        let mut generations = BTreeMap::new();
        for (id, job) in &jobs {
            let keep = state
                .jobs
                .get(id)
                .is_some_and(|old| old.metadata_id == job.metadata_id && job.seq_no >= old.seq_no);
            let generation = if keep && let Some(gen_id) = state.job_generations.get(id).copied() {
                gen_id
            } else {
                state.next_generation = state.next_generation.wrapping_add(1).max(1);
                state.next_generation
            };
            generations.insert(id.clone(), generation);
        }
        state.checkpoints.clear();
        state.jobs = jobs;
        state.job_generations = generations;
        for (id, checkpoint) in checkpoints {
            self.save_checkpoint(&mut state, &id, checkpoint);
        }
        Ok(())
    }
}
