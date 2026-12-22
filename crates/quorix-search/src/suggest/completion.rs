//! FST-backed `completion` and `context` (`category` / `geo`) suggester.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).
//!
//! **DLS Side-Channel Safety:** Whenever `sec.has_dls()` is `true`, every
//! completion candidate is post-verified against `segments[entry.segment_index].effective_live_docs(sec)`.
//! Candidates without a live, DLS-permitted backing document are dropped (fail-closed).
//! FLS is enforced on the target completion field.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;

use fst::{IntoStreamer, Map, MapBuilder, Streamer};
use hashbrown::{HashMap, HashSet};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{NO_MORE_DOCS, SegmentReader};
use quorix_query::bounded_edit_distance;
use serde::{Deserialize, Serialize};

use crate::suggest::{SuggestOption, SuggestResultEntry};

/// Default maximum suggestions returned when `size` is omitted.
pub const DEFAULT_COMPLETION_SIZE: usize = 5;

/// Default geo grid precision in kilometers when unspecified.
pub const DEFAULT_GEO_PRECISION_KM: f64 = 10.0;

/// Geographic coordinate used by `geo` completion contexts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoPoint {
    /// Latitude in degrees (`-90.0..=90.0`).
    pub lat: f64,
    /// Longitude in degrees (`-180.0..=180.0`).
    pub lon: f64,
}

impl GeoPoint {
    /// Creates a new [`GeoPoint`].
    #[must_use]
    pub const fn new(lat: f64, lon: f64) -> Self {
        Self { lat, lon }
    }

    /// Computes approximate Haversine distance in kilometers.
    #[must_use]
    pub fn distance_km(self, other: Self) -> f64 {
        const EARTH_RADIUS_KM: f64 = 6371.0088;
        let lat1 = self.lat.to_radians();
        let lat2 = other.lat.to_radians();
        let dlat = (other.lat - self.lat).to_radians();
        let dlon = (other.lon - self.lon).to_radians();
        let a = (dlat * 0.5).sin().powi(2) + lat1.cos() * lat2.cos() * (dlon * 0.5).sin().powi(2);
        let c = 2.0 * a.sqrt().clamp(0.0, 1.0).asin();
        EARTH_RADIUS_KM * c
    }

    /// Encodes this point into a coarse bucket key at `precision_km` granularity.
    #[must_use]
    pub fn grid_bucket(self, precision_km: f64) -> (i64, i64) {
        let step_deg = (precision_km.max(0.01) / 111.32).max(1e-6);
        let lat_bin = (self.lat / step_deg).floor() as i64;
        let lon_bin = (self.lon / step_deg).floor() as i64;
        (lat_bin, lon_bin)
    }
}

/// Fuzziness parameters for `completion` suggester lookup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionFuzzy {
    /// Maximum edit distance (`0..=2`).
    #[serde(default = "default_fuzziness")]
    pub fuzziness: usize,
    /// Treat adjacent character swaps as 1 edit (Damerau-Levenshtein).
    #[serde(default = "default_true")]
    pub transpositions: bool,
    /// Minimum input length required before fuzzy matching activates.
    #[serde(default = "default_min_length")]
    pub min_length: usize,
    /// Exact leading character count that must match before edits are allowed.
    #[serde(default = "default_prefix_length")]
    pub prefix_length: usize,
}

const fn default_fuzziness() -> usize {
    1
}
const fn default_true() -> bool {
    true
}
const fn default_min_length() -> usize {
    3
}
const fn default_prefix_length() -> usize {
    1
}

impl Default for CompletionFuzzy {
    fn default() -> Self {
        Self {
            fuzziness: 1,
            transpositions: true,
            min_length: 3,
            prefix_length: 1,
        }
    }
}

/// A single `category` context filter entry with optional boost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryContextFilter {
    /// Context category label (e.g., `"electronics"`).
    pub context: String,
    /// Score boost multiplier (default `1.0`).
    #[serde(default = "default_boost")]
    pub boost: f32,
}

impl CategoryContextFilter {
    /// Creates a category context filter with boost `1.0`.
    #[must_use]
    pub fn new(context: impl Into<String>) -> Self {
        Self {
            context: context.into(),
            boost: 1.0,
        }
    }

    /// Sets the boost multiplier.
    #[must_use]
    pub const fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }
}

/// A single `geo` context filter entry with precision/distance bucket and optional boost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoContextFilter {
    /// Center coordinate.
    pub context: GeoPoint,
    /// Matching radius / bucket precision in kilometers.
    #[serde(default = "default_precision_km")]
    pub precision_km: f64,
    /// Score boost multiplier (default `1.0`).
    #[serde(default = "default_boost")]
    pub boost: f32,
}

const fn default_boost() -> f32 {
    1.0
}
const fn default_precision_km() -> f64 {
    DEFAULT_GEO_PRECISION_KM
}

impl GeoContextFilter {
    /// Creates a geo context filter with boost `1.0`.
    #[must_use]
    pub const fn new(context: GeoPoint, precision_km: f64) -> Self {
        Self {
            context,
            precision_km,
            boost: 1.0,
        }
    }

    /// Sets the boost multiplier.
    #[must_use]
    pub const fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }
}

/// Context filter values for a `completion` request.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ContextFilterValue {
    /// No filter values.
    #[default]
    Empty,
    /// One or more category filters.
    Categories(Vec<CategoryContextFilter>),
    /// One or more geo filters.
    Geo(Vec<GeoContextFilter>),
}

/// Request specification for an OpenSearch `completion` suggester.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletionSuggestSpec {
    /// Target completion field name (subject to FLS).
    pub field: String,
    /// Maximum number of suggestions to return (default `5`).
    #[serde(default = "default_completion_size")]
    pub size: usize,
    /// Deduplicate suggestions sharing the same output text.
    #[serde(default)]
    pub skip_duplicates: bool,
    /// Optional fuzzy matching configuration.
    #[serde(default)]
    pub fuzzy: Option<CompletionFuzzy>,
    /// Optional named context filters (`category` or `geo`).
    #[serde(default)]
    pub contexts: BTreeMap<String, ContextFilterValue>,
}

const fn default_completion_size() -> usize {
    DEFAULT_COMPLETION_SIZE
}

impl CompletionSuggestSpec {
    /// Creates a default [`CompletionSuggestSpec`] targeting `field`.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            size: DEFAULT_COMPLETION_SIZE,
            skip_duplicates: false,
            fuzzy: None,
            contexts: BTreeMap::new(),
        }
    }

    /// Sets the maximum returned suggestions.
    #[must_use]
    pub const fn with_size(mut self, size: usize) -> Self {
        self.size = size;
        self
    }

    /// Enables or disables duplicate elimination.
    #[must_use]
    pub const fn with_skip_duplicates(mut self, skip: bool) -> Self {
        self.skip_duplicates = skip;
        self
    }

    /// Enables fuzzy matching.
    #[must_use]
    pub fn with_fuzzy(mut self, fuzzy: CompletionFuzzy) -> Self {
        self.fuzzy = Some(fuzzy);
        self
    }

    /// Adds category context filters under `context_name`.
    #[must_use]
    pub fn with_category_contexts(
        mut self,
        context_name: impl Into<String>,
        filters: Vec<CategoryContextFilter>,
    ) -> Self {
        self.contexts
            .insert(context_name.into(), ContextFilterValue::Categories(filters));
        self
    }

    /// Adds geo context filters under `context_name`.
    #[must_use]
    pub fn with_geo_contexts(
        mut self,
        context_name: impl Into<String>,
        filters: Vec<GeoContextFilter>,
    ) -> Self {
        self.contexts
            .insert(context_name.into(), ContextFilterValue::Geo(filters));
        self
    }
}

/// Stored completion entry indexed inside [`CompletionIndex`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompletionEntry {
    /// Indexed input phrase used for prefix / fuzzy FST lookup.
    pub input: String,
    /// Displayed output text (defaults to `input` if empty).
    pub output: String,
    /// Ranking weight (`>= 0`).
    pub weight: u64,
    /// Backing document ID (`_id`).
    pub doc_id_str: String,
    /// Owning segment index within the shard slice (for mandatory DLS post-verification).
    pub segment_index: usize,
    /// Owning segment-local document ordinal (for mandatory DLS post-verification).
    pub doc_id: u32,
    /// Optional named category contexts (`context_name -> labels`).
    pub category_contexts: BTreeMap<String, Vec<String>>,
    /// Optional named geo contexts (`context_name -> points`).
    pub geo_contexts: BTreeMap<String, Vec<GeoPoint>>,
    /// Optional payload serialized alongside the suggestion.
    pub payload: Option<String>,
    /// Name of the index owning the backing document, when known.
    pub index_name: Option<String>,
}

impl CompletionEntry {
    /// Creates a new [`CompletionEntry`] anchored to `(segment_index, doc_id)`.
    #[must_use]
    pub fn new(
        input: impl Into<String>,
        weight: u64,
        segment_index: usize,
        doc_id: u32,
        doc_id_str: impl Into<String>,
    ) -> Self {
        let input = input.into();
        let output = input.clone();
        Self {
            input,
            output,
            weight,
            doc_id_str: doc_id_str.into(),
            segment_index,
            doc_id,
            category_contexts: BTreeMap::new(),
            geo_contexts: BTreeMap::new(),
            payload: None,
            index_name: None,
        }
    }

    /// Sets custom output text distinct from `input`.
    #[must_use]
    pub fn with_output(mut self, output: impl Into<String>) -> Self {
        self.output = output.into();
        self
    }

    /// Attaches category context labels under `context_name`.
    #[must_use]
    pub fn with_category_context(
        mut self,
        context_name: impl Into<String>,
        labels: Vec<String>,
    ) -> Self {
        self.category_contexts.insert(context_name.into(), labels);
        self
    }

    /// Attaches geo context coordinates under `context_name`.
    #[must_use]
    pub fn with_geo_context(
        mut self,
        context_name: impl Into<String>,
        points: Vec<GeoPoint>,
    ) -> Self {
        self.geo_contexts.insert(context_name.into(), points);
        self
    }

    /// Attaches an optional payload string.
    #[must_use]
    pub fn with_payload(mut self, payload: impl Into<String>) -> Self {
        self.payload = Some(payload.into());
        self
    }
}

/// Weighted FST prefix & context index for a single `completion` field.
#[derive(Debug)]
pub struct CompletionIndex {
    field: String,
    fst: Map<Vec<u8>>,
    /// Posting buckets indexed by the `u64` value stored in `fst`.
    buckets: Vec<Vec<usize>>,
    entries: Vec<CompletionEntry>,
}

impl CompletionIndex {
    /// Returns the completion field name.
    #[must_use]
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Returns the total number of indexed entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no entries have been indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Builds an immutable FST-backed [`CompletionIndex`] from `entries`.
    pub fn build(field: impl Into<String>, entries: Vec<CompletionEntry>) -> QuorixResult<Self> {
        let mut by_key: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, entry) in entries.iter().enumerate() {
            let key = entry.input.to_lowercase();
            by_key.entry(key).or_default().push(idx);
        }

        let mut builder = MapBuilder::memory();
        let mut buckets = Vec::with_capacity(by_key.len());
        for (key, idxs) in by_key {
            let bucket_id = buckets.len() as u64;
            buckets.push(idxs);
            builder
                .insert(key.as_bytes(), bucket_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("failed to insert completion FST key [{key}]: {e}"),
                    caused_by: None,
                })?;
        }
        let fst_bytes = builder.into_inner().map_err(|e| QuorixError::Internal {
            reason: format!("failed to finalize completion FST: {e}"),
            caused_by: None,
        })?;
        let fst = Map::new(fst_bytes).map_err(|e| QuorixError::Internal {
            reason: format!("failed to open completion FST: {e}"),
            caused_by: None,
        })?;

        Ok(Self {
            field: field.into(),
            fst,
            buckets,
            entries,
        })
    }

    /// Builds a [`CompletionIndex`] for `field` from the indexed values of `segments`.
    ///
    /// Every live, DLS-permitted `(term, document)` pair of the field whose term passes
    /// `term_filter` becomes one entry anchored to its segment and document ordinal, so the
    /// lookup honours deletes and DLS exactly like a search. The field is resolved through
    /// [`SegmentReader::field_id_by_name`], so a field hidden by FLS yields an empty index.
    /// `segment_indices` names the index owning each segment (shorter slices leave the name unset).
    pub fn from_segments(
        field: &str,
        segments: &[Arc<dyn SegmentReader>],
        segment_indices: &[String],
        sec: &SecurityContext,
        term_filter: &dyn Fn(&str) -> bool,
    ) -> QuorixResult<Self> {
        let mut entries = Vec::new();
        for (segment_index, seg) in segments.iter().enumerate() {
            let Some(field_id) = seg.field_id_by_name(field, sec) else {
                continue;
            };
            let (Some(dict), Some(postings)) =
                (seg.term_dict(field_id, sec), seg.postings(field_id, sec))
            else {
                continue;
            };
            let mut iter = dict.iter_all();
            while let Some((term_bytes, meta)) = iter.next_ref()? {
                let Ok(term) = std::str::from_utf8(term_bytes) else {
                    continue;
                };
                if !term_filter(term) {
                    continue;
                }
                let term = term.to_owned();
                let mut cursor = postings.open_cursor_from_term_meta(&meta).map_err(|e| {
                    QuorixError::Internal {
                        reason: format!("failed to open completion postings for [{field}]: {e}"),
                        caused_by: None,
                    }
                })?;
                loop {
                    let doc_id = cursor.next_doc();
                    if doc_id == NO_MORE_DOCS {
                        break;
                    }
                    if entries.len() >= MAX_COMPLETION_CANDIDATES {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "completion on [{field}] matches more than \
                                 [{MAX_COMPLETION_CANDIDATES}] inputs, use a longer prefix"
                            ),
                        });
                    }
                    // The `_id` is resolved later, only for the options that are returned.
                    let mut entry =
                        CompletionEntry::new(term.clone(), 1, segment_index, doc_id, String::new());
                    entry.index_name = segment_indices.get(segment_index).cloned();
                    entries.push(entry);
                }
            }
        }
        Self::build(field, entries)
    }

    /// Executes a `completion` lookup with FLS enforcement and mandatory DLS post-verification.
    pub fn suggest(
        &self,
        prefix: &str,
        spec: &CompletionSuggestSpec,
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
    ) -> QuorixResult<SuggestResultEntry> {
        // Fail-closed FLS & masking check on the target completion field.
        if !sec.can_access_field_unmasked(&self.field) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "FLS/masking denied access to completion field [{}]",
                    self.field
                ),
            });
        }

        if spec.size == 0 || self.entries.is_empty() {
            return Ok(SuggestResultEntry {
                text: prefix.to_owned(),
                offset: 0,
                length: prefix.encode_utf16().count(),
                options: Vec::new(),
            });
        }

        let q_lower = prefix.to_lowercase();
        let q_chars: Vec<char> = q_lower.chars().collect();
        let mut candidates: Vec<(usize, f32, usize)> = Vec::new(); // (entry_idx, score, edit_dist)
        let mut seen_entries: HashSet<usize> = HashSet::new();

        // 1. Exact prefix scan over the FST via lexicographic range.
        let end_prefix = next_prefix_bound(&q_lower);
        let mut exact_stream = match end_prefix {
            Some(ref end) => self
                .fst
                .range()
                .ge(q_lower.as_bytes())
                .lt(end.as_bytes())
                .into_stream(),
            None => self.fst.range().ge(q_lower.as_bytes()).into_stream(),
        };
        while let Some((_key, bucket_id)) = exact_stream.next() {
            if let Some(bucket) = self.buckets.get(bucket_id as usize) {
                for &entry_idx in bucket {
                    if seen_entries.insert(entry_idx)
                        && let Some(score) =
                            self.score_candidate(entry_idx, 0, &q_chars, spec, segments, sec)
                    {
                        candidates.push((entry_idx, score, 0));
                    }
                }
            }
        }

        // 2. Fuzzy prefix scan when configured and input meets `min_length`.
        if let Some(ref fuzzy) = spec.fuzzy {
            let max_edits = fuzzy.fuzziness.min(2);
            if max_edits > 0 && q_chars.len() >= fuzzy.min_length {
                let pfx_len = fuzzy.prefix_length.min(q_chars.len());
                let fixed_prefix: String = q_chars[..pfx_len].iter().collect();
                let fixed_end = next_prefix_bound(&fixed_prefix);
                let mut stream = match fixed_end {
                    Some(ref end) => self
                        .fst
                        .range()
                        .ge(fixed_prefix.as_bytes())
                        .lt(end.as_bytes())
                        .into_stream(),
                    None => self.fst.range().ge(fixed_prefix.as_bytes()).into_stream(),
                };

                while let Some((key_bytes, bucket_id)) = stream.next() {
                    let Ok(key_str) = std::str::from_utf8(key_bytes) else {
                        continue;
                    };
                    let key_chars: Vec<char> = key_str.chars().collect();
                    let dist = best_prefix_edit_distance(
                        &q_chars,
                        &key_chars,
                        max_edits,
                        fuzzy.transpositions,
                    );
                    if let Some(d) = dist
                        && let Some(bucket) = self.buckets.get(bucket_id as usize)
                    {
                        for &entry_idx in bucket {
                            if seen_entries.insert(entry_idx)
                                && let Some(score) = self
                                    .score_candidate(entry_idx, d, &q_chars, spec, segments, sec)
                            {
                                candidates.push((entry_idx, score, d));
                            }
                        }
                    }
                }
            }
        }

        // Rank by score DESC, edit_distance ASC, weight DESC, output ASC.
        candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| self.entries[b.0].weight.cmp(&self.entries[a.0].weight))
                .then_with(|| self.entries[a.0].output.cmp(&self.entries[b.0].output))
        });

        let mut options = Vec::with_capacity(spec.size.min(candidates.len()));
        let mut chosen: Vec<usize> = Vec::with_capacity(options.capacity());
        let mut seen_outputs: HashSet<String> = HashSet::new();
        for (entry_idx, score, _dist) in candidates {
            let entry = &self.entries[entry_idx];
            if spec.skip_duplicates && !seen_outputs.insert(entry.output.clone()) {
                continue;
            }
            chosen.push(entry_idx);
            options.push(SuggestOption {
                text: entry.output.clone(),
                score,
                freq: None,
                collate_match: None,
                highlighted: None,
                id: Some(entry.doc_id_str.clone()),
                index: entry.index_name.clone(),
                payload: entry.payload.clone(),
            });
            if options.len() >= spec.size {
                break;
            }
        }

        self.resolve_option_ids(&chosen, &mut options, segments, sec);

        Ok(SuggestResultEntry {
            text: prefix.to_owned(),
            offset: 0,
            length: prefix.encode_utf16().count(),
            options,
        })
    }

    /// Fills the `_id` of the returned options whose entry carries none yet. Entries built from
    /// segments keep only their document ordinal, so a request looks up just the few ids it
    /// returns instead of materialising an ordinal-to-id map for whole segments.
    fn resolve_option_ids(
        &self,
        chosen: &[usize],
        options: &mut [SuggestOption],
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
    ) {
        let mut wanted: HashMap<usize, HashSet<u32>> = HashMap::new();
        for &entry_idx in chosen {
            let entry = &self.entries[entry_idx];
            if entry.doc_id_str.is_empty() {
                wanted
                    .entry(entry.segment_index)
                    .or_default()
                    .insert(entry.doc_id);
            }
        }
        if wanted.is_empty() {
            return;
        }
        let mut found: HashMap<(usize, u32), String> = HashMap::new();
        for (segment_index, docs) in &wanted {
            let Some(seg) = segments.get(*segment_index) else {
                continue;
            };
            for (id, id_entry) in seg.id_primary_index(sec).iter().filter_map(Result::ok) {
                if docs.contains(&id_entry.doc_id) {
                    found.insert((*segment_index, id_entry.doc_id), id.to_owned());
                    if found.len() >= chosen.len() {
                        break;
                    }
                }
            }
        }
        for (&entry_idx, option) in chosen.iter().zip(options.iter_mut()) {
            let entry = &self.entries[entry_idx];
            if entry.doc_id_str.is_empty() {
                option.id = Some(
                    found
                        .get(&(entry.segment_index, entry.doc_id))
                        .cloned()
                        .unwrap_or_default(),
                );
            }
        }
    }

    fn score_candidate(
        &self,
        entry_idx: usize,
        edit_dist: usize,
        q_chars: &[char],
        spec: &CompletionSuggestSpec,
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
    ) -> Option<f32> {
        let entry = &self.entries[entry_idx];

        // Mandatory DLS & live-doc post-verification:
        // When DLS is active, NEVER return a suggestion unless we positively confirm
        // its backing document is live and DLS-permitted in `segments`.
        if sec.has_dls() {
            let seg = segments.get(entry.segment_index)?;
            let eff = seg.effective_live_docs(sec);
            if !eff.is_live(entry.doc_id) {
                return None;
            }
        } else if let Some(seg) = segments.get(entry.segment_index) {
            let eff = seg.effective_live_docs(sec);
            if !eff.is_live(entry.doc_id) {
                return None;
            }
        }

        // Apply context filtering & accumulate boost multiplier.
        let mut context_boost = 1.0_f32;
        for (ctx_name, filter_val) in &spec.contexts {
            match filter_val {
                ContextFilterValue::Empty => {}
                ContextFilterValue::Categories(filters) if !filters.is_empty() => {
                    let entry_cats = entry.category_contexts.get(ctx_name)?;
                    let mut matched_boost: Option<f32> = None;
                    for f in filters {
                        if entry_cats.iter().any(|c| c == &f.context) {
                            matched_boost = Some(matched_boost.map_or(f.boost, |b| b.max(f.boost)));
                        }
                    }
                    context_boost *= matched_boost?;
                }
                ContextFilterValue::Geo(filters) if !filters.is_empty() => {
                    let entry_pts = entry.geo_contexts.get(ctx_name)?;
                    let mut matched_boost: Option<f32> = None;
                    for f in filters {
                        let target_bin = f.context.grid_bucket(f.precision_km);
                        for &pt in entry_pts {
                            let pt_bin = pt.grid_bucket(f.precision_km);
                            let in_grid = (pt_bin.0 - target_bin.0).abs() <= 1
                                && (pt_bin.1 - target_bin.1).abs() <= 1;
                            if in_grid && f.context.distance_km(pt) <= f.precision_km {
                                matched_boost =
                                    Some(matched_boost.map_or(f.boost, |b| b.max(f.boost)));
                            }
                        }
                    }
                    context_boost *= matched_boost?;
                }
                _ => {}
            }
        }

        let base_weight = entry.weight.max(1) as f32;
        let distance_penalty = if edit_dist == 0 {
            1.0_f32
        } else {
            let denom = q_chars.len().max(1) as f32;
            (1.0 - (edit_dist as f32 / (denom + 1.0))).max(0.1)
        };
        Some(base_weight * context_boost * distance_penalty)
    }
}

/// Computes the minimum bounded edit distance between `query` and any prefix of `candidate`.
fn best_prefix_edit_distance(
    query: &[char],
    candidate: &[char],
    max_edits: usize,
    transpositions: bool,
) -> Option<usize> {
    if candidate.len() < query.len().saturating_sub(max_edits) {
        return None;
    }
    let min_len = query.len().saturating_sub(max_edits);
    let max_len = (query.len() + max_edits).min(candidate.len());
    let mut best: Option<usize> = None;
    for len in min_len..=max_len {
        if let Some(d) = bounded_edit_distance(query, &candidate[..len], max_edits, transpositions)
        {
            best = Some(best.map_or(d, |cur| cur.min(d)));
            if d == 0 {
                return Some(0);
            }
        }
    }
    best
}

/// Computes the exclusive lexicographical upper bound for all UTF-8 strings starting with `prefix`.
fn next_prefix_bound(prefix: &str) -> Option<String> {
    let mut bytes = prefix.as_bytes().to_vec();
    while let Some(last) = bytes.pop() {
        if last < u8::MAX {
            bytes.push(last + 1);
            return String::from_utf8(bytes).ok();
        }
    }
    None
}

/// Upper bound on the `(input, document)` pairs one segment-backed completion request collects.
const MAX_COMPLETION_CANDIDATES: usize = 1_000_000;

/// Registry mapping completion field names to their built [`CompletionIndex`].
#[derive(Debug, Default)]
pub struct CompletionRegistry {
    indexes: HashMap<String, Arc<CompletionIndex>>,
}

impl CompletionRegistry {
    /// Creates an empty [`CompletionRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a [`CompletionIndex`] for its field name.
    pub fn insert(&mut self, index: Arc<CompletionIndex>) {
        self.indexes.insert(index.field().to_owned(), index);
    }

    /// Returns the [`CompletionIndex`] registered for `field`.
    #[must_use]
    pub fn get(&self, field: &str) -> Option<&Arc<CompletionIndex>> {
        self.indexes.get(field)
    }
}
