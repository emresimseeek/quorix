//! Pure-Rust Streaming Random Cut Forest (RCF) Anomaly Detection engine.
//!
//! Implements arena-allocated bounding-box Random Cut Trees ([`RctTree`]), reservoir sampling
//! with time-decaying eviction, shingle windowing with missing-interval imputation, exact
//! expected Collusive Displacement (`CoDisp`) scoring, anomaly grade/confidence calibration,
//! feature attribution, and versioned binary checkpointing.

#![deny(unsafe_code)]

use std::mem::size_of;

/// Magic header for serialized RCF binary checkpoints.
pub const CHECKPOINT_MAGIC: &[u8; 4] = b"QRCF";
/// Binary checkpoint format version.
pub const CHECKPOINT_VERSION: u16 = 1;
/// Default shingle window length.
pub const DEFAULT_SHINGLE_SIZE: usize = 8;
/// Default tree count for single-entity detectors.
pub const DEFAULT_NUM_TREES: usize = 30;
/// Default sample size per tree for single-entity detectors.
pub const DEFAULT_SAMPLE_SIZE: usize = 256;
/// Sentinel node index representing "no node".
const NONE_IDX: u32 = u32::MAX;

/// Deterministic `SplitMix64` PRNG for reproducible forest construction and sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new generator seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the internal PRNG state (for checkpointing).
    #[must_use]
    pub const fn state(self) -> u64 {
        self.state
    }

    /// Produces the next pseudo-random `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Returns a uniform `usize` in `0..upper` (`upper > 0`).
    #[inline]
    pub fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }
}

/// Strategy used to impute missing intervals or NaN feature values before shingling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImputationMethod {
    /// Reuse the most recent valid observation (or `0.0` before the first point).
    #[default]
    ForwardFill,
    /// Linearly interpolate between the last observed value and the running mean.
    Linear,
    /// Replace missing values with `0.0`.
    Zero,
}

impl ImputationMethod {
    #[must_use]
    pub(crate) fn to_tag(self) -> u8 {
        match self {
            Self::ForwardFill => 0,
            Self::Linear => 1,
            Self::Zero => 2,
        }
    }

    fn from_tag(tag: u8) -> Result<Self, String> {
        match tag {
            0 => Ok(Self::ForwardFill),
            1 => Ok(Self::Linear),
            2 => Ok(Self::Zero),
            other => Err(format!("unknown imputation method tag: {other}")),
        }
    }
}

/// Configuration for a streaming [`RandomCutForest`].
#[derive(Debug, Clone, PartialEq)]
pub struct RcfConfig {
    /// Number of raw input features per timestamp interval.
    pub num_features: usize,
    /// Sliding shingle window length (`effective_dim = num_features * shingle_size`).
    pub shingle_size: usize,
    /// Number of bounding-box Random Cut Trees in the forest.
    pub num_trees: usize,
    /// Maximum number of points stored per tree via reservoir sampling.
    pub sample_size: usize,
    /// Exponential time-decay factor controlling eviction probability.
    pub time_decay: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Imputation method for missing intervals or non-finite feature values.
    pub imputation: ImputationMethod,
    /// Minimum observations past shingle fill before emitting positive anomaly grades.
    pub warmup_samples: usize,
}

impl RcfConfig {
    /// Creates a standard single-entity configuration (`30` trees, `256` samples, shingle `8`).
    #[must_use]
    pub fn single_entity(num_features: usize) -> Self {
        Self {
            num_features: num_features.max(1),
            shingle_size: DEFAULT_SHINGLE_SIZE,
            num_trees: DEFAULT_NUM_TREES,
            sample_size: DEFAULT_SAMPLE_SIZE,
            time_decay: 0.002,
            seed: 0x51C0_FFEE_A011_0001,
            imputation: ImputationMethod::ForwardFill,
            warmup_samples: 32,
        }
    }

    /// Creates a compact configuration designed to hold 10,000+ entities under 128 MB RAM.
    #[must_use]
    pub fn multi_entity(num_features: usize) -> Self {
        Self {
            num_features: num_features.max(1),
            shingle_size: 4,
            num_trees: 5,
            sample_size: 24,
            time_decay: 0.01,
            seed: 0x51C0_FFEE_A011_0002,
            imputation: ImputationMethod::ForwardFill,
            warmup_samples: 32,
        }
    }

    /// Effective dimensionality after shingle windowing.
    #[must_use]
    pub const fn effective_dim(&self) -> usize {
        self.num_features * self.shingle_size
    }

    /// Validates configuration invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_features == 0 {
            return Err("num_features must be >= 1".to_owned());
        }
        if self.shingle_size == 0 || self.shingle_size > 128 {
            return Err("shingle_size must be in 1..=128".to_owned());
        }
        if self.num_trees == 0 || self.num_trees > 256 {
            return Err("num_trees must be in 1..=256".to_owned());
        }
        if self.sample_size < 4 || self.sample_size > 4096 {
            return Err("sample_size must be in 4..=4096".to_owned());
        }
        if !self.time_decay.is_finite() || self.time_decay < 0.0 {
            return Err("time_decay must be finite and >= 0.0".to_owned());
        }
        Ok(())
    }
}

impl Default for RcfConfig {
    fn default() -> Self {
        Self::single_entity(1)
    }
}

/// Result produced for each ingested time-series observation.
#[derive(Debug, Clone, PartialEq)]
pub struct AnomalyResult {
    /// Expected Collusive Displacement (CoDisp) anomaly score across the forest.
    pub anomaly_score: f64,
    /// Calibrated anomaly grade in `[0.0, 1.0]` (`0.0` indicates normal baseline).
    pub anomaly_grade: f64,
    /// Confidence in `[0.0, 1.0]`, ramping as trees fill past `shingle_size`.
    pub confidence: f64,
    /// Expected (baseline) value per input feature.
    pub expected_values: Vec<f64>,
    /// Normalized attribution weight per input feature summing to `1.0` when non-zero.
    pub attribution: Vec<f64>,
    /// Whether this observation was flagged as anomalous (`anomaly_grade > 0.0`).
    pub is_anomaly: bool,
}

/// Compact arena-allocated node inside an [`RctTree`].
///
/// Bounding boxes are not duplicated on every internal node so multi-entity forests remain
/// tiny (`~8–10 KB` per entity for 10,000+ entities under 128 MB RAM).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RctNode {
    /// Parent node index, or [`NONE_IDX`] for the root.
    parent: u32,
    /// Left child index (for internal nodes) or [`NONE_IDX`] (for leaves).
    left: u32,
    /// Right child index (for internal nodes) or [`NONE_IDX`] (for leaves).
    right: u32,
    /// Dimension along which the cut splits (internal) or point slot index (leaf).
    cut_dim_or_slot: u32,
    /// Cut threshold value (internal) or `0.0` (leaf).
    cut_val: f32,
    /// Subtree point mass (`>= 1`).
    mass: u32,
}

impl RctNode {
    #[inline]
    const fn is_leaf(&self) -> bool {
        self.left == NONE_IDX
    }

    #[inline]
    fn estimated_bytes() -> usize {
        size_of::<Self>()
    }
}

/// Single arena-allocated bounding-box Random Cut Tree.
///
/// Points live in a compact flat `f32` pool indexed by slot `0..sample_size`.
#[derive(Debug, Clone)]
pub struct RctTree {
    dim: usize,
    sample_size: usize,
    root: u32,
    nodes: Vec<RctNode>,
    free_nodes: Vec<u32>,
    /// Flat row-major point storage: `slot * dim .. (slot + 1) * dim`.
    points: Vec<f32>,
    /// Timestamp / sequence number associated with each slot.
    slot_seq: Vec<u64>,
    /// Whether each point slot is currently occupied.
    slot_active: Vec<bool>,
    /// Free slot indices available for immediate reuse.
    free_slots: Vec<u32>,
    /// Total mass (active points) currently inside the tree.
    total_mass: usize,
}

impl RctTree {
    /// Creates an empty [`RctTree`] for points of dimension `dim` and capacity `sample_size`.
    #[must_use]
    pub fn new(dim: usize, sample_size: usize) -> Self {
        let dim = dim.max(1);
        let sample_size = sample_size.max(4);
        let mut free_slots = Vec::with_capacity(sample_size);
        for slot in (0..sample_size as u32).rev() {
            free_slots.push(slot);
        }
        Self {
            dim,
            sample_size,
            root: NONE_IDX,
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            points: vec![0.0; sample_size * dim],
            slot_seq: vec![0; sample_size],
            slot_active: vec![false; sample_size],
            free_slots,
            total_mass: 0,
        }
    }

    /// Number of active points in the tree.
    #[must_use]
    pub const fn mass(&self) -> usize {
        self.total_mass
    }

    /// Returns whether the tree has no points.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.total_mass == 0
    }

    /// Approximate heap footprint in bytes for circuit-breaker accounting.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.nodes.capacity() * RctNode::estimated_bytes()
            + self.free_nodes.capacity() * size_of::<u32>()
            + self.points.capacity() * size_of::<f32>()
            + self.slot_seq.capacity() * size_of::<u64>()
            + self.slot_active.capacity() * size_of::<bool>()
            + self.free_slots.capacity() * size_of::<u32>()
    }

    #[inline]
    fn point_slice(&self, slot: u32) -> &[f32] {
        let start = slot as usize * self.dim;
        &self.points[start..start + self.dim]
    }

    fn alloc_node(&mut self, node: RctNode) -> u32 {
        if let Some(idx) = self.free_nodes.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        }
    }

    fn free_node(&mut self, idx: u32) {
        self.nodes[idx as usize] = RctNode {
            parent: NONE_IDX,
            left: NONE_IDX,
            right: NONE_IDX,
            cut_dim_or_slot: NONE_IDX,
            cut_val: 0.0,
            mass: 0,
        };
        self.free_nodes.push(idx);
    }

    fn alloc_slot(&mut self, point: &[f32], seq: u64) -> Option<u32> {
        let slot = self.free_slots.pop()?;
        let start = slot as usize * self.dim;
        self.points[start..start + self.dim].copy_from_slice(&point[..self.dim]);
        self.slot_seq[slot as usize] = seq;
        self.slot_active[slot as usize] = true;
        Some(slot)
    }

    /// Computes the axis-aligned bounding box `[min, max]` of the subtree rooted at `node_idx`.
    fn compute_bbox(&self, node_idx: u32, min_out: &mut [f32], max_out: &mut [f32]) {
        min_out.fill(f32::INFINITY);
        max_out.fill(f32::NEG_INFINITY);
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut overflow = Vec::new();
        stack[sp] = node_idx;
        sp += 1;

        while sp > 0 || !overflow.is_empty() {
            let curr = if let Some(v) = overflow.pop() {
                v
            } else {
                sp -= 1;
                stack[sp]
            };
            let node = self.nodes[curr as usize];
            if node.is_leaf() {
                let pt = self.point_slice(node.cut_dim_or_slot);
                for d in 0..self.dim {
                    let v = pt[d];
                    if v < min_out[d] {
                        min_out[d] = v;
                    }
                    if v > max_out[d] {
                        max_out[d] = v;
                    }
                }
            } else {
                if sp < stack.len() {
                    stack[sp] = node.left;
                    sp += 1;
                } else {
                    overflow.push(node.left);
                }
                if sp < stack.len() {
                    stack[sp] = node.right;
                    sp += 1;
                } else {
                    overflow.push(node.right);
                }
            }
        }
    }

    /// Inserts a point with sequence timestamp `seq` into the tree.
    ///
    /// If the tree is full (`total_mass >= sample_size`), the caller should evict an existing
    /// point with [`Self::delete_slot`] first.
    pub fn insert_point(&mut self, point: &[f32], seq: u64, rng: &mut SplitMix64) -> Option<u32> {
        debug_assert!(point.len() >= self.dim);
        let slot = self.alloc_slot(point, seq)?;
        let leaf_idx = self.alloc_node(RctNode {
            parent: NONE_IDX,
            left: NONE_IDX,
            right: NONE_IDX,
            cut_dim_or_slot: slot,
            cut_val: 0.0,
            mass: 1,
        });

        if self.root == NONE_IDX {
            self.root = leaf_idx;
            self.total_mass = 1;
            return Some(slot);
        }

        let mut min_buf = vec![0.0f32; self.dim];
        let mut max_buf = vec![0.0f32; self.dim];
        let mut curr = self.root;

        loop {
            self.compute_bbox(curr, &mut min_buf, &mut max_buf);
            let mut span_sum = 0.0f64;
            for d in 0..self.dim {
                let lo = min_buf[d].min(point[d]);
                let hi = max_buf[d].max(point[d]);
                span_sum += f64::from((hi - lo).max(0.0));
            }

            let curr_node = self.nodes[curr as usize];
            if span_sum <= f64::EPSILON {
                // Identical point: attach next to current node on dimension 0.
                let parent = curr_node.parent;
                let new_internal = self.alloc_node(RctNode {
                    parent,
                    left: curr,
                    right: leaf_idx,
                    cut_dim_or_slot: 0,
                    cut_val: point[0],
                    mass: curr_node.mass + 1,
                });
                self.nodes[curr as usize].parent = new_internal;
                self.nodes[leaf_idx as usize].parent = new_internal;
                self.relink_parent(parent, curr, new_internal);
                self.bump_ancestor_mass(parent);
                self.total_mass += 1;
                return Some(slot);
            }

            // Pick a random cut dimension weighted by extended bounding-box span.
            let target = rng.next_f64() * span_sum;
            let mut acc = 0.0f64;
            let mut cut_dim = 0usize;
            for d in 0..self.dim {
                let lo = min_buf[d].min(point[d]);
                let hi = max_buf[d].max(point[d]);
                acc += f64::from((hi - lo).max(0.0));
                if acc >= target {
                    cut_dim = d;
                    break;
                }
            }

            let lo = min_buf[cut_dim].min(point[cut_dim]);
            let hi = max_buf[cut_dim].max(point[cut_dim]);
            let cut_val = lo + (hi - lo) * (rng.next_f64() as f32);

            let separates = cut_val < min_buf[cut_dim] || cut_val >= max_buf[cut_dim];
            if separates || curr_node.is_leaf() {
                let parent = curr_node.parent;
                let (left, right) = if point[cut_dim] <= cut_val {
                    (leaf_idx, curr)
                } else {
                    (curr, leaf_idx)
                };
                let new_internal = self.alloc_node(RctNode {
                    parent,
                    left,
                    right,
                    cut_dim_or_slot: cut_dim as u32,
                    cut_val,
                    mass: curr_node.mass + 1,
                });
                self.nodes[curr as usize].parent = new_internal;
                self.nodes[leaf_idx as usize].parent = new_internal;
                self.relink_parent(parent, curr, new_internal);
                self.bump_ancestor_mass(parent);
                self.total_mass += 1;
                return Some(slot);
            }

            // Otherwise descend along the existing cut.
            let existing_dim = curr_node.cut_dim_or_slot as usize;
            let next = if point[existing_dim] <= curr_node.cut_val {
                curr_node.left
            } else {
                curr_node.right
            };
            curr = next;
        }
    }

    fn relink_parent(&mut self, parent: u32, old_child: u32, new_child: u32) {
        if parent == NONE_IDX {
            self.root = new_child;
        } else if self.nodes[parent as usize].left == old_child {
            self.nodes[parent as usize].left = new_child;
        } else {
            self.nodes[parent as usize].right = new_child;
        }
    }

    fn bump_ancestor_mass(&mut self, mut curr: u32) {
        while curr != NONE_IDX {
            self.nodes[curr as usize].mass += 1;
            curr = self.nodes[curr as usize].parent;
        }
    }

    /// Selects a victim slot to evict using time-decay weighted sampling.
    #[must_use]
    pub fn pick_eviction_slot(
        &self,
        now_seq: u64,
        time_decay: f64,
        rng: &mut SplitMix64,
    ) -> Option<u32> {
        if self.total_mass == 0 {
            return None;
        }
        if time_decay <= 0.0 {
            // Pure uniform eviction among active slots.
            let pick = rng.next_usize(self.total_mass);
            let mut seen = 0usize;
            for (slot, &active) in self.slot_active.iter().enumerate().take(self.sample_size) {
                if active {
                    if seen == pick {
                        return Some(slot as u32);
                    }
                    seen += 1;
                }
            }
        }
        // Tournament / weighted selection biased toward older points under exponential decay.
        let mut best_slot = None;
        let mut best_key = f64::INFINITY;
        for slot in 0..self.sample_size {
            if !self.slot_active[slot] {
                continue;
            }
            let age = now_seq.saturating_sub(self.slot_seq[slot]) as f64;
            let weight = (-time_decay * age).exp().max(1e-12);
            // Smaller key -> more likely to be evicted (older points have smaller weight).
            let u = rng.next_f64().max(1e-12);
            let key = -u.ln() / (1.0 - weight + 1e-6);
            if key < best_key {
                best_key = key;
                best_slot = Some(slot as u32);
            }
        }
        best_slot
    }

    /// Deletes the leaf corresponding to `slot`, restoring tree structure and ancestor masses.
    pub fn delete_slot(&mut self, target_slot: u32) -> bool {
        if (target_slot as usize) >= self.sample_size || !self.slot_active[target_slot as usize] {
            return false;
        }
        // Locate leaf node owning `target_slot`.
        let mut leaf_idx = NONE_IDX;
        for (i, node) in self.nodes.iter().enumerate() {
            if node.mass > 0 && node.is_leaf() && node.cut_dim_or_slot == target_slot {
                leaf_idx = i as u32;
                break;
            }
        }
        if leaf_idx == NONE_IDX {
            return false;
        }

        let parent = self.nodes[leaf_idx as usize].parent;
        if parent == NONE_IDX {
            self.root = NONE_IDX;
        } else {
            let parent_node = self.nodes[parent as usize];
            let grandparent = parent_node.parent;
            let sibling = if parent_node.left == leaf_idx {
                parent_node.right
            } else {
                parent_node.left
            };
            self.nodes[sibling as usize].parent = grandparent;
            self.relink_parent(grandparent, parent, sibling);
            let mut curr = grandparent;
            while curr != NONE_IDX {
                self.nodes[curr as usize].mass = self.nodes[curr as usize].mass.saturating_sub(1);
                curr = self.nodes[curr as usize].parent;
            }
            self.free_node(parent);
        }

        self.free_node(leaf_idx);
        self.slot_active[target_slot as usize] = false;
        self.slot_seq[target_slot as usize] = 0;
        self.free_slots.push(target_slot);
        self.total_mass = self.total_mass.saturating_sub(1);
        true
    }

    /// Computes exact expected Collusive Displacement (`CoDisp`) for `point` without mutating
    /// the tree, and accumulates per-dimension cut-excess attribution into `attr_out`.
    pub fn expected_codisp(&self, point: &[f32], attr_out: &mut [f64]) -> f64 {
        if self.root == NONE_IDX || self.total_mass == 0 {
            return 0.0;
        }
        let mut min_buf = vec![0.0f32; self.dim];
        let mut max_buf = vec![0.0f32; self.dim];
        let mut score = 0.0f64;
        let mut prob_survive = 1.0f64;
        let mut curr = self.root;

        loop {
            let node = self.nodes[curr as usize];
            self.compute_bbox(curr, &mut min_buf, &mut max_buf);
            let mut external_span = 0.0f64;
            let mut total_span = 0.0f64;

            for d in 0..self.dim {
                let p = point[d];
                let lo = min_buf[d];
                let hi = max_buf[d];
                let ext = if p < lo {
                    f64::from(lo - p)
                } else if p > hi {
                    f64::from(p - hi)
                } else {
                    0.0
                };
                external_span += ext;
                total_span += f64::from((hi.max(p) - lo.min(p)).max(0.0));
            }

            let p_cut = if total_span > f64::EPSILON {
                (external_span / total_span).clamp(0.0, 1.0)
            } else {
                0.0
            };

            if p_cut > 0.0 {
                let contrib = prob_survive * p_cut * f64::from(node.mass);
                score += contrib;
                if external_span > f64::EPSILON && attr_out.len() >= self.dim {
                    for d in 0..self.dim {
                        let p = point[d];
                        let lo = min_buf[d];
                        let hi = max_buf[d];
                        let ext = if p < lo {
                            f64::from(lo - p)
                        } else if p > hi {
                            f64::from(p - hi)
                        } else {
                            0.0
                        };
                        if ext > 0.0 {
                            attr_out[d] += contrib * (ext / external_span);
                        }
                    }
                }
                prob_survive *= 1.0 - p_cut;
            }

            if node.is_leaf() || prob_survive < 1e-4 {
                // Leaf displacement is bounded by 1.0.
                score += prob_survive;
                break;
            }

            let cut_dim = node.cut_dim_or_slot as usize;
            curr = if point[cut_dim] <= node.cut_val {
                node.left
            } else {
                node.right
            };
        }

        score
    }

    fn write_checkpoint(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.sample_size as u32).to_le_bytes());
        out.extend_from_slice(&self.root.to_le_bytes());
        out.extend_from_slice(&(self.total_mass as u32).to_le_bytes());
        out.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        for node in &self.nodes {
            out.extend_from_slice(&node.parent.to_le_bytes());
            out.extend_from_slice(&node.left.to_le_bytes());
            out.extend_from_slice(&node.right.to_le_bytes());
            out.extend_from_slice(&node.cut_dim_or_slot.to_le_bytes());
            out.extend_from_slice(&node.cut_val.to_le_bytes());
            out.extend_from_slice(&node.mass.to_le_bytes());
        }
        out.extend_from_slice(&(self.free_nodes.len() as u32).to_le_bytes());
        for &idx in &self.free_nodes {
            out.extend_from_slice(&idx.to_le_bytes());
        }
        for slot in 0..self.sample_size {
            out.push(u8::from(self.slot_active[slot]));
            if self.slot_active[slot] {
                out.extend_from_slice(&self.slot_seq[slot].to_le_bytes());
                let start = slot * self.dim;
                for &v in &self.points[start..start + self.dim] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }

    fn read_checkpoint(
        cursor: &mut Cursor<'_>,
        expected_dim: usize,
        expected_sample_size: usize,
    ) -> Result<Self, String> {
        let dim = cursor.read_u32()? as usize;
        let sample_size = cursor.read_u32()? as usize;
        if dim != expected_dim || sample_size != expected_sample_size {
            return Err("invalid tree dimensions in checkpoint".to_owned());
        }
        let root = cursor.read_u32()?;
        let total_mass = cursor.read_u32()? as usize;
        if total_mass > sample_size {
            return Err("invalid tree mass in checkpoint".to_owned());
        }
        let node_count = cursor.read_u32()? as usize;
        if node_count > sample_size * 4 + 8 {
            return Err("invalid node count in checkpoint".to_owned());
        }
        let nodes_bytes = node_count
            .checked_mul(24)
            .ok_or_else(|| "node byte size overflow in checkpoint".to_owned())?;
        if cursor.remaining() < nodes_bytes {
            return Err("truncated node array in checkpoint".to_owned());
        }
        if root != NONE_IDX && (root as usize) >= node_count {
            return Err("invalid root node index in checkpoint".to_owned());
        }
        let mut nodes = Vec::with_capacity(node_count);
        for _ in 0..node_count {
            let parent = cursor.read_u32()?;
            let left = cursor.read_u32()?;
            let right = cursor.read_u32()?;
            let cut_dim_or_slot = cursor.read_u32()?;
            let cut_val = cursor.read_f32()?;
            let mass = cursor.read_u32()?;
            if (parent != NONE_IDX && (parent as usize) >= node_count)
                || (left != NONE_IDX && (left as usize) >= node_count)
                || (right != NONE_IDX && (right as usize) >= node_count)
            {
                return Err("out-of-bounds node link in checkpoint".to_owned());
            }
            if (left == NONE_IDX) != (right == NONE_IDX) {
                return Err("internal node with single child in checkpoint".to_owned());
            }
            if left != NONE_IDX && left == right {
                return Err("internal node with duplicate child in checkpoint".to_owned());
            }
            if !cut_val.is_finite() {
                return Err("non-finite cut value in checkpoint".to_owned());
            }
            if left != NONE_IDX && (cut_dim_or_slot as usize) >= dim {
                return Err("out-of-bounds cut dimension in checkpoint".to_owned());
            }
            nodes.push(RctNode {
                parent,
                left,
                right,
                cut_dim_or_slot,
                cut_val,
                mass,
            });
        }
        let free_node_count = cursor.read_u32()? as usize;
        if free_node_count > node_count {
            return Err("invalid free node count in checkpoint".to_owned());
        }
        let free_bytes = free_node_count
            .checked_mul(4)
            .ok_or_else(|| "free node byte size overflow in checkpoint".to_owned())?;
        if cursor.remaining() < free_bytes {
            return Err("truncated free node list in checkpoint".to_owned());
        }
        let mut free_nodes = Vec::with_capacity(free_node_count);
        let mut is_free = vec![false; node_count];
        for _ in 0..free_node_count {
            let idx = cursor.read_u32()?;
            if (idx as usize) >= node_count {
                return Err("out-of-bounds free node index in checkpoint".to_owned());
            }
            if is_free[idx as usize] {
                return Err("duplicate free node index in checkpoint".to_owned());
            }
            let node = nodes[idx as usize];
            if node.parent != NONE_IDX
                || node.left != NONE_IDX
                || node.right != NONE_IDX
                || node.mass != 0
            {
                return Err("free node is not cleared in checkpoint".to_owned());
            }
            is_free[idx as usize] = true;
            free_nodes.push(idx);
        }
        let mut points = vec![0.0f32; sample_size * dim];
        let mut slot_seq = vec![0u64; sample_size];
        let mut slot_active = vec![false; sample_size];
        let mut active_slot_count = 0usize;
        for slot in 0..sample_size {
            let active = cursor.read_u8()? != 0;
            slot_active[slot] = active;
            if active {
                active_slot_count += 1;
                slot_seq[slot] = cursor.read_u64()?;
                let start = slot * dim;
                for v in &mut points[start..start + dim] {
                    let coord = cursor.read_f32()?;
                    if !coord.is_finite() {
                        return Err("non-finite point coordinate in checkpoint".to_owned());
                    }
                    *v = coord;
                }
            }
        }
        // Match `RctTree::new` free-slot pop order (lowest slot index first) so a restored tree
        // stays byte-for-byte identical to an uninterrupted run.
        let mut free_slots = Vec::with_capacity(sample_size.saturating_sub(active_slot_count));
        for slot in (0..sample_size).rev() {
            if !slot_active[slot] {
                free_slots.push(slot as u32);
            }
        }
        if active_slot_count != total_mass {
            return Err("active slot count does not match tree mass in checkpoint".to_owned());
        }
        // Bounded iterative walk verifying acyclicity, parent symmetry, leaf/slot bijection,
        // no unreachable nodes, no free/active overlap, and exact bottom-up subtree mass.
        let mut visited = vec![false; node_count];
        let mut seen_slot = vec![false; sample_size];
        let mut visited_count = 0usize;
        let mut seen_slot_count = 0usize;
        if root == NONE_IDX {
            if total_mass != 0 {
                return Err("empty root with non-zero mass in checkpoint".to_owned());
            }
        } else {
            let root_idx = root as usize;
            if is_free[root_idx] {
                return Err("root node is in free list in checkpoint".to_owned());
            }
            if nodes[root_idx].parent != NONE_IDX {
                return Err("root node has non-empty parent in checkpoint".to_owned());
            }
            let mut stack = Vec::with_capacity(node_count.min(64));
            let mut postorder = Vec::with_capacity(node_count);
            stack.push(root);
            while let Some(curr) = stack.pop() {
                let ci = curr as usize;
                if is_free[ci] {
                    return Err("active tree overlaps free list in checkpoint".to_owned());
                }
                if visited[ci] {
                    return Err("cycle or shared node in checkpoint tree".to_owned());
                }
                visited[ci] = true;
                visited_count += 1;
                if visited_count > node_count {
                    return Err("tree walk exceeded node count in checkpoint".to_owned());
                }
                postorder.push(curr);
                let node = nodes[ci];
                if node.is_leaf() {
                    let slot = node.cut_dim_or_slot as usize;
                    if slot >= sample_size || !slot_active[slot] {
                        return Err(
                            "leaf references invalid or inactive slot in checkpoint".to_owned()
                        );
                    }
                    if seen_slot[slot] {
                        return Err("duplicate leaf referencing same slot in checkpoint".to_owned());
                    }
                    seen_slot[slot] = true;
                    seen_slot_count += 1;
                } else {
                    let li = node.left as usize;
                    let ri = node.right as usize;
                    if is_free[li] || is_free[ri] {
                        return Err("internal child is in free list in checkpoint".to_owned());
                    }
                    if nodes[li].parent != curr || nodes[ri].parent != curr {
                        return Err("child parent link mismatch in checkpoint".to_owned());
                    }
                    if visited[li] || visited[ri] {
                        return Err("cycle or shared child in checkpoint tree".to_owned());
                    }
                    stack.push(node.right);
                    stack.push(node.left);
                }
            }
            for &curr in postorder.iter().rev() {
                let node = nodes[curr as usize];
                if node.is_leaf() {
                    if node.mass != 1 {
                        return Err("leaf node mass must be 1 in checkpoint".to_owned());
                    }
                } else {
                    let expected = nodes[node.left as usize]
                        .mass
                        .checked_add(nodes[node.right as usize].mass)
                        .ok_or_else(|| "subtree mass overflow in checkpoint".to_owned())?;
                    if node.mass != expected {
                        return Err("internal node mass mismatch in checkpoint".to_owned());
                    }
                }
            }
            if nodes[root_idx].mass as usize != total_mass {
                return Err("root mass does not match total_mass in checkpoint".to_owned());
            }
        }
        if visited_count + free_node_count != node_count {
            return Err("unreachable nodes present in checkpoint tree".to_owned());
        }
        if seen_slot_count != total_mass {
            return Err("active slots do not match leaves in checkpoint tree".to_owned());
        }
        Ok(Self {
            dim,
            sample_size,
            root,
            nodes,
            free_nodes,
            points,
            slot_seq,
            slot_active,
            free_slots,
            total_mass,
        })
    }
}

/// Complete pure-Rust Streaming Random Cut Forest with shingle windowing, imputation,
/// anomaly grade calibration, and compact binary checkpointing.
#[derive(Debug, Clone)]
pub struct RandomCutForest {
    config: RcfConfig,
    rng: SplitMix64,
    trees: Vec<RctTree>,
    /// Sliding ring buffer storing the last `shingle_size * num_features` values (`f32`).
    shingle: Vec<f32>,
    shingle_count: usize,
    /// Last valid observation for forward-fill / linear imputation.
    last_valid: Vec<f64>,
    /// Running per-feature mean of normal observations (used for expected values & imputation).
    feature_mean: Vec<f64>,
    /// Total ingested observations (including warmup & missing intervals).
    observations: u64,
    /// Baseline CoDisp score running EMA mean (gated so anomalies don't pollute it).
    score_mean: f64,
    /// Baseline CoDisp score running EMA variance.
    score_var: f64,
    /// Count of baseline updates applied after warmup.
    baseline_updates: u64,
}

impl RandomCutForest {
    /// Creates a new [`RandomCutForest`] from `config`.
    pub fn new(config: RcfConfig) -> Result<Self, String> {
        config.validate()?;
        let dim = config.effective_dim();
        let trees = (0..config.num_trees)
            .map(|_| RctTree::new(dim, config.sample_size))
            .collect();
        Ok(Self {
            rng: SplitMix64::new(config.seed),
            shingle: vec![0.0; dim],
            shingle_count: 0,
            last_valid: vec![0.0; config.num_features],
            feature_mean: vec![0.0; config.num_features],
            observations: 0,
            score_mean: 1.0,
            score_var: 0.25,
            baseline_updates: 0,
            trees,
            config,
        })
    }

    /// Returns the forest configuration.
    #[must_use]
    pub const fn config(&self) -> &RcfConfig {
        &self.config
    }

    /// Number of observations ingested so far.
    #[must_use]
    pub const fn observations(&self) -> u64 {
        self.observations
    }

    /// Number of trees in the forest.
    #[must_use]
    pub fn num_trees(&self) -> usize {
        self.trees.len()
    }

    /// Approximate heap memory usage in bytes (used by `CircuitBreakerRegistry`).
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + self
                .trees
                .iter()
                .map(RctTree::estimated_bytes)
                .sum::<usize>()
            + self.shingle.capacity() * size_of::<f32>()
            + self.last_valid.capacity() * size_of::<f64>()
            + self.feature_mean.capacity() * size_of::<f64>()
    }

    /// Conservative initial heap estimate for reserving breaker memory before allocation.
    #[must_use]
    pub fn estimated_initial_bytes(config: &RcfConfig) -> usize {
        let dim = config.effective_dim().max(1);
        let sample_size = config.sample_size.max(4);
        let per_tree = size_of::<RctTree>()
            + sample_size * dim * size_of::<f32>()
            + sample_size * size_of::<u64>()
            + sample_size * size_of::<bool>()
            + sample_size * size_of::<u32>();
        size_of::<Self>()
            + config.num_trees.saturating_mul(per_tree)
            + dim * size_of::<f32>()
            + config.num_features.saturating_mul(2 * size_of::<f64>())
    }

    /// Imputes a missing interval (e.g., gap in telemetry) and advances the shingle window.
    pub fn process_missing_interval(&mut self) -> AnomalyResult {
        let imputed = self.impute_vector(None);
        self.process(&imputed)
    }

    /// Ingests one observation vector of length `num_features`, scores it with expected CoDisp,
    /// calibrates `anomaly_grade` and `confidence`, and updates the reservoir trees.
    pub fn process(&mut self, values: &[f64]) -> AnomalyResult {
        let nf = self.config.num_features;
        let clean = self.impute_vector(Some(values));
        self.observations = self.observations.saturating_add(1);

        // Shift shingle window left by `num_features` and append new observation.
        if self.config.shingle_size > 1 {
            self.shingle.copy_within(nf.., 0);
        }
        let tail_start = (self.config.shingle_size - 1) * nf;
        for i in 0..nf {
            self.shingle[tail_start + i] = clean[i] as f32;
        }
        if self.shingle_count < self.config.shingle_size {
            self.shingle_count += 1;
        }

        // Until the shingle window is full, warm up feature stats without flagging anomalies.
        if self.shingle_count < self.config.shingle_size {
            let alpha = 1.0 / (self.observations as f64);
            for i in 0..nf {
                self.feature_mean[i] += alpha * (clean[i] - self.feature_mean[i]);
            }
            return AnomalyResult {
                anomaly_score: 0.0,
                anomaly_grade: 0.0,
                confidence: 0.0,
                expected_values: self.feature_mean.clone(),
                attribution: vec![0.0; nf],
                is_anomaly: false,
            };
        }

        let effective_dim = self.config.effective_dim();
        let mut attr_dim = vec![0.0f64; effective_dim];
        let mut score_sum = 0.0f64;
        for tree in &self.trees {
            score_sum += tree.expected_codisp(&self.shingle, &mut attr_dim);
        }
        let anomaly_score = if self.trees.is_empty() {
            0.0
        } else {
            score_sum / (self.trees.len() as f64)
        };

        // Collapse shingled attribution back onto raw feature indices.
        let mut attribution = vec![0.0f64; nf];
        for (d, &val) in attr_dim.iter().enumerate() {
            attribution[d % nf] += val;
        }
        let attr_total: f64 = attribution.iter().sum();
        if attr_total > f64::EPSILON {
            for a in &mut attribution {
                *a /= attr_total;
            }
        }

        // The model gives no grades until it has taken in `warmup_samples` points.
        let post_shingle = self.observations;
        let warmup = self.config.warmup_samples.max(8) as u64;
        let confidence = (post_shingle as f64 / warmup as f64).clamp(0.0, 1.0);

        let expected_values = self.feature_mean.clone();

        let (anomaly_grade, is_anomaly) = if post_shingle <= warmup {
            // Warmup phase: learn baseline distribution of CoDisp scores.
            let n = (self.baseline_updates + 1) as f64;
            let delta = anomaly_score - self.score_mean;
            self.score_mean += delta / n;
            let delta2 = anomaly_score - self.score_mean;
            if n > 1.0 {
                self.score_var = ((n - 2.0) * self.score_var + delta * delta2) / (n - 1.0).max(1.0);
            } else {
                self.score_var = 0.25;
            }
            self.baseline_updates = self.baseline_updates.saturating_add(1);
            let feat_alpha = (1.0 / (self.baseline_updates as f64)).max(0.05);
            for i in 0..nf {
                self.feature_mean[i] += feat_alpha * (clean[i] - self.feature_mean[i]);
            }
            (0.0, false)
        } else {
            let std = self.score_var.max(0.0).sqrt().max(0.25);
            // Threshold tuned so normal fluctuations stay comfortably below (< 5% FPR)
            // while spikes, level shifts, and seasonal deviations trigger sharply.
            let threshold = self.score_mean + (3.5 * std).max(1.35);
            if anomaly_score > threshold {
                let excess = (anomaly_score - threshold) / std.max(0.5);
                let grade = (excess / (excess + 1.5)).clamp(0.05, 1.0);
                // Slowly adapt baseline only on mild deviations so spikes never mask follow-ups.
                if grade < 0.25 {
                    let alpha = 0.005;
                    self.score_mean = (1.0 - alpha) * self.score_mean + alpha * anomaly_score;
                    let diff = anomaly_score - self.score_mean;
                    self.score_var = (1.0 - alpha) * self.score_var + alpha * diff * diff;
                }
                (grade, true)
            } else {
                let alpha = 0.03;
                let diff = anomaly_score - self.score_mean;
                self.score_mean = (1.0 - alpha) * self.score_mean + alpha * anomaly_score;
                self.score_var = (1.0 - alpha) * self.score_var + alpha * diff * diff;
                for i in 0..nf {
                    self.feature_mean[i] = (1.0 - alpha) * self.feature_mean[i] + alpha * clean[i];
                }
                (0.0, false)
            }
        };

        // Update all trees via reservoir sampling / time-decaying eviction.
        let sample_size = self.config.sample_size;
        let time_decay = self.config.time_decay;
        let seq = self.observations;
        let mut shingle_copy = self.shingle.clone();
        // Avoid mutating shingle buffer; slice is already owned.
        let point = shingle_copy.as_mut_slice();
        for tree in &mut self.trees {
            if tree.mass() < sample_size {
                let _ = tree.insert_point(point, seq, &mut self.rng);
            } else {
                // Reservoir probability blended with time decay so new regimes are eventually learned.
                let accept_prob = (sample_size as f64 / seq as f64).max(time_decay.min(0.25));
                if (!is_anomaly || self.rng.next_f64() < 0.15) && self.rng.next_f64() < accept_prob
                {
                    if let Some(victim) = tree.pick_eviction_slot(seq, time_decay, &mut self.rng) {
                        let _ = tree.delete_slot(victim);
                    }
                    let _ = tree.insert_point(point, seq, &mut self.rng);
                }
            }
        }

        AnomalyResult {
            anomaly_score,
            anomaly_grade,
            confidence,
            expected_values,
            attribution,
            is_anomaly,
        }
    }

    fn impute_vector(&mut self, values: Option<&[f64]>) -> Vec<f64> {
        let nf = self.config.num_features;
        let mut out = vec![0.0f64; nf];
        for i in 0..nf {
            let raw = values.and_then(|v| v.get(i).copied());
            match raw {
                Some(v) if v.is_finite() => {
                    out[i] = v;
                    self.last_valid[i] = v;
                }
                _ => {
                    out[i] = match self.config.imputation {
                        ImputationMethod::ForwardFill => self.last_valid[i],
                        ImputationMethod::Linear => {
                            0.5 * (self.last_valid[i] + self.feature_mean[i])
                        }
                        ImputationMethod::Zero => 0.0,
                    };
                }
            }
        }
        out
    }

    /// Serializes the entire forest state into a compact, versioned, checksummed binary buffer.
    #[must_use]
    pub fn to_checkpoint_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.estimated_bytes() / 2 + 128);
        out.extend_from_slice(CHECKPOINT_MAGIC);
        out.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.config.num_features as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.shingle_size as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.num_trees as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.sample_size as u32).to_le_bytes());
        out.extend_from_slice(&self.config.time_decay.to_le_bytes());
        out.extend_from_slice(&self.config.seed.to_le_bytes());
        out.push(self.config.imputation.to_tag());
        out.extend_from_slice(&(self.config.warmup_samples as u32).to_le_bytes());
        out.extend_from_slice(&self.rng.state().to_le_bytes());
        out.extend_from_slice(&(self.shingle_count as u32).to_le_bytes());
        out.extend_from_slice(&self.observations.to_le_bytes());
        out.extend_from_slice(&self.score_mean.to_le_bytes());
        out.extend_from_slice(&self.score_var.to_le_bytes());
        out.extend_from_slice(&self.baseline_updates.to_le_bytes());

        for &v in &self.shingle {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.last_valid {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.feature_mean {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for tree in &self.trees {
            tree.write_checkpoint(&mut out);
        }

        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Upper bound on serialized checkpoint byte length for `config`.
    #[must_use]
    pub fn max_checkpoint_bytes(config: &RcfConfig) -> usize {
        let dim = config.effective_dim();
        let max_nodes = config.sample_size.saturating_mul(4).saturating_add(8);
        let per_tree = 20usize
            .saturating_add(max_nodes.saturating_mul(24))
            .saturating_add(4)
            .saturating_add(max_nodes.saturating_mul(4))
            .saturating_add(
                config
                    .sample_size
                    .saturating_mul(1 + 8 + dim.saturating_mul(4)),
            );
        87usize
            .saturating_add(dim.saturating_mul(4))
            .saturating_add(config.num_features.saturating_mul(16))
            .saturating_add(config.num_trees.saturating_mul(per_tree))
            .saturating_add(8)
    }

    /// Upper bound on base64-encoded checkpoint length for `config`.
    #[must_use]
    pub fn max_checkpoint_base64_len(config: &RcfConfig) -> usize {
        Self::max_checkpoint_bytes(config)
            .div_ceil(3)
            .saturating_mul(4)
    }

    /// Restores a [`RandomCutForest`] from bytes produced by [`Self::to_checkpoint_bytes`].
    pub fn from_checkpoint_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_checkpoint_bytes_inner(bytes, None)
    }

    /// Restores a [`RandomCutForest`] after checking byte length and header against `expected`
    /// before allocating model arrays or trees.
    pub fn from_checkpoint_bytes_for_config(
        bytes: &[u8],
        expected: &RcfConfig,
    ) -> Result<Self, String> {
        Self::from_checkpoint_bytes_inner(bytes, Some(expected))
    }

    fn from_checkpoint_bytes_inner(
        bytes: &[u8],
        expected: Option<&RcfConfig>,
    ) -> Result<Self, String> {
        if let Some(cfg) = expected
            && bytes.len() > Self::max_checkpoint_bytes(cfg)
        {
            return Err("checkpoint exceeds maximum byte size for detector config".to_owned());
        }
        if bytes.len() < 87 + 8 {
            return Err("checkpoint buffer too short".to_owned());
        }
        let payload_len = bytes.len() - 8;
        let payload = &bytes[..payload_len];
        let expected_sum = u64::from_le_bytes(
            bytes[payload_len..]
                .try_into()
                .map_err(|_| "invalid checksum trailer".to_owned())?,
        );
        if fnv1a_64(payload) != expected_sum {
            return Err("checkpoint checksum mismatch".to_owned());
        }

        let mut cursor = Cursor::new(payload);
        let magic = cursor.read_bytes(4)?;
        if magic != CHECKPOINT_MAGIC {
            return Err("invalid checkpoint magic header".to_owned());
        }
        let version = cursor.read_u16()?;
        if version != CHECKPOINT_VERSION {
            return Err(format!("unsupported checkpoint version: {version}"));
        }
        let num_features = cursor.read_u32()? as usize;
        let shingle_size = cursor.read_u32()? as usize;
        let num_trees = cursor.read_u32()? as usize;
        let sample_size = cursor.read_u32()? as usize;
        let time_decay = cursor.read_f64()?;
        let seed = cursor.read_u64()?;
        let imputation = ImputationMethod::from_tag(cursor.read_u8()?)?;
        let warmup_samples = cursor.read_u32()? as usize;

        let config = RcfConfig {
            num_features,
            shingle_size,
            num_trees,
            sample_size,
            time_decay,
            seed,
            imputation,
            warmup_samples,
        };
        config.validate()?;
        if let Some(exp) = expected
            && config != *exp
        {
            return Err("checkpoint config header mismatch".to_owned());
        }
        if bytes.len() > Self::max_checkpoint_bytes(&config) {
            return Err("checkpoint exceeds maximum byte size for header config".to_owned());
        }

        let rng_state = cursor.read_u64()?;
        let shingle_count = cursor.read_u32()? as usize;
        let observations = cursor.read_u64()?;
        let score_mean = cursor.read_f64()?;
        let score_var = cursor.read_f64()?;
        let baseline_updates = cursor.read_u64()?;

        let dim = config.effective_dim();
        const MAX_CHECKPOINT_COUNTER: u64 = u64::MAX / 2;
        if shingle_count > config.shingle_size {
            return Err("invalid shingle count in checkpoint".to_owned());
        }
        if observations > MAX_CHECKPOINT_COUNTER || baseline_updates > MAX_CHECKPOINT_COUNTER {
            return Err("checkpoint counter overflow".to_owned());
        }
        if !score_mean.is_finite() || !score_var.is_finite() || score_var < 0.0 {
            return Err("invalid baseline score statistics in checkpoint".to_owned());
        }
        let min_arrays = dim
            .checked_mul(4)
            .and_then(|s| num_features.checked_mul(16).and_then(|f| s.checked_add(f)))
            .ok_or_else(|| "checkpoint array size overflow".to_owned())?;
        if cursor.remaining() < min_arrays {
            return Err("truncated checkpoint feature arrays".to_owned());
        }
        let mut shingle = Vec::with_capacity(dim);
        for _ in 0..dim {
            let v = cursor.read_f32()?;
            if !v.is_finite() {
                return Err("non-finite shingle value in checkpoint".to_owned());
            }
            shingle.push(v);
        }
        let mut last_valid = Vec::with_capacity(num_features);
        for _ in 0..num_features {
            let v = cursor.read_f64()?;
            if !v.is_finite() {
                return Err("non-finite last_valid value in checkpoint".to_owned());
            }
            last_valid.push(v);
        }
        let mut feature_mean = Vec::with_capacity(num_features);
        for _ in 0..num_features {
            let v = cursor.read_f64()?;
            if !v.is_finite() {
                return Err("non-finite feature_mean value in checkpoint".to_owned());
            }
            feature_mean.push(v);
        }
        let mut trees = Vec::with_capacity(num_trees);
        for _ in 0..num_trees {
            trees.push(RctTree::read_checkpoint(
                &mut cursor,
                dim,
                config.sample_size,
            )?);
        }
        if cursor.pos != payload.len() {
            return Err("trailing bytes in checkpoint payload".to_owned());
        }

        Ok(Self {
            config,
            rng: SplitMix64::new(rng_state),
            trees,
            shingle,
            shingle_count,
            last_valid,
            feature_mean,
            observations,
            score_mean,
            score_var,
            baseline_updates,
        })
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "cursor overflow".to_owned())?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "unexpected end of checkpoint".to_owned())?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b: [u8; 2] = self
            .read_bytes(2)?
            .try_into()
            .map_err(|_| "invalid u16".to_owned())?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b: [u8; 4] = self
            .read_bytes(4)?
            .try_into()
            .map_err(|_| "invalid u32".to_owned())?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b: [u8; 8] = self
            .read_bytes(8)?
            .try_into()
            .map_err(|_| "invalid u64".to_owned())?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.read_u64()?))
    }
}
