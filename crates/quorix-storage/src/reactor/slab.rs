//! Generation-tagged, bounded [`InFlightSlab`] for orphan-safe async I/O tracking (100% safe Rust).
//!
//! Each live operation receives a 64-bit `op_id` packing a 32-bit slot index in the low half
//! and a 32-bit monotonic generation counter in the high half:
//! `op_id = (slot_idx as u64) | ((generation as u64) << 32)`.
//!
//! Because `slot_idx < MAX_SLAB_CAPACITY (4096) < u32::MAX`, no valid `op_id` can ever collide
//! with `u64::MAX` (reserved by the Linux `io_uring` reactor for `eventfd` wakeups). Stale or
//! duplicate completions carrying an older generation are rejected in O(1) time (ABA protection).

use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Minimum allowed capacity for [`InFlightSlab`].
pub const MIN_SLAB_CAPACITY: usize = 1024;

/// Maximum allowed capacity for [`InFlightSlab`].
pub const MAX_SLAB_CAPACITY: usize = 4096;

const FREE_LIST_END: usize = usize::MAX;

/// Packs a slot index and generation counter into a 64-bit `io_uring` `user_data` identifier.
#[inline]
#[must_use]
pub const fn encode_op_id(slot_idx: u32, generation: u32) -> u64 {
    (slot_idx as u64) | ((generation as u64) << 32)
}

/// Unpacks a 64-bit `op_id` into `(slot_idx, generation)`.
#[inline]
#[must_use]
pub const fn decode_op_id(op_id: u64) -> (usize, u32) {
    ((op_id & 0xFFFF_FFFF) as usize, (op_id >> 32) as u32)
}

/// Error returned by [`InFlightSlab::insert`] when all bounded slots are occupied.
///
/// Preserves ownership of `T` so callers never drop or leak an owned `AlignedBuf` under
/// backpressure.
#[derive(Debug, PartialEq, Eq)]
pub struct SlabFull<T>(pub T);

impl<T> SlabFull<T> {
    /// Consumes the error and returns the rejected value.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> fmt::Display for SlabFull<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("in-flight reactor slab is full")
    }
}

impl<T: fmt::Debug> Error for SlabFull<T> {}

enum Slot<T> {
    Vacant { next_free: usize, generation: u32 },
    Occupied { generation: u32, value: T },
}

/// Bounded O(1) generation-tagged slab holding in-flight I/O operations and owned DMA buffers.
pub struct InFlightSlab<T> {
    slots: Vec<Slot<T>>,
    free_head: usize,
    occupied: usize,
    inflight: Arc<AtomicUsize>,
    orphan_reclaimed: Arc<AtomicU64>,
}

impl<T> fmt::Debug for InFlightSlab<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InFlightSlab")
            .field("capacity", &self.slots.len())
            .field("len", &self.occupied)
            .field("inflight", &self.inflight_count())
            .field("orphan_reclaimed", &self.orphan_reclaimed_count())
            .finish()
    }
}

impl<T> InFlightSlab<T> {
    /// Creates a new slab with capacity clamped to `1024..=4096` and fresh atomic counters.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self::with_shared_counters(
            capacity,
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicU64::new(0)),
        )
    }

    /// Creates a new slab sharing aggregate `inflight` and `orphan_reclaimed` counters with a
    /// parent reactor.
    #[must_use]
    pub fn with_shared_counters(
        capacity: usize,
        inflight: Arc<AtomicUsize>,
        orphan_reclaimed: Arc<AtomicU64>,
    ) -> Self {
        let cap = capacity.clamp(MIN_SLAB_CAPACITY, MAX_SLAB_CAPACITY);
        let mut slots = Vec::with_capacity(cap);
        for idx in 0..cap {
            let next_free = if idx + 1 < cap {
                idx + 1
            } else {
                FREE_LIST_END
            };
            slots.push(Slot::Vacant {
                next_free,
                generation: 0,
            });
        }

        Self {
            slots,
            free_head: 0,
            occupied: 0,
            inflight,
            orphan_reclaimed,
        }
    }

    /// Returns the fixed slot capacity (`1024..=4096`).
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Returns the number of entries currently occupied in this slab.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.occupied
    }

    /// Returns `true` when this slab holds no occupied entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.occupied == 0
    }

    /// Returns `true` when all slots in this slab are occupied.
    #[inline]
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.free_head == FREE_LIST_END
    }

    /// Returns the current value of the (possibly shared) atomic `inflight` counter.
    #[inline]
    #[must_use]
    pub fn inflight_count(&self) -> usize {
        self.inflight.load(Ordering::Acquire)
    }

    /// Returns the current value of the (possibly shared) atomic `orphan_reclaimed` counter.
    #[inline]
    #[must_use]
    pub fn orphan_reclaimed_count(&self) -> u64 {
        self.orphan_reclaimed.load(Ordering::Relaxed)
    }

    /// Returns a reference to the underlying atomic `inflight` counter.
    #[inline]
    #[must_use]
    pub fn inflight_counter(&self) -> &Arc<AtomicUsize> {
        &self.inflight
    }

    /// Returns a reference to the underlying atomic `orphan_reclaimed` counter.
    #[inline]
    #[must_use]
    pub fn orphan_reclaimed_counter(&self) -> &Arc<AtomicU64> {
        &self.orphan_reclaimed
    }

    /// Inserts `value` into a vacant slot in O(1) time and returns its generation-tagged `op_id`.
    ///
    /// Returns [`SlabFull`] containing `value` if all slots are currently occupied.
    pub fn insert(&mut self, value: T) -> Result<u64, SlabFull<T>> {
        if self.free_head == FREE_LIST_END {
            return Err(SlabFull(value));
        }

        let idx = self.free_head;
        let (next_free, generation) = match &self.slots[idx] {
            Slot::Vacant {
                next_free,
                generation,
            } => (*next_free, *generation),
            Slot::Occupied { .. } => {
                unreachable!("InFlightSlab free list pointed to occupied slot")
            }
        };

        self.free_head = next_free;
        self.slots[idx] = Slot::Occupied { generation, value };
        self.occupied += 1;
        self.inflight.fetch_add(1, Ordering::AcqRel);

        Ok(encode_op_id(idx as u32, generation))
    }

    /// Returns a shared reference to the value stored at `op_id` if occupied with matching generation.
    #[must_use]
    pub fn get(&self, op_id: u64) -> Option<&T> {
        let (idx, expected_gen) = decode_op_id(op_id);
        match self.slots.get(idx)? {
            Slot::Occupied { generation, value } if *generation == expected_gen => Some(value),
            _ => None,
        }
    }

    /// Returns a mutable reference to the value stored at `op_id` if occupied with matching generation.
    #[must_use]
    pub fn get_mut(&mut self, op_id: u64) -> Option<&mut T> {
        let (idx, expected_gen) = decode_op_id(op_id);
        match self.slots.get_mut(idx)? {
            Slot::Occupied { generation, value } if *generation == expected_gen => Some(value),
            _ => None,
        }
    }

    /// Removes and returns the value associated with `op_id` in O(1) time.
    ///
    /// Advances the slot's generation counter (wrapping on `u32::MAX`) so any stale `op_id`
    /// referencing the previous occupant is rejected. Returns `None` on out-of-range index,
    /// vacant slot, or generation mismatch (ABA rejection).
    pub fn remove(&mut self, op_id: u64) -> Option<T> {
        let (idx, expected_gen) = decode_op_id(op_id);
        let slot = self.slots.get_mut(idx)?;
        match slot {
            Slot::Occupied { generation, .. } if *generation == expected_gen => {
                let next_gen = expected_gen.wrapping_add(1);
                let previous = std::mem::replace(
                    slot,
                    Slot::Vacant {
                        next_free: self.free_head,
                        generation: next_gen,
                    },
                );
                self.free_head = idx;
                self.occupied -= 1;
                self.inflight.fetch_sub(1, Ordering::AcqRel);
                match previous {
                    Slot::Occupied { value, .. } => Some(value),
                    Slot::Vacant { .. } => unreachable!("slot matched Occupied immediately prior"),
                }
            }
            _ => None,
        }
    }

    /// Removes an orphaned in-flight entry after completion, drops its owned value, and
    /// increments `orphan_reclaimed` by 1.
    ///
    /// Returns `true` if `op_id` matched a live slot and was reclaimed; `false` on stale or
    /// missing IDs (preventing double reclamation).
    pub fn reclaim_orphaned(&mut self, op_id: u64) -> bool {
        let Some(value) = self.remove(op_id) else {
            return false;
        };
        drop(value);
        self.orphan_reclaimed.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Records `count` orphaned buffers reclaimed immediately after completion outside
    /// [`Self::reclaim_orphaned`] (for example, when a `oneshot::Sender::send` observes a
    /// concurrently dropped receiver).
    pub fn record_orphan_reclaimed(&self, count: u64) {
        self.orphan_reclaimed.fetch_add(count, Ordering::Relaxed);
    }

    /// Drains all currently occupied entries, yielding `(op_id, value)` pairs and advancing
    /// every drained slot's generation counter.
    ///
    /// Dropping the returned iterator before exhaustion still drains all remaining entries so
    /// the free list and `inflight` counter stay consistent.
    pub fn drain(&mut self) -> SlabDrain<'_, T> {
        SlabDrain {
            slab: self,
            cursor: 0,
        }
    }
}

impl<T> Drop for InFlightSlab<T> {
    fn drop(&mut self) {
        // Release all remaining occupied values and decrement shared `inflight` without
        // classifying orderly shutdown/drop as orphaned CQE reclamation.
        drop(self.drain());
    }
}

/// Draining iterator returned by [`InFlightSlab::drain`].
pub struct SlabDrain<'a, T> {
    slab: &'a mut InFlightSlab<T>,
    cursor: usize,
}

impl<T> Iterator for SlabDrain<'_, T> {
    type Item = (u64, T);

    fn next(&mut self) -> Option<Self::Item> {
        while self.cursor < self.slab.slots.len() {
            let idx = self.cursor;
            self.cursor += 1;

            let matching_gen = match &self.slab.slots[idx] {
                Slot::Occupied { generation, .. } => Some(*generation),
                Slot::Vacant { .. } => None,
            };

            if let Some(generation) = matching_gen {
                let next_gen = generation.wrapping_add(1);
                let previous = std::mem::replace(
                    &mut self.slab.slots[idx],
                    Slot::Vacant {
                        next_free: self.slab.free_head,
                        generation: next_gen,
                    },
                );
                self.slab.free_head = idx;
                self.slab.occupied -= 1;
                self.slab.inflight.fetch_sub(1, Ordering::AcqRel);
                let value = match previous {
                    Slot::Occupied { value, .. } => value,
                    Slot::Vacant { .. } => unreachable!("slot matched Occupied immediately prior"),
                };
                return Some((encode_op_id(idx as u32, generation), value));
            }
        }
        None
    }
}

impl<T> Drop for SlabDrain<'_, T> {
    fn drop(&mut self) {
        for _ in self.by_ref() {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aligned_buf::{AlignedBuf, AlignedBufPool, PAGE_SIZE};

    #[test]
    fn insert_remove_roundtrip_and_op_id_bit_layout() {
        let mut slab: InFlightSlab<u64> = InFlightSlab::new(MIN_SLAB_CAPACITY);
        assert_eq!(slab.capacity(), MIN_SLAB_CAPACITY);
        assert!(slab.is_empty());
        assert!(!slab.is_full());
        assert_eq!(slab.len(), 0);
        assert_eq!(slab.inflight_count(), 0);
        assert_eq!(slab.orphan_reclaimed_count(), 0);

        let id0 = slab.insert(11).expect("insert 0");
        let id1 = slab.insert(22).expect("insert 1");
        assert_eq!(id0, encode_op_id(0, 0));
        assert_eq!(id1, encode_op_id(1, 0));
        assert_eq!(decode_op_id(id0), (0, 0));
        assert_eq!(decode_op_id(id1), (1, 0));
        assert_eq!(slab.len(), 2);
        assert_eq!(slab.inflight_count(), 2);

        assert_eq!(slab.get(id0), Some(&11));
        *slab.get_mut(id1).expect("get_mut 1") = 222;
        assert_eq!(slab.get(id1), Some(&222));

        assert_eq!(slab.remove(id0), Some(11));
        assert_eq!(slab.len(), 1);
        assert_eq!(slab.inflight_count(), 1);
        assert_eq!(slab.get(id0), None);
        assert_eq!(slab.remove(id0), None);

        assert_eq!(slab.remove(id1), Some(222));
        assert!(slab.is_empty());
        assert_eq!(slab.inflight_count(), 0);
    }

    #[test]
    fn capacity_is_clamped_to_1024_4096() {
        let cases = [
            (0, MIN_SLAB_CAPACITY),
            (16, MIN_SLAB_CAPACITY),
            (MIN_SLAB_CAPACITY, MIN_SLAB_CAPACITY),
            (2048, 2048),
            (MAX_SLAB_CAPACITY, MAX_SLAB_CAPACITY),
            (10_000, MAX_SLAB_CAPACITY),
        ];
        for (requested, expected) in cases {
            let slab: InFlightSlab<()> = InFlightSlab::new(requested);
            assert_eq!(slab.capacity(), expected);
        }
    }

    #[test]
    fn aba_protection_rejects_stale_generations_and_sentinel() {
        let mut slab: InFlightSlab<&'static str> = InFlightSlab::new(MIN_SLAB_CAPACITY);

        let mut old_ids = Vec::new();
        for generation in 0..5u32 {
            let id = slab.insert("active").expect("insert succeeds");
            assert_eq!(decode_op_id(id), (0, generation));
            assert_eq!(id, (generation as u64) << 32);

            for &stale in &old_ids {
                assert_eq!(slab.get(stale), None);
                assert_eq!(slab.get_mut(stale), None);
                assert_eq!(slab.remove(stale), None);
                assert!(!slab.reclaim_orphaned(stale));
            }
            assert_eq!(slab.get(u64::MAX), None);
            assert_eq!(slab.remove(u64::MAX), None);
            assert!(!slab.reclaim_orphaned(u64::MAX));
            assert_eq!(slab.remove(encode_op_id(MIN_SLAB_CAPACITY as u32, 0)), None);

            assert_eq!(slab.get(id), Some(&"active"));
            assert_eq!(slab.remove(id), Some("active"));
            old_ids.push(id);
        }

        assert!(slab.is_empty());
        assert_eq!(slab.inflight_count(), 0);
        assert_eq!(slab.orphan_reclaimed_count(), 0);
    }

    #[test]
    fn full_slab_backpressure_returns_owned_aligned_buf() {
        let pool = AlignedBufPool::with_capacity(MIN_SLAB_CAPACITY + 4);
        let mut slab: InFlightSlab<AlignedBuf> = InFlightSlab::new(MIN_SLAB_CAPACITY);

        let mut ids = Vec::with_capacity(MIN_SLAB_CAPACITY);
        for i in 0..MIN_SLAB_CAPACITY {
            let mut buf = pool.acquire(PAGE_SIZE);
            buf.write_from_slice(&i.to_le_bytes()).expect("fits");
            let id = slab.insert(buf).expect("slot available");
            ids.push(id);
        }

        assert!(slab.is_full());
        assert_eq!(slab.len(), MIN_SLAB_CAPACITY);
        assert_eq!(slab.inflight_count(), MIN_SLAB_CAPACITY);
        assert_eq!(pool.stats().checked_out, MIN_SLAB_CAPACITY);

        let mut overflow = pool.acquire(PAGE_SIZE);
        overflow.write_from_slice(b"overflow").expect("fits");
        let full_err = slab
            .insert(overflow)
            .expect_err("slab must reject overflow");
        let recovered = full_err.into_inner();
        assert_eq!(recovered.as_slice(), b"overflow");
        assert_eq!(pool.stats().checked_out, MIN_SLAB_CAPACITY + 1);

        let freed_id = ids.pop().expect("at least one id");
        let (freed_idx, freed_gen) = decode_op_id(freed_id);
        let freed_buf = slab.remove(freed_id).expect("remove freed slot");
        drop(freed_buf);
        assert!(!slab.is_full());

        let reused_id = slab.insert(recovered).expect("insert into freed slot");
        assert_eq!(decode_op_id(reused_id), (freed_idx, freed_gen + 1));
        assert_eq!(
            slab.get(reused_id).expect("present").as_slice(),
            b"overflow"
        );
        assert!(slab.get(freed_id).is_none());
        assert!(slab.is_full());

        let drained_count = slab.drain().count();
        assert_eq!(drained_count, MIN_SLAB_CAPACITY);
        assert!(slab.is_empty());
        assert_eq!(slab.inflight_count(), 0);
        assert_eq!(pool.stats().checked_out, 0);
        pool.clear();
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
    }

    #[test]
    fn reclaim_orphaned_drops_aligned_buf_and_prevents_double_count() {
        let pool = AlignedBufPool::with_capacity(4);
        let mut slab: InFlightSlab<AlignedBuf> = InFlightSlab::new(MIN_SLAB_CAPACITY);

        let mut buf = pool.acquire(PAGE_SIZE);
        buf.write_from_slice(b"orphan-dma").expect("fits");
        let id = slab.insert(buf).expect("insert");
        assert_eq!(pool.stats().checked_out, 1);
        assert_eq!(slab.inflight_count(), 1);
        assert_eq!(slab.orphan_reclaimed_count(), 0);

        assert!(slab.reclaim_orphaned(id));
        assert_eq!(pool.stats().checked_out, 0);
        assert_eq!(slab.inflight_count(), 0);
        assert_eq!(slab.orphan_reclaimed_count(), 1);

        assert!(!slab.reclaim_orphaned(id));
        assert_eq!(slab.orphan_reclaimed_count(), 1);

        slab.record_orphan_reclaimed(3);
        assert_eq!(slab.orphan_reclaimed_count(), 4);

        pool.clear();
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
    }

    #[test]
    fn drain_partial_drain_and_drop_cleanup_reset_shared_counters() {
        let pool = AlignedBufPool::with_capacity(16);
        let shared_inflight = Arc::new(AtomicUsize::new(0));
        let shared_orphans = Arc::new(AtomicU64::new(0));

        let mut slab: InFlightSlab<AlignedBuf> = InFlightSlab::with_shared_counters(
            MIN_SLAB_CAPACITY,
            Arc::clone(&shared_inflight),
            Arc::clone(&shared_orphans),
        );

        let mut ids = Vec::new();
        for _ in 0..8 {
            ids.push(slab.insert(pool.acquire(PAGE_SIZE)).expect("insert"));
        }
        assert_eq!(shared_inflight.load(Ordering::Acquire), 8);
        assert_eq!(pool.stats().checked_out, 8);

        // Partially consume drain iterator and drop it early; remaining slots must still drain.
        {
            let mut drain = slab.drain();
            let first = drain.next().expect("first drained item");
            assert_eq!(first.0, ids[0]);
            drop(first.1);
        }
        assert!(slab.is_empty());
        assert_eq!(shared_inflight.load(Ordering::Acquire), 0);
        assert_eq!(pool.stats().checked_out, 0);
        for &old_id in &ids {
            assert!(slab.remove(old_id).is_none());
        }

        // Dropping a non-empty slab must release all buffers and reset shared `inflight` to 0
        // without marking orderly drop as orphan reclamation.
        for _ in 0..5 {
            let _ = slab.insert(pool.acquire(PAGE_SIZE)).expect("insert");
        }
        assert_eq!(shared_inflight.load(Ordering::Acquire), 5);
        assert_eq!(pool.stats().checked_out, 5);
        drop(slab);

        assert_eq!(shared_inflight.load(Ordering::Acquire), 0);
        assert_eq!(shared_orphans.load(Ordering::Relaxed), 0);
        assert_eq!(pool.stats().checked_out, 0);
        pool.clear();
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
    }
}
