//! Cache-line-isolated striped `docIdLock` table.
//!
//! Guards concurrent `create`, `upsert`, `delete`, and `if_seq_no`/`if_primary_term` mutations
//! targeting the same `_id` without false sharing across neighboring stripes (`Aligned64`).
//! Batch locking via [`DocIdLockTable::lock_many`] deduplicates and acquires stripes in strictly
//! ascending index order to guarantee deadlock freedom.

use std::sync::{Mutex, MutexGuard, TryLockError};

use quorix_common::Aligned64;

use crate::id_index::IdIndexError;
use crate::id_index::bloom::hash_doc_id;

/// Default number of `docIdLock` stripes (`2048`).
pub const DEFAULT_DOC_LOCK_STRIPES: usize = 2048;

/// Maximum permitted number of `docIdLock` stripes (`4096`).
pub const MAX_DOC_LOCK_STRIPES: usize = 4096;

/// Power-of-two striped mutex table isolating per-`_id` write paths.
#[derive(Debug)]
pub struct DocIdLockTable {
    stripes: Box<[Aligned64<Mutex<()>>]>,
    mask: usize,
}

impl Default for DocIdLockTable {
    fn default() -> Self {
        Self::new()
    }
}

impl DocIdLockTable {
    /// Creates a lock table with [`DEFAULT_DOC_LOCK_STRIPES`] (`2048`) cache-line-aligned stripes.
    #[must_use]
    pub fn new() -> Self {
        Self::with_stripes(DEFAULT_DOC_LOCK_STRIPES).expect("default stripe count is valid")
    }

    /// Creates a lock table with `num_stripes` cache-line-aligned stripes.
    ///
    /// `num_stripes` must be a power of two within `1..=MAX_DOC_LOCK_STRIPES`.
    pub fn with_stripes(num_stripes: usize) -> Result<Self, IdIndexError> {
        if num_stripes == 0 || num_stripes > MAX_DOC_LOCK_STRIPES || !num_stripes.is_power_of_two()
        {
            return Err(IdIndexError::InvalidStripeCount {
                requested: num_stripes,
                max: MAX_DOC_LOCK_STRIPES,
            });
        }
        let mut stripes = Vec::with_capacity(num_stripes);
        for _ in 0..num_stripes {
            stripes.push(Aligned64::new(Mutex::new(())));
        }
        Ok(Self {
            stripes: stripes.into_boxed_slice(),
            mask: num_stripes - 1,
        })
    }

    /// Returns the total number of lock stripes in this table.
    #[inline]
    #[must_use]
    pub fn stripe_count(&self) -> usize {
        self.stripes.len()
    }

    /// Computes the deterministic stripe index for `id` using `XXH3-64`.
    #[inline]
    #[must_use]
    pub fn stripe_for(&self, id: &str) -> usize {
        (hash_doc_id(id) as usize) & self.mask
    }

    /// Computes a shard-salted stripe index so multiple shards can share one lock table without
    /// piling identical `_id`s onto the same stripe.
    #[inline]
    #[must_use]
    pub fn stripe_for_salted(&self, salt: u64, id: &str) -> usize {
        let mixed = hash_doc_id(id) ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (mixed as usize) & self.mask
    }

    /// Acquires the stripe guarding `id`, recovering cleanly if a previous holder panicked.
    #[inline]
    pub fn lock(&self, id: &str) -> DocIdLockGuard<'_> {
        self.lock_stripe(self.stripe_for(id))
    }

    /// Acquires the stripe guarding `(salt, id)`, recovering cleanly if a previous holder panicked.
    #[inline]
    pub fn lock_salted(&self, salt: u64, id: &str) -> DocIdLockGuard<'_> {
        self.lock_stripe(self.stripe_for_salted(salt, id))
    }

    /// Attempts to acquire the stripe guarding `id` without blocking.
    #[inline]
    pub fn try_lock(&self, id: &str) -> Option<DocIdLockGuard<'_>> {
        self.try_lock_stripe(self.stripe_for(id))
    }

    /// Attempts to acquire the stripe guarding `(salt, id)` without blocking.
    #[inline]
    pub fn try_lock_salted(&self, salt: u64, id: &str) -> Option<DocIdLockGuard<'_>> {
        self.try_lock_stripe(self.stripe_for_salted(salt, id))
    }

    #[inline]
    fn lock_stripe(&self, stripe: usize) -> DocIdLockGuard<'_> {
        let guard = match self.stripes[stripe].0.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        DocIdLockGuard {
            stripe,
            _guard: guard,
        }
    }

    #[inline]
    fn try_lock_stripe(&self, stripe: usize) -> Option<DocIdLockGuard<'_>> {
        let guard = match self.stripes[stripe].0.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        Some(DocIdLockGuard {
            stripe,
            _guard: guard,
        })
    }

    /// Acquires all distinct stripes covering `ids` in strictly ascending index order.
    ///
    /// Deduplicates colliding stripes and enforces a global lock acquisition order to prevent
    /// AB-BA deadlocks across concurrent multi-document batches.
    pub fn lock_many<'a>(&'a self, ids: &[&str]) -> DocIdMultiLockGuard<'a> {
        let stripe_indices = self.sorted_unique_stripes(ids);
        let mut guards = Vec::with_capacity(stripe_indices.len());
        for stripe in stripe_indices {
            let guard = match self.stripes[stripe].0.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guards.push((stripe, guard));
        }
        DocIdMultiLockGuard { guards }
    }

    /// Attempts to acquire all distinct stripes covering `ids` in strictly ascending order.
    ///
    /// If any stripe would block, all previously acquired stripes are released before returning
    /// `None`.
    pub fn try_lock_many<'a>(&'a self, ids: &[&str]) -> Option<DocIdMultiLockGuard<'a>> {
        let stripe_indices = self.sorted_unique_stripes(ids);
        let mut guards = Vec::with_capacity(stripe_indices.len());
        for stripe in stripe_indices {
            let guard = match self.stripes[stripe].0.try_lock() {
                Ok(g) => g,
                Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
                Err(TryLockError::WouldBlock) => return None,
            };
            guards.push((stripe, guard));
        }
        Some(DocIdMultiLockGuard { guards })
    }

    fn sorted_unique_stripes(&self, ids: &[&str]) -> Vec<usize> {
        let mut stripe_indices: Vec<usize> = ids.iter().map(|id| self.stripe_for(id)).collect();
        stripe_indices.sort_unstable();
        stripe_indices.dedup();
        stripe_indices
    }
}

/// RAII guard for a single locked `docIdLock` stripe.
#[derive(Debug)]
pub struct DocIdLockGuard<'a> {
    stripe: usize,
    _guard: MutexGuard<'a, ()>,
}

impl DocIdLockGuard<'_> {
    /// Returns the acquired stripe index.
    #[inline]
    #[must_use]
    pub const fn stripe(&self) -> usize {
        self.stripe
    }
}

/// RAII guard holding one or more distinct `docIdLock` stripes acquired in ascending order.
#[derive(Debug)]
pub struct DocIdMultiLockGuard<'a> {
    guards: Vec<(usize, MutexGuard<'a, ()>)>,
}

impl DocIdMultiLockGuard<'_> {
    /// Returns the number of distinct locked stripes held by this guard.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.guards.len()
    }

    /// Returns `true` when zero stripes are held (e.g., `lock_many(&[])`).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.guards.is_empty()
    }

    /// Iterates over the held stripe indices in strictly ascending order.
    pub fn stripes(&self) -> impl Iterator<Item = usize> + '_ {
        self.guards.iter().map(|&(stripe, _)| stripe)
    }
}

impl Drop for DocIdMultiLockGuard<'_> {
    fn drop(&mut self) {
        // Explicitly release guards in reverse (LIFO) order relative to acquisition.
        while self.guards.pop().is_some() {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync + 'static>() {}

    #[test]
    fn lock_table_is_send_sync_and_cache_line_isolated() {
        assert_send_sync::<DocIdLockTable>();

        let table = DocIdLockTable::with_stripes(16).expect("16 stripes");
        assert_eq!(table.stripe_count(), 16);
        assert!(table.stripes.len() >= 2);

        let a = (&table.stripes[0] as *const Aligned64<Mutex<()>>).addr();
        let b = (&table.stripes[1] as *const Aligned64<Mutex<()>>).addr();
        assert_eq!(a % 64, 0);
        assert_eq!(b % 64, 0);
        assert!(b - a >= 64);

        assert_eq!(
            DocIdLockTable::with_stripes(0).expect_err("0 stripes"),
            IdIndexError::InvalidStripeCount {
                requested: 0,
                max: MAX_DOC_LOCK_STRIPES,
            }
        );
        assert_eq!(
            DocIdLockTable::with_stripes(3).expect_err("non-power-of-two"),
            IdIndexError::InvalidStripeCount {
                requested: 3,
                max: MAX_DOC_LOCK_STRIPES,
            }
        );
        assert_eq!(
            DocIdLockTable::with_stripes(MAX_DOC_LOCK_STRIPES + 1).expect_err("above max"),
            IdIndexError::InvalidStripeCount {
                requested: MAX_DOC_LOCK_STRIPES + 1,
                max: MAX_DOC_LOCK_STRIPES,
            }
        );
        assert_eq!(
            DocIdLockTable::new().stripe_count(),
            DEFAULT_DOC_LOCK_STRIPES
        );
        assert_eq!(
            DocIdLockTable::default().stripe_count(),
            DEFAULT_DOC_LOCK_STRIPES
        );
        assert_eq!(
            DocIdLockTable::with_stripes(MAX_DOC_LOCK_STRIPES)
                .expect("max stripes")
                .stripe_count(),
            MAX_DOC_LOCK_STRIPES
        );
    }

    #[test]
    fn try_lock_and_lock_many_deduplicate_and_sort_stripes() {
        let table = DocIdLockTable::with_stripes(32).expect("32 stripes");

        let g = table.lock("alpha");
        assert_eq!(g.stripe(), table.stripe_for("alpha"));
        assert!(table.try_lock("alpha").is_none());
        drop(g);
        assert!(table.try_lock("alpha").is_some());

        let empty = table.lock_many(&[]);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        drop(empty);

        let batch = ["zeta", "alpha", "beta", "alpha", "gamma", "delta", "zeta"];
        let multi = table.lock_many(&batch);
        let held: Vec<usize> = multi.stripes().collect();
        assert!(!held.is_empty());
        for pair in held.windows(2) {
            assert!(
                pair[0] < pair[1],
                "stripes must be strictly ascending: {held:?}"
            );
        }

        // Contention on any single stripe rolls back `try_lock_many`.
        let mut expected = batch
            .iter()
            .map(|id| table.stripe_for(id))
            .collect::<Vec<_>>();
        expected.sort_unstable();
        expected.dedup();
        assert_eq!(held, expected);
        assert!(table.try_lock_many(&["alpha", "omega"]).is_none());
        drop(multi);

        // Once released, both single and batch acquisitions succeed immediately.
        let retry = table
            .try_lock_many(&batch)
            .expect("batch succeeds after release");
        assert_eq!(retry.len(), expected.len());
    }
}
