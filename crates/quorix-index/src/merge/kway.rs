//! Index-based binary min-heap for k-way merges over a few dozen sorted sources.
//!
//! The heap stores source indices only; the caller owns the current head of every source and
//! supplies the comparison, so no head has to be moved or cloned into the heap. Equal heads are
//! ordered by source index, which makes the merge order deterministic.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::cmp::Ordering;

/// Min-heap of source indices ordered by the caller's head comparison.
#[derive(Debug, Default)]
pub(crate) struct KWayHeap {
    slots: Vec<usize>,
}

impl KWayHeap {
    /// Creates an empty heap with room for `sources` entries.
    pub(crate) fn with_capacity(sources: usize) -> Self {
        Self {
            slots: Vec::with_capacity(sources),
        }
    }

    /// Removes every entry, keeping the allocation.
    pub(crate) fn clear(&mut self) {
        self.slots.clear();
    }

    /// Returns the number of sources still in the heap.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns the source whose head is smallest.
    pub(crate) fn top(&self) -> Option<usize> {
        self.slots.first().copied()
    }

    /// Inserts `source`, whose head is already set.
    pub(crate) fn push(&mut self, source: usize, cmp: &impl Fn(usize, usize) -> Ordering) {
        self.slots.push(source);
        let mut pos = self.slots.len() - 1;
        while pos > 0 {
            let parent = (pos - 1) / 2;
            if Self::less(self.slots[pos], self.slots[parent], cmp) {
                self.slots.swap(pos, parent);
                pos = parent;
            } else {
                break;
            }
        }
    }

    /// Restores the heap order after the head of the top source changed.
    pub(crate) fn top_changed(&mut self, cmp: &impl Fn(usize, usize) -> Ordering) {
        self.sift_down(0, cmp);
    }

    /// Removes the top source, whose input is exhausted.
    pub(crate) fn pop_top(&mut self, cmp: &impl Fn(usize, usize) -> Ordering) {
        if self.slots.is_empty() {
            return;
        }
        let last = self.slots.len() - 1;
        self.slots.swap(0, last);
        self.slots.pop();
        self.sift_down(0, cmp);
    }

    fn sift_down(&mut self, mut pos: usize, cmp: &impl Fn(usize, usize) -> Ordering) {
        let len = self.slots.len();
        loop {
            let left = 2 * pos + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut smallest = left;
            if right < len && Self::less(self.slots[right], self.slots[left], cmp) {
                smallest = right;
            }
            if Self::less(self.slots[smallest], self.slots[pos], cmp) {
                self.slots.swap(smallest, pos);
                pos = smallest;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn less(a: usize, b: usize, cmp: &impl Fn(usize, usize) -> Ordering) -> bool {
        match cmp(a, b) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => a < b,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn merge_sorted(runs: &[Vec<u32>]) -> Vec<(u32, usize)> {
        let mut pos = vec![0usize; runs.len()];
        let head = |s: usize, pos: &[usize]| runs[s][pos[s]];
        let mut heap = KWayHeap::with_capacity(runs.len());
        for (s, run) in runs.iter().enumerate() {
            if !run.is_empty() {
                let cmp = |a: usize, b: usize| head(a, &pos).cmp(&head(b, &pos));
                heap.push(s, &cmp);
            }
        }
        let mut out = Vec::new();
        while let Some(s) = heap.top() {
            out.push((head(s, &pos), s));
            pos[s] += 1;
            if pos[s] < runs[s].len() {
                let cmp = |a: usize, b: usize| head(a, &pos).cmp(&head(b, &pos));
                heap.top_changed(&cmp);
            } else {
                let cmp = |a: usize, b: usize| head(a, &pos).cmp(&head(b, &pos));
                heap.pop_top(&cmp);
            }
        }
        out
    }

    #[test]
    fn merges_runs_in_order_with_source_index_tie_break() {
        let runs = vec![vec![1, 4, 4, 9], vec![], vec![1, 2, 4], vec![0, 10]];
        let merged = merge_sorted(&runs);
        let keys: Vec<u32> = merged.iter().map(|&(k, _)| k).collect();
        assert_eq!(keys, vec![0, 1, 1, 2, 4, 4, 4, 9, 10]);
        let ones: Vec<usize> = merged
            .iter()
            .filter(|&&(k, _)| k == 1)
            .map(|&(_, s)| s)
            .collect();
        assert_eq!(ones, vec![0, 2]);
    }

    #[test]
    fn empty_heap_has_no_top() {
        let heap = KWayHeap::with_capacity(0);
        assert!(heap.top().is_none());
        assert_eq!(heap.len(), 0);
    }
}
