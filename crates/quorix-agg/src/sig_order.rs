//! Order in which `significant_terms` buckets with equal scores come out: the shard keeps the
//! best buckets in a bounded binary heap, the final merge walks them in the order of a hash
//! table of their keys and keeps the best ones in a second such heap, and both heaps hand out
//! equal scores in an order that follows from how they are filled.

/// Bounded binary min-heap on the score, filled and emptied the way the reference does it.
struct ScoreHeap {
    /// Slot `0` is unused, the top of the heap is slot `1`.
    slots: Vec<usize>,
    max_size: usize,
}

impl ScoreHeap {
    fn new(max_size: usize) -> Self {
        Self {
            slots: vec![usize::MAX],
            max_size,
        }
    }

    fn len(&self) -> usize {
        self.slots.len() - 1
    }

    fn insert_with_overflow(&mut self, item: usize, score: &impl Fn(usize) -> f64) {
        if self.len() < self.max_size {
            self.slots.push(item);
            self.up_heap(self.len(), score);
        } else if self.len() > 0 && score(item) >= score(self.slots[1]) {
            self.slots[1] = item;
            self.down_heap(1, score);
        }
    }

    fn up_heap(&mut self, from: usize, score: &impl Fn(usize) -> f64) {
        let mut i = from;
        let node = self.slots[i];
        let mut j = i >> 1;
        while j > 0 && score(node) < score(self.slots[j]) {
            self.slots[i] = self.slots[j];
            i = j;
            j >>= 1;
        }
        self.slots[i] = node;
    }

    fn down_heap(&mut self, from: usize, score: &impl Fn(usize) -> f64) {
        let size = self.len();
        let mut i = from;
        let node = self.slots[i];
        let mut j = i << 1;
        let mut k = j + 1;
        if k <= size && score(self.slots[k]) < score(self.slots[j]) {
            j = k;
        }
        while j <= size && score(self.slots[j]) < score(node) {
            self.slots[i] = self.slots[j];
            i = j;
            j = i << 1;
            k = j + 1;
            if k <= size && score(self.slots[k]) < score(self.slots[j]) {
                j = k;
            }
        }
        self.slots[i] = node;
    }

    fn pop(&mut self, score: &impl Fn(usize) -> f64) -> Option<usize> {
        if self.len() == 0 {
            return None;
        }
        let top = self.slots[1];
        let last = self.slots.pop()?;
        if self.len() > 0 {
            self.slots[1] = last;
            self.down_heap(1, score);
        }
        Some(top)
    }

    /// Empties the heap into a list that starts with the best bucket.
    fn into_best_first(mut self, score: &impl Fn(usize) -> f64) -> Vec<usize> {
        let n = self.len();
        let mut out = vec![0; n];
        for slot in (0..n).rev() {
            out[slot] = self.pop(score).unwrap_or(0);
        }
        out
    }
}

/// Java's `String.hashCode` followed by the spreading step of `HashMap`.
fn spread_hash(key: &str) -> u32 {
    let mut h: i32 = 0;
    for unit in key.encode_utf16() {
        h = h.wrapping_mul(31).wrapping_add(i32::from(unit));
    }
    let h = h as u32;
    h ^ (h >> 16)
}

/// Positions `0..keys.len()` in the order a hash table iterates them after they were put in
/// order.
fn hash_table_order(keys: &[&str]) -> Vec<usize> {
    let mut capacity = 16_usize;
    while keys.len() * 4 > capacity * 3 {
        capacity *= 2;
    }
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by_key(|&i| (spread_hash(keys[i]) as usize) & (capacity - 1));
    order
}

/// Puts `items`, given in the order the shard visits them, in the order the reference returns
/// them and keeps at most `size` (`shard_size` is how many the shard keeps first).
pub(crate) fn reference_order<T>(
    items: Vec<T>,
    score: impl Fn(&T) -> f64,
    key: impl Fn(&T) -> String,
    shard_size: usize,
    size: usize,
) -> Vec<T> {
    let scores: Vec<f64> = items.iter().map(&score).collect();
    let by_index = |i: usize| scores[i];
    let mut shard = ScoreHeap::new(shard_size.max(1));
    for i in 0..items.len() {
        shard.insert_with_overflow(i, &by_index);
    }
    let from_shard = shard.into_best_first(&by_index);
    let keys: Vec<String> = from_shard.iter().map(|&i| key(&items[i])).collect();
    let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
    let walk = hash_table_order(&key_refs);
    let mut merge = ScoreHeap::new(size.min(from_shard.len()).max(1));
    for pos in walk {
        merge.insert_with_overflow(from_shard[pos], &by_index);
    }
    let order = merge.into_best_first(&by_index);
    let mut slots: Vec<Option<T>> = items.into_iter().map(Some).collect();
    order.into_iter().filter_map(|i| slots[i].take()).collect()
}

#[cfg(test)]
mod tests {
    use super::{reference_order, spread_hash};

    #[test]
    fn hash_matches_java() {
        // "a".hashCode() == 97, "ab".hashCode() == 3105
        assert_eq!(spread_hash("a"), 97);
        assert_eq!(spread_hash("ab"), 3105);
    }

    #[test]
    fn higher_scores_come_first() {
        let items = vec![("a", 1.0), ("b", 3.0), ("c", 2.0)];
        let out = reference_order(items, |i| i.1, |i| i.0.to_owned(), 10, 10);
        let keys: Vec<&str> = out.iter().map(|i| i.0).collect();
        assert_eq!(keys, ["b", "c", "a"]);
    }

    #[test]
    fn size_cuts_the_list() {
        let items = vec![("a", 1.0), ("b", 3.0), ("c", 2.0)];
        let out = reference_order(items, |i| i.1, |i| i.0.to_owned(), 10, 2);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, "b");
    }
}
