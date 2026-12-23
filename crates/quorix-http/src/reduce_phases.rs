//! Number of reduce phases a search takes when partial reduces are batched.

/// Default of the `batched_reduce_size` parameter.
pub(crate) const DEFAULT_BATCH: usize = 512;

/// Reduce phases for `shards` results consumed in batches of `batch`:
/// every full buffer is reduced early, and one final reduce follows.
pub(crate) fn phases(shards: usize, batch: usize) -> u32 {
    let batch = batch.max(2).min(shards.max(2));
    let (mut buffered, mut partial, mut count) = (0usize, false, 0u32);
    for _ in 0..shards {
        if buffered + usize::from(partial) >= batch {
            count += 1;
            partial = true;
            buffered = 1;
        } else {
            buffered += 1;
        }
    }
    count + 1
}

#[cfg(test)]
mod tests {
    use super::phases;

    #[test]
    fn batches_of_two_over_five_shards() {
        assert_eq!(phases(5, 2), 4);
    }

    #[test]
    fn default_batch_is_a_single_reduce() {
        assert_eq!(phases(5, 512), 1);
    }
}
