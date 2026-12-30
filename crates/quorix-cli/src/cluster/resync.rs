//! The arithmetic of a promotion: which checkpoint is safe to start from, and how pages of
//! operations are walked.

use quorix_common::QuorixError;
use quorix_http::ReplicatedOp;

/// The global checkpoint a new primary may ask for operations above: the highest one any copy
/// knows. Every in-sync copy holds all operations up to it, because a global checkpoint only
/// rises when all of them reached it.
#[must_use]
pub fn start_checkpoint(own: i64, copies: &[i64]) -> i64 {
    copies.iter().copied().fold(own, i64::max)
}

/// The global checkpoint after the promotion: the lowest local checkpoint of the new primary
/// and the copies that stayed in sync, never below `started_from` and never above
/// `primary_local`.
#[must_use]
pub fn promoted_checkpoint(started_from: i64, primary_local: i64, copies: &[i64]) -> i64 {
    copies
        .iter()
        .copied()
        .fold(primary_local, i64::min)
        .max(started_from)
        .min(primary_local)
}

/// Where the next page of operations starts, or `None` when the last page was read.
///
/// A page that says more follows but moves nowhere would repeat for ever; that is an error of
/// the copy, which then fails.
pub fn next_page(
    cursor: i64,
    page: &[ReplicatedOp],
    more: bool,
) -> Result<Option<i64>, QuorixError> {
    if !more {
        return Ok(None);
    }
    let last = page
        .iter()
        .filter_map(|op| i64::try_from(op.seq_no).ok())
        .max();
    match last {
        Some(last) if last > cursor => Ok(Some(last)),
        _ => Err(QuorixError::IllegalState {
            reason: format!(
                "a copy said that more operations follow above [{cursor}] but sent none above it"
            ),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_start_is_the_highest_global_checkpoint_any_copy_knows() {
        assert_eq!(start_checkpoint(-1, &[]), -1);
        assert_eq!(start_checkpoint(4, &[2, 9, -1]), 9);
        assert_eq!(start_checkpoint(7, &[2]), 7);
    }

    #[test]
    fn the_promoted_checkpoint_is_the_lowest_local_one_and_never_exceeds_primary_local() {
        assert_eq!(promoted_checkpoint(3, 10, &[8, 12]), 8);
        assert_eq!(promoted_checkpoint(3, 10, &[]), 10);
        assert_eq!(promoted_checkpoint(5, 10, &[-1]), 5);
        assert_eq!(promoted_checkpoint(5, 3, &[5]), 3);
    }

    #[test]
    fn a_page_walk_moves_on_and_stops_and_refuses_to_stand_still() {
        let ops: Vec<ReplicatedOp> = [4u64, 5, 6]
            .iter()
            .map(|seq| ReplicatedOp::no_op(*seq, 1))
            .collect();
        assert_eq!(next_page(3, &ops, true).unwrap(), Some(6));
        assert_eq!(next_page(3, &ops, false).unwrap(), None);
        assert!(next_page(6, &ops, true).is_err());
        assert!(next_page(3, &[], true).is_err());
    }
}
