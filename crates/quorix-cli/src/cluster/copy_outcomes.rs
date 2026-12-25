//! What the answers of the copies to one write mean for the write and for the tracker.

use quorix_common::{NodeId, QuorixError};

use super::repl_calls::CopyCallError;
use super::repl_wire::ApplyReply;
use super::tracker::ShardTracker;

/// What one copy answered.
#[derive(Debug)]
pub struct CopyReport {
    /// The node of the copy.
    pub node: NodeId,
    /// `true` for a copy of the in-sync set, `false` for one whose recovery has started.
    pub in_sync: bool,
    /// `true` for a copy in recovery that was named in [`Targets::joining`](super::tracker::Targets).
    pub joining: bool,
    /// The answer or the reason there is none.
    pub result: Result<ApplyReply, CopyCallError>,
}

/// The result of all answers to one write.
#[derive(Debug, Default)]
pub struct Verdict {
    /// In-sync copies that applied the operations.
    pub confirmed: u32,
    /// In-sync copies that must be failed through the leader, with the reason.
    pub failed: Vec<(NodeId, QuorixError)>,
    /// Copies in recovery whose recovery was cancelled.
    pub cancelled: Vec<NodeId>,
    /// Joining copies that missed the operations, with the reason: the write may only be
    /// acknowledged after they were failed through the leader.
    pub missed_joining: Vec<(NodeId, QuorixError)>,
    /// Set when a copy knows a higher primary term than this node: it is no longer the primary.
    pub higher_term: Option<u64>,
}

/// Reads the answers: records the checkpoints of the copies that applied, sorts out the copies
/// that did not, and cancels the recovery of a copy in recovery that failed.
///
/// An answer that only buffered the operations is no confirmation of an in-sync copy: a copy
/// that is in the in-sync set must hold the data, so it is failed.
pub fn settle(tracker: &ShardTracker, reports: Vec<CopyReport>) -> Verdict {
    let mut verdict = Verdict::default();
    for report in reports {
        let CopyReport {
            node,
            in_sync,
            joining,
            result,
        } = report;
        match result {
            Ok(reply) if reply.buffered => {
                let reason = "the copy is still being recovered and did not apply the operations";
                let error = QuorixError::ServiceUnavailable {
                    reason: reason.to_owned(),
                };
                if in_sync {
                    verdict.failed.push((node, error));
                } else if joining {
                    verdict.missed_joining.push((node, error));
                }
            }
            Ok(reply) => {
                tracker.record_checkpoint(&node, reply.local_checkpoint);
                if in_sync {
                    verdict.confirmed += 1;
                }
            }
            Err(err) if err.is_higher_term() => {
                let known = match &err {
                    CopyCallError::Fault(fault) => fault.known_term,
                    CopyCallError::Transport(_) => 0,
                };
                verdict.higher_term = Some(verdict.higher_term.map_or(known, |t| t.max(known)));
            }
            Err(err) if in_sync => verdict.failed.push((node, err.into_error())),
            Err(err) if joining => verdict.missed_joining.push((node, err.into_error())),
            Err(_) => {
                tracker.cancel_recovering_target(&node);
                verdict.cancelled.push(node);
            }
        }
    }
    verdict
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use quorix_common::{IndexAllocation, IndexUuid};
    use quorix_transport::NodeCallError;

    use super::*;
    use crate::cluster::repl_wire::{Fault, FaultKind};
    use crate::cluster::tracker::RecoveryPhase;

    fn node(id: &str) -> NodeId {
        NodeId::new(id).expect("node id")
    }

    /// Tracker of `a` (term 2) with `b` in sync and `c` in recovery, recovery started.
    fn tracker() -> Arc<ShardTracker> {
        let tracker = ShardTracker::new(IndexUuid::from_bytes([1; 16]), "logs", node("a"));
        let alloc = IndexAllocation {
            primary_term: 2,
            primary: Some(node("a")),
            in_sync: vec![node("a"), node("b")],
            recovering: vec![node("c")],
            ..IndexAllocation::default()
        };
        tracker.apply_state(&alloc, 5);
        tracker.activate(2, &alloc, 5, 9, -1).expect("activate");
        tracker.add_recovering_target(&node("c")).expect("target");
        tracker
    }

    fn applied(local: i64) -> Result<ApplyReply, CopyCallError> {
        Ok(ApplyReply {
            local_checkpoint: local,
            max_seq_no: local,
            ..ApplyReply::default()
        })
    }

    fn buffered() -> Result<ApplyReply, CopyCallError> {
        Ok(ApplyReply {
            local_checkpoint: -1,
            buffered: true,
            ..ApplyReply::default()
        })
    }

    fn fault(kind: FaultKind, known: u64) -> Result<ApplyReply, CopyCallError> {
        Err(CopyCallError::Fault(Fault {
            kind: kind as i32,
            known_term: known,
            got_term: 2,
            reason: "x".to_owned(),
        }))
    }

    fn report(id: &str, in_sync: bool, result: Result<ApplyReply, CopyCallError>) -> CopyReport {
        CopyReport {
            node: node(id),
            in_sync,
            joining: false,
            result,
        }
    }

    #[test]
    fn an_in_sync_copy_that_applied_counts_and_its_checkpoint_is_kept() {
        let tracker = tracker();
        let verdict = settle(&tracker, vec![report("b", true, applied(7))]);
        assert_eq!(verdict.confirmed, 1);
        assert!(verdict.failed.is_empty());
        assert_eq!(tracker.in_sync_copies(), vec![(node("b"), 7)]);
        assert_eq!(tracker.global_checkpoint(), 7);
    }

    #[test]
    fn a_buffered_answer_is_no_confirmation_of_an_in_sync_copy() {
        let tracker = tracker();
        let verdict = settle(&tracker, vec![report("b", true, buffered())]);
        assert_eq!(verdict.confirmed, 0);
        assert_eq!(verdict.failed.len(), 1);
        assert_eq!(tracker.global_checkpoint(), -1);
    }

    #[test]
    fn a_buffered_answer_of_a_copy_in_recovery_is_normal() {
        let tracker = tracker();
        let verdict = settle(&tracker, vec![report("c", false, buffered())]);
        assert_eq!(verdict.confirmed, 0);
        assert!(verdict.failed.is_empty());
        assert!(verdict.cancelled.is_empty());
    }

    #[test]
    fn a_failed_recovering_copy_is_cancelled_and_the_write_goes_on() {
        let tracker = tracker();
        let verdict = settle(
            &tracker,
            vec![report(
                "c",
                false,
                Err(CopyCallError::Transport(NodeCallError::timed_out(true))),
            )],
        );
        assert_eq!(verdict.cancelled, vec![node("c")]);
        assert!(verdict.failed.is_empty());
        let (_, copy) = tracker.recovering_copies().remove(0);
        assert_eq!(copy.phase, RecoveryPhase::Listed);
        assert!(tracker.targets().recovering.is_empty());
    }

    #[test]
    fn a_failed_in_sync_copy_is_listed_for_the_leader_and_a_higher_term_wins() {
        let tracker = tracker();
        let verdict = settle(
            &tracker,
            vec![
                report("b", true, fault(FaultKind::NoLocalCopy, 0)),
                report("c", false, fault(FaultKind::StalePrimaryTerm, 5)),
            ],
        );
        assert_eq!(verdict.failed.len(), 1);
        assert_eq!(verdict.higher_term, Some(5));
    }

    #[test]
    fn a_write_that_misses_a_joining_copy_does_not_just_cancel_it() {
        for result in [fault(FaultKind::NoLocalCopy, 0), buffered()] {
            let tracker = tracker();
            assert!(tracker.begin_join(&node("c"), 2));
            let mut missed = report("c", false, result);
            missed.joining = true;
            let verdict = settle(&tracker, vec![missed]);
            assert!(verdict.cancelled.is_empty());
            assert!(verdict.failed.is_empty());
            assert_eq!(verdict.missed_joining.len(), 1);
            // Later writes still go to it.
            assert_eq!(tracker.targets().joining, vec![node("c")]);
            // Once it was failed they do not.
            tracker.mark_failed(&node("c"), 7);
            assert!(tracker.targets().recovering.is_empty());
        }
    }
}
