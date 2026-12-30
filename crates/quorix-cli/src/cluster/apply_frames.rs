//! Sends operations to one copy in frames of bounded size.

use std::time::Duration;

use quorix_common::NodeId;
use quorix_http::ReplicatedOp;

use super::repl_calls::{CopyCallError, call_apply};
use super::repl_wire::{ApplyReply, ApplyRequest, IndexRef, Op};
use super::wire::SharedNetwork;

/// What every frame of one send has in common.
#[derive(Debug, Clone)]
pub struct ApplyHead {
    /// The index.
    pub index: IndexRef,
    /// Term of the sending primary.
    pub primary_term: u64,
    /// Version of the state the primary has applied.
    pub state_version: u64,
    /// Global checkpoint of the primary.
    pub global_checkpoint: i64,
    /// Refresh the copy before it answers to the last frame.
    pub refresh: bool,
    /// Node id of the sender.
    pub sender: String,
    /// `true` for promotion resend / resync batches.
    pub resync: bool,
}

/// Cuts `ops` into frames of at most `max_bytes` (a single larger operation is a frame of its
/// own), keeping the order. No frame is empty; no operations give no frames.
#[must_use]
pub fn split_frames(ops: &[ReplicatedOp], max_bytes: usize) -> Vec<Vec<Op>> {
    let mut frames = Vec::new();
    let mut frame: Vec<&ReplicatedOp> = Vec::new();
    let mut size = 0usize;
    for op in ops {
        let bytes = op.heap_bytes();
        if !frame.is_empty() && size.saturating_add(bytes) > max_bytes {
            frames.push(frame_to_wire(&frame));
            frame.clear();
            size = 0;
        }
        size = size.saturating_add(bytes);
        frame.push(op);
    }
    if !frame.is_empty() {
        frames.push(frame_to_wire(&frame));
    }
    frames
}

fn frame_to_wire(frame: &[&ReplicatedOp]) -> Vec<Op> {
    frame.iter().map(|op| Op::from(*op)).collect()
}

/// Sends the frames to `node` one after the other and returns the answer to the last one.
/// Without frames one call carries only the global checkpoint. The first failure ends the send:
/// the frames before it were applied (applying is idempotent), the ones after it were not.
pub async fn send_frames(
    network: &SharedNetwork,
    node: &NodeId,
    head: &ApplyHead,
    frames: &[Vec<Op>],
    timeout: Duration,
) -> Result<ApplyReply, CopyCallError> {
    let empty: [Vec<Op>; 1] = [Vec::new()];
    let frames = if frames.is_empty() {
        &empty[..]
    } else {
        frames
    };
    let mut last = None;
    let mut buffered = false;
    for (position, frame) in frames.iter().enumerate() {
        let request = ApplyRequest {
            index: Some(head.index.clone()),
            primary_term: head.primary_term,
            state_version: head.state_version,
            global_checkpoint: head.global_checkpoint,
            refresh: head.refresh && position + 1 == frames.len(),
            ops: frame.clone(),
            sender: head.sender.clone(),
            resync: head.resync,
        };
        let reply = call_apply(network, node, &request, timeout).await?;
        buffered |= reply.buffered;
        last = Some(reply);
    }
    // `frames` is never empty, so there is an answer.
    let mut reply = last.unwrap_or_default();
    reply.buffered = buffered;
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use quorix_http::{Bytes, OpKind};

    use super::*;

    fn op(seq: u64, payload: usize) -> ReplicatedOp {
        ReplicatedOp {
            seq_no: seq,
            primary_term: 1,
            version: 1,
            id: seq.to_string(),
            kind: OpKind::Index {
                source: Bytes::from(vec![b'x'; payload]),
                routing: None,
            },
        }
    }

    #[test]
    fn frames_keep_the_order_and_the_bound() {
        let ops: Vec<ReplicatedOp> = (0..10).map(|seq| op(seq, 100)).collect();
        let one = ops[0].heap_bytes();
        let frames = split_frames(&ops, one * 3);
        assert_eq!(frames.len(), 4);
        let seqs: Vec<u64> = frames.iter().flatten().map(|op| op.seq_no).collect();
        assert_eq!(seqs, (0..10).collect::<Vec<u64>>());
        assert!(
            frames
                .iter()
                .all(|frame| !frame.is_empty() && frame.len() <= 3)
        );
        assert!(split_frames(&[], 1000).is_empty());
    }

    #[test]
    fn a_single_large_operation_is_a_frame_of_its_own() {
        let ops = vec![op(0, 10), op(1, 10_000), op(2, 10)];
        let frames = split_frames(&ops, 1000);
        assert_eq!(
            frames.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![1, 1, 1]
        );
    }
}
