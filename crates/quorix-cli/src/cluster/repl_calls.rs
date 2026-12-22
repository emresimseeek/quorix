//! The calls a node makes to the other copies of an index, typed.
//!
//! Every call has a deadline. An answer that carries a [`Fault`] becomes
//! [`CopyCallError::Fault`], so callers match on the kind and never on text.

use std::time::Duration;

use quorix_common::{NodeId, QuorixError};
use quorix_transport::{CallClass, NodeCallError};

use super::calls::{CallSpec, call_collect};
use super::repl_wire::{
    Answer, ApplyReply, ApplyRequest, CheckpointsReply, CheckpointsRequest, Fault, FaultKind,
    MAX_OPS_ANSWER_BYTES, MAX_SMALL_ANSWER_BYTES, METHOD_RECOVERY_FINALIZE, METHOD_RECOVERY_READ,
    METHOD_RECOVERY_RELEASE, METHOD_RECOVERY_START, METHOD_REPLICA_APPLY,
    METHOD_REPLICA_CHECKPOINTS, METHOD_REPLICA_OPS, METHOD_WRITE_OPS, OpsReply, OpsRequest,
    RecoveryFinalizeReply, RecoveryFinalizeRequest, RecoveryReadReply, RecoveryReadRequest,
    RecoveryReleaseReply, RecoveryReleaseRequest, RecoveryStartReply, RecoveryStartRequest,
    WriteOpsReply, WriteOpsRequest, decode_message, encode_message,
};
use super::wire::SharedNetwork;

/// Why a call to another copy gave no answer.
#[derive(Debug, Clone, PartialEq)]
pub enum CopyCallError {
    /// The call itself failed: unreachable, cut, timed out, or an error of the handler.
    /// `NodeCallError::may_have_executed` says whether the other node may have done the work.
    Transport(NodeCallError),
    /// The other node answered with a refusal the caller acts on.
    Fault(Fault),
}

impl CopyCallError {
    /// The kind of the fault, if this is one.
    #[must_use]
    pub fn fault_kind(&self) -> Option<FaultKind> {
        match self {
            Self::Fault(fault) => Some(fault.kind()),
            Self::Transport(_) => None,
        }
    }

    /// `true` when the other node had a higher term than the sender: the sender is no longer
    /// the primary.
    #[must_use]
    pub fn is_higher_term(&self) -> bool {
        self.fault_kind() == Some(FaultKind::StalePrimaryTerm)
    }

    /// `true` when the work may have been done on the other node.
    #[must_use]
    pub fn may_have_executed(&self) -> bool {
        match self {
            Self::Transport(err) => err.may_have_executed,
            Self::Fault(_) => false,
        }
    }

    /// The error for a client or a log.
    #[must_use]
    pub fn into_error(self) -> QuorixError {
        match self {
            Self::Transport(err) => super::wire::call_error(&err),
            Self::Fault(fault) => fault.into_error(),
        }
    }
}

impl From<NodeCallError> for CopyCallError {
    fn from(err: NodeCallError) -> Self {
        Self::Transport(err)
    }
}

async fn call_typed<Q: prost::Message, A: Answer>(
    network: &SharedNetwork,
    peer: &NodeId,
    method: &str,
    request: &Q,
    timeout: Duration,
    answer_limit: usize,
) -> Result<A, CopyCallError> {
    let answer = call_collect(
        network,
        peer,
        CallSpec {
            class: CallClass::Bulk,
            method,
            header: Vec::new(),
            body: encode_message(request),
            timeout,
        },
        answer_limit,
    )
    .await?;
    let answer: A = decode_message(&answer)?;
    match answer.fault() {
        Some(fault) => Err(CopyCallError::Fault(fault.clone())),
        None => Ok(answer),
    }
}

/// `replica.apply`.
pub async fn call_apply(
    network: &SharedNetwork,
    peer: &NodeId,
    request: &ApplyRequest,
    timeout: Duration,
) -> Result<ApplyReply, CopyCallError> {
    call_typed(
        network,
        peer,
        METHOD_REPLICA_APPLY,
        request,
        timeout,
        MAX_SMALL_ANSWER_BYTES,
    )
    .await
}

/// `replica.checkpoints`.
pub async fn call_checkpoints(
    network: &SharedNetwork,
    peer: &NodeId,
    request: &CheckpointsRequest,
    timeout: Duration,
) -> Result<CheckpointsReply, CopyCallError> {
    call_typed(
        network,
        peer,
        METHOD_REPLICA_CHECKPOINTS,
        request,
        timeout,
        MAX_SMALL_ANSWER_BYTES,
    )
    .await
}

/// `replica.ops`.
pub async fn call_ops(
    network: &SharedNetwork,
    peer: &NodeId,
    request: &OpsRequest,
    timeout: Duration,
) -> Result<OpsReply, CopyCallError> {
    call_typed(
        network,
        peer,
        METHOD_REPLICA_OPS,
        request,
        timeout,
        MAX_OPS_ANSWER_BYTES,
    )
    .await
}

/// `recovery.start`.
pub async fn call_recovery_start(
    network: &SharedNetwork,
    peer: &NodeId,
    request: &RecoveryStartRequest,
    timeout: Duration,
) -> Result<RecoveryStartReply, CopyCallError> {
    call_typed(
        network,
        peer,
        METHOD_RECOVERY_START,
        request,
        timeout,
        MAX_SMALL_ANSWER_BYTES,
    )
    .await
}

/// `recovery.read`.
pub async fn call_recovery_read(
    network: &SharedNetwork,
    peer: &NodeId,
    request: &RecoveryReadRequest,
    timeout: Duration,
) -> Result<RecoveryReadReply, CopyCallError> {
    call_typed(
        network,
        peer,
        METHOD_RECOVERY_READ,
        request,
        timeout,
        super::repl_wire::MAX_READ_BYTES as usize + 4096,
    )
    .await
}

/// `recovery.finalize`.
pub async fn call_recovery_finalize(
    network: &SharedNetwork,
    peer: &NodeId,
    request: &RecoveryFinalizeRequest,
    timeout: Duration,
) -> Result<RecoveryFinalizeReply, CopyCallError> {
    call_typed(
        network,
        peer,
        METHOD_RECOVERY_FINALIZE,
        request,
        timeout,
        MAX_SMALL_ANSWER_BYTES,
    )
    .await
}

/// `recovery.release`.
pub async fn call_recovery_release(
    network: &SharedNetwork,
    peer: &NodeId,
    request: &RecoveryReleaseRequest,
    timeout: Duration,
) -> Result<RecoveryReleaseReply, CopyCallError> {
    call_typed(
        network,
        peer,
        METHOD_RECOVERY_RELEASE,
        request,
        timeout,
        MAX_SMALL_ANSWER_BYTES,
    )
    .await
}

/// `write.ops`.
pub async fn call_write_ops(
    network: &SharedNetwork,
    peer: &NodeId,
    request: &WriteOpsRequest,
    timeout: Duration,
) -> Result<WriteOpsReply, CopyCallError> {
    call_typed(
        network,
        peer,
        METHOD_WRITE_OPS,
        request,
        timeout,
        MAX_SMALL_ANSWER_BYTES,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_higher_term_fault_is_told_apart_and_was_not_executed() {
        let fault = Fault {
            kind: FaultKind::StalePrimaryTerm as i32,
            known_term: 4,
            got_term: 2,
            reason: "old".to_owned(),
        };
        let err = CopyCallError::Fault(fault);
        assert!(err.is_higher_term());
        assert!(!err.may_have_executed());
        let cut = CopyCallError::Transport(NodeCallError::timed_out(true));
        assert!(cut.may_have_executed());
        assert!(!cut.is_higher_term());
    }
}
