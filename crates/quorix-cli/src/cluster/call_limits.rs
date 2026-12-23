//! How large the request of a replication call may be.

use super::repl_wire::{MAX_REQUEST_BYTES, METHOD_REPLICA_APPLY, METHOD_WRITE_OPS};

/// Room for the head of a call around the largest document.
const HEAD_ALLOWANCE: usize = 1024 * 1024;

/// Most bytes `method` may carry. A call that carries a document can be as large as the
/// largest request the node accepts from clients, so that a write that was acknowledged to
/// its client is not refused between the copies.
#[must_use]
pub fn request_limit(method: &str, max_request_body: u64) -> usize {
    match method {
        METHOD_REPLICA_APPLY | METHOD_WRITE_OPS => {
            let body = usize::try_from(max_request_body).unwrap_or(usize::MAX);
            MAX_REQUEST_BYTES.max(body.saturating_add(HEAD_ALLOWANCE))
        }
        _ => MAX_REQUEST_BYTES,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::repl_wire::METHOD_RECOVERY_READ;

    #[test]
    fn a_call_with_a_document_may_be_as_large_as_a_client_request() {
        let big = 200 * 1024 * 1024;
        assert!(request_limit(METHOD_REPLICA_APPLY, big) > big as usize);
        assert!(request_limit(METHOD_WRITE_OPS, big) > big as usize);
    }

    #[test]
    fn small_client_limits_and_other_calls_keep_the_fixed_limit() {
        assert_eq!(request_limit(METHOD_REPLICA_APPLY, 1024), MAX_REQUEST_BYTES);
        assert_eq!(
            request_limit(METHOD_RECOVERY_READ, u64::MAX),
            MAX_REQUEST_BYTES
        );
    }

    #[test]
    fn an_absurd_client_limit_does_not_overflow() {
        assert_eq!(request_limit(METHOD_WRITE_OPS, u64::MAX), usize::MAX);
    }
}
