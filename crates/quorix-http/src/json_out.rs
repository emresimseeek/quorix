//! Re-exports [`quorix_http_codec::json_out`] plus `write_quorix_error` (bound to `server`).

pub use quorix_http_codec::json_out::*;

use quorix_common::QuorixError;

/// Appends an item error derived from `err` (`{"type","reason",...}`) and returns its HTTP status.
pub fn write_quorix_error(out: &mut Vec<u8>, err: &QuorixError) -> u16 {
    let envelope = crate::server::err_to_http_envelope(err);
    write_item_error(out, &envelope);
    envelope.status
}
