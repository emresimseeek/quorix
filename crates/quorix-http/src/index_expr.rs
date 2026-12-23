//! Index expressions of admin requests: `ignore_unavailable`, `allow_no_indices` and
//! `expand_wildcards` read from the query, resolved against the cluster state.

#![deny(unsafe_code)]

use quorix_common::QuorixResult;
use quorix_index::{IndicesOptions, resolve_indices_with};

use crate::engine::SingleNodeEngine;
use crate::server::HttpRequestContext;

/// The options of the request, with `defaults` for what it does not set.
pub(crate) fn options_of(
    ctx: &HttpRequestContext,
    defaults: IndicesOptions,
) -> QuorixResult<IndicesOptions> {
    defaults.with_params(|name| ctx.query.extra.get(name).cloned())
}

/// Concrete index names that `expr` selects under the options of the request.
pub(crate) fn resolve(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
    expr: Option<&str>,
    defaults: IndicesOptions,
) -> QuorixResult<Vec<String>> {
    let opts = options_of(ctx, defaults)?;
    resolve_indices_with(&engine.metadata_store().current_state(), expr, &opts)
}

/// Whether the request asks for `human` output on purpose; the parsed flag is on by default.
pub(crate) fn human_asked(ctx: &HttpRequestContext) -> bool {
    ctx.uri.query().is_some_and(|query| {
        query.split('&').any(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            key == "human" && matches!(value, "" | "true")
        })
    })
}

/// Options that include closed indices when wildcards are expanded.
pub(crate) fn open_and_closed() -> IndicesOptions {
    IndicesOptions {
        expand_closed: true,
        ..IndicesOptions::strict_expand_open()
    }
}
