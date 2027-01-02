//! OpenSearch `_cat` column registries, table formatting, sorting, and `SecurityContext` filtering.

#![deny(unsafe_code)]

pub mod cat_columns;
pub mod cat_list;

pub use cat_list::*;

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-http-cat";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[quorix_common::CRATE_NAME, quorix_http_codec::CRATE_NAME];
