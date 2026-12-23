//! Composable `_index_template`, `_component_template`, legacy `_template` resolution
//! and deterministic target expression resolution.

#![deny(unsafe_code)]

mod resolver;
mod targets;

pub use resolver::{
    ResolvedTemplate, deep_merge_json_objects, merge_create_index_body, resolve_template,
};
pub use targets::{ResolvedTarget, TargetOptions, resolve_delete_targets, resolve_targets};
