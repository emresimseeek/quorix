//! Composable `_index_template`, `_component_template`, legacy `_template` resolution
//! and deterministic target expression resolution.

#![deny(unsafe_code)]

mod expand;
mod resolver;
mod settings_flat;
mod targets;

pub use expand::{IndicesOptions, resolve_indices_with};
pub use resolver::{
    ResolvedTemplate, deep_merge_json_objects, merge_create_index_body, resolve_composable,
    resolve_template,
};
pub use settings_flat::{flatten_index_settings, nest_settings, setting_text};
pub use targets::{ResolvedTarget, TargetOptions, resolve_delete_targets, resolve_targets};
