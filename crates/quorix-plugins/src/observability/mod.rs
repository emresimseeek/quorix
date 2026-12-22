//! OpenSearch 3.10.1 Observability plugin: saved objects CRUD and local stats.

#![deny(unsafe_code)]

pub mod json;
pub mod router;
pub mod store;

pub use json::{ObsJson, parse_json};
pub use router::{OBSERVABILITY_API_OPERATIONS, ObservabilityPluginRouter};
pub use store::{
    ListObjectsFilter, OBSERVABILITY_OBJECT_TYPES, ObservabilityEngine, ObservabilityObject,
    ObservabilityStats, is_valid_object_type,
};
