//! OpenSearch 3.10.1 Security Analytics plugin: Sigma parser, evaluator, findings & alerts.

#![deny(unsafe_code)]

pub mod json;
pub mod router;
pub mod sigma;

pub use json::{SecAnaJson, parse_json};
pub use router::{SECURITY_ANALYTICS_API_OPERATIONS, SecurityAnalyticsPluginRouter};
pub use sigma::{
    FieldMatchOp, SecurityAlert, SecurityAnalyticsEngine, SecurityFinding, SigmaFieldMatcher,
    SigmaRule,
};
