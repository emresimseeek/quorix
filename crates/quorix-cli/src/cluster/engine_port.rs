//! The calls the cluster runtime makes into the engine, in one place.
//!
//! The engine follows the cluster state through `apply_cluster_state` and reports the copies
//! that still recover through `pending_recoveries`. Until the engine provides them, the default
//! does what the engine did before: it reads the state from its metadata store by itself.

use std::sync::Arc;

use quorix_common::{ClusterState, QuorixResult};
use quorix_http::SingleNodeEngine;

/// What the cluster runtime needs from the engine.
pub trait EnginePort: Send + Sync + 'static {
    /// Brings the local copies in line with `state`. Called on a blocking thread, with the
    /// latest state after every change, and again after a failure.
    fn apply_cluster_state(&self, state: &Arc<ClusterState>) -> QuorixResult<()>;

    /// Number of local copies that still recover.
    fn pending_recoveries(&self) -> usize;
}

/// The engine of today: it needs no call.
pub struct CurrentEngine {
    _engine: Arc<SingleNodeEngine>,
}

impl CurrentEngine {
    /// Wraps the engine of the node.
    #[must_use]
    pub fn new(engine: Arc<SingleNodeEngine>) -> Self {
        Self { _engine: engine }
    }
}

impl EnginePort for CurrentEngine {
    fn apply_cluster_state(&self, _state: &Arc<ClusterState>) -> QuorixResult<()> {
        Ok(())
    }

    fn pending_recoveries(&self) -> usize {
        0
    }
}
