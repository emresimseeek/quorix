//! Runs async work from the blocking threads of the engine.

use std::future::Future;

use tokio::runtime::{Handle, RuntimeFlavor};

/// Runs `future` on `runtime` and waits for it on the calling thread.
///
/// Meant for the engine threads (the blocking pool, or threads outside the runtime). A worker
/// thread of a multi-thread runtime gives its place to others while it waits, like the cluster
/// store does.
pub fn block_on<F: Future>(runtime: &Handle, future: F) -> F::Output {
    if Handle::try_current().is_ok() && runtime.runtime_flavor() == RuntimeFlavor::MultiThread {
        tokio::task::block_in_place(|| runtime.block_on(future))
    } else {
        runtime.block_on(future)
    }
}
