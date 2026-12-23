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

/// Runs `work`, which may block for long, so that it does not hold back the worker of a
/// multi-thread runtime it is called on. On any other thread it just runs.
pub fn in_place<T>(work: impl FnOnce() -> T) -> T {
    match Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_runs_outside_a_runtime() {
        assert_eq!(in_place(|| 7), 7);
    }

    #[tokio::test]
    async fn work_runs_on_a_single_thread_runtime_without_panic() {
        assert_eq!(in_place(|| 8), 8);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn work_runs_on_a_worker_of_a_multi_thread_runtime() {
        assert_eq!(in_place(|| 9), 9);
    }
}
