//! Time that searches spend in their phases, on the node that received them: the
//! `indices.search.request` node statistics and the `phase_took` of a response.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// A phase of a search, in the order OpenSearch lists them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Statistics for `dfs_query_then_fetch`.
    DfsPreQuery,
    /// Finding the best hits.
    Query,
    /// Reading the hits that won.
    Fetch,
    /// The query of `dfs_query_then_fetch`.
    DfsQuery,
    /// The searches for the `inner_hits` of collapsed groups.
    Expand,
    /// Finding the shards that cannot match.
    CanMatch,
}

const PHASES: [&str; 6] = [
    "dfs_pre_query",
    "query",
    "fetch",
    "dfs_query",
    "expand",
    "can_match",
];

/// The name, milliseconds, running and finished count of the whole search and of each phase.
pub type Snapshot = [(&'static str, (u64, u64, u64)); 7];

/// Milliseconds of each phase of one search.
pub type PhaseMillis = [u64; 6];

#[derive(Debug, Default)]
struct Counter {
    nanos: AtomicU64,
    current: AtomicU64,
    total: AtomicU64,
}

impl Counter {
    fn read(&self) -> (u64, u64, u64) {
        (
            self.nanos.load(Ordering::Relaxed) / 1_000_000,
            self.current.load(Ordering::Relaxed),
            self.total.load(Ordering::Relaxed),
        )
    }
}

/// The counters of one node.
#[derive(Debug, Default)]
pub struct RequestStats {
    took: Counter,
    phases: [Counter; 6],
}

/// A search or one of its phases that is running. Dropped without [`Running::finish`] it
/// failed and is not counted.
#[derive(Debug)]
pub struct Running<'a> {
    counter: &'a Counter,
    started: Instant,
}

impl Running<'_> {
    /// Counts it. Returns its milliseconds.
    pub fn finish(self) -> u64 {
        let took = self.started.elapsed();
        self.counter.total.fetch_add(1, Ordering::Relaxed);
        self.counter.nanos.fetch_add(nanos(took), Ordering::Relaxed);
        u64::try_from(took.as_millis()).unwrap_or(u64::MAX)
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.counter.current.fetch_sub(1, Ordering::Relaxed);
    }
}

fn nanos(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

impl RequestStats {
    /// Starts a phase; `None` is the whole search.
    #[must_use]
    pub fn begin(&self, phase: Option<Phase>) -> Running<'_> {
        let counter = phase.map_or(&self.took, |phase| &self.phases[phase as usize]);
        counter.current.fetch_add(1, Ordering::Relaxed);
        Running {
            counter,
            started: Instant::now(),
        }
    }

    /// What the node has counted.
    #[must_use]
    pub fn snapshot(&self) -> Snapshot {
        std::array::from_fn(|at| match at.checked_sub(1) {
            None => ("took", self.took.read()),
            Some(phase) => (PHASES[phase], self.phases[phase].read()),
        })
    }
}

thread_local! {
    /// Nanoseconds of the phases of the search that runs on this thread.
    static SEARCH: Cell<Option<[u64; 6]>> = const { Cell::new(None) };
    /// A phase is running: what runs inside it belongs to it.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// Runs a search of this thread and returns the time of its phases.
pub(crate) fn collect<T>(search: impl FnOnce() -> T) -> (T, PhaseMillis) {
    let outer = SEARCH.replace(Some([0; 6]));
    let result = search();
    let spent = SEARCH.replace(outer).unwrap_or_default();
    (result, spent.map(|n| n / 1_000_000))
}

/// Runs `work` as a phase of the search of this thread.
pub(crate) fn run<T>(stats: &RequestStats, phase: Phase, work: impl FnOnce() -> T) -> T {
    if SEARCH.get().is_none() || INSIDE.get() {
        return work();
    }
    INSIDE.set(true);
    let running = stats.begin(Some(phase));
    let started = Instant::now();
    let result = work();
    running.finish();
    INSIDE.set(false);
    add_here(phase, started.elapsed());
    result
}

/// Adds time to a phase that was counted before.
pub(crate) fn add(stats: &RequestStats, phase: Phase, time: Duration) {
    if SEARCH.get().is_none() || INSIDE.get() {
        return;
    }
    stats.phases[phase as usize]
        .nanos
        .fetch_add(nanos(time), Ordering::Relaxed);
    add_here(phase, time);
}

fn add_here(phase: Phase, time: Duration) {
    if let Some(mut spent) = SEARCH.get() {
        spent[phase as usize] = spent[phase as usize].saturating_add(nanos(time));
        SEARCH.set(Some(spent));
    }
}

/// Time of the phases of this search so far.
pub(crate) fn spent(phase: Phase) -> u64 {
    SEARCH.get().map_or(0, |spent| spent[phase as usize])
}

/// The `phase_took` member of a response.
#[must_use]
pub fn phase_took(spent: &PhaseMillis) -> String {
    let members: Vec<String> = PHASES
        .iter()
        .zip(spent)
        .map(|(name, millis)| format!("\"{name}\":{millis}"))
        .collect();
    format!("\"phase_took\":{{{}}}", members.join(","))
}
