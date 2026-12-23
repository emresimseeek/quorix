//! The log of what the writers did and what was acknowledged, and the rules checked on it.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Write;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Absent,
    Present(u64),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Index,
    Create,
    Update,
    Delete,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Index => "index",
            Self::Create => "create",
            Self::Update => "update",
            Self::Delete => "delete",
        }
    }
}

/// What came of one request for one document.
#[derive(Clone, Debug)]
pub enum Outcome {
    Acked {
        seq_no: i64,
        term: u64,
        version: u64,
    },
    /// Refused or never sent: the document is as before.
    NoEffect,
    /// May or may not have been applied; `timed_out` when the client gave up waiting.
    Unknown { timed_out: bool },
    /// The answer breaks the protocol.
    Bad(String),
}

#[derive(Default)]
struct Track {
    base: Option<State>,
    high: Option<(u64, i64)>,
    later: Vec<State>,
    ghosts: Vec<State>,
}

pub struct Ledger {
    tracks: HashMap<String, Track>,
    max_term: u64,
    pub violations: Vec<String>,
    pub warnings: Vec<String>,
    acks: File,
    pub acked: u64,
    pub unknown: u64,
    /// How often each failure answer came: status and error type.
    pub errors: BTreeMap<String, u64>,
}

const MAX_NOTES: usize = 40;
const MAX_GHOSTS: usize = 8;

impl Ledger {
    pub fn new(acks: File) -> Self {
        Self {
            tracks: HashMap::new(),
            max_term: 0,
            violations: Vec::new(),
            warnings: Vec::new(),
            acks,
            acked: 0,
            unknown: 0,
            errors: BTreeMap::new(),
        }
    }

    pub fn max_term(&self) -> u64 {
        self.max_term
    }

    pub fn violate(&mut self, text: String) {
        if self.violations.len() < MAX_NOTES {
            self.violations.push(text);
        }
    }

    pub fn count_error(&mut self, what: String) {
        *self.errors.entry(what).or_default() += 1;
    }

    pub fn warn(&mut self, text: String) {
        if self.warnings.len() < MAX_NOTES {
            self.warnings.push(text);
        }
    }

    /// The highest acknowledged position of `id` so far.
    pub fn high(&self, id: &str) -> Option<(u64, i64)> {
        self.tracks.get(id).and_then(|t| t.high)
    }

    /// Records the outcome of one request. `term_at_start` is the highest term acknowledged
    /// before the request began.
    pub fn record(
        &mut self,
        id: &str,
        kind: Kind,
        op: u64,
        applied: State,
        outcome: &Outcome,
        term_at_start: u64,
    ) {
        match outcome {
            Outcome::Acked {
                seq_no,
                term,
                version,
            } => {
                let line = format!(
                    "{{\"ts_ms\":{},\"id\":\"{id}\",\"op\":{op},\"kind\":\"{}\",\"seq_no\":{seq_no},\"term\":{term},\"version\":{version}}}\n",
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_millis()),
                    kind.name()
                );
                let _ = self.acks.write_all(line.as_bytes());
                self.acked += 1;
                let key = (*term, *seq_no);
                let mut notes = Vec::new();
                if *term < term_at_start {
                    notes.push(format!(
                        "[{id}] op {op} acknowledged with term {term} after term {term_at_start} was acknowledged"
                    ));
                }
                let track = self.tracks.entry(id.to_owned()).or_default();
                // A delete of a missing document is no operation: it answers with the highest
                // sequence number, which the delete before it may have used already.
                let repeat_allowed = matches!(kind, Kind::Delete) && applied == State::Absent;
                if let Some(high) = track.high
                    && (key < high || (key == high && !repeat_allowed))
                {
                    notes.push(format!(
                        "[{id}] op {op} acknowledged at (term {term}, seq_no {seq_no}), not above the earlier acknowledged (term {}, seq_no {})",
                        high.0, high.1
                    ));
                }
                track.high = Some(key);
                track.base = Some(applied);
                track.later.clear();
                self.max_term = self.max_term.max(*term);
                for n in notes {
                    self.violate(n);
                }
            }
            Outcome::NoEffect => {}
            Outcome::Unknown { timed_out } => {
                self.unknown += 1;
                let track = self.tracks.entry(id.to_owned()).or_default();
                track.later.push(applied);
                if *timed_out {
                    if track.ghosts.len() == MAX_GHOSTS {
                        track.ghosts.remove(0);
                    }
                    track.ghosts.push(applied);
                }
            }
            Outcome::Bad(text) => self.violate(format!("[{id}] op {op} {}: {text}", kind.name())),
        }
    }

    /// Every id that was ever written to.
    pub fn ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.tracks.keys().cloned().collect();
        ids.sort();
        ids
    }

    /// `true` when `seen` may be the end state of `id`: the last acknowledged state or one
    /// of the states that later attempts could have left.
    pub fn allows(&self, id: &str, seen: State) -> bool {
        let Some(track) = self.tracks.get(id) else {
            return seen == State::Absent;
        };
        track.base.unwrap_or(State::Absent) == seen
            || track.later.contains(&seen)
            || track.ghosts.contains(&seen)
    }

    pub fn describe(&self, id: &str) -> String {
        self.tracks.get(id).map_or_else(String::new, |t| {
            format!(
                "last acknowledged {:?} at {:?}, later attempts {:?}, ghosts {:?}",
                t.base, t.high, t.later, t.ghosts
            )
        })
    }
}
