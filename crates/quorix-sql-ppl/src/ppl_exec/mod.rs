//! Custom DataFusion `ExecutionPlan` operators and executor for OpenSearch 3.10.1 PPL.

pub mod functions;
pub mod grok;
pub mod ops;
pub mod planner;
pub mod stateful;

pub use grok::{CompiledGrok, CompiledParse, CompiledRex, builtin_patterns, expand_grok_pattern};
pub use ops::{
    EvalExec, FillNullExec, MvExpandExec, ParseGrokRexExec, ParseGrokRexKind, SpathExec,
    TopRareExec, TopRareMode,
};
pub use planner::{PplExecutor, collect_ppl_doc_value_fields, extract_quorix_error};
pub use stateful::{DedupExec, EventStatsExec, JoinAppendExec, LookupExec, StreamStatsExec};
