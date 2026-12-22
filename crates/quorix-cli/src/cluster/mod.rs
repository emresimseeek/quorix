//! A node that works with others: identity, discovery, membership, the cluster store, and the
//! forwarding of requests.

pub mod boot;
pub mod calls;
pub mod core;
pub mod discovery;
pub mod engine_port;
pub mod forward;
pub mod identity;
pub mod leader;
pub mod loopback;
pub mod membership;
pub mod peers;
pub mod promotion;
pub mod recovery;
pub mod repl_calls;
pub mod repl_rpc;
pub mod repl_wire;
pub mod replica;
pub mod replicator;
pub mod runtime;
pub mod server;
pub mod service;
pub mod settings;
pub mod state_loop;
pub mod store;
pub mod takeover;
pub mod tracker;
pub mod wire;
