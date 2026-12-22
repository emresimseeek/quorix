//! Typed Quorix WIT capability bridge for `quorix:plugin/host@0.1.0`.
//!
//! Only the four explicit Quorix host capabilities are exposed to guest modules:
//! `log_event`, `read_field`, `emit_score`, and `transform_doc`. No WASI filesystem,
//! network socket, clock, or environment imports are ever linked.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use wasmtime::component::{ResourceTable, ResourceTableError};

use super::config::WasmHostConfig;
use super::error::WasmHostError;

/// Canonical WIT interface identifier used as the core Wasm import module name.
pub const QUORIX_WIT_HOST_INTERFACE: &str = "quorix:plugin/host@0.1.0";

/// Versioned WIT contract identifier.
pub const QUORIX_WIT_CONTRACT_VERSION: &str = "0.1.0";

/// Human-readable WIT contract snapshot for diagnostics and plugin authoring.
pub const QUORIX_WIT_CONTRACT: &str = r#"interface host@0.1.0 {
  log-event: func(level: s32, ptr: u32, len: u32) -> s32;
  read-field: func(key-ptr: u32, key-len: u32, out-ptr: u32, out-cap: u32) -> s32;
  emit-score: func(score: f64) -> s32;
  transform-doc: func(in-ptr: u32, in-len: u32, out-ptr: u32, out-cap: u32) -> s32;
}"#;

/// Host capability names exposed under [`QUORIX_WIT_HOST_INTERFACE`].
pub const WIT_HOST_LOG_EVENT: &str = "log_event";
/// Host capability name for reading a document field.
pub const WIT_HOST_READ_FIELD: &str = "read_field";
/// Host capability name for emitting a score.
pub const WIT_HOST_EMIT_SCORE: &str = "emit_score";
/// Host capability name for transforming a document payload.
pub const WIT_HOST_TRANSFORM_DOC: &str = "transform_doc";

/// Core value type used in the typed WIT host bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WitValueType {
    /// 32-bit signed integer / pointer / length.
    I32,
    /// 64-bit IEEE-754 float used for scores.
    F64,
}

/// Static signature descriptor for a Quorix WIT host capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WitHostFunction {
    /// Exported import name.
    pub name: &'static str,
    /// Parameter types in order.
    pub params: &'static [WitValueType],
    /// Result types in order.
    pub results: &'static [WitValueType],
}

/// Complete typed table of host capabilities linked into guest modules.
pub const QUORIX_WIT_HOST_FUNCTIONS: &[WitHostFunction] = &[
    WitHostFunction {
        name: WIT_HOST_LOG_EVENT,
        params: &[WitValueType::I32, WitValueType::I32, WitValueType::I32],
        results: &[WitValueType::I32],
    },
    WitHostFunction {
        name: WIT_HOST_READ_FIELD,
        params: &[
            WitValueType::I32,
            WitValueType::I32,
            WitValueType::I32,
            WitValueType::I32,
        ],
        results: &[WitValueType::I32],
    },
    WitHostFunction {
        name: WIT_HOST_EMIT_SCORE,
        params: &[WitValueType::F64],
        results: &[WitValueType::I32],
    },
    WitHostFunction {
        name: WIT_HOST_TRANSFORM_DOC,
        params: &[
            WitValueType::I32,
            WitValueType::I32,
            WitValueType::I32,
            WitValueType::I32,
        ],
        results: &[WitValueType::I32],
    },
];

/// A bounded log event emitted by a guest module through `log_event`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmHostLogEntry {
    /// Caller-provided severity level.
    pub level: i32,
    /// Guest-provided UTF-8 (lossy) message.
    pub message: String,
}

/// Bounded host-heap limits enforced for the WIT capability bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WitLimits {
    /// Maximum bytes accepted in a WIT list.
    pub max_list_bytes: usize,
    /// Maximum elements accepted in a WIT list.
    pub max_list_elements: usize,
    /// Maximum live resource handles in the bounded `ResourceTable`.
    pub max_resource_handles: usize,
}

impl WitLimits {
    /// Derives WIT limits from a validated host configuration.
    #[must_use]
    pub const fn from_config(config: &WasmHostConfig) -> Self {
        Self {
            max_list_bytes: config.wit_max_list_bytes,
            max_list_elements: config.wit_max_list_elements,
            max_resource_handles: config.max_resource_handles,
        }
    }
}

/// Per-execution WIT host state with strict byte, element, and resource-handle caps.
pub struct WitHostContext {
    limits: WitLimits,
    doc: Vec<u8>,
    fields: BTreeMap<String, Vec<u8>>,
    logs: Vec<WasmHostLogEntry>,
    emitted_scores: Vec<f64>,
    transformed_docs: Vec<Vec<u8>>,
    resources: ResourceTable,
}

impl WitHostContext {
    /// Creates a new bounded host context for `doc` and `fields`.
    pub fn new(
        config: &WasmHostConfig,
        doc: Vec<u8>,
        fields: BTreeMap<String, Vec<u8>>,
    ) -> Result<Self, WasmHostError> {
        let limits = WitLimits::from_config(config);
        let mut resources = ResourceTable::new();
        resources.set_max_capacity(limits.max_resource_handles);
        let mut context = Self {
            limits,
            doc: Vec::new(),
            fields: BTreeMap::new(),
            logs: Vec::new(),
            emitted_scores: Vec::new(),
            transformed_docs: Vec::new(),
            resources,
        };
        context.check_list(doc.len())?;
        for (key, value) in fields {
            context.check_list(key.len())?;
            context.check_list(value.len())?;
            context.fields.insert(key, value);
        }
        Ok(Self { doc, ..context })
    }

    fn check_list(&self, len: usize) -> Result<(), WasmHostError> {
        if len > self.limits.max_list_bytes {
            return Err(WasmHostError::WitListLimitExceeded {
                limit_name: "wit_max_list_bytes",
                limit: self.limits.max_list_bytes,
                actual: len,
            });
        }
        if len > self.limits.max_list_elements {
            return Err(WasmHostError::WitListLimitExceeded {
                limit_name: "wit_max_list_elements",
                limit: self.limits.max_list_elements,
                actual: len,
            });
        }
        Ok(())
    }

    fn check_output_list_len(&self, len: usize) -> Result<(), WasmHostError> {
        if len >= self.limits.max_list_elements {
            return Err(WasmHostError::WitListLimitExceeded {
                limit_name: "wit_max_list_elements",
                limit: self.limits.max_list_elements,
                actual: len.saturating_add(1),
            });
        }
        Ok(())
    }

    /// Host capability `log_event`.
    pub fn log_event(&mut self, level: i32, message: &[u8]) -> Result<(), WasmHostError> {
        self.check_list(message.len())?;
        self.check_output_list_len(self.logs.len())?;
        self.logs.push(WasmHostLogEntry {
            level,
            message: String::from_utf8_lossy(message).into_owned(),
        });
        Ok(())
    }

    /// Host capability `read_field`. Returns `None` when the field is absent.
    pub fn read_field(&self, key: &[u8], out: &mut [u8]) -> Result<Option<usize>, WasmHostError> {
        self.check_list(key.len())?;
        if out.len() > self.limits.max_list_bytes {
            return Err(WasmHostError::WitListLimitExceeded {
                limit_name: "wit_max_list_bytes",
                limit: self.limits.max_list_bytes,
                actual: out.len(),
            });
        }
        let key = std::str::from_utf8(key)
            .map_err(|_| WasmHostError::InvalidRequest("field key must be UTF-8".to_owned()))?;
        let Some(value) = self.fields.get(key) else {
            return Ok(None);
        };
        let copied = value.len().min(out.len());
        out[..copied].copy_from_slice(&value[..copied]);
        Ok(Some(copied))
    }

    /// Returns a cloned field value for guest memory transfer.
    pub fn field_value(&self, key: &[u8]) -> Result<Option<Vec<u8>>, WasmHostError> {
        self.check_list(key.len())?;
        let key = std::str::from_utf8(key)
            .map_err(|_| WasmHostError::InvalidRequest("field key must be UTF-8".to_owned()))?;
        Ok(self.fields.get(key).cloned())
    }

    /// Host capability `emit_score`.
    pub fn emit_score(&mut self, score: f64) -> Result<(), WasmHostError> {
        if !score.is_finite() {
            return Err(WasmHostError::InvalidRequest(
                "emitted score must be finite".to_owned(),
            ));
        }
        self.check_output_list_len(self.emitted_scores.len())?;
        self.emitted_scores.push(score);
        Ok(())
    }

    /// Host capability `transform_doc`: ASCII-uppercases the input bytes and stores the
    /// result behind a bounded `ResourceTable` handle.
    pub fn transform_doc(&mut self, input: &[u8]) -> Result<Vec<u8>, WasmHostError> {
        self.check_list(input.len())?;
        if self.resources.len() >= self.limits.max_resource_handles {
            return Err(WasmHostError::ResourceHandleLimitExceeded {
                limit: self.limits.max_resource_handles,
            });
        }
        self.check_output_list_len(self.transformed_docs.len())?;
        let transformed: Vec<u8> = input.iter().map(u8::to_ascii_uppercase).collect();
        if let Err(err) = self.resources.push(transformed.clone()) {
            return Err(match err {
                ResourceTableError::Full => WasmHostError::ResourceHandleLimitExceeded {
                    limit: self.limits.max_resource_handles,
                },
                other => WasmHostError::InvalidRequest(format!("resource table error: {other}")),
            });
        }
        self.transformed_docs.push(transformed.clone());
        Ok(transformed)
    }

    /// Returns the current number of live resource handles.
    #[must_use]
    pub fn resource_handles_used(&self) -> usize {
        self.resources.len()
    }

    /// Returns the configured WIT limits.
    #[must_use]
    pub const fn limits(&self) -> WitLimits {
        self.limits
    }

    /// Returns the original document payload length.
    #[must_use]
    pub fn doc_len(&self) -> usize {
        self.doc.len()
    }

    /// Returns logged events accumulated by the guest.
    #[must_use]
    pub fn logs(&self) -> &[WasmHostLogEntry] {
        &self.logs
    }

    /// Returns scores emitted by the guest.
    #[must_use]
    pub fn emitted_scores(&self) -> &[f64] {
        &self.emitted_scores
    }

    /// Returns transformed documents produced through `transform_doc`.
    #[must_use]
    pub fn transformed_docs(&self) -> &[Vec<u8>] {
        &self.transformed_docs
    }
}
