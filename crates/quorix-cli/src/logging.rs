//! Zero-dependency structured logger writing key=value lines to stderr.

use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

/// Log severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    /// Informational lifecycle message.
    Info,
    /// Non-fatal warning (e.g., ignored JVM-only OpenSearch settings).
    Warn,
    /// Fatal or operational error.
    Error,
}

impl LogLevel {
    #[must_use]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        }
    }
}

/// Lightweight structured logger bound to a single node name.
#[derive(Debug, Clone)]
pub struct NodeLogger {
    node_name: String,
}

impl NodeLogger {
    /// Creates a new logger tagging every line with `node_name`.
    #[must_use]
    pub fn new(node_name: impl Into<String>) -> Self {
        Self {
            node_name: node_name.into(),
        }
    }

    /// Emits a structured `INFO` log line to stderr.
    pub fn info(&self, component: &str, event: &str, fields: &[(&str, &str)]) {
        self.emit(LogLevel::Info, component, event, fields);
    }

    /// Emits a structured `WARN` log line to stderr.
    pub fn warn(&self, component: &str, event: &str, fields: &[(&str, &str)]) {
        self.emit(LogLevel::Warn, component, event, fields);
    }

    /// Emits a structured `ERROR` log line to stderr.
    pub fn error(&self, component: &str, event: &str, fields: &[(&str, &str)]) {
        self.emit(LogLevel::Error, component, event, fields);
    }

    fn emit(&self, level: LogLevel, component: &str, event: &str, fields: &[(&str, &str)]) {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        let mut line = format!(
            "ts_ms={ts_ms} level={} node={} component={component} event={event}",
            level.as_str(),
            self.node_name
        );
        for (k, v) in fields {
            line.push(' ');
            line.push_str(k);
            line.push('=');
            if v.contains([' ', '\t', '"', '\n', '\r']) {
                line.push('"');
                for ch in v.chars() {
                    match ch {
                        '"' => line.push_str("\\\""),
                        '\n' | '\r' => line.push(' '),
                        other => line.push(other),
                    }
                }
                line.push('"');
            } else {
                line.push_str(v);
            }
        }
        line.push('\n');
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}
