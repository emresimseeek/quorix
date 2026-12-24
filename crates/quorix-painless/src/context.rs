//! OpenSearch 3.10.1 Painless script contexts and their bound globals.

use std::fmt;

/// The eight OpenSearch 3.10.1 Painless script contexts supported by the compiler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScriptContext {
    /// `script_score` (numeric return value, `_score` bound).
    Score,
    /// `script` query filter (boolean return value).
    Filter,
    /// `script_fields` (arbitrary return value).
    Field,
    /// OpenSearch 3.10.1 derived fields (`emit(...)`, void return).
    Derived,
    /// Update scripts (`ctx._source`, `ctx.op`).
    Update,
    /// Ingest pipelines (`ctx._source`, ingest metadata).
    Ingest,
    /// `scripted_metric`, `bucket_script`, `bucket_selector` (`state`).
    Aggs,
    /// `POST /_scripts/painless/_execute` test scripts.
    PainlessTest,
}

impl ScriptContext {
    /// All supported contexts in canonical order.
    pub const ALL: [Self; 8] = [
        Self::Score,
        Self::Filter,
        Self::Field,
        Self::Derived,
        Self::Update,
        Self::Ingest,
        Self::Aggs,
        Self::PainlessTest,
    ];

    /// Whether `params` is an unmodifiable map in this context, as in OpenSearch: the filter,
    /// update, ingest and test contexts get the script's own map, the others a private copy.
    #[must_use]
    pub const fn params_unmodifiable(self) -> bool {
        matches!(
            self,
            Self::Filter | Self::Update | Self::Ingest | Self::PainlessTest
        )
    }

    /// Canonical lowercase context name used by OpenSearch APIs and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Score => "score",
            Self::Filter => "filter",
            Self::Field => "field",
            Self::Derived => "derived",
            Self::Update => "update",
            Self::Ingest => "ingest",
            Self::Aggs => "aggs",
            Self::PainlessTest => "painless_test",
        }
    }

    /// Parses a context name (accepts `painless-test` and `painlessTest` aliases).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let normalized = name.trim().to_ascii_lowercase().replace('-', "_");
        Some(match normalized.as_str() {
            "score" | "script_score" => Self::Score,
            "filter" | "script_query" => Self::Filter,
            "field" | "script_fields" => Self::Field,
            "derived" | "derived_field" | "derived_fields" => Self::Derived,
            "update" => Self::Update,
            "ingest" => Self::Ingest,
            "aggs" | "agg" | "aggregation" => Self::Aggs,
            "painless_test" | "painlesstest" | "execute" => Self::PainlessTest,
            _ => return None,
        })
    }

    /// Return-type constraint enforced on script results for this context.
    #[must_use]
    pub const fn return_constraint(self) -> ReturnConstraint {
        match self {
            Self::Score => ReturnConstraint::Numeric,
            Self::Filter => ReturnConstraint::Boolean,
            Self::Field | Self::Aggs | Self::PainlessTest => ReturnConstraint::Any,
            Self::Derived | Self::Update | Self::Ingest => ReturnConstraint::Void,
        }
    }

    /// Returns `true` when `name` is a known global in this context.
    #[must_use]
    pub fn allows_global(self, name: &str) -> bool {
        Self::global_contexts(name).is_some_and(|contexts| contexts.contains(&self))
    }

    /// All contexts in which a known global is bound. Returns `None` for names
    /// that are not Painless globals at all.
    #[must_use]
    pub fn global_contexts(name: &str) -> Option<&'static [Self]> {
        Some(match name {
            "params" => &[
                Self::Score,
                Self::Filter,
                Self::Field,
                Self::Derived,
                Self::Update,
                Self::Ingest,
                Self::Aggs,
                Self::PainlessTest,
            ],
            "doc" => &[
                Self::Score,
                Self::Filter,
                Self::Field,
                Self::Derived,
                Self::Aggs,
            ],
            "_score" => &[Self::Score, Self::Aggs],
            "ctx" => &[Self::Update, Self::Ingest],
            "state" => &[Self::Aggs],
            "emit" => &[Self::Derived],
            _ => return None,
        })
    }

    /// Returns the list of globals bound in this context.
    #[must_use]
    pub fn allowed_globals(self) -> Vec<&'static str> {
        ["params", "doc", "_score", "ctx", "state", "emit"]
            .into_iter()
            .filter(|name| self.allows_global(name))
            .collect()
    }
}

impl fmt::Display for ScriptContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ScriptContext {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_name(s).ok_or_else(|| format!("unknown Painless script context '{s}'"))
    }
}

/// Return-type constraint imposed by a [`ScriptContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReturnConstraint {
    /// Score scripts must return a numeric (or dynamically typed `def`) value.
    Numeric,
    /// Filter scripts must return a boolean (or dynamically typed `def`) value.
    Boolean,
    /// Void contexts (`derived`, `update`, `ingest`) must not return a value.
    Void,
    /// Any value is accepted (`field`, `aggs`, `painless_test`).
    Any,
}

impl ReturnConstraint {
    /// Human-readable description used in diagnostics.
    #[must_use]
    pub const fn describe(self) -> &'static str {
        match self {
            Self::Numeric => "a numeric value",
            Self::Boolean => "a boolean value",
            Self::Void => "no return value (void)",
            Self::Any => "any value",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_names_round_trip() {
        for context in ScriptContext::ALL {
            assert_eq!(ScriptContext::from_name(context.as_str()), Some(context));
        }
        assert_eq!(
            ScriptContext::from_name("painless-test"),
            Some(ScriptContext::PainlessTest)
        );
        assert_eq!(ScriptContext::from_name("unknown"), None);
    }

    #[test]
    fn context_globals_are_restricted() {
        assert!(ScriptContext::Derived.allows_global("emit"));
        assert!(!ScriptContext::Score.allows_global("emit"));
        assert!(ScriptContext::Score.allows_global("_score"));
        assert!(!ScriptContext::Filter.allows_global("_score"));
        assert!(ScriptContext::Update.allows_global("ctx"));
        assert!(ScriptContext::Ingest.allows_global("ctx"));
        assert!(!ScriptContext::Filter.allows_global("ctx"));
        assert!(ScriptContext::Aggs.allows_global("state"));
        assert!(!ScriptContext::Score.allows_global("state"));
        for context in ScriptContext::ALL {
            assert!(context.allows_global("params"));
        }
    }
}
