//! OpenSearch 3.10.1 span query AST: `span_term`, `span_near`, `span_or`, `span_not`,
//! `span_first`, `span_multi`, `span_containing`, `span_within`, and `span_field_masking`.
//!
//! Span trees are recursive [`SpanQuery`] values wrapped by [`crate::dsl::Query::Span`]. Every
//! node carries its own `boost`; only the **root** boost participates in scoring (Lucene parity:
//! nested `SpanBoostQuery` instances only influence span enumeration, never the single
//! `SpanWeight` built at the root).

use quorix_common::{QuorixError, QuorixResult};

use super::ast::Query;

#[inline]
fn bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Recursive span query node.
#[derive(Debug, Clone, PartialEq)]
pub enum SpanQuery {
    /// `span_term`: a single raw (un-analyzed) term.
    Term(SpanTermQuery),
    /// `span_near`: ordered / unordered proximity of clauses.
    Near(SpanNearQuery),
    /// `span_or`: union of clause spans.
    Or(SpanOrQuery),
    /// `span_not`: `include` spans that do not overlap `exclude` spans.
    Not(SpanNotQuery),
    /// `span_first`: spans ending at or before `end`.
    First(SpanFirstQuery),
    /// `span_multi`: `prefix` / `wildcard` / `regexp` / `fuzzy` expanded to a span disjunction.
    Multi(SpanMultiQuery),
    /// `span_containing`: `big` spans containing at least one `little` span.
    Containing(SpanContainingQuery),
    /// `span_within`: `little` spans enclosed by at least one `big` span.
    Within(SpanWithinQuery),
    /// `span_field_masking`: evaluates `query` on its real field but reports `field`.
    FieldMasking(SpanFieldMaskingQuery),
}

/// `span_term` leaf.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanTermQuery {
    /// Field name.
    pub field: String,
    /// Raw term text (not analyzed).
    pub value: String,
    /// Boost (default `1.0`).
    pub boost: f32,
}

/// `span_near` node.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanNearQuery {
    /// Child clauses (non-empty, all on the same logical field).
    pub clauses: Vec<SpanQuery>,
    /// Maximum total gap between clauses.
    pub slop: u32,
    /// Whether clauses must appear in listed order (default `true`).
    pub in_order: bool,
    /// Boost (default `1.0`).
    pub boost: f32,
}

/// `span_or` node.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanOrQuery {
    /// Child clauses (non-empty, all on the same logical field).
    pub clauses: Vec<SpanQuery>,
    /// Boost (default `1.0`).
    pub boost: f32,
}

/// `span_not` node.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanNotQuery {
    /// Spans to keep.
    pub include: Box<SpanQuery>,
    /// Spans whose (padded) range disqualifies overlapping `include` spans.
    pub exclude: Box<SpanQuery>,
    /// Tokens before each `exclude` span that also disqualify (default `0`).
    pub pre: u32,
    /// Tokens after each `exclude` span that also disqualify (default `0`).
    pub post: u32,
    /// Boost (default `1.0`).
    pub boost: f32,
}

/// `span_first` node.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanFirstQuery {
    /// Wrapped span query (`match`).
    pub inner: Box<SpanQuery>,
    /// Maximum (exclusive) end position bound: spans must satisfy `end <= self.end`.
    pub end: u32,
    /// Boost (default `1.0`).
    pub boost: f32,
}

/// `span_multi` node.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanMultiQuery {
    /// One of [`Query::Prefix`], [`Query::Wildcard`], [`Query::Regexp`], [`Query::Fuzzy`].
    pub inner: Box<Query>,
    /// Boost (default `1.0`).
    pub boost: f32,
}

/// `span_containing` node.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanContainingQuery {
    /// Spans that must be contained.
    pub little: Box<SpanQuery>,
    /// Spans that are emitted when they contain a `little` span.
    pub big: Box<SpanQuery>,
    /// Boost (default `1.0`).
    pub boost: f32,
}

/// `span_within` node.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanWithinQuery {
    /// Spans that are emitted when enclosed by a `big` span.
    pub little: Box<SpanQuery>,
    /// Enclosing spans.
    pub big: Box<SpanQuery>,
    /// Boost (default `1.0`).
    pub boost: f32,
}

/// `span_field_masking` node.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanFieldMaskingQuery {
    /// Wrapped span query evaluated on its own real field(s).
    pub inner: Box<SpanQuery>,
    /// Logical field reported to enclosing span combinators.
    pub field: String,
    /// Boost (default `1.0`).
    pub boost: f32,
}

/// Returns the field targeted by a `span_multi` inner multi-term query.
fn multi_field(q: &Query) -> Option<&str> {
    match q {
        Query::Prefix(p) => Some(&p.field),
        Query::Wildcard(p) => Some(&p.field),
        Query::Regexp(p) => Some(&p.field),
        Query::Fuzzy(p) => Some(&p.field),
        _ => None,
    }
}

fn multi_field_mut(q: &mut Query) -> Option<&mut String> {
    match q {
        Query::Prefix(p) => Some(&mut p.field),
        Query::Wildcard(p) => Some(&mut p.field),
        Query::Regexp(p) => Some(&mut p.field),
        Query::Fuzzy(p) => Some(&mut p.field),
        _ => None,
    }
}

fn same_field_err(what: &str, a: &str, b: &str) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!(
            "[{what}] Clauses must have same field. Found [{a}] and [{b}]; wrap in [span_field_masking] to combine different fields"
        ),
    }
}

impl SpanQuery {
    /// Logical field of this node (masked field for `span_field_masking`).
    #[must_use]
    pub fn field(&self) -> &str {
        match self {
            Self::Term(q) => &q.field,
            Self::Near(q) => q.clauses.first().map_or("", Self::field),
            Self::Or(q) => q.clauses.first().map_or("", Self::field),
            Self::Not(q) => q.include.field(),
            Self::First(q) => q.inner.field(),
            Self::Multi(q) => multi_field(&q.inner).unwrap_or(""),
            Self::Containing(q) => q.big.field(),
            Self::Within(q) => q.little.field(),
            Self::FieldMasking(q) => &q.field,
        }
    }

    /// Node boost.
    #[must_use]
    pub const fn boost(&self) -> f32 {
        match self {
            Self::Term(q) => q.boost,
            Self::Near(q) => q.boost,
            Self::Or(q) => q.boost,
            Self::Not(q) => q.boost,
            Self::First(q) => q.boost,
            Self::Multi(q) => q.boost,
            Self::Containing(q) => q.boost,
            Self::Within(q) => q.boost,
            Self::FieldMasking(q) => q.boost,
        }
    }

    /// Multiplies this node's boost by `factor`.
    pub fn multiply_boost(&mut self, factor: f32) {
        match self {
            Self::Term(q) => q.boost *= factor,
            Self::Near(q) => q.boost *= factor,
            Self::Or(q) => q.boost *= factor,
            Self::Not(q) => q.boost *= factor,
            Self::First(q) => q.boost *= factor,
            Self::Multi(q) => q.boost *= factor,
            Self::Containing(q) => q.boost *= factor,
            Self::Within(q) => q.boost *= factor,
            Self::FieldMasking(q) => q.boost *= factor,
        }
    }

    /// Short DSL name (`span_term`, `span_near`, ...).
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Term(_) => "span_term",
            Self::Near(_) => "span_near",
            Self::Or(_) => "span_or",
            Self::Not(_) => "span_not",
            Self::First(_) => "span_first",
            Self::Multi(_) => "span_multi",
            Self::Containing(_) => "span_containing",
            Self::Within(_) => "span_within",
            Self::FieldMasking(_) => "span_field_masking",
        }
    }

    /// Validates structural invariants: `span_multi` inner kind and logical-field consistency
    /// for `span_near`, `span_or`, `span_not`, `span_containing`, `span_within`.
    ///
    /// # Errors
    /// Returns [`QuorixError::IllegalArgument`] on any violation.
    pub fn validate(&self) -> QuorixResult<()> {
        match self {
            Self::Term(_) => Ok(()),
            Self::Near(q) => {
                if q.clauses.is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: "[span_near] must include at least one clause".to_owned(),
                    });
                }
                validate_same_field("span_near", &q.clauses)
            }
            Self::Or(q) => {
                if q.clauses.is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: "[span_or] must include at least one clause".to_owned(),
                    });
                }
                validate_same_field("span_or", &q.clauses)
            }
            Self::Not(q) => {
                q.include.validate()?;
                q.exclude.validate()?;
                if q.include.field() != q.exclude.field() {
                    return Err(same_field_err(
                        "span_not",
                        q.include.field(),
                        q.exclude.field(),
                    ));
                }
                Ok(())
            }
            Self::First(q) => q.inner.validate(),
            Self::Multi(q) => {
                if multi_field(&q.inner).is_none() {
                    return Err(QuorixError::IllegalArgument {
                        reason: "[span_multi] [match] must be a [prefix], [wildcard], [regexp], or [fuzzy] query"
                            .to_owned(),
                    });
                }
                Ok(())
            }
            Self::Containing(q) => {
                q.little.validate()?;
                q.big.validate()?;
                if q.little.field() != q.big.field() {
                    return Err(same_field_err(
                        "span_containing",
                        q.little.field(),
                        q.big.field(),
                    ));
                }
                Ok(())
            }
            Self::Within(q) => {
                q.little.validate()?;
                q.big.validate()?;
                if q.little.field() != q.big.field() {
                    return Err(same_field_err(
                        "span_within",
                        q.little.field(),
                        q.big.field(),
                    ));
                }
                Ok(())
            }
            Self::FieldMasking(q) => q.inner.validate(),
        }
    }

    /// Rewrites every field name (real leaf fields **and** masked logical fields) through `f`,
    /// then re-validates logical-field consistency. Used for alias resolution.
    ///
    /// # Errors
    /// Propagates `f` errors and [`Self::validate`] failures.
    pub fn try_map_fields(&self, f: &impl Fn(&str) -> QuorixResult<String>) -> QuorixResult<Self> {
        let mut out = self.clone();
        out.map_fields_in_place(f)?;
        out.validate()?;
        Ok(out)
    }

    fn map_fields_in_place(
        &mut self,
        f: &impl Fn(&str) -> QuorixResult<String>,
    ) -> QuorixResult<()> {
        match self {
            Self::Term(q) => q.field = f(&q.field)?,
            Self::Near(q) => {
                for c in &mut q.clauses {
                    c.map_fields_in_place(f)?;
                }
            }
            Self::Or(q) => {
                for c in &mut q.clauses {
                    c.map_fields_in_place(f)?;
                }
            }
            Self::Not(q) => {
                q.include.map_fields_in_place(f)?;
                q.exclude.map_fields_in_place(f)?;
            }
            Self::First(q) => q.inner.map_fields_in_place(f)?,
            Self::Multi(q) => {
                if let Some(field) = multi_field_mut(&mut q.inner) {
                    *field = f(field)?;
                }
            }
            Self::Containing(q) => {
                q.little.map_fields_in_place(f)?;
                q.big.map_fields_in_place(f)?;
            }
            Self::Within(q) => {
                q.little.map_fields_in_place(f)?;
                q.big.map_fields_in_place(f)?;
            }
            Self::FieldMasking(q) => {
                q.inner.map_fields_in_place(f)?;
                q.field = f(&q.field)?;
            }
        }
        Ok(())
    }

    /// Structural canonical equality (`-0.0 == +0.0`).
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        fn all(a: &[SpanQuery], b: &[SpanQuery]) -> bool {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.canonical_eq(y))
        }
        match (self, other) {
            (Self::Term(a), Self::Term(b)) => {
                a.field == b.field && a.value == b.value && bits(a.boost) == bits(b.boost)
            }
            (Self::Near(a), Self::Near(b)) => {
                a.slop == b.slop
                    && a.in_order == b.in_order
                    && bits(a.boost) == bits(b.boost)
                    && all(&a.clauses, &b.clauses)
            }
            (Self::Or(a), Self::Or(b)) => {
                bits(a.boost) == bits(b.boost) && all(&a.clauses, &b.clauses)
            }
            (Self::Not(a), Self::Not(b)) => {
                a.pre == b.pre
                    && a.post == b.post
                    && bits(a.boost) == bits(b.boost)
                    && a.include.canonical_eq(&b.include)
                    && a.exclude.canonical_eq(&b.exclude)
            }
            (Self::First(a), Self::First(b)) => {
                a.end == b.end && bits(a.boost) == bits(b.boost) && a.inner.canonical_eq(&b.inner)
            }
            (Self::Multi(a), Self::Multi(b)) => {
                bits(a.boost) == bits(b.boost) && a.inner.canonical_eq(&b.inner)
            }
            (Self::Containing(a), Self::Containing(b)) => {
                bits(a.boost) == bits(b.boost)
                    && a.little.canonical_eq(&b.little)
                    && a.big.canonical_eq(&b.big)
            }
            (Self::Within(a), Self::Within(b)) => {
                bits(a.boost) == bits(b.boost)
                    && a.little.canonical_eq(&b.little)
                    && a.big.canonical_eq(&b.big)
            }
            (Self::FieldMasking(a), Self::FieldMasking(b)) => {
                a.field == b.field
                    && bits(a.boost) == bits(b.boost)
                    && a.inner.canonical_eq(&b.inner)
            }
            _ => false,
        }
    }

    /// Visits every leaf whose terms make up the weight of the query: all but those that only
    /// exclude matches.
    pub fn for_each_weight_leaf<'a>(&'a self, f: &mut impl FnMut(&'a SpanQuery)) {
        match self {
            Self::Term(_) | Self::Multi(_) => f(self),
            Self::Near(q) => q.clauses.iter().for_each(|c| c.for_each_weight_leaf(f)),
            Self::Or(q) => q.clauses.iter().for_each(|c| c.for_each_weight_leaf(f)),
            Self::Not(q) => q.include.for_each_weight_leaf(f),
            Self::First(q) => q.inner.for_each_weight_leaf(f),
            Self::FieldMasking(q) => q.inner.for_each_weight_leaf(f),
            Self::Containing(q) => {
                q.little.for_each_weight_leaf(f);
                q.big.for_each_weight_leaf(f);
            }
            Self::Within(q) => {
                q.little.for_each_weight_leaf(f);
                q.big.for_each_weight_leaf(f);
            }
        }
    }

    /// Visits every leaf (`span_term` / `span_multi`) node.
    pub fn for_each_leaf<'a>(&'a self, f: &mut impl FnMut(&'a SpanQuery)) {
        match self {
            Self::Term(_) | Self::Multi(_) => f(self),
            Self::Near(q) => q.clauses.iter().for_each(|c| c.for_each_leaf(f)),
            Self::Or(q) => q.clauses.iter().for_each(|c| c.for_each_leaf(f)),
            Self::Not(q) => {
                q.include.for_each_leaf(f);
                q.exclude.for_each_leaf(f);
            }
            Self::First(q) => q.inner.for_each_leaf(f),
            Self::Containing(q) => {
                q.little.for_each_leaf(f);
                q.big.for_each_leaf(f);
            }
            Self::Within(q) => {
                q.little.for_each_leaf(f);
                q.big.for_each_leaf(f);
            }
            Self::FieldMasking(q) => q.inner.for_each_leaf(f),
        }
    }
}

fn validate_same_field(what: &str, clauses: &[SpanQuery]) -> QuorixResult<()> {
    let first = clauses[0].field();
    for c in clauses {
        c.validate()?;
        if c.field() != first {
            return Err(same_field_err(what, first, c.field()));
        }
    }
    Ok(())
}
