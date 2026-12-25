//! The `sltr` query of learning to rank: the features are queries, and a model turns their
//! scores into the score of the document. The stored model and features live outside this crate,
//! so whoever runs a request installs a [`SltrResolver`] while it is parsed.

use std::cell::RefCell;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult};

use crate::dsl::Query;

/// Turns the values of the features of a document, in the order of the features, into its score.
/// Unmatched features are passed as `f32::NAN`.
pub trait Ranker: Send + Sync + std::fmt::Debug {
    /// The score of the model.
    fn score(&self, features: &[f32]) -> f32;
}

/// Evaluates a derived feature (`derived_expression`) from the values of the earlier features
/// of the same document. Unmatched features are `f32::NAN`.
pub trait DerivedExpr: Send + Sync + std::fmt::Debug {
    /// Value of the expression for the document.
    fn eval(&self, features: &[f32]) -> f32;
}

/// One feature of a resolved `sltr` query.
#[derive(Debug, Clone)]
pub struct SltrFeature {
    /// Name in the feature set.
    pub name: String,
    /// The query whose score is the value; `None` when inactive or derived.
    pub query: Option<Query>,
    /// Expression over earlier features (`derived_expression`); `None` when inactive or a query.
    pub derived: Option<Arc<dyn DerivedExpr>>,
    /// Whether this feature came from `script_feature`, which OpenSearch's `LtrScript` evaluates
    /// without applying the enclosing `sltr` boost.
    pub is_script: bool,
}

/// A feature set and the model that ranks by it.
#[derive(Debug, Clone)]
pub struct SltrModel {
    /// The features in the order of the set.
    pub features: Vec<SltrFeature>,
    /// The model.
    pub ranker: Arc<dyn Ranker>,
}

impl SltrModel {
    /// Rewrites every active feature query with `f`.
    ///
    /// # Errors
    ///
    /// Returns the first error reported by `f`.
    pub fn try_map_queries(
        &self,
        mut f: impl FnMut(&Query) -> QuorixResult<Query>,
    ) -> QuorixResult<Self> {
        let mut features = Vec::with_capacity(self.features.len());
        for feat in &self.features {
            let query = match &feat.query {
                Some(q) => Some(f(q)?),
                None => None,
            };
            features.push(SltrFeature {
                name: feat.name.clone(),
                query,
                derived: feat.derived.clone(),
                is_script: feat.is_script,
            });
        }
        Ok(Self {
            features,
            ranker: Arc::clone(&self.ranker),
        })
    }

    /// Rewrites every active feature query in place.
    ///
    /// # Errors
    ///
    /// Returns the first error reported by `f`.
    pub fn visit_queries_mut(
        &mut self,
        mut f: impl FnMut(&mut Query) -> QuorixResult<()>,
    ) -> QuorixResult<()> {
        for feat in &mut self.features {
            if let Some(q) = feat.query.as_mut() {
                f(q)?;
            }
        }
        Ok(())
    }

    /// Visits every active feature query by reference.
    ///
    /// # Errors
    ///
    /// Returns the first error reported by `f`.
    pub fn visit_queries(&self, mut f: impl FnMut(&Query) -> QuorixResult<()>) -> QuorixResult<()> {
        for feat in &self.features {
            if let Some(q) = feat.query.as_ref() {
                f(q)?;
            }
        }
        Ok(())
    }
}

/// What an `sltr` query names, as the request wrote it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SltrRequest {
    /// `model`.
    pub model: Option<String>,
    /// `featureset`.
    pub featureset: Option<String>,
    /// `store`.
    pub store: Option<String>,
    /// `params` as JSON.
    pub params: Option<String>,
    /// `active_features`.
    pub active_features: Vec<String>,
    /// `cache`.
    pub cache: Option<bool>,
}

/// The `sltr` query. It matches every document.
#[derive(Debug, Clone)]
pub struct SltrQuery {
    /// What was asked for.
    pub request: SltrRequest,
    /// The stored model and features.
    pub model: Arc<SltrModel>,
    /// Multiplies the score of the model.
    pub boost: f32,
    /// `_name`.
    pub name: Option<String>,
}

impl SltrQuery {
    /// Returns a clone with every active feature query mapped through `f`.
    ///
    /// # Errors
    ///
    /// Returns the first error reported by `f`.
    pub fn try_map_queries(
        &self,
        f: impl FnMut(&Query) -> QuorixResult<Query>,
    ) -> QuorixResult<Self> {
        Ok(Self {
            request: self.request.clone(),
            model: Arc::new(self.model.try_map_queries(f)?),
            boost: self.boost,
            name: self.name.clone(),
        })
    }

    /// Returns a clone with every active feature query mapped through an infallible closure.
    #[must_use]
    pub fn map_queries(&self, mut f: impl FnMut(&Query) -> Query) -> Self {
        let model = self
            .model
            .try_map_queries(|q| Ok(f(q)))
            .expect("infallible map");
        Self {
            request: self.request.clone(),
            model: Arc::new(model),
            boost: self.boost,
            name: self.name.clone(),
        }
    }

    /// Visits every active feature query mutably.
    ///
    /// # Errors
    ///
    /// Returns the first error reported by `f`.
    pub fn visit_queries_mut(
        &mut self,
        f: impl FnMut(&mut Query) -> QuorixResult<()>,
    ) -> QuorixResult<()> {
        Arc::make_mut(&mut self.model).visit_queries_mut(f)
    }
}

impl PartialEq for SltrQuery {
    fn eq(&self, other: &Self) -> bool {
        self.request == other.request
            && self.boost.to_bits() == other.boost.to_bits()
            && Arc::ptr_eq(&self.model, &other.model)
    }
}

/// Reads stored models and feature sets.
pub trait SltrResolver: Send + Sync {
    /// The model or feature set that `request` names.
    ///
    /// # Errors
    ///
    /// It is not stored, or a feature of it cannot be read.
    fn resolve(&self, request: &SltrRequest) -> QuorixResult<SltrModel>;
}

#[derive(Default)]
struct Scope {
    resolver: Option<Arc<dyn SltrResolver>>,
    seen: Vec<SltrQuery>,
}

thread_local! {
    static SCOPE: RefCell<Scope> = RefCell::default();
}

/// Puts the scope back when it is dropped, so a search inside a search keeps its own.
struct Restore(Option<Scope>);

impl Drop for Restore {
    fn drop(&mut self) {
        let outer = self.0.take().unwrap_or_default();
        SCOPE.with(|scope| *scope.borrow_mut() = outer);
    }
}

/// Runs `run` with `resolver` answering the `sltr` queries that are parsed on this thread.
pub fn scoped<T>(resolver: Option<Arc<dyn SltrResolver>>, run: impl FnOnce() -> T) -> T {
    let outer = SCOPE.with(|scope| {
        std::mem::replace(
            &mut *scope.borrow_mut(),
            Scope {
                resolver,
                seen: Vec::new(),
            },
        )
    });
    let _restore = Restore(Some(outer));
    run()
}

/// The `sltr` queries parsed in the current scope.
#[must_use]
pub fn parsed() -> Vec<SltrQuery> {
    SCOPE.with(|scope| scope.borrow().seen.clone())
}

pub(crate) fn resolve(
    request: SltrRequest,
    boost: f32,
    name: Option<String>,
) -> QuorixResult<SltrQuery> {
    let resolver = SCOPE
        .with(|scope| scope.borrow().resolver.clone())
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[sltr] cannot be used here".to_owned(),
        })?;
    // The resolver parses the queries of the features, so no borrow is held.
    let model = Arc::new(resolver.resolve(&request)?);
    let query = SltrQuery {
        request,
        model,
        boost,
        name,
    };
    SCOPE.with(|scope| scope.borrow_mut().seen.push(query.clone()));
    Ok(query)
}
