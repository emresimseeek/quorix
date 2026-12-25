//! `Query.rewrite` for the trees of this module: the rules that decide which clauses an
//! explanation shows.

use super::{Node, Occur};

/// Upper bound of the rounds, far above what a query within the depth limit needs.
const MAX_ROUNDS: usize = 1_024;

impl Node {
    /// `self` for documents that are not nested ones; `nested` tells whether it might match them.
    pub(super) fn without_nested(self, nested: bool) -> Self {
        if nested {
            let constant = matches!(self, Self::Constant(_));
            let filtered = Self::Bool {
                clauses: vec![(Occur::Must, self), (Occur::Filter, Self::NotNested)],
                required: 0,
            };
            if constant {
                Self::Constant(Box::new(filtered))
            } else {
                filtered
            }
        } else {
            self
        }
    }

    /// The query that is searched for: `self` for documents that are not nested ones, rewritten.
    #[must_use]
    pub fn into_searched(self, nested: bool) -> Self {
        let mut query = self.without_nested(nested);
        // Only a query that runs by itself uses its approximation.
        if let Self::Leaf(leaf) = &mut query
            && let Some(text) = leaf.approximate.take()
        {
            leaf.shown = Some(text);
        }
        query.into_rewritten()
    }

    /// The rewritten form of the query.
    #[must_use]
    pub fn into_rewritten(mut self) -> Self {
        self.settle();
        for _ in 0..MAX_ROUNDS {
            let (next, changed) = self.rewrite();
            self = next;
            if !changed {
                break;
            }
        }
        self
    }

    /// Takes over the texts that hold after the rewrite.
    fn settle(&mut self) {
        match self {
            Self::Leaf(leaf) => {
                leaf.approximate = None;
                if let Some(text) = leaf.rewritten.take() {
                    leaf.text = text;
                }
            }
            Self::All(approximate) => *approximate = false,
            Self::Blended { rewritten, .. } => {
                rewritten.settle();
                let rewritten = std::mem::replace(&mut **rewritten, Self::NotNested);
                *self = rewritten;
            }
            Self::Bool { clauses, .. } => clauses.iter_mut().for_each(|(_, c)| c.settle()),
            Self::DisMax { queries, .. } => queries.iter_mut().for_each(Self::settle),
            Self::Constant(q) | Self::Boost(q, _) => q.settle(),
            Self::FunctionScore { inner, filters, .. } => {
                inner.settle();
                filters.iter_mut().flatten().for_each(Self::settle);
            }
            Self::ScriptScore { inner, .. }
            | Self::Boosting {
                positive: inner, ..
            }
            | Self::Nested { inner, .. }
            | Self::HasChild { inner, .. }
            | Self::HasParent { inner, .. } => inner.settle(),
            Self::Sltr { features, .. } => features.iter_mut().flatten().for_each(Self::settle),
            _ => {}
        }
    }

    /// Whether the query might match nested documents, so that the search has to exclude them.
    pub(crate) fn might_match_nested(&self) -> bool {
        match self {
            Self::Constant(q) | Self::Boost(q, _) => q.might_match_nested(),
            Self::Nothing(_) | Self::Nested { .. } | Self::Hidden => false,
            Self::Term { nested, .. } => *nested,
            Self::Leaf(leaf) => leaf.nested,
            Self::Bool { clauses, .. } => {
                let mut required = clauses
                    .iter()
                    .filter(|(o, _)| matches!(o, Occur::Must | Occur::Filter))
                    .peekable();
                if required.peek().is_some() {
                    required.all(|(_, q)| q.might_match_nested())
                } else {
                    clauses
                        .iter()
                        .any(|(o, q)| *o == Occur::Should && q.might_match_nested())
                }
            }
            _ => true,
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.text() == other.text()
    }

    fn unboosted(self) -> (Self, f64) {
        let (mut query, mut boost) = (self, 1.0);
        while let Self::Boost(inner, b) = query {
            boost *= f64::from(b);
            query = *inner;
        }
        (query, boost)
    }

    fn boosted(self, boost: f32) -> Self {
        if boost == 1.0 {
            self
        } else {
            Self::Boost(Box::new(self), boost)
        }
    }

    /// One round of the rewrite, and whether it changed something.
    fn rewrite(self) -> (Self, bool) {
        match self {
            Self::Bool { clauses, required } => rewrite_bool(clauses, required),
            Self::DisMax {
                queries,
                tie_breaker,
            } => rewrite_dis_max(queries, tie_breaker),
            Self::Constant(inner) => {
                let (inner, changed) = inner.rewrite();
                match inner {
                    Self::Boost(q, _) | Self::Constant(q) => (Self::Constant(q), true),
                    Self::Bool { clauses, required } => {
                        let (query, more) = without_scores(clauses, required);
                        (Self::Constant(Box::new(query)), changed || more)
                    }
                    Self::Nothing(reason) => (Self::Nothing(reason), true),
                    other => (Self::Constant(Box::new(other)), changed),
                }
            }
            Self::Boost(inner, boost) => {
                let (inner, changed) = inner.rewrite();
                match inner {
                    inner if boost == 1.0 => (inner, true),
                    Self::Boost(q, b) => (Self::Boost(q, boost * b), true),
                    Self::Nothing(reason) => (Self::Nothing(reason), true),
                    Self::Constant(_) => (Self::Boost(Box::new(inner), boost), changed),
                    // Keep `sltr` unwrapped from ConstantScore so rankers with a non-zero intercept
                    // still run with boost 0.0.
                    other @ Self::Sltr { .. } if boost == 0.0 => {
                        (Self::Boost(Box::new(other), 0.0), changed)
                    }
                    other if boost == 0.0 => (
                        Self::Boost(Box::new(Self::Constant(Box::new(other))), 0.0),
                        true,
                    ),
                    other => (Self::Boost(Box::new(other), boost), changed),
                }
            }
            Self::FunctionScore {
                query,
                inner,
                filters,
            } => {
                let (inner, mut changed) = inner.rewrite();
                let filters = filters
                    .into_iter()
                    .map(|filter| {
                        filter.map(|filter| {
                            let (filter, more) = filter.rewrite();
                            changed |= more;
                            filter
                        })
                    })
                    .collect();
                if matches!(inner, Self::Nothing(_)) {
                    return (inner, true);
                }
                let inner = Box::new(inner);
                (
                    Self::FunctionScore {
                        query,
                        inner,
                        filters,
                    },
                    changed,
                )
            }
            Self::ScriptScore { query, inner } => {
                let (inner, changed) = inner.rewrite();
                let inner = Box::new(inner);
                (Self::ScriptScore { query, inner }, changed)
            }
            Self::Sltr { query, features } => {
                let mut changed = false;
                let features = features
                    .into_iter()
                    .map(|feature| {
                        feature.map(|feature| {
                            let (feature, more) = feature.rewrite();
                            changed |= more;
                            feature
                        })
                    })
                    .collect();
                (Self::Sltr { query, features }, changed)
            }
            Self::Boosting {
                query,
                positive,
                negative,
                negative_text,
            } => {
                let (positive, changed) = positive.rewrite();
                if matches!(positive, Self::Nothing(_)) {
                    return (positive, true);
                }
                let (negative, more) = negative.rewrite();
                (
                    Self::Boosting {
                        query,
                        positive: Box::new(positive),
                        negative: Box::new(negative),
                        negative_text,
                    },
                    changed || more,
                )
            }
            Self::Nested { query, inner } => {
                let (inner, changed) = inner.rewrite();
                let inner = Box::new(inner);
                (Self::Nested { query, inner }, changed)
            }
            other => (other, false),
        }
    }
}

fn rewrite_dis_max(queries: Vec<Node>, tie_breaker: f32) -> (Node, bool) {
    if queries.len() == 1 {
        return (first(queries), true);
    }
    if tie_breaker == 1.0 && !queries.is_empty() {
        let clauses = queries.into_iter().map(|q| (Occur::Should, q)).collect();
        return (
            Node::Bool {
                clauses,
                required: 0,
            },
            true,
        );
    }
    let mut changed = false;
    let mut out = Vec::with_capacity(queries.len());
    for query in queries {
        let (query, more) = query.rewrite();
        changed |= more;
        if matches!(query, Node::Nothing(_)) {
            changed = true;
        } else {
            out.push(query);
        }
    }
    match out.len() {
        0 => (Node::Nothing("empty DisjunctionMaxQuery".to_owned()), true),
        1 => (first(out), true),
        _ => (
            Node::DisMax {
                queries: out,
                tie_breaker,
            },
            changed,
        ),
    }
}

fn first(queries: Vec<Node>) -> Node {
    queries
        .into_iter()
        .next()
        .unwrap_or_else(|| Node::Nothing(String::new()))
}

/// `BooleanQuery.rewriteNoScoring`: required clauses become filters, optional ones go away when
/// they decide nothing, and no clause keeps a boost or a constant score.
fn without_scores(clauses: Vec<(Occur, Node)>, required: usize) -> (Node, bool) {
    let keep_optional = required > 0
        || !clauses
            .iter()
            .any(|(o, _)| matches!(o, Occur::Must | Occur::Filter));
    let mut changed = false;
    let mut out = Vec::with_capacity(clauses.len());
    for (occur, mut query) in clauses {
        if let Node::Boost(inner, _) = query {
            query = *inner;
            changed = true;
        }
        if let Node::Constant(inner) = query {
            query = *inner;
            changed = true;
        }
        if let Node::Bool { clauses, required } = query {
            let (inner, more) = without_scores(clauses, required);
            query = inner;
            changed |= more;
        }
        match occur {
            Occur::Must => {
                changed = true;
                out.push((Occur::Filter, query));
            }
            Occur::Should if !keep_optional => changed = true,
            _ => out.push((occur, query)),
        }
    }
    (
        Node::Bool {
            clauses: out,
            required,
        },
        changed,
    )
}

fn of(clauses: &[(Occur, Node)], occur: Occur) -> impl Iterator<Item = &Node> {
    clauses
        .iter()
        .filter(move |(o, _)| *o == occur)
        .map(|(_, q)| q)
}

fn pure_disjunction(clauses: &[(Occur, Node)], required: usize) -> bool {
    required <= 1 && clauses.iter().all(|(o, _)| *o == Occur::Should)
}

/// The rules of `BooleanQuery.rewrite`, in its order; the first that applies ends the round.
fn rewrite_bool(clauses: Vec<(Occur, Node)>, required: usize) -> (Node, bool) {
    let nothing = |reason: &str| (Node::Nothing(reason.to_owned()), true);
    let done = |clauses, required| (Node::Bool { clauses, required }, true);
    if clauses.is_empty() {
        return nothing("empty BooleanQuery");
    }
    if clauses.iter().all(|(o, _)| *o == Occur::MustNot) {
        return nothing("pure negative BooleanQuery");
    }
    if let [(occur, _)] = clauses.as_slice() {
        let occur = *occur;
        let single = || {
            clauses
                .first()
                .map_or(Node::All(false), |(_, query)| query.clone())
        };
        match occur {
            Occur::Should if required <= 1 => return (single(), true),
            Occur::Must if required == 0 => return (single(), true),
            Occur::Filter if required == 0 => {
                return (
                    Node::Boost(Box::new(Node::Constant(Box::new(single()))), 0.0),
                    true,
                );
            }
            _ => {}
        }
    }

    // The clauses are rewritten first, filters without their scores.
    let mut changed = false;
    let mut out = Vec::with_capacity(clauses.len());
    for (occur, query) in clauses {
        let (query, more) = if matches!(occur, Occur::Filter | Occur::MustNot) {
            let bare = !matches!(query, Node::Constant(_));
            let (query, more) = Node::Constant(Box::new(query)).rewrite();
            match query {
                Node::Constant(inner) => (*inner, more || !bare),
                other => (other, more),
            }
        } else {
            query.rewrite()
        };
        changed |= more;
        if matches!(query, Node::Nothing(_)) {
            changed = true;
            if matches!(occur, Occur::Must | Occur::Filter) {
                return (query, true);
            }
        } else {
            out.push((occur, query));
        }
    }
    let mut clauses = out;
    if changed {
        return done(clauses, required);
    }

    // Filters and exclusions count once.
    let before = clauses.len();
    let mut kept: Vec<(Occur, Node)> = Vec::with_capacity(before);
    for (occur, query) in clauses {
        let twice = matches!(occur, Occur::Filter | Occur::MustNot)
            && kept.iter().any(|(o, q)| *o == occur && q.same(&query));
        if !twice {
            kept.push((occur, query));
        }
    }
    clauses = kept;
    if clauses.len() != before {
        return done(clauses, required);
    }

    for excluded in of(&clauses, Occur::MustNot) {
        if of(&clauses, Occur::Filter).any(|q| q.same(excluded)) {
            return nothing("FILTER clause also in MUST_NOT");
        }
        let bare = |q: &Node| match q {
            Node::Constant(inner) => inner.same(excluded),
            other => other.same(excluded),
        };
        if of(&clauses, Occur::Must).any(|q| match q {
            Node::Boost(inner, _) => bare(inner),
            other => bare(other),
        }) {
            return nothing("MUST clause also in MUST_NOT");
        }
        if matches!(excluded, Node::All(_)) {
            return nothing("MUST_NOT clause is MatchAllDocsQuery");
        }
    }

    // A filter that matches everything or is required anyway goes away.
    let filters = of(&clauses, Occur::Filter).count();
    let musts = of(&clauses, Occur::Must).count();
    if filters > 0 {
        let redundant: Vec<bool> = clauses
            .iter()
            .map(|(o, q)| {
                *o == Occur::Filter
                    && ((matches!(q, Node::All(_)) && (filters > 1 || musts > 0))
                        || of(&clauses, Occur::Must).any(|m| m.same(q)))
            })
            .collect();
        if redundant.contains(&true) {
            let (mut rest, mut last) = (Vec::new(), Vec::new());
            for ((occur, query), gone) in clauses.into_iter().zip(redundant) {
                match occur {
                    Occur::Filter if gone => {}
                    Occur::Filter => last.push((occur, query)),
                    _ => rest.push((occur, query)),
                }
            }
            rest.append(&mut last);
            return done(rest, required);
        }
    }

    // An optional clause that is a filter too is required.
    let shared: Vec<bool> = clauses
        .iter()
        .map(|(o, q)| match o {
            Occur::Should => of(&clauses, Occur::Filter).any(|f| f.same(q)),
            Occur::Filter => of(&clauses, Occur::Should).any(|s| s.same(q)),
            _ => false,
        })
        .collect();
    if shared.contains(&true) {
        let mut required = required;
        let clauses = clauses
            .into_iter()
            .zip(shared)
            .filter_map(|((occur, query), shared)| match (occur, shared) {
                (Occur::Should, true) => {
                    required = required.saturating_sub(1);
                    Some((Occur::Must, query))
                }
                (Occur::Filter, true) => None,
                _ => Some((occur, query)),
            })
            .collect();
        return done(clauses, required);
    }

    // Equal scoring clauses become one with the sum of their boosts.
    for occur in [Occur::Should, Occur::Must] {
        if occur == Occur::Should && required > 1 {
            continue;
        }
        if let Some(merged) = merge_equal(&clauses, occur) {
            return done(merged, required);
        }
    }

    // Everything that passes the filters scores the same.
    let everything = of(&clauses, Occur::Must).next().and_then(|q| match q {
        Node::All(_) => Some(1.0),
        Node::Boost(inner, boost) if matches!(**inner, Node::All(_)) => Some(*boost),
        _ => None,
    });
    if musts == 1
        && filters > 0
        && let Some(boost) = everything
    {
        let (optional, rest): (Vec<_>, Vec<_>) = clauses
            .into_iter()
            .filter(|(o, _)| *o != Occur::Must)
            .partition(|(o, _)| *o == Occur::Should);
        let constant = Node::Constant(Box::new(Node::Bool {
            clauses: rest,
            required: 0,
        }))
        .boosted(boost);
        let mut out = vec![(Occur::Must, constant)];
        out.extend(optional);
        return done(out, required);
    }

    // Disjunctions inside a disjunction are part of it.
    if required <= 1 && clauses.iter().any(|(o, q)| {
        *o == Occur::Should
            && matches!(q, Node::Bool { clauses, required } if pure_disjunction(clauses, *required))
    }) {
        let mut out = Vec::new();
        for (occur, query) in clauses {
            match query {
                Node::Bool {
                    clauses: inner,
                    required: r,
                } if occur == Occur::Should && pure_disjunction(&inner, r) => out.extend(inner),
                query => out.push((occur, query)),
            }
        }
        return done(out, required);
    }

    // So are conjunctions inside a conjunction.
    let conjunction = |inner: &[(Occur, Node)], r: usize| {
        r == 0 && !inner.iter().any(|(o, _)| *o == Occur::Should)
    };
    if clauses.iter().any(|(o, q)| {
        matches!(o, Occur::Must | Occur::Filter)
            && matches!(q, Node::Bool { clauses, required } if conjunction(clauses, *required))
    }) {
        let mut out = Vec::new();
        for (occur, query) in clauses {
            match query {
                Node::Bool {
                    clauses: inner,
                    required: r,
                } if matches!(occur, Occur::Must | Occur::Filter) && conjunction(&inner, r) => {
                    for (inner_occur, query) in inner {
                        let occur = match inner_occur {
                            Occur::Must => occur,
                            other => other,
                        };
                        out.push((occur, query));
                    }
                }
                query => out.push((occur, query)),
            }
        }
        return done(out, required);
    }

    let optional = of(&clauses, Occur::Should).count();
    if optional < required {
        return nothing("SHOULD clause count less than minimumNumberShouldMatch");
    }
    if optional > 0 && optional == required {
        let clauses = clauses
            .into_iter()
            .map(|(o, q)| (if o == Occur::Should { Occur::Must } else { o }, q))
            .collect();
        return done(clauses, 0);
    }

    // The clauses of the only required clause become the clauses that decide.
    if optional == 0
        && musts == 1
        && of(&clauses, Occur::Must).any(|q| {
            matches!(q, Node::Bool { clauses, .. } if clauses.iter().all(|(o, _)| *o == Occur::Should))
        })
    {
        let (mut out, mut inner_clauses, mut inner_required) = (Vec::new(), Vec::new(), 0);
        for (occur, query) in clauses {
            match query {
                Node::Bool { clauses, required } if occur == Occur::Must => {
                    inner_clauses = clauses;
                    inner_required = required;
                }
                query => out.push((occur, query)),
            }
        }
        out.append(&mut inner_clauses);
        return done(out, inner_required.max(1));
    }
    (Node::Bool { clauses, required }, false)
}

/// Joins equal clauses of the kind `occur`; `None` when all differ.
fn merge_equal(clauses: &[(Occur, Node)], occur: Occur) -> Option<Vec<(Occur, Node)>> {
    let mut merged: Vec<(Node, String, f64)> = Vec::new();
    let mut count = 0;
    for query in of(clauses, occur) {
        count += 1;
        let (query, boost) = query.clone().unboosted();
        let text = query.text();
        match merged.iter_mut().find(|(_, t, _)| *t == text) {
            Some(entry) => entry.2 += boost,
            None => merged.push((query, text, boost)),
        }
    }
    if merged.len() == count {
        return None;
    }
    let mut out: Vec<(Occur, Node)> = merged
        .into_iter()
        .map(|(query, _, boost)| (occur, query.boosted(boost as f32)))
        .collect();
    out.extend(clauses.iter().filter(|(o, _)| *o != occur).cloned());
    Some(out)
}
