//! Builds the Lucene query tree of a parsed query from the types of its fields.

use quorix_common::{EffectiveLiveDocs, FieldMapping, IndexMapping, SecurityContext};
use quorix_index::lucene_shape::Part;
use quorix_index::{
    BkdKeyKind, BkdNdKeyKind, SegmentReader, dequantize_lat, dequantize_lon,
    encode_date_millis_key, encode_f64_key, encode_i64_key, encode_u64_key,
};
use quorix_query::dsl::{IntervalRule, IntervalsQuery, SpanQuery};
use quorix_query::explain_parts::{
    cross_fields_terms, id_term, lower_dates, prefix_expansions, sortable_float,
    sortable_half_float,
};
use quorix_query::{
    AnalyzerRegistry, BoolQuery, BoostingQuery, CombinedFieldsQuery, FunctionScoreQuery,
    GeoBoundingBoxQuery, GeoDistanceQuery, GeoPolygonQuery, MatchOperator, MatchPhrasePrefixQuery,
    MatchPhraseQuery, MatchQuery, MinimumShouldMatch, MultiMatchQuery, MultiMatchType,
    PreparedShardPlan, Query, RangeBound, RangeQuery, RangeValue, ScoreFunctionKind, TermQuery,
    TermValue, TermsQuery, TermsSetQuery, ZeroTermsQuery,
};

use super::text::{automaton, double, float, fuzzy_text, interval_text, script_text};
use super::{ConstantLeaf, Node, Occur, Phrase};

const NO_TERMS: &str = "Matching no documents because no terms present";
const NO_FIELD: &str = "User requested \"match_none\" query.";
const NO_PREFIX: &str =
    "No terms supplied for org.opensearch.common.lucene.search.MultiPhrasePrefixQuery";
/// Name of the hidden field that only the documents of the request have, not nested ones.
const ROOT_FIELD: &str = "_quorix_root";

#[derive(Clone, Copy)]
enum BkdRewrite {
    MatchAll,
    FieldExists,
}

/// What the tree has to know about the fields of an index: from its mapping, from a segment, or
/// from both.
#[derive(Clone, Copy)]
pub struct Fields<'a> {
    /// The mapping, when it is at hand.
    pub mapping: Option<&'a IndexMapping>,
    /// The segment of the explained document; without it nothing is expanded to terms.
    pub segment: Option<&'a dyn SegmentReader>,
    /// The segments that query strings look up their default fields in.
    pub segments: &'a [&'a dyn SegmentReader],
    /// The plan of the search with its statistics.
    pub plan: Option<&'a PreparedShardPlan>,
    /// Fields the user must not see.
    pub sec: &'a SecurityContext,
    /// Analyzers of the index.
    pub analyzers: &'a AnalyzerRegistry,
}

/// Takes the filter for documents that are not nested ones off a query, and tells whether it had
/// one.
#[must_use]
pub(crate) fn without_root_filter(query: &Query) -> (&Query, bool) {
    if let Query::Bool(BoolQuery { must, filter, .. }) = query
        && let ([inner], [Query::Term(root)]) = (must.as_slice(), filter.as_slice())
        && root.field == ROOT_FIELD
    {
        return (inner, true);
    }
    (query, false)
}

fn leaf(query: Query, text: String) -> Node {
    Node::Leaf(ConstantLeaf::new(query, text))
}

/// Text of a query for shapes: a single box by its edges, other shapes by their parts.
fn shape_text(family: &str, field: &str, parts: &[Part]) -> String {
    if let [
        Part::Rect {
            min_x,
            max_x,
            min_y,
            max_y,
        },
    ] = parts
        && family == "LatLonShape"
    {
        return format!(
            "LatLonShapeBoundingBoxQuery: field={field}:Rectangle(lat={} TO {} lon={} TO {})",
            double(*min_y),
            double(*max_y),
            double(*min_x),
            double(*max_x)
        );
    }
    let kinds: Vec<&str> = parts
        .iter()
        .map(|part| match part {
            Part::Point(_) => "Point",
            Part::Line(_) => "Line",
            Part::Polygon { .. } => "Polygon",
            Part::Rect { .. } => "Rectangle",
            Part::Circle { .. } => "Circle",
        })
        .collect();
    format!("{family}Query: field={field}:[{}]", kinds.join(", "))
}

/// Leaf on a field that nested documents do not have.
fn plain_leaf(query: Query, text: String) -> Node {
    Node::Leaf(ConstantLeaf {
        nested: false,
        ..ConstantLeaf::new(query, text)
    })
}

fn constant(node: Node) -> Node {
    Node::Constant(Box::new(node))
}

fn boosted(node: Node, boost: f32) -> Node {
    if boost == 1.0 {
        node
    } else {
        Node::Boost(Box::new(node), boost)
    }
}

/// The boost of a leaf is a node of its own.
fn unboosted(mut query: Query) -> Query {
    match &mut query {
        Query::Term(q) => q.boost = 1.0,
        Query::Terms(q) => q.boost = 1.0,
        Query::Range(q) => q.boost = 1.0,
        Query::Match(q) => q.boost = 1.0,
        Query::MatchPhrase(q) => q.boost = 1.0,
        Query::MatchPhrasePrefix(q) => q.boost = 1.0,
        Query::Ids(q) => q.boost = 1.0,
        Query::Exists(q) => q.boost = 1.0,
        Query::Prefix(q) => q.boost = 1.0,
        Query::Wildcard(q) => q.boost = 1.0,
        Query::Regexp(q) => q.boost = 1.0,
        Query::Fuzzy(q) => q.boost = 1.0,
        Query::GeoBoundingBox(q) => q.boost = 1.0,
        Query::GeoDistance(q) => q.boost = 1.0,
        Query::GeoPolygon(q) => q.boost = 1.0,
        Query::GeoGrid(q) => q.boost = 1.0,
        Query::GeoShape(q) => q.boost = 1.0,
        Query::XyShape(q) => q.boost = 1.0,
        Query::Script(q) => q.boost = 1.0,
        Query::ParentId(q) => q.boost = 1.0,
        Query::TermsLookup(q) => q.boost = 1.0,
        Query::Knn(q) => q.boost = 1.0,
        Query::KnnResolved(_) => {}
        Query::Neural(q) => q.boost = 1.0,
        Query::NeuralSparse(q) => q.boost = 1.0,
        Query::Hybrid(q) => q.boost = 1.0,
        Query::Pinned(q) => q.boost = 1.0,
        Query::Sltr(q) => q.boost = 1.0,
        _ => {}
    }
    query
}

fn match_query(field: &str, query: &str) -> MatchQuery {
    MatchQuery {
        field: field.to_owned(),
        query: query.to_owned(),
        operator: MatchOperator::Or,
        minimum_should_match: None,
        analyzer: None,
        zero_terms_query: ZeroTermsQuery::None,
        fuzzy: None,
        lenient: false,
        boost: 1.0,
        auto_generate_synonyms_phrase_query: true,
    }
}

fn is_numeric(kind: &str) -> bool {
    matches!(
        kind,
        "long"
            | "integer"
            | "short"
            | "byte"
            | "token_count"
            | "unsigned_long"
            | "double"
            | "float"
            | "half_float"
            | "scaled_float"
            | "date"
            | "date_nanos"
    )
}

fn value_text(value: &TermValue) -> String {
    match value {
        TermValue::Float(v) => double(*v),
        other => other.as_term_string().into_owned(),
    }
}

fn range_value(value: &TermValue) -> RangeValue {
    match value {
        TermValue::String(v) => v.trim().parse().map_or_else(
            |_| {
                v.trim()
                    .parse()
                    .map_or_else(|_| RangeValue::Keyword(v.clone()), RangeValue::Float)
            },
            RangeValue::Int,
        ),
        TermValue::Int(v) => RangeValue::Int(*v),
        TermValue::Uint(v) => RangeValue::Uint(*v),
        TermValue::Float(v) => RangeValue::Float(*v),
        TermValue::Bool(v) => RangeValue::Keyword(v.to_string()),
    }
}

/// Smallest and largest whole number of a field type.
fn limits(kind: &str) -> (i128, i128) {
    match kind {
        "integer" | "short" | "byte" | "token_count" => {
            (i128::from(i32::MIN), i128::from(i32::MAX))
        }
        "unsigned_long" => (0, i128::from(u64::MAX)),
        _ => (i128::from(i64::MIN), i128::from(i64::MAX)),
    }
}

/// Inclusive whole number of a bound.
fn whole(bound: &RangeBound, open: i128, upper: bool) -> Option<i128> {
    let (value, excluded) = match bound {
        RangeBound::Unbounded => return Some(open),
        RangeBound::Included(v) => (v, false),
        RangeBound::Excluded(v) => (v, true),
    };
    let number = match value {
        RangeValue::Uint(v) => i128::from(*v),
        RangeValue::Float(v) if v.fract() != 0.0 => {
            return Some(if upper { v.floor() } else { v.ceil() } as i128);
        }
        RangeValue::Float(v) => *v as i128,
        RangeValue::Keyword(v) if v.trim().parse::<i128>().is_err() => {
            let v: f64 = v.trim().parse().ok()?;
            return Some(if upper { v.floor() } else { v.ceil() } as i128);
        }
        RangeValue::Keyword(v) => v.trim().parse().ok()?,
        other => i128::from(other.as_i64()?),
    };
    Some(match (excluded, upper) {
        (false, _) => number,
        (true, true) => number - 1,
        (true, false) => number + 1,
    })
}

fn next(value: f64, kind: &str, upper: bool) -> f64 {
    match (kind, upper) {
        ("double", false) => value.next_up(),
        ("double", true) => value.next_down(),
        ("float", false) => f64::from((value as f32).next_up()),
        ("float", true) => f64::from((value as f32).next_down()),
        // One step of a number with 10 bits after the leading one.
        _ => {
            let step = sortable_half_float(value) + if upper { -1 } else { 1 };
            half_float_of(step)
        }
    }
}

fn half_float_of(sortable: i64) -> f64 {
    let bits = (sortable ^ ((sortable >> 15) & 0x7fff)) as u16;
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (exponent, fraction) = (i32::from((bits >> 10) & 0x1f), f64::from(bits & 0x3ff));
    sign * match exponent {
        0 => fraction * 2.0_f64.powi(-24),
        31 => f64::INFINITY,
        _ => (1.0 + fraction / 1024.0) * 2.0_f64.powi(exponent - 15),
    }
}

fn decimal(bound: &RangeBound, kind: &str, upper: bool) -> Option<f64> {
    let round = |v: f64| match kind {
        "double" => v,
        "float" => f64::from(v as f32),
        _ => half_float_of(sortable_half_float(v)),
    };
    match bound {
        RangeBound::Unbounded if upper => Some(f64::INFINITY),
        RangeBound::Unbounded => Some(f64::NEG_INFINITY),
        RangeBound::Included(v) => Some(round(v.as_f64()?)),
        RangeBound::Excluded(v) => Some(next(round(v.as_f64()?), kind, upper)),
    }
}

/// How a decimal number is printed by the point query and by the query on doc values.
fn decimal_texts(value: f64, kind: &str) -> (String, String) {
    match kind {
        "double" => {
            let bits = value.to_bits() as i64;
            let sortable = bits ^ ((bits >> 63) & i64::MAX);
            (double(value), sortable.to_string())
        }
        "float" => (float(value as f32), sortable_float(value).to_string()),
        _ => (float(value as f32), sortable_half_float(value).to_string()),
    }
}

/// `field:[lower TO upper]` of a point query and of the query on doc values.
fn point_texts(q: &RangeQuery, kind: &str) -> Option<(String, String)> {
    let texts = |lo: &str, hi: &str| format!("{}:[{lo} TO {hi}]", q.field);
    if matches!(kind, "double" | "float" | "half_float") {
        let (lo, lo_bits) = decimal_texts(decimal(&q.lower, kind, false)?, kind);
        let (hi, hi_bits) = decimal_texts(decimal(&q.upper, kind, true)?, kind);
        return Some((texts(&lo, &hi), texts(&lo_bits, &hi_bits)));
    }
    let (min, max) = limits(kind);
    let lo = whole(&q.lower, min, false)?.to_string();
    let hi = whole(&q.upper, max, true)?.to_string();
    let text = texts(&lo, &hi);
    Some((text.clone(), text))
}

fn both(index: &str, doc_values: &str) -> String {
    format!("IndexOrDocValuesQuery(indexQuery={index}, dvQuery={doc_values})")
}

fn hex(bytes: &[u8]) -> String {
    let bytes: Vec<String> = bytes.iter().map(|b| format!("{b:x}")).collect();
    format!("[{}]", bytes.join(" "))
}

type Ip = [u8; 16];

fn parse_ip(text: &str) -> Option<Ip> {
    Some(match text.trim().parse().ok()? {
        std::net::IpAddr::V4(v) => v.to_ipv6_mapped().octets(),
        std::net::IpAddr::V6(v) => v.octets(),
    })
}

/// `NetworkAddress.format`, which leaves out no groups of the largest address.
fn ip_text(ip: Ip) -> String {
    let ip = std::net::Ipv6Addr::from(ip);
    ip.to_ipv4_mapped()
        .map_or_else(|| ip.to_string(), |v4| v4.to_string())
}

fn ip_step(ip: Ip, up: bool) -> Ip {
    let number = u128::from_be_bytes(ip);
    if up {
        number.saturating_add(1)
    } else {
        number.saturating_sub(1)
    }
    .to_be_bytes()
}

fn ip_range(field: &str, lo: Ip, hi: Ip) -> (String, String) {
    (
        format!("{field}:[{} TO {}]", ip_text(lo), ip_text(hi)),
        format!("{field}:[{} TO {}]", hex(&lo), hex(&hi)),
    )
}

fn network(text: &str) -> Option<(Ip, Ip)> {
    let (address, bits) = text.split_once('/')?;
    let is_v4 = address.trim().parse::<std::net::Ipv4Addr>().is_ok();
    let bits: u32 = bits.trim().parse().ok()?;
    let bits = if is_v4 { bits + 96 } else { bits };
    let mask = u128::MAX
        .checked_shl(128_u32.checked_sub(bits)?)
        .unwrap_or(0);
    let number = u128::from_be_bytes(parse_ip(address)?);
    Some((
        (number & mask).to_be_bytes(),
        (number | !mask).to_be_bytes(),
    ))
}

/// Clauses with the sign of the operator, and `minimum_should_match` over the optional ones.
fn text_clauses(
    mut queries: Vec<Node>,
    operator: MatchOperator,
    msm: Option<&MinimumShouldMatch>,
) -> Node {
    if queries.len() == 1 {
        return queries.remove(0);
    }
    let occur = match operator {
        MatchOperator::Or => Occur::Should,
        MatchOperator::And => Occur::Must,
    };
    let optional = if occur == Occur::Should {
        queries.len()
    } else {
        0
    };
    Node::Bool {
        clauses: queries.into_iter().map(|q| (occur, q)).collect(),
        required: msm.map_or(0, |m| m.resolve(optional)),
    }
}

impl<'a> Fields<'a> {
    /// The tree of `query`.
    #[must_use]
    pub fn build(&self, query: &Query) -> Node {
        if self.hides(query) {
            return Node::Hidden;
        }
        let bare = || unboosted(query.clone());
        match query {
            Query::MatchAll(q) => boosted(Node::All(true), q.boost),
            Query::MatchNone(_) => Node::Nothing(NO_FIELD.to_owned()),
            Query::Term(q) => self.boosted(self.term(q), q.boost),
            Query::Terms(q) => self.boosted(self.terms(q), q.boost),
            Query::Ids(q) => self.boosted(ids(&q.values, bare()), q.boost),
            Query::Exists(q) => self.boosted(self.exists(&q.field, bare()), q.boost),
            Query::Range(q) => self.boosted(self.range(q), q.boost),
            Query::Prefix(q) => {
                let text = if self.kind(&q.field).as_deref() == Some("wildcard") {
                    format!("WildcardMatchingQuery({}:\"{}*\")", q.field, q.value)
                } else {
                    format!("{}:{}*", q.field, q.value)
                };
                self.boosted(leaf(bare(), text), q.boost)
            }
            Query::Wildcard(q) => {
                let text = if self.kind(&q.field).as_deref() == Some("wildcard") {
                    format!("WildcardMatchingQuery({}:\"{}\")", q.field, q.value)
                } else if q.case_insensitive {
                    automaton(&q.field, &q.value)
                } else {
                    format!("{}:{}", q.field, q.value)
                };
                self.boosted(leaf(bare(), text), q.boost)
            }
            Query::Regexp(q) => {
                let text = format!("{}:/{}/", q.field, q.value);
                self.boosted(leaf(bare(), text), q.boost)
            }
            Query::Fuzzy(q) => {
                let text = fuzzy_text(&q.field, &q.value, q.fuzziness);
                self.boosted(leaf(bare(), text), q.boost)
            }
            Query::Match(q) => self.boosted(self.match_text(q), q.boost),
            Query::MatchPhrase(q) => self.boosted(self.phrase(q), q.boost),
            Query::MatchPhrasePrefix(q) => self.boosted(self.phrase_prefix(q), q.boost),
            Query::MatchBoolPrefix(q) => {
                let as_match = MatchQuery {
                    operator: q.operator,
                    minimum_should_match: q.minimum_should_match.clone(),
                    analyzer: q.analyzer.clone(),
                    fuzzy: q.fuzzy.clone(),
                    ..match_query(&q.field, &q.query)
                };
                self.boosted(self.bool_prefix(&as_match), q.boost)
            }
            Query::MultiMatch(q) => self.boosted(self.multi_match(q), q.boost),
            Query::CombinedFields(q) => self.boosted(self.combined_fields(q), q.boost),
            Query::Bool(q) => self.boosted(self.bool_query(q), q.boost),
            Query::ConstantScore(q) => match self.build(&q.filter) {
                Node::Nothing(reason) => Node::Nothing(reason),
                inner => boosted(constant(inner), q.boost),
            },
            Query::DisMax(q) => boosted(
                Node::DisMax {
                    queries: q.queries.iter().map(|q| self.build(q)).collect(),
                    tie_breaker: q.tie_breaker,
                },
                q.boost,
            ),
            Query::Boosting(q) => boosted(self.boosting(q), q.boost),
            Query::FunctionScore(q) => boosted(self.function_score(q), q.boost),
            Query::ScriptScore(q) => boosted(
                Node::ScriptScore {
                    query: q.clone(),
                    inner: Box::new(self.build(&q.query)),
                },
                q.boost,
            ),
            Query::Script(q) => {
                let text = format!("ScriptQuery({})", script_text(&q.script));
                boosted(leaf(bare(), text), q.boost)
            }
            Query::TermsSet(q) => boosted(self.terms_set(q), q.boost),
            Query::Span(q) => boosted(self.span(q), q.boost()),
            Query::Intervals(q) => boosted(self.intervals(q), q.boost),
            Query::GeoBoundingBox(q) => self.boosted(self.geo_box(q, bare()), q.boost),
            Query::GeoDistance(q) => self.boosted(geo_distance(q, bare()), q.boost),
            Query::GeoPolygon(q) => self.boosted(geo_polygon(q, bare()), q.boost),
            Query::GeoShape(q) => {
                let text = shape_text("LatLonShape", &q.field, &q.shape.parts);
                self.boosted(constant(leaf(bare(), text)), q.boost)
            }
            Query::XyShape(q) => {
                let text = shape_text("XYShape", &q.field, &q.shape.parts);
                self.boosted(constant(leaf(bare(), text)), q.boost)
            }
            Query::GeoGrid(q) => {
                let text = format!("{}:{:?}", q.field, q.grid);
                self.boosted(leaf(bare(), text), q.boost)
            }
            Query::DistanceFeature(q) => {
                let nanos = self.kind(&q.field).as_deref() == Some("date_nanos");
                let mut query = q.clone();
                query.boost = 1.0;
                boosted(Node::Distance { query, nanos }, q.boost)
            }
            Query::RankFeature(q) => {
                let (field, feature) = match q.field.rsplit_once('.') {
                    Some((field, feature))
                        if self.kind(field).as_deref() == Some("rank_features") =>
                    {
                        (field.to_owned(), feature.to_owned())
                    }
                    _ => ("_feature".to_owned(), q.field.clone()),
                };
                let node = Node::Feature {
                    field,
                    feature,
                    function: q.function,
                };
                boosted(node, q.boost)
            }
            Query::RankFeatures(q) => {
                let (field, feature) = match (&q.feature, q.field.rsplit_once('.')) {
                    (Some(feature), _) => (q.field.clone(), feature.clone()),
                    (None, Some((field, feature))) => (field.to_owned(), feature.to_owned()),
                    (None, None) => ("_feature".to_owned(), q.field.clone()),
                };
                let node = Node::Feature {
                    field,
                    feature,
                    function: q.function,
                };
                boosted(node, q.boost)
            }
            Query::Nested(q) => {
                let inner = match &*q.query {
                    Query::Range(r) if self.segment.is_some() => self
                        .kind(&r.field)
                        .filter(|kind| is_numeric(kind) && !kind.starts_with("date"))
                        .and_then(|kind| self.bkd_1d_rewrite(&r.field, r, &kind, false))
                        .map(|rw| {
                            self.rewrite_node(
                                rw,
                                &r.field,
                                unboosted(Query::Range(r.clone())),
                                false,
                            )
                        })
                        .map(|node| self.boosted(node, r.boost))
                        .unwrap_or_else(|| self.build(&q.query)),
                    _ => self.build(&q.query),
                };
                let inner = Box::new(inner);
                boosted(
                    Node::Nested {
                        query: q.clone(),
                        inner,
                    },
                    q.boost,
                )
            }
            Query::HasChild(q) => {
                let inner = Box::new(self.build(&q.query));
                let (join, parent) = self.join_of_child(&q.type_name);
                let node = Node::HasChild {
                    query: q.clone(),
                    inner,
                    join: (
                        format!("{join}#{parent}"),
                        format!("{join}:{}", q.type_name),
                    ),
                };
                boosted(node, q.boost)
            }
            Query::HasParent(q) => {
                let inner = Box::new(self.build(&q.query));
                let join = self.join_field();
                let node = Node::HasParent {
                    query: q.clone(),
                    inner,
                    join: (
                        format!("{join}#{}", q.parent_type),
                        format!("{join}:{}", q.parent_type),
                    ),
                };
                boosted(node, q.boost)
            }
            Query::ParentId(q) => {
                let (join, parent) = self.join_of_child(&q.type_name);
                let text = format!("+{join}#{parent}:{} #{join}:{}", q.id, q.type_name);
                boosted(plain_leaf(bare(), text), q.boost)
            }
            Query::Slice(q) => {
                let text = format!("SliceQuery[field={}, id={}, max={}]", q.field, q.id, q.max);
                leaf(query.clone(), text)
            }
            Query::Hybrid(q) => Node::Other {
                query: query.clone(),
                text: format!("hybrid(queries={})", q.queries.len()),
                inner: q.queries.iter().map(|q| self.build(q)).collect(),
            },
            Query::Pinned(q) => Node::Other {
                query: query.clone(),
                text: format!("pinned(ids={}, docs={})", q.ids.len(), q.docs.len()),
                inner: vec![self.build(&q.organic)],
            },
            Query::Knn(q) => self.other(query, format!("knn(field={}, k={:?})", q.field, q.k)),
            Query::KnnResolved(q) => {
                self.other(query, format!("Within top {} doc(s)", q.total_winners()))
            }
            Query::Neural(q) => {
                self.other(query, format!("neural(field={}, k={:?})", q.field, q.k))
            }
            Query::NeuralSparse(q) => {
                if q.query_tokens.len() == 1 {
                    let (tok, w) = &q.query_tokens[0];
                    boosted(
                        Node::Feature {
                            field: q.field.clone(),
                            feature: tok.clone(),
                            function: quorix_query::RankFeatureFunction::Linear,
                        },
                        *w * q.boost,
                    )
                } else if !q.query_tokens.is_empty() {
                    let clauses = q
                        .query_tokens
                        .iter()
                        .map(|(tok, w)| {
                            (
                                Occur::Should,
                                boosted(
                                    Node::Feature {
                                        field: q.field.clone(),
                                        feature: tok.clone(),
                                        function: quorix_query::RankFeatureFunction::Linear,
                                    },
                                    *w * q.boost,
                                ),
                            )
                        })
                        .collect();
                    Node::Bool {
                        clauses,
                        required: 0,
                    }
                } else {
                    self.other(query, format!("neural_sparse(field={}, tokens=0)", q.field))
                }
            }
            Query::TermsLookup(q) => self.other(
                query,
                format!("terms_lookup(field={}, index={})", q.field, q.index),
            ),
            Query::QueryString(q) => {
                match quorix_query::parse_query_string(q, self.segments, self.sec, self.analyzers) {
                    Ok(Query::MatchAll(m)) => boosted(Node::All(false), m.boost),
                    Ok(parsed) => self.build(&parsed),
                    Err(_) if !self.sec.is_unrestricted() => Node::Hidden,
                    Err(_) => self.other(query, format!("query_string({})", q.query)),
                }
            }
            Query::SimpleQueryString(q) => {
                let parsed = quorix_query::parse_simple_query_string(
                    q,
                    self.segments,
                    self.sec,
                    self.analyzers,
                );
                match parsed {
                    Ok(parsed) => self.build(&parsed),
                    Err(_) if !self.sec.is_unrestricted() => Node::Hidden,
                    Err(_) => self.other(query, format!("simple_query_string({})", q.query)),
                }
            }
            Query::MoreLikeThis(q) => {
                let mut texts = Vec::new();
                for like in &q.like {
                    if let quorix_query::MoreLikeThisLike::Text(text) = like {
                        texts.push(text.as_str());
                    }
                }
                self.other(query, format!("like:[{}]", texts.join(", ")))
            }
            Query::CommonTerms(q) => {
                let as_match = MatchQuery {
                    analyzer: q.analyzer.clone(),
                    ..match_query(&q.field, &q.query)
                };
                self.boosted(self.match_text(&as_match), q.boost)
            }
            Query::Sltr(q) => {
                let features = q
                    .model
                    .features
                    .iter()
                    .map(|feature| feature.query.as_ref().map(|fq| self.build(fq)))
                    .collect();
                let mut query = q.clone();
                query.boost = 1.0;
                self.boosted(Node::Sltr { query, features }, q.boost)
            }
        }
    }

    /// A field without mapping has no query that a boost could belong to.
    fn boosted(&self, node: Node, boost: f32) -> Node {
        match node {
            Node::Nothing(_) | Node::Hidden => node,
            node => boosted(node, boost),
        }
    }

    fn other(&self, query: &Query, text: String) -> Node {
        Node::Other {
            query: query.clone(),
            text,
            inner: Vec::new(),
        }
    }

    /// Whether the query reads a field that the user must not see. Clauses are looked at one by
    /// one; a script has no parts that could be shown without the rest.
    fn hides(&self, query: &Query) -> bool {
        let is_flat_object = |name: &str| {
            self.mapping
                .and_then(|m| m.get_field_path(name))
                .is_some_and(|f| f.field_type == quorix_common::FieldType::FlatObject)
        };
        let hidden = |field: &str| {
            let name = field.split('^').next().unwrap_or(field);
            // `join#parent` holds the ids that the field `join` names.
            let base = name.split('#').next().unwrap_or(name);
            !name.is_empty()
                && !name.contains('*')
                && [name, base].iter().any(|n| {
                    !self.sec.can_access_field_unmasked(n)
                        || (is_flat_object(n)
                            && (self.sec.fls_may_hide_descendant(n)
                                || self.sec.may_mask_descendant(n)))
                })
        };
        let script = |script: &quorix_query::ScriptSpec| {
            quorix_query::script_exec::script_field_refs(script)
                .iter()
                .any(|f| hidden(f))
        };
        match query {
            Query::Term(q) => q.field != ROOT_FIELD && hidden(&q.field),
            Query::Terms(q) => hidden(&q.field),
            Query::Exists(q) => hidden(&q.field),
            Query::Range(q) => hidden(&q.field),
            Query::Prefix(q) => hidden(&q.field),
            Query::Wildcard(q) => hidden(&q.field),
            Query::Regexp(q) => hidden(&q.field),
            Query::Fuzzy(q) => hidden(&q.field),
            Query::Match(q) => hidden(&q.field),
            Query::MatchPhrase(q) => hidden(&q.field),
            Query::MatchPhrasePrefix(q) => hidden(&q.field),
            Query::MatchBoolPrefix(q) => hidden(&q.field),
            Query::CommonTerms(q) => hidden(&q.field),
            Query::CombinedFields(q) => q.fields.iter().any(|f| hidden(f)),
            Query::TermsSet(q) => {
                hidden(&q.field)
                    || q.minimum_should_match_field.as_deref().is_some_and(hidden)
                    || q.minimum_should_match_script.as_ref().is_some_and(script)
            }
            Query::Span(q) => span_fields(q).iter().any(|f| hidden(f)),
            Query::Intervals(q) => hidden(&q.field) || interval_fields(&q.rule, &hidden),
            Query::GeoBoundingBox(q) => hidden(&q.field),
            Query::GeoDistance(q) => hidden(&q.field),
            Query::GeoPolygon(q) => hidden(&q.field),
            Query::GeoShape(q) => hidden(&q.field),
            Query::XyShape(q) => hidden(&q.field),
            Query::GeoGrid(q) => hidden(&q.field),
            Query::DistanceFeature(q) => hidden(&q.field),
            Query::RankFeature(q) => hidden(&q.field),
            Query::RankFeatures(q) => hidden(&q.field),
            Query::Knn(q) => hidden(&q.field),
            Query::KnnResolved(q) => hidden(&q.field),
            Query::Neural(q) => hidden(&q.field),
            Query::NeuralSparse(q) => hidden(&q.field),
            Query::TermsLookup(q) => hidden(&q.field),
            Query::Slice(q) => hidden(&q.field),
            Query::Script(q) => script(&q.script),
            Query::ScriptScore(q) => script(&q.script),
            Query::FunctionScore(q) => q.functions.iter().any(|f| match &f.kind {
                Some(ScoreFunctionKind::RandomScore(f)) => f.field.as_deref().is_some_and(hidden),
                Some(ScoreFunctionKind::FieldValueFactor(f)) => hidden(&f.field),
                Some(ScoreFunctionKind::Decay(f)) => hidden(&f.field),
                Some(ScoreFunctionKind::ScriptScore(s)) => script(s),
                None => false,
            }),
            Query::Nested(q) => hidden(&q.path),
            Query::ParentId(q) => hidden(&self.join_of_child(&q.type_name).0),
            Query::HasChild(q) => hidden(&self.join_of_child(&q.type_name).0),
            Query::HasParent(_) => hidden(&self.join_field()),
            // Their own texts name the words of the request without the field each belongs to.
            Query::MoreLikeThis(_) => !self.sec.is_unrestricted(),
            _ => false,
        }
    }

    fn mapped(&self, field: &str) -> Option<&'a FieldMapping> {
        self.mapping?.get_field_path(field)
    }

    /// Mapping type of `field`.
    pub(crate) fn kind(&self, field: &str) -> Option<String> {
        if let Some(mapped) = self.mapped(field) {
            return Some(mapped.field_type.as_str().to_owned());
        }
        let segment = self.segment?;
        let fid = segment.field_id_by_name(field, self.sec)?;
        segment
            .field_info(fid, self.sec)
            .map(|info| info.field_type.clone())
    }

    fn below_flat_object(&self, field: &str) -> bool {
        field
            .match_indices('.')
            .any(|(at, _)| self.kind(&field[..at]).as_deref() == Some("flat_object"))
    }

    /// Whether the field has points or terms, and doc values.
    fn storage(&self, field: &str) -> (bool, bool) {
        if let Some(mapped) = self.mapped(field) {
            return (mapped.indexed, mapped.doc_values);
        }
        self.segment
            .and_then(|segment| {
                let fid = segment.field_id_by_name(field, self.sec)?;
                segment.field_info(fid, self.sec)
            })
            .map_or((true, true), |info| (info.indexed, info.doc_values))
    }

    fn analyzer(&self, field: &str, asked: Option<&str>) -> String {
        if let Some(name) = asked {
            return name.to_owned();
        }
        let mapped = self
            .mapped(field)
            .and_then(|f| quorix_index::field_search_analyzer(f).or(f.analyzer.as_deref()))
            .map(str::to_owned);
        mapped
            .or_else(|| {
                let segment = self.segment?;
                let fid = segment.field_id_by_name(field, self.sec)?;
                segment.field_info(fid, self.sec)?.analyzer.clone()
            })
            .map_or_else(
                || self.analyzers.default_search_name().to_owned(),
                |name| self.analyzers.search_name_for(&name).to_owned(),
            )
    }

    /// The terms of `text` for every position.
    fn positions(&self, field: &str, asked: Option<&str>, text: &str) -> Vec<(u32, Vec<String>)> {
        let name = self.analyzer(field, asked);
        let mut positions: Vec<(u32, Vec<String>)> = Vec::new();
        for token in
            quorix_query::analyze_phrase_tokens(self.analyzers, &name, text).unwrap_or_default()
        {
            match positions.last_mut() {
                Some((at, terms)) if *at == token.rel_pos => {
                    if !terms.contains(&token.term) {
                        terms.push(token.term);
                    }
                }
                _ => positions.push((token.rel_pos, vec![token.term])),
            }
        }
        positions
    }

    fn is_text(&self, field: &str) -> bool {
        self.kind(field).is_none_or(|kind| {
            matches!(
                kind.as_str(),
                "text" | "match_only_text" | "search_as_you_type" | "annotated_text"
            )
        })
    }

    fn dates(&self, query: Query, field: &str, kind: &str) -> Query {
        // The dates of a plan are numbers already.
        if self.plan.is_some() && kind == "date_nanos" {
            return query;
        }
        let format = self
            .mapped(field)
            .and_then(quorix_index::field_date_format)
            .map(str::to_owned);
        lower_dates(query, kind == "date_nanos", format.as_deref())
    }

    fn term(&self, q: &TermQuery) -> Node {
        let query = unboosted(Query::Term(q.clone()));
        let text = value_text(&q.value);
        if q.field == ROOT_FIELD {
            return Node::NotNested;
        }
        if q.field == "_id" {
            return ids(&[text], query);
        }
        // The ids of the parents of a join field score with BM25.
        if q.field.contains('#') {
            return Node::Term {
                field: q.field.clone(),
                term: text,
                shown: None,
                doc_freq: None,
                nested: false,
            };
        }
        let Some(kind) = self.kind(&q.field) else {
            return if self.below_flat_object(&q.field) || q.field.starts_with('_') {
                constant(plain_leaf(query, format!("{}:{text}", q.field)))
            } else {
                Node::Nothing(NO_FIELD.to_owned())
            };
        };
        match kind.as_str() {
            "date" | "date_nanos" => match self.dates(query.clone(), &q.field, &kind) {
                Query::Range(range) => self.points(&range, &kind, kind != "date_nanos"),
                _ => self.point(query, &q.field, &q.value, &kind),
            },
            kind if is_numeric(kind) => {
                if !matches!(kind, "double" | "float" | "half_float" | "scaled_float")
                    && let RangeValue::Float(v) = range_value(&q.value)
                    && v.fract() != 0.0
                {
                    return Node::Nothing(format!("Value [{text}] has a decimal part"));
                }
                self.point(query, &q.field, &q.value, kind)
            }
            "ip" => {
                let bounds = network(&text).or_else(|| parse_ip(&text).map(|ip| (ip, ip)));
                match bounds {
                    Some((lo, hi)) => {
                        if let Some(rw) = self.bkd_nd_ip_rewrite(&q.field, lo, hi) {
                            return self.rewrite_node(rw, &q.field, query, false);
                        }
                        let (index, doc_values) = ip_range(&q.field, lo, hi);
                        self.two_ways(query, &q.field, index, doc_values, false)
                    }
                    None => plain_leaf(query, format!("{}:{text}", q.field)),
                }
            }
            "boolean" => {
                if matches!(text.as_str(), "true" | "false") {
                    Node::Term {
                        field: q.field.clone(),
                        shown: Some(if text == "true" { "T" } else { "F" }.to_owned()),
                        term: text,
                        doc_freq: q.doc_freq,
                        nested: false,
                    }
                } else {
                    Node::Nothing(format!(
                        "failed [{}] query, caused by illegal_argument_exception:[Can't parse boolean value [{text}], expected [true] or [false]]",
                        q.field
                    ))
                }
            }
            "text" | "search_as_you_type" | "annotated_text" => Node::Term {
                field: q.field.clone(),
                term: text,
                shown: None,
                doc_freq: q.doc_freq,
                nested: false,
            },
            _ if q.doc_freq.is_some() => Node::Term {
                field: q.field.clone(),
                term: text,
                shown: None,
                doc_freq: q.doc_freq,
                nested: false,
            },
            "wildcard" => leaf(
                query,
                format!("WildcardMatchingQuery({}:\"{text}\")", q.field),
            ),
            "join" => plain_leaf(query, format!("{}:{text}", q.field)),
            _ => constant(plain_leaf(query, format!("{}:{text}", q.field))),
        }
    }

    fn point(&self, query: Query, field: &str, value: &TermValue, kind: &str) -> Node {
        let value = range_value(value);
        let range = RangeQuery {
            field: field.to_owned(),
            lower: RangeBound::Included(value.clone()),
            upper: RangeBound::Included(value),
            relation: quorix_query::RangeRelation::Intersects,
            boost: 1.0,
        };
        if !matches!(kind, "date" | "date_nanos")
            && let Some(rw) = self.bkd_1d_rewrite(field, &range, kind, false)
        {
            return self.rewrite_node(rw, field, query, false);
        }
        match point_texts(&range, kind) {
            Some((index, doc_values)) => self.two_ways(query, field, index, doc_values, false),
            None => plain_leaf(query, format!("{field}:[]")),
        }
    }

    /// A query that runs on points or on doc values, whichever costs less.
    fn two_ways(
        &self,
        query: Query,
        field: &str,
        index: String,
        doc_values: String,
        approximate: bool,
    ) -> Node {
        let (text, shown) = match self.storage(field) {
            (true, true) => (both(&index, &doc_values), Some(doc_values)),
            (false, true) => (doc_values, None),
            _ => (index.clone(), None),
        };
        let mut node = ConstantLeaf {
            nested: false,
            shown,
            ..ConstantLeaf::new(query, text.clone())
        };
        if approximate {
            let approximation = format!("Approximate({index})");
            node.rewritten = Some(text.clone());
            node.text = format!(
                "ApproximateScoreQuery(originalQuery={text}, approximationQuery={approximation})"
            );
            node.approximate = Some(approximation);
        }
        Node::Leaf(node)
    }

    pub(crate) fn date_term_range(&self, q: &RangeQuery, kind: &str) -> Node {
        self.points(q, kind, false)
    }

    /// A range of numbers or of dates that are numbers already.
    fn points(&self, q: &RangeQuery, kind: &str, allow_exists_rewrite: bool) -> Node {
        let query = unboosted(Query::Range(q.clone()));
        if allow_exists_rewrite
            && matches!(kind, "date" | "date_nanos")
            && let Some(rw) = self.bkd_1d_rewrite(&q.field, q, kind, true)
        {
            return self.rewrite_node(rw, &q.field, query, true);
        }
        match point_texts(q, kind) {
            Some((index, doc_values)) => {
                // Numbers without points have no approximation.
                let approximate = self.storage(&q.field) == (true, true);
                self.two_ways(query, &q.field, index, doc_values, approximate)
            }
            None => plain_leaf(query, term_range(q)),
        }
    }

    fn range(&self, q: &RangeQuery) -> Node {
        let query = unboosted(Query::Range(q.clone()));
        let Some(kind) = self.kind(&q.field) else {
            return if q.field.starts_with('_') || self.below_flat_object(&q.field) {
                leaf(query, term_range(q))
            } else {
                Node::Nothing(NO_FIELD.to_owned())
            };
        };
        match kind.as_str() {
            kind if is_numeric(kind) => {
                let lowered = if kind.starts_with("date") {
                    match self.dates(query.clone(), &q.field, kind) {
                        Query::Range(range) => range,
                        _ => q.clone(),
                    }
                } else {
                    q.clone()
                };
                self.points(&lowered, kind, true)
            }
            "ip" => {
                let bound = |bound: &RangeBound, up: bool| match bound {
                    RangeBound::Unbounded if up => Some([0xff; 16]),
                    RangeBound::Unbounded => Some([0; 16]),
                    RangeBound::Included(v) => parse_ip(&v.as_keyword_string()),
                    RangeBound::Excluded(v) => {
                        parse_ip(&v.as_keyword_string()).map(|ip| ip_step(ip, !up))
                    }
                };
                match (bound(&q.lower, false), bound(&q.upper, true)) {
                    (Some(lo), Some(hi)) => {
                        if let Some(rw) = self.bkd_nd_ip_rewrite(&q.field, lo, hi) {
                            return self.rewrite_node(rw, &q.field, query, false);
                        }
                        let (index, doc_values) = ip_range(&q.field, lo, hi);
                        self.two_ways(query, &q.field, index, doc_values, false)
                    }
                    _ => plain_leaf(query, term_range(q)),
                }
            }
            "keyword" => {
                let text = term_range(q);
                let shown = format!("ConstantScore({text})");
                Node::Leaf(ConstantLeaf {
                    rewritten: Some(both(&text, &shown)),
                    shown: Some(shown),
                    ..ConstantLeaf::new(query, both(&text, &text))
                })
            }
            _ => leaf(query, term_range(q)),
        }
    }

    fn terms(&self, q: &TermsQuery) -> Node {
        let query = unboosted(Query::Terms(q.clone()));
        let mut texts: Vec<String> = q.values.iter().map(value_text).collect();
        if texts.is_empty() {
            return Node::Nothing(NO_FIELD.to_owned());
        }
        if q.field == "_id" {
            return ids(&texts, query);
        }
        let kind = self.kind(&q.field);
        match kind.as_deref() {
            None if !self.below_flat_object(&q.field) && !q.field.starts_with('_') => {
                Node::Nothing(NO_FIELD.to_owned())
            }
            Some("boolean") => text_clauses(
                q.values
                    .iter()
                    .map(|value| {
                        self.term(&TermQuery {
                            field: q.field.clone(),
                            value: value.clone(),
                            doc_freq: None,
                            boost: 1.0,
                        })
                    })
                    .collect(),
                MatchOperator::Or,
                None,
            ),
            Some(kind @ ("date" | "date_nanos")) => {
                match self.dates(query.clone(), &q.field, kind) {
                    Query::ConstantScore(q) => match &*q.filter {
                        Query::Bool(q) => match q.should.as_slice() {
                            [Query::Range(range)] if self.segment.is_none() => {
                                constant(self.points(range, kind, false))
                            }
                            _ => constant(text_clauses(
                                q.should.iter().map(|q| self.build(q)).collect(),
                                MatchOperator::Or,
                                None,
                            )),
                        },
                        Query::Range(range) if self.segment.is_none() => {
                            constant(self.points(range, kind, false))
                        }
                        other => constant(self.build(other)),
                    },
                    _ => plain_leaf(query, format!("{}:({})", q.field, texts.join(" "))),
                }
            }
            Some("ip") => {
                let mut ips: Vec<Ip> = texts.iter().filter_map(|t| parse_ip(t)).collect();
                ips.sort_unstable();
                ips.dedup();
                let list = |f: &dyn Fn(Ip) -> String| {
                    ips.iter().map(|ip| f(*ip)).collect::<Vec<_>>().join(" ")
                };
                let index = format!("{}:{{{}}}", q.field, list(&ip_text));
                let doc_values = format!("{}:({})", q.field, list(&|ip| hex(&ip)));
                Node::Leaf(ConstantLeaf {
                    shown: Some(format!("ConstantScore({doc_values})")),
                    ..ConstantLeaf::new(query, both(&index, &doc_values))
                })
            }
            Some(kind @ ("double" | "float" | "half_float")) => {
                let mut values: Vec<f64> = q
                    .values
                    .iter()
                    .filter_map(|v| range_value(v).as_f64())
                    .collect();
                values.sort_unstable_by(f64::total_cmp);
                values.dedup();
                let (index, bits): (Vec<_>, Vec<_>) =
                    values.iter().map(|v| decimal_texts(*v, kind)).unzip();
                self.number_set(query, &q.field, &index, &bits)
            }
            Some(kind) if is_numeric(kind) => {
                let mut values: Vec<i128> = q
                    .values
                    .iter()
                    .filter_map(|v| whole(&RangeBound::Included(range_value(v)), 0, false))
                    .collect();
                values.sort_unstable();
                values.dedup();
                let texts: Vec<String> = values.iter().map(ToString::to_string).collect();
                self.number_set(query, &q.field, &texts, &texts)
            }
            _ => {
                texts.sort_unstable();
                texts.dedup();
                plain_leaf(query, format!("{}:({})", q.field, texts.join(" ")))
            }
        }
    }

    fn number_set(&self, query: Query, field: &str, index: &[String], bits: &[String]) -> Node {
        let index = format!("{field}:{{{}}}", index.join(" "));
        let doc_values = format!("{field}: [{}]", bits.join(", "));
        let mut node = self.two_ways(query, field, index, doc_values, false);
        if let Node::Leaf(leaf) = &mut node {
            leaf.nested = true;
        }
        node
    }

    fn exists(&self, field: &str, query: Query) -> Node {
        if field == "_id" || (self.segment.is_some() && self.all_docs_have_field(field)) {
            return constant(Node::All(false));
        }
        if self.kind(field).is_none() && !field.starts_with('_') && !self.below_flat_object(field) {
            return Node::Nothing(NO_FIELD.to_owned());
        }
        constant(leaf(query, format!("FieldExistsQuery [field={field}]")))
    }

    fn rewrite_node(
        &self,
        rewrite: BkdRewrite,
        field: &str,
        query: Query,
        as_constant: bool,
    ) -> Node {
        let node = match rewrite {
            BkdRewrite::MatchAll => Node::All(false),
            BkdRewrite::FieldExists => leaf(query, format!("FieldExistsQuery [field={field}]")),
        };
        if as_constant { constant(node) } else { node }
    }

    fn all_docs_have_field(&self, field: &str) -> bool {
        if self.sec.has_dls() {
            return false;
        }
        let Some(seg) = self.segment else {
            return false;
        };
        let live = seg.effective_live_docs(self.sec);
        if !matches!(live, EffectiveLiveDocs::AllLive { .. }) {
            return false;
        }
        let max_doc = live.max_doc();
        let Some(fid) = seg.field_id_by_name(field, self.sec) else {
            return false;
        };
        seg.field_bm25_stats(fid, self.sec)
            .is_some_and(|stats| stats.doc_count == u64::from(max_doc))
            || seg
                .bkd_tree(fid, self.sec)
                .and_then(|bkd| bkd.doc_count_shortcut())
                == Some(max_doc)
            || seg
                .bkd_nd(fid, self.sec)
                .and_then(|bkd| bkd.doc_count_shortcut())
                == Some(max_doc)
    }

    fn bkd_1d_bounds(
        range: &RangeQuery,
        kind: &str,
        bkd_kind: BkdKeyKind,
    ) -> Option<([u8; 8], [u8; 8])> {
        match bkd_kind {
            BkdKeyKind::I64 | BkdKeyKind::DateMillis => {
                let (min, max) = limits(kind);
                let lo = i64::try_from(whole(&range.lower, min, false)?).ok()?;
                let hi = i64::try_from(whole(&range.upper, max, true)?).ok()?;
                if lo > hi {
                    return None;
                }
                let encode = if bkd_kind == BkdKeyKind::DateMillis {
                    encode_date_millis_key
                } else {
                    encode_i64_key
                };
                Some((encode(lo), encode(hi)))
            }
            BkdKeyKind::U64 => {
                let (min, max) = limits(kind);
                let lo = u64::try_from(whole(&range.lower, min, false)?).ok()?;
                let hi = u64::try_from(whole(&range.upper, max, true)?).ok()?;
                if lo > hi {
                    return None;
                }
                Some((encode_u64_key(lo), encode_u64_key(hi)))
            }
            BkdKeyKind::F64 => {
                let lo = encode_f64_key(decimal(&range.lower, kind, false)?)?;
                let hi = encode_f64_key(decimal(&range.upper, kind, true)?)?;
                if lo > hi {
                    return None;
                }
                Some((lo, hi))
            }
        }
    }

    fn bkd_1d_rewrite(
        &self,
        field: &str,
        range: &RangeQuery,
        kind: &str,
        all_segments: bool,
    ) -> Option<BkdRewrite> {
        if self.sec.has_dls() || !self.storage(field).0 {
            return None;
        }
        let segs: &[&dyn SegmentReader] = if let Some(ref seg) = self.segment {
            std::slice::from_ref(seg)
        } else if all_segments {
            self.segments
        } else {
            return None;
        };
        if segs.is_empty() {
            return None;
        }
        let mut saw_points = false;
        let mut all_docs = true;
        for &seg in segs {
            let Some(fid) = seg.field_id_by_name(field, self.sec) else {
                all_docs = false;
                continue;
            };
            let Some(bkd) = seg.bkd_tree(fid, self.sec) else {
                all_docs = false;
                continue;
            };
            let (Some(min_p), Some(max_p)) = (bkd.min_packed(), bkd.max_packed()) else {
                return None;
            };
            let (lo, hi) = Self::bkd_1d_bounds(range, kind, bkd.key_kind())?;
            if min_p < lo || max_p > hi {
                return None;
            }
            saw_points = true;
            let live = seg.effective_live_docs(self.sec);
            if bkd.doc_count_shortcut() != Some(live.max_doc()) {
                all_docs = false;
            }
        }
        if !saw_points {
            return None;
        }
        if all_docs {
            Some(BkdRewrite::MatchAll)
        } else if self.storage(field).1 {
            Some(BkdRewrite::FieldExists)
        } else {
            None
        }
    }

    fn bkd_nd_ip_rewrite(&self, field: &str, lo: Ip, hi: Ip) -> Option<BkdRewrite> {
        if self.sec.has_dls() {
            return None;
        }
        let seg = self.segment?;
        let fid = seg.field_id_by_name(field, self.sec)?;
        let bkd = seg.bkd_nd(fid, self.sec)?;
        if bkd.key_kind() != BkdNdKeyKind::Ip {
            return None;
        }
        let (min_p, max_p) = (bkd.root_min_packed()?, bkd.root_max_packed()?);
        if min_p.len() != 16 || max_p.len() != 16 || min_p < lo.as_slice() || max_p > hi.as_slice()
        {
            return None;
        }
        let live = seg.effective_live_docs(self.sec);
        if bkd.doc_count_shortcut() == Some(live.max_doc()) {
            Some(BkdRewrite::MatchAll)
        } else if self.storage(field).1 {
            Some(BkdRewrite::FieldExists)
        } else {
            None
        }
    }

    fn bkd_nd_geo_box_rewrite(
        &self,
        field: &str,
        min_lat: f64,
        max_lat: f64,
        min_lon: f64,
        max_lon: f64,
    ) -> Option<BkdRewrite> {
        if self.sec.has_dls() || min_lon > max_lon {
            return None;
        }
        let seg = self.segment?;
        let fid = seg.field_id_by_name(field, self.sec)?;
        let bkd = seg.bkd_nd(fid, self.sec)?;
        if bkd.key_kind() != BkdNdKeyKind::GeoPoint {
            return None;
        }
        let (min_p, max_p) = (bkd.root_min_packed()?, bkd.root_max_packed()?);
        if min_p.len() != 8 || max_p.len() != 8 {
            return None;
        }
        let seg_min_lat =
            dequantize_lat(u32::from_be_bytes([min_p[0], min_p[1], min_p[2], min_p[3]]));
        let seg_min_lon =
            dequantize_lon(u32::from_be_bytes([min_p[4], min_p[5], min_p[6], min_p[7]]));
        let seg_max_lat =
            dequantize_lat(u32::from_be_bytes([max_p[0], max_p[1], max_p[2], max_p[3]]));
        let seg_max_lon =
            dequantize_lon(u32::from_be_bytes([max_p[4], max_p[5], max_p[6], max_p[7]]));
        if seg_min_lat < min_lat
            || seg_max_lat > max_lat
            || seg_min_lon < min_lon
            || seg_max_lon > max_lon
        {
            return None;
        }
        let live = seg.effective_live_docs(self.sec);
        if bkd.doc_count_shortcut() == Some(live.max_doc()) {
            Some(BkdRewrite::MatchAll)
        } else if self.storage(field).1 {
            Some(BkdRewrite::FieldExists)
        } else {
            None
        }
    }

    /// The query of the terms at one position.
    fn at_position(&self, field: &str, mut terms: Vec<String>) -> Node {
        if terms.len() == 1 {
            return self.term(&TermQuery {
                field: field.to_owned(),
                value: TermValue::String(terms.remove(0)),
                doc_freq: None,
                boost: 1.0,
            });
        }
        terms.sort_unstable();
        Node::Synonym {
            field: field.to_owned(),
            terms,
        }
    }

    /// The query of a field that takes the whole text as one value.
    fn whole_text(&self, field: &str, text: &str) -> Node {
        self.term(&TermQuery {
            field: field.to_owned(),
            value: TermValue::String(text.to_owned()),
            doc_freq: None,
            boost: 1.0,
        })
    }

    fn match_text(&self, q: &MatchQuery) -> Node {
        self.match_clauses(q, false)
    }

    fn bool_prefix(&self, q: &MatchQuery) -> Node {
        self.match_clauses(q, true)
    }

    fn match_clauses(&self, q: &MatchQuery, last_is_prefix: bool) -> Node {
        if self.kind(&q.field).is_none() && !self.below_flat_object(&q.field) {
            return Node::Nothing(NO_FIELD.to_owned());
        }
        if !self.is_text(&q.field) && q.analyzer.as_deref().is_none_or(|a| a == "keyword") {
            return match &q.fuzzy {
                Some(fuzzy) => {
                    let text = fuzzy_text(&q.field, &q.query, fuzzy.fuzziness);
                    leaf(Query::Match(q.clone()), text)
                }
                None => self.whole_text(&q.field, &q.query),
            };
        }
        let positions = self.positions(&q.field, q.analyzer.as_deref(), &q.query);
        if positions.is_empty() {
            return no_terms(q.zero_terms_query);
        }
        let last = positions.len() - 1;
        let clauses = positions
            .into_iter()
            .enumerate()
            .map(|(at, (_, terms))| match (&q.fuzzy, terms.as_slice()) {
                (_, [term]) if last_is_prefix && at == last => {
                    let prefix = Query::Prefix(quorix_query::PrefixQuery {
                        field: q.field.clone(),
                        value: term.clone(),
                        rewrite: quorix_query::RewriteMode::ConstantScore,
                        boost: 1.0,
                    });
                    self.build(&prefix)
                }
                (Some(fuzzy), [term]) => leaf(
                    Query::match_none(),
                    fuzzy_text(&q.field, term, fuzzy.fuzziness),
                ),
                _ => self.at_position(&q.field, terms),
            })
            .collect();
        text_clauses(clauses, q.operator, q.minimum_should_match.as_ref())
    }

    fn phrase(&self, q: &MatchPhraseQuery) -> Node {
        let query = unboosted(Query::MatchPhrase(q.clone()));
        if self.kind(&q.field).is_none() && !self.below_flat_object(&q.field) {
            return Node::Nothing(NO_FIELD.to_owned());
        }
        if !self.is_text(&q.field) && q.analyzer.as_deref().is_none_or(|a| a == "keyword") {
            return self.whole_text(&q.field, &q.query);
        }
        let mut positions = self.positions(&q.field, q.analyzer.as_deref(), &q.query);
        match positions.len() {
            0 => return no_terms(q.zero_terms_query),
            1 => return self.at_position(&q.field, positions.remove(0).1),
            _ => {}
        }
        self.phrase_node(Phrase {
            field: q.field.clone(),
            positions,
            slop: q.slop,
            prefix: None,
            query,
        })
    }

    fn phrase_node(&self, phrase: Phrase) -> Node {
        if self.kind(&phrase.field).as_deref() != Some("match_only_text") {
            return Node::Phrase(phrase);
        }
        // Without positions the phrase is looked for in the source of the documents.
        let terms: Vec<String> = phrase
            .positions
            .iter()
            .flat_map(|(_, terms)| terms)
            .map(|term| format!("#{}:{term}", phrase.field))
            .collect();
        let query = phrase.query.clone();
        let text = format!(
            "SourceFieldMatchQuery (delegate query: [ {} ], filter query: [ {}])",
            terms.join(" "),
            Node::Phrase(phrase).text()
        );
        leaf(query, text)
    }

    fn phrase_prefix(&self, q: &MatchPhrasePrefixQuery) -> Node {
        let query = unboosted(Query::MatchPhrasePrefix(q.clone()));
        if self.kind(&q.field).is_none() {
            return Node::Nothing(NO_FIELD.to_owned());
        }
        let mut positions = self.positions(&q.field, q.analyzer.as_deref(), &q.query);
        let Some((at, last)) = positions.last().cloned() else {
            return no_terms(q.zero_terms_query);
        };
        let Some(segment) = self.segment else {
            return Node::Phrase(Phrase {
                field: q.field.clone(),
                positions,
                slop: q.slop,
                prefix: Some(q.max_expansions),
                query,
            });
        };
        let mut expanded: Vec<String> = last
            .iter()
            .flat_map(|prefix| {
                prefix_expansions(segment, self.sec, &q.field, prefix, q.max_expansions)
            })
            .collect();
        expanded.dedup();
        positions.pop();
        if positions.is_empty() {
            let terms = expanded
                .into_iter()
                .map(|term| (Occur::Should, self.at_position(&q.field, vec![term])))
                .collect();
            return Node::Bool {
                clauses: terms,
                required: 0,
            };
        }
        if expanded.is_empty() {
            let rest = if positions.len() == 1 {
                self.at_position(&q.field, positions.remove(0).1)
            } else {
                let words: Vec<&str> = q.query.split_whitespace().collect();
                let known = words[..words.len().saturating_sub(1)].join(" ");
                Node::Phrase(Phrase {
                    field: q.field.clone(),
                    positions,
                    slop: q.slop,
                    prefix: None,
                    query: Query::MatchPhrase(MatchPhraseQuery {
                        field: q.field.clone(),
                        query: known,
                        slop: q.slop,
                        analyzer: q.analyzer.clone(),
                        zero_terms_query: ZeroTermsQuery::None,
                        boost: 1.0,
                    }),
                })
            };
            return Node::Bool {
                clauses: vec![
                    (Occur::Must, rest),
                    (Occur::Must, Node::Never(NO_PREFIX.to_owned())),
                ],
                required: 0,
            };
        }
        positions.push((at, expanded));
        Node::Phrase(Phrase {
            field: q.field.clone(),
            positions,
            slop: q.slop,
            prefix: None,
            query,
        })
    }

    fn multi_match(&self, q: &MultiMatchQuery) -> Node {
        let expanded: Vec<String>;
        let specs = if q.fields.is_empty() || q.fields.iter().any(|f| f.contains(['*', '?'])) {
            expanded = quorix_query::expand_fields(&q.fields, self.segments, self.sec)
                .unwrap_or_default()
                .into_iter()
                .map(|f| format!("{}^{}", f.name, f.boost))
                .collect();
            &expanded
        } else {
            &q.fields
        };
        let fields: Vec<(&str, f32)> = specs
            .iter()
            .map(|spec| match spec.rsplit_once('^') {
                Some((name, boost)) => (name, boost.parse().unwrap_or(1.0)),
                None => (spec.as_str(), 1.0),
            })
            .collect();
        if q.query_type == MultiMatchType::CrossFields && fields.len() > 1 {
            return self.cross_fields(q, &fields);
        }
        let mut queries: Vec<Node> = fields
            .into_iter()
            .map(|(field, boost)| {
                let as_match = || MatchQuery {
                    operator: q.operator,
                    minimum_should_match: q.minimum_should_match.clone(),
                    analyzer: q.analyzer.clone(),
                    zero_terms_query: q.zero_terms_query,
                    fuzzy: q.fuzzy.clone(),
                    ..match_query(field, &q.query)
                };
                let node = match q.query_type {
                    MultiMatchType::Phrase => self.phrase(&MatchPhraseQuery {
                        field: field.to_owned(),
                        query: q.query.clone(),
                        slop: q.slop,
                        analyzer: q.analyzer.clone(),
                        zero_terms_query: q.zero_terms_query,
                        boost: 1.0,
                    }),
                    MultiMatchType::PhrasePrefix => self.phrase_prefix(&MatchPhrasePrefixQuery {
                        field: field.to_owned(),
                        query: q.query.clone(),
                        slop: q.slop,
                        max_expansions: q.max_expansions,
                        analyzer: q.analyzer.clone(),
                        zero_terms_query: q.zero_terms_query,
                        boost: 1.0,
                    }),
                    MultiMatchType::BoolPrefix => self.bool_prefix(&as_match()),
                    _ => self.match_text(&as_match()),
                };
                self.boosted(node, boost)
            })
            .collect();
        if queries.len() == 1 {
            return queries.remove(0);
        }
        let tie_breaker = match q.query_type {
            MultiMatchType::MostFields | MultiMatchType::BoolPrefix => 1.0,
            _ => q.tie_breaker,
        };
        Node::DisMax {
            queries,
            tie_breaker,
        }
    }

    fn cross_fields(&self, q: &MultiMatchQuery, fields: &[(&str, f32)]) -> Node {
        let tie_breaker = q.tie_breaker;
        if let (Some(plan), Some(segment)) = (self.plan, self.segment) {
            let Some((terms, _)) = cross_fields_terms(q, plan, segment, self.sec, self.analyzers)
            else {
                return self.other(
                    &Query::MultiMatch(q.clone()),
                    format!("cross_fields({})", q.query),
                );
            };
            let mut clauses = Vec::new();
            for term in terms {
                for _ in 0..term.count {
                    clauses.push(Node::DisMax {
                        queries: term
                            .fields
                            .iter()
                            .map(|q| self.boosted(self.term(q), q.boost))
                            .collect(),
                        tie_breaker,
                    });
                }
            }
            return text_clauses(clauses, q.operator, q.minimum_should_match.as_ref());
        }
        let Some((first, _)) = fields.first() else {
            return Node::Nothing(NO_FIELD.to_owned());
        };
        let clauses = self
            .positions(first, q.analyzer.as_deref(), &q.query)
            .into_iter()
            .flat_map(|(_, terms)| terms)
            .map(|term| Node::Blended {
                terms: fields
                    .iter()
                    .map(|(field, boost)| ((*field).to_owned(), term.clone(), *boost))
                    .collect(),
                rewritten: Box::new(Node::NotNested),
            })
            .collect::<Vec<_>>();
        if clauses.is_empty() {
            return no_terms(q.zero_terms_query);
        }
        text_clauses(clauses, q.operator, q.minimum_should_match.as_ref())
    }

    fn combined_fields(&self, q: &CombinedFieldsQuery) -> Node {
        let fields: Vec<(String, f32)> = q
            .fields
            .iter()
            .map(|spec| match spec.rsplit_once('^') {
                Some((name, boost)) => (name.to_owned(), boost.parse().unwrap_or(1.0)),
                None => (spec.clone(), 1.0),
            })
            .collect();
        let Some((first, _)) = fields.first() else {
            return Node::Nothing(NO_FIELD.to_owned());
        };
        let mut terms: Vec<String> = Vec::new();
        for (_, group) in self.positions(first, None, &q.query) {
            for term in group {
                if !terms.contains(&term) {
                    terms.push(term);
                }
            }
        }
        if terms.is_empty() {
            return no_terms(q.zero_terms_query);
        }
        let clauses = terms
            .into_iter()
            .map(|term| Node::Bool {
                clauses: vec![(
                    Occur::Should,
                    Node::Combined {
                        query: q.clone(),
                        term,
                        fields: fields.clone(),
                    },
                )],
                required: 0,
            })
            .collect();
        text_clauses(clauses, q.operator, q.minimum_should_match.as_ref())
    }

    fn bool_query(&self, q: &BoolQuery) -> Node {
        let mut clauses = Vec::new();
        for (occur, queries) in [
            (Occur::Must, &q.must),
            (Occur::MustNot, &q.must_not),
            (Occur::Should, &q.should),
            (Occur::Filter, &q.filter),
        ] {
            clauses.extend(queries.iter().map(|q| (occur, self.build(q))));
        }
        if clauses.is_empty() {
            return Node::All(true);
        }
        if clauses.iter().all(|(o, _)| *o == Occur::MustNot) {
            clauses.push((Occur::Filter, Node::All(false)));
        }
        Node::Bool {
            clauses,
            required: q
                .minimum_should_match
                .as_ref()
                .map_or(0, |m| m.resolve(q.should.len())),
        }
    }

    fn boosting(&self, q: &BoostingQuery) -> Node {
        let negative = self.build(&q.negative);
        Node::Boosting {
            query: q.clone(),
            positive: Box::new(self.build(&q.positive)),
            negative_text: negative.text(),
            negative: Box::new(negative),
        }
    }

    fn function_score(&self, q: &FunctionScoreQuery) -> Node {
        Node::FunctionScore {
            query: q.clone(),
            inner: Box::new(self.build(&q.query)),
            filters: q
                .functions
                .iter()
                .map(|f| f.filter.as_ref().map(|q| self.build(q)))
                .collect(),
        }
    }

    fn terms_set(&self, q: &TermsSetQuery) -> Node {
        let mut query = q.clone();
        query.boost = 1.0;
        Node::Covering {
            query,
            terms: q
                .terms
                .iter()
                .map(|term| self.whole_text(&q.field, term))
                .collect(),
        }
    }

    fn span(&self, q: &SpanQuery) -> Node {
        // One term is a term query with the score of a span.
        let mut query = q.clone();
        if query.boost() != 0.0 {
            query.multiply_boost(1.0 / query.boost());
        }
        let mut expanded = query.clone();
        if self.segment.is_some() {
            self.expand_span(&mut expanded);
        }
        Node::Span { query, expanded }
    }

    /// Replaces the patterns of a span query by the terms they stand for.
    fn expand_span(&self, q: &mut SpanQuery) {
        match q {
            SpanQuery::Term(_) => {}
            SpanQuery::Near(q) => q.clauses.iter_mut().for_each(|q| self.expand_span(q)),
            SpanQuery::Or(q) => q.clauses.iter_mut().for_each(|q| self.expand_span(q)),
            SpanQuery::Not(q) => {
                self.expand_span(&mut q.include);
                self.expand_span(&mut q.exclude);
            }
            SpanQuery::First(q) => self.expand_span(&mut q.inner),
            SpanQuery::Containing(q) => {
                self.expand_span(&mut q.little);
                self.expand_span(&mut q.big);
            }
            SpanQuery::Within(q) => {
                self.expand_span(&mut q.little);
                self.expand_span(&mut q.big);
            }
            SpanQuery::FieldMasking(q) => self.expand_span(&mut q.inner),
            SpanQuery::Multi(multi) => {
                if let Some(segment) = self.segment
                    && let Some(expanded) =
                        quorix_query::explain_parts::span_expansion(multi, segment, self.sec)
                {
                    *q = expanded;
                }
            }
        }
    }

    fn intervals(&self, q: &IntervalsQuery) -> Node {
        let analyzer = self.analyzer(&q.field, None);
        let mut query = q.clone();
        query.boost = 1.0;
        Node::Intervals {
            source: interval_text(&q.rule, self.analyzers, &analyzer),
            query,
        }
    }

    fn geo_box(&self, q: &GeoBoundingBoxQuery, query: Query) -> Node {
        let lat = (
            geo_step(q.bottom_right.lat, 180.0, true),
            geo_step(q.top_left.lat, 180.0, false),
        );
        let lon = (
            geo_step(q.top_left.lon, 360.0, true),
            geo_step(q.bottom_right.lon, 360.0, false),
        );
        if let Some(rw) = self.bkd_nd_geo_box_rewrite(&q.field, lat.0, lat.1, lon.0, lon.1) {
            return self.rewrite_node(rw, &q.field, query, false);
        }
        let index = format!(
            "{}:[{} TO {}],[{} TO {}]",
            q.field,
            double(lat.0),
            double(lat.1),
            double(lon.0),
            double(lon.1)
        );
        let doc_values = format!(
            "{}:box(minLat={}, maxLat={}, minLon={}, maxLon={})",
            q.field,
            double(lat.0),
            double(lat.1),
            double(lon.0),
            double(lon.1)
        );
        self.two_ways(query, &q.field, index, doc_values, false)
    }

    /// Name of the join field.
    fn join_field(&self) -> String {
        if let Some(mapping) = self.mapping
            && let Some((name, _)) = mapping.fields.iter().find(|(_, f)| f.join.is_some())
        {
            return name.clone();
        }
        self.segment
            .and_then(|s| quorix_query::explain_parts::join_parts(s, self.sec, 0, "").ok())
            .map(|parts| parts.field)
            .unwrap_or_default()
    }

    /// Name of the join field and the parent relation of `child`.
    fn join_of_child(&self, child: &str) -> (String, String) {
        let mapped = self.mapping.and_then(|mapping| {
            mapping.fields.iter().find_map(|(name, f)| {
                f.join
                    .as_ref()?
                    .relations
                    .iter()
                    .find_map(|(parent, children)| {
                        children
                            .iter()
                            .any(|c| c == child)
                            .then(|| (name.clone(), parent.clone()))
                    })
            })
        });
        mapped.unwrap_or_else(|| {
            self.segment
                .and_then(|s| quorix_query::explain_parts::join_parts(s, self.sec, 0, child).ok())
                .map(|parts| (parts.field, parts.parent_of_type.unwrap_or_default()))
                .unwrap_or_default()
        })
    }
}

fn no_terms(zero_terms: ZeroTermsQuery) -> Node {
    match zero_terms {
        ZeroTermsQuery::All => Node::All(false),
        ZeroTermsQuery::None => Node::Nothing(NO_TERMS.to_owned()),
    }
}

fn ids(values: &[String], query: Query) -> Node {
    let mut terms: Vec<Vec<u8>> = values.iter().map(|id| id_term(id)).collect();
    terms.sort_unstable();
    terms.dedup();
    let terms: Vec<String> = terms.iter().map(|term| hex(term)).collect();
    leaf(query, format!("_id:({})", terms.join(" ")))
}

/// `TermRangeQuery.toString`
fn term_range(q: &RangeQuery) -> String {
    let (open, lo) = match &q.lower {
        RangeBound::Unbounded => ('[', "*".to_owned()),
        RangeBound::Included(v) => ('[', v.as_keyword_string().into_owned()),
        RangeBound::Excluded(v) => ('{', v.as_keyword_string().into_owned()),
    };
    let (hi, close) = match &q.upper {
        RangeBound::Unbounded => ("*".to_owned(), ']'),
        RangeBound::Included(v) => (v.as_keyword_string().into_owned(), ']'),
        RangeBound::Excluded(v) => (v.as_keyword_string().into_owned(), '}'),
    };
    format!("{}:{open}{lo} TO {hi}{close}", q.field)
}

/// The number that a latitude or longitude is stored as.
fn geo_step(value: f64, span: f64, up: bool) -> f64 {
    let step = span / 4_294_967_296.0;
    let max = f64::from(i32::MAX);
    let code = if up {
        (value / step).ceil()
    } else {
        (value / step).floor()
    };
    code.min(max) * step
}

fn geo_distance(q: &GeoDistanceQuery, query: Query) -> Node {
    let (lat, lon) = (double(q.point.lat), double(q.point.lon));
    let meters = double(q.distance_meters);
    let index = format!("{}:{lat},{lon} +/- {meters} meters", q.field);
    let doc_values = format!(
        "{}:INTERSECTS:geometries([Circle([{lat},{lon}] radius = {meters} meters)])",
        q.field
    );
    Node::Leaf(ConstantLeaf {
        shown: Some(doc_values.clone()),
        ..ConstantLeaf::new(query, both(&index, &doc_values))
    })
}

fn geo_polygon(q: &GeoPolygonQuery, query: Query) -> Node {
    let mut points = q.points.clone();
    if points.first() != points.last()
        && let Some(first) = points.first().copied()
    {
        points.push(first);
    }
    let points: String = points
        .iter()
        .map(|p| format!("[{}, {}] ", double(p.lat), double(p.lon)))
        .collect();
    let index = format!("LatLonPointQuery: field={}:[Polygon{points},]", q.field);
    let doc_values = format!("{}:INTERSECTS:geometries([Polygon{points}])", q.field);
    Node::Leaf(ConstantLeaf {
        shown: Some(doc_values.clone()),
        ..ConstantLeaf::new(query, both(&index, &doc_values))
    })
}

/// Fields a span query reads.
fn span_fields(q: &SpanQuery) -> Vec<String> {
    match q {
        SpanQuery::Near(q) => q.clauses.iter().flat_map(span_fields).collect(),
        SpanQuery::Or(q) => q.clauses.iter().flat_map(span_fields).collect(),
        SpanQuery::Not(q) => [span_fields(&q.include), span_fields(&q.exclude)].concat(),
        SpanQuery::First(q) => span_fields(&q.inner),
        SpanQuery::Containing(q) => [span_fields(&q.little), span_fields(&q.big)].concat(),
        SpanQuery::Within(q) => [span_fields(&q.little), span_fields(&q.big)].concat(),
        SpanQuery::FieldMasking(q) => {
            let mut fields = span_fields(&q.inner);
            fields.push(q.field.clone());
            fields
        }
        SpanQuery::Term(_) | SpanQuery::Multi(_) => vec![q.field().to_owned()],
    }
}

/// Whether a rule reads another field that is hidden.
fn interval_fields(rule: &IntervalRule, hidden: &dyn Fn(&str) -> bool) -> bool {
    let named = |field: &Option<String>| field.as_deref().is_some_and(hidden);
    let filtered = |filter: &Option<Box<quorix_query::IntervalFilter>>| {
        use quorix_query::IntervalFilter as F;
        filter.as_deref().is_some_and(|filter| match filter {
            F::After(r)
            | F::Before(r)
            | F::ContainedBy(r)
            | F::Containing(r)
            | F::NotContainedBy(r)
            | F::NotContaining(r)
            | F::Overlapping(r)
            | F::NotOverlapping(r) => interval_fields(r, hidden),
            F::Script(_) => false,
        })
    };
    match rule {
        IntervalRule::Match(r) => named(&r.use_field) || filtered(&r.filter),
        IntervalRule::Prefix(r) => named(&r.use_field),
        IntervalRule::Wildcard(r) => named(&r.use_field),
        IntervalRule::Fuzzy(r) => named(&r.use_field),
        IntervalRule::Regexp(r) => named(&r.use_field),
        IntervalRule::AllOf(r) => {
            r.intervals.iter().any(|r| interval_fields(r, hidden)) || filtered(&r.filter)
        }
        IntervalRule::AnyOf(r) => {
            r.intervals.iter().any(|r| interval_fields(r, hidden)) || filtered(&r.filter)
        }
    }
}
