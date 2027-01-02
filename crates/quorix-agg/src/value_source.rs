//! Value sources that a stored `field` cannot express: `script`, a `missing` replacement the
//! aggregation does not apply itself, and the `value_type` hint.
//!
//! The values of such a source are computed once per segment into an in-memory column. The tree
//! is rewritten to read that column as a field of an [`OverlaySegment`], so every aggregation
//! reads script results and replacements exactly like a stored field, with its own sub
//! aggregations, ordering and formatting.

use std::sync::Arc;

use jiff::tz::TimeZone;
use quorix_common::{FieldId, InternalSystemPrivilege, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{
    ColumnKind, MemoryColumn, OverlayColumn, OverlaySegment, ScopedDocValues, SegmentReader,
};
use quorix_painless::ScriptContext;
use quorix_query::{
    CompiledSearchScript, MICRO_BATCH_DOCS, ScriptParam, ScriptSpec, ScriptValue,
    SegmentDocValuesBridge, SelectionMask,
};

use crate::ast::{AggKind, AggSpec, AggTree, CompositeSourceSpec, MetricAggSpec, ValueSourceExt};
use crate::field_names as names;
use crate::traits::{AggContext, AggMemoryTracker};

/// Marks the name of a column built here, so it cannot clash with a mapped field.
const COLUMN_PREFIX: &str = "\u{1}value_source:";

/// Parameter that carries `_value` into a script.
const VALUE_PARAM: &str = "__value_source_value";

/// What an aggregation reads from a value source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expect {
    /// Numbers (a date column stays a date).
    Numeric,
    /// Dates as epoch milliseconds.
    Date,
    /// Terms: strings, unless the field holds something else.
    Terms,
    /// Whatever the values are.
    Any,
    /// Points of a `geo_point` field.
    Geo,
}

/// Type of the values of a built column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    Long,
    Double,
    Date,
    Keyword,
    Bool,
    /// Packed coordinates, as a `geo_point` column holds them.
    Geo,
}

/// A value of a document before it is stored in its column.
#[derive(Debug, Clone)]
enum Raw {
    Long(i64),
    Double(f64),
    Text(String),
    Bool(bool),
    /// A point packed like the doc values of a `geo_point` field.
    Packed(u64),
}

/// One column to build for every segment.
struct ColumnDef {
    name: String,
    field: Option<String>,
    script: Option<ScriptSpec>,
    uses_value: bool,
    missing: Option<serde_json::Value>,
    hint: Option<Target>,
    expect: Expect,
}

/// The tree and the segments an aggregation runs on after its value sources were resolved.
pub(crate) struct Prepared {
    pub(crate) tree: AggTree,
    pub(crate) segments: Vec<Arc<dyn SegmentReader>>,
}

/// Resolves the value sources of `tree`; `None` when every aggregation reads plain fields.
///
/// `fill_mask` selects the documents of a segment that are matched; columns are computed for
/// those, or for all live documents when the tree looks at documents the query did not match.
pub(crate) fn prepare<F>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    tracker: &mut AggMemoryTracker<'_>,
    ctx: AggContext<'_>,
    fill_mask: &mut F,
) -> QuorixResult<Option<Prepared>>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    if !has_value_sources(tree) {
        return Ok(None);
    }
    let mut defs = Vec::new();
    let rewritten = rewrite_tree(tree, segments, sec, &mut defs)?;
    if defs.is_empty() {
        return Ok(None);
    }
    let all_docs = looks_beyond_matches(tree);
    let mut out: Vec<Arc<dyn SegmentReader>> = Vec::with_capacity(segments.len());
    for (seg_idx, segment) in segments.iter().enumerate() {
        let token = InternalSystemPrivilege::acquire_audited_internal("quorix-agg::value_source");
        let max_doc = segment.doc_count_internal(&token);
        let docs = if all_docs {
            Docs::All
        } else {
            Docs::matched(seg_idx, max_doc, fill_mask)
        };
        let mut columns = Vec::with_capacity(defs.len());
        for (at, def) in defs.iter().enumerate() {
            let column = build_column(
                segment.as_ref(),
                sec,
                def,
                &docs,
                max_doc,
                at,
                ctx.cancel(),
                &|doc| ctx.score(seg_idx, doc),
            )?;
            tracker.reserve(column.column.heap_bytes() as u64)?;
            columns.push(column);
        }
        out.push(Arc::new(OverlaySegment::new(Arc::clone(segment), columns)));
    }
    Ok(Some(Prepared {
        tree: rewritten,
        segments: out,
    }))
}

fn has_value_sources(tree: &AggTree) -> bool {
    tree.iter().any(|(_, spec)| {
        spec.value_sources
            .iter()
            .any(|ext| ext.script.is_some() || ext.missing.is_some() || ext.value_type.is_some())
            || has_value_sources(&spec.sub_aggs)
    })
}

/// Whether some aggregation of the tree reads documents the query did not match.
fn looks_beyond_matches(tree: &AggTree) -> bool {
    tree.iter().any(|(_, spec)| {
        matches!(
            spec.kind,
            AggKind::Global(_)
                | AggKind::Nested(_)
                | AggKind::ReverseNested(_)
                | AggKind::Children(_)
                | AggKind::Parent(_)
        ) || looks_beyond_matches(&spec.sub_aggs)
    })
}

/// Documents a column is computed for.
enum Docs {
    All,
    Matched(Vec<u64>),
}

impl Docs {
    fn matched<F>(seg_idx: usize, max_doc: u32, fill_mask: &mut F) -> Self
    where
        F: FnMut(usize, u32, &mut SelectionMask),
    {
        let mut words = vec![0_u64; (max_doc as usize).div_ceil(64)];
        let mut base = 0_u32;
        while base < max_doc {
            let mut mask = SelectionMask::new_empty();
            fill_mask(seg_idx, base, &mut mask);
            mask.for_each_active(|rel| {
                let doc = base + u32::from(rel);
                if let Some(word) = words.get_mut((doc / 64) as usize) {
                    *word |= 1_u64 << (doc % 64);
                }
            });
            let Some(next) = base.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base = next;
        }
        Self::Matched(words)
    }

    fn contains(&self, doc: u32) -> bool {
        match self {
            Self::All => true,
            Self::Matched(words) => words
                .get((doc / 64) as usize)
                .is_some_and(|w| w & (1_u64 << (doc % 64)) != 0),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Planning

fn rewrite_tree(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    defs: &mut Vec<ColumnDef>,
) -> QuorixResult<AggTree> {
    let mut out = AggTree::new();
    for (name, spec) in tree.iter() {
        let mut copy = AggSpec {
            kind: spec.kind.clone(),
            sub_aggs: AggTree::new(),
            meta: None,
            // Only the output `format` stays: the rest is resolved into the columns.
            value_sources: spec
                .value_sources
                .iter()
                .filter(|ext| ext.format.is_some())
                .map(|ext| ValueSourceExt {
                    slot: ext.slot,
                    format: ext.format.clone(),
                    ..ValueSourceExt::default()
                })
                .collect(),
        };
        for ext in &spec.value_sources {
            if let Some(def) = plan_column(&copy.kind, ext, defs.len(), segments, sec)? {
                set_slot_field(&mut copy.kind, ext.slot, &def.name);
                defs.push(def);
            }
        }
        copy.sub_aggs = rewrite_tree(&spec.sub_aggs, segments, sec, defs)?;
        out.insert(name.clone(), copy);
    }
    Ok(out)
}

fn plan_column(
    kind: &AggKind,
    ext: &ValueSourceExt,
    index: usize,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> QuorixResult<Option<ColumnDef>> {
    let field = slot_field(kind, ext.slot).filter(|f| !f.is_empty());
    let mut hint = ext.value_type.as_deref().and_then(target_of_hint);
    if hint.is_none()
        && ext.script.is_some()
        && let Some(name) = &field
    {
        // A script over a numeric field yields numbers, which terms report as doubles.
        let numeric = segments.iter().find_map(|s| {
            let fid = s.field_id_by_name(name, sec)?;
            s.field_info(fid, sec).map(|info| {
                matches!(
                    info.field_type.as_str(),
                    "long"
                        | "integer"
                        | "short"
                        | "byte"
                        | "double"
                        | "float"
                        | "half_float"
                        | "scaled_float"
                )
            })
        });
        if numeric == Some(true) {
            hint = Some(Target::Double);
        }
    }
    let wants_missing = ext
        .missing
        .as_ref()
        .is_some_and(|m| missing_needs_column(kind, m));
    let wants_string_hint = ext.script.is_none()
        && hint == Some(Target::Keyword)
        && field.as_deref().is_some_and(|f| {
            segments.iter().any(|s| {
                s.field_id_by_name(f, sec)
                    .and_then(|fid| s.doc_values(fid, sec))
                    .is_some_and(|dv| dv.column_kind() != ColumnKind::SortedKeyword)
            })
        });
    if ext.script.is_none()
        && matches!(hint, Some(Target::Long | Target::Double | Target::Date))
        && let Some(name) = &field
    {
        let keyword = segments.iter().find_map(|s| {
            let fid = s.field_id_by_name(name, sec)?;
            let dv = s.doc_values(fid, sec)?;
            (dv.column_kind() == ColumnKind::SortedKeyword).then(|| {
                s.field_info(fid, sec)
                    .map_or_else(String::new, |info| info.field_type.clone())
            })
        });
        if let Some(type_name) = keyword {
            return Err(QuorixError::IllegalArgument {
                reason: format!("Expected numeric type on field [{name}], but got [{type_name}]"),
            });
        }
    }
    if ext.script.is_none() && !wants_missing && !wants_string_hint {
        return Ok(None);
    }
    let Some(expect) = expect_of(kind, ext.slot) else {
        let parameter = if ext.script.is_some() {
            "script"
        } else {
            "missing"
        };
        return Err(names::unsupported(agg_type_name(kind), parameter));
    };
    if expect == Expect::Geo && ext.script.is_some() {
        return Err(names::unsupported(agg_type_name(kind), "script"));
    }
    let (script, uses_value) = match &ext.script {
        Some(spec) => {
            let (source, used) = rewrite_value_references(&spec.source);
            let mut spec = spec.clone();
            spec.source = source;
            (Some(spec), used && field.is_some())
        }
        None => (None, false),
    };
    Ok(Some(ColumnDef {
        name: format!("{COLUMN_PREFIX}{index}"),
        field,
        script,
        uses_value,
        missing: ext.missing.clone(),
        hint,
        expect,
    }))
}

fn target_of_hint(hint: &str) -> Option<Target> {
    match hint {
        "string" | "ip" => Some(Target::Keyword),
        "long" | "integer" | "short" | "byte" | "number" | "numeric" | "unsigned_long" => {
            Some(Target::Long)
        }
        "double" | "float" => Some(Target::Double),
        "date" => Some(Target::Date),
        "boolean" => Some(Target::Bool),
        _ => None,
    }
}

/// Whether the aggregation cannot apply this `missing` itself.
fn missing_needs_column(kind: &AggKind, missing: &serde_json::Value) -> bool {
    let numeric = match missing {
        serde_json::Value::Number(_) => true,
        serde_json::Value::String(s) => s.trim().parse::<f64>().is_ok(),
        _ => false,
    };
    match kind {
        AggKind::Metric(
            MetricAggSpec::Percentiles(_)
            | MetricAggSpec::PercentileRanks(_)
            | MetricAggSpec::MedianAbsoluteDeviation(_),
        )
        | AggKind::RareTerms(_)
        | AggKind::SignificantTerms(_)
        | AggKind::Missing(_)
        | AggKind::DiversifiedSampler(_)
        | AggKind::GeoDistance(_)
        | AggKind::GeohashGrid(_)
        | AggKind::GeotileGrid(_)
        | AggKind::GeohexGrid(_)
        | AggKind::Metric(MetricAggSpec::GeoBounds(_) | MetricAggSpec::GeoCentroid(_)) => true,
        AggKind::Metric(_) | AggKind::Histogram(_) | AggKind::Range(_) => !numeric,
        _ => false,
    }
}

fn expect_of(kind: &AggKind, slot: u32) -> Option<Expect> {
    match kind {
        AggKind::Composite(s) => match &s.sources.get(slot as usize)?.spec {
            CompositeSourceSpec::Terms(_) => Some(Expect::Terms),
            CompositeSourceSpec::Histogram(_) => Some(Expect::Numeric),
            CompositeSourceSpec::DateHistogram(_) => Some(Expect::Date),
            CompositeSourceSpec::GeotileGrid(_) => None,
        },
        AggKind::Metric(m) => match m {
            MetricAggSpec::Avg(_)
            | MetricAggSpec::Sum(_)
            | MetricAggSpec::Min(_)
            | MetricAggSpec::Max(_)
            | MetricAggSpec::Stats(_)
            | MetricAggSpec::ExtendedStats(_)
            | MetricAggSpec::WeightedAvg(_)
            | MetricAggSpec::Percentiles(_)
            | MetricAggSpec::PercentileRanks(_)
            | MetricAggSpec::MedianAbsoluteDeviation(_)
            | MetricAggSpec::VariableWidthHistogram(_) => Some(Expect::Numeric),
            MetricAggSpec::ValueCount(_) | MetricAggSpec::Cardinality(_) => Some(Expect::Any),
            MetricAggSpec::GeoBounds(_) | MetricAggSpec::GeoCentroid(_) => Some(Expect::Geo),
            _ => None,
        },
        AggKind::Terms(_)
        | AggKind::MultiTerms(_)
        | AggKind::RareTerms(_)
        | AggKind::SignificantTerms(_)
        | AggKind::DiversifiedSampler(_) => Some(Expect::Terms),
        AggKind::Histogram(_) | AggKind::Range(_) => Some(Expect::Numeric),
        AggKind::DateHistogram(_) | AggKind::AutoDateHistogram(_) | AggKind::DateRange(_) => {
            Some(Expect::Date)
        }
        AggKind::Missing(_) => Some(Expect::Any),
        AggKind::GeoDistance(_)
        | AggKind::GeohashGrid(_)
        | AggKind::GeotileGrid(_)
        | AggKind::GeohexGrid(_) => Some(Expect::Geo),
        _ => None,
    }
}

fn agg_type_name(kind: &AggKind) -> &'static str {
    match kind {
        AggKind::Metric(m) => m.type_name(),
        AggKind::Terms(_) => "terms",
        AggKind::MultiTerms(_) => "multi_terms",
        AggKind::RareTerms(_) => "rare_terms",
        AggKind::SignificantTerms(_) => "significant_terms",
        AggKind::Histogram(_) => "histogram",
        AggKind::DateHistogram(_) => "date_histogram",
        AggKind::AutoDateHistogram(_) => "auto_date_histogram",
        AggKind::Range(_) => "range",
        AggKind::DateRange(_) => "date_range",
        AggKind::IpRange(_) => "ip_range",
        AggKind::Composite(_) => "composite",
        AggKind::Missing(_) => "missing",
        AggKind::DiversifiedSampler(_) => "diversified_sampler",
        AggKind::GeoDistance(_) => "geo_distance",
        AggKind::GeohashGrid(_) => "geohash_grid",
        AggKind::GeotileGrid(_) => "geotile_grid",
        AggKind::GeohexGrid(_) => "geohex_grid",
        _ => "aggregation",
    }
}

pub(crate) fn slot_field(kind: &AggKind, slot: u32) -> Option<String> {
    let mut copy = kind.clone();
    slot_field_mut(&mut copy, slot).map(|f| f.clone())
}

fn slot_field_mut(kind: &mut AggKind, slot: u32) -> Option<&mut String> {
    match kind {
        AggKind::Metric(m) => match m {
            MetricAggSpec::Avg(s)
            | MetricAggSpec::Sum(s)
            | MetricAggSpec::Min(s)
            | MetricAggSpec::Max(s)
            | MetricAggSpec::ValueCount(s)
            | MetricAggSpec::Stats(s) => Some(&mut s.field),
            MetricAggSpec::ExtendedStats(s) => Some(&mut s.field_spec.field),
            MetricAggSpec::WeightedAvg(s) => Some(if slot == 0 {
                &mut s.value.field
            } else {
                &mut s.weight.field
            }),
            MetricAggSpec::Cardinality(s) => Some(&mut s.field),
            MetricAggSpec::Percentiles(s) => Some(&mut s.field),
            MetricAggSpec::PercentileRanks(s) => Some(&mut s.field),
            MetricAggSpec::MedianAbsoluteDeviation(s) => Some(&mut s.field),
            MetricAggSpec::VariableWidthHistogram(s) => Some(&mut s.field),
            MetricAggSpec::GeoBounds(s) => Some(&mut s.field),
            MetricAggSpec::GeoCentroid(s) => Some(&mut s.field),
            _ => None,
        },
        AggKind::Terms(s) => Some(&mut s.field),
        AggKind::MultiTerms(s) => s.terms.get_mut(slot as usize).map(|t| &mut t.field),
        AggKind::RareTerms(s) => Some(&mut s.field),
        AggKind::SignificantTerms(s) => Some(&mut s.field),
        AggKind::Histogram(s) => Some(&mut s.field),
        AggKind::DateHistogram(s) => Some(&mut s.field),
        AggKind::AutoDateHistogram(s) => Some(&mut s.field),
        AggKind::Range(s) => Some(&mut s.field),
        AggKind::DateRange(s) => Some(&mut s.field),
        AggKind::IpRange(s) => Some(&mut s.field),
        AggKind::Missing(s) => Some(&mut s.field),
        AggKind::GeoDistance(s) => Some(&mut s.field),
        AggKind::GeohashGrid(s) => Some(&mut s.field),
        AggKind::GeotileGrid(s) => Some(&mut s.field),
        AggKind::GeohexGrid(s) => Some(&mut s.field),
        AggKind::Composite(s) => s
            .sources
            .get_mut(slot as usize)
            .map(|src| match &mut src.spec {
                CompositeSourceSpec::Terms(t) => &mut t.field,
                CompositeSourceSpec::Histogram(t) => &mut t.field,
                CompositeSourceSpec::DateHistogram(t) => &mut t.field,
                CompositeSourceSpec::GeotileGrid(t) => &mut t.field,
            }),
        _ => None,
    }
}

pub(crate) fn set_slot_field(kind: &mut AggKind, slot: u32, name: &str) {
    if let AggKind::DiversifiedSampler(s) = kind {
        s.field = Some(name.to_owned());
    } else if let Some(field) = slot_field_mut(kind, slot) {
        name.clone_into(field);
    }
}

/// Replaces the `_value` of a value script by the parameter that carries it; whether the script
/// uses `_value` at all is returned too.
fn rewrite_value_references(source: &str) -> (String, bool) {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len() + 16);
    let mut used = false;
    let mut quote: Option<u8> = None;
    let mut i = 0;
    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$';
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            quote = Some(b);
            out.push(b as char);
            i += 1;
            continue;
        }
        let word = b"_value";
        let starts = bytes[i..].starts_with(word)
            && (i == 0 || !(ident(bytes[i - 1]) || bytes[i - 1] == b'.'))
            && bytes.get(i + word.len()).is_none_or(|n| !ident(*n));
        if starts {
            used = true;
            out.push_str("params.");
            out.push_str(VALUE_PARAM);
            i += word.len();
            continue;
        }
        // Multi-byte characters are copied whole.
        let ch_len = utf8_len(b);
        out.push_str(&source[i..i + ch_len]);
        i += ch_len;
    }
    (out, used)
}

const fn utf8_len(first: u8) -> usize {
    match first {
        0..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        _ => 4,
    }
}

// ---------------------------------------------------------------------------------------------
// Building

fn script_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::AggregationExecution {
        reason: reason.into(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_column(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    def: &ColumnDef,
    docs: &Docs,
    max_doc: u32,
    at: usize,
    cancel: Option<&quorix_common::CancellationToken>,
    score_of: &dyn Fn(u32) -> f32,
) -> QuorixResult<OverlayColumn> {
    let field_id = def
        .field
        .as_deref()
        .and_then(|f| segment.field_id_by_name(f, sec));
    let field_dv = field_id.and_then(|fid| segment.agg_doc_values(fid, sec));
    let source_kind = field_dv.as_ref().map(ScopedDocValues::column_kind);
    let date_format = field_id.and_then(|fid| segment.date_format(fid, sec));
    let live = segment.effective_live_docs(sec);

    let mut compiled = match &def.script {
        Some(spec) => Some(CompiledSearchScript::compile(spec, ScriptContext::Aggs)?),
        None => None,
    };
    let mut bridge = compiled
        .as_ref()
        .map(|c| SegmentDocValuesBridge::new(segment, sec, c.referenced_fields()));
    if let (Some(c), Some(b)) = (compiled.as_mut(), bridge.as_ref()) {
        c.maybe_promote_tier1(b.live_doc_count());
        c.set_cancel(cancel);
    }

    let mut values: Vec<Raw> = Vec::new();
    let mut ends: Vec<u32> = Vec::with_capacity(max_doc as usize);
    let mut source_values: Vec<Raw> = Vec::new();
    for doc in 0..max_doc {
        if docs.contains(doc) && live.is_live(doc) {
            let start = values.len();
            match (&mut compiled, &mut bridge) {
                (Some(script), Some(bridge)) => {
                    bridge.load_doc(doc);
                    if def.uses_value {
                        source_values.clear();
                        if let Some(dv) = &field_dv {
                            read_field_values(
                                dv,
                                doc,
                                &mut source_values,
                                def.expect == Expect::Geo,
                            )?;
                        }
                        for value in &source_values {
                            let extra = [(VALUE_PARAM.to_owned(), raw_param(value))];
                            let out = bridge.with_provider(|provider| {
                                script.eval_on_provider(
                                    Some(provider),
                                    Some(sec),
                                    score_of(doc),
                                    &extra,
                                    None,
                                )
                            })?;
                            push_script_value(&out, &mut values)?;
                        }
                    } else {
                        let out = bridge
                            .with_provider(|provider| {
                                script.eval_on_provider(
                                    Some(provider),
                                    Some(sec),
                                    score_of(doc),
                                    &[],
                                    None,
                                )
                            })
                            .map_err(|err| name_bytes_source(err, def.hint))?;
                        push_script_value(&out, &mut values)?;
                    }
                }
                _ => {
                    if let Some(dv) = &field_dv {
                        read_field_values(dv, doc, &mut values, def.expect == Expect::Geo)?;
                    }
                }
            }
            if values.len() == start
                && let Some(missing) = &def.missing
            {
                let target = decide_target(def, source_kind, &values);
                values.push(coerce_missing(
                    missing,
                    target,
                    source_kind,
                    date_format.as_deref(),
                )?);
            }
        }
        ends.push(u32::try_from(values.len()).map_err(|_| {
            script_error("a value source produced more than 4294967295 values in one segment")
        })?);
    }

    let target = decide_target(def, source_kind, &values);
    let id = FieldId::new(u32::try_from(at).unwrap_or(u32::MAX));
    let column = store(id, target, &values, &ends, date_format.as_deref())?;
    Ok(OverlayColumn {
        name: def.name.clone(),
        column,
        date_format: if target == Target::Date {
            date_format
        } else {
            None
        },
    })
}

/// A string-valued script that returns a self-referencing collection names its value source.
fn name_bytes_source(err: QuorixError, hint: Option<Target>) -> QuorixError {
    match err {
        QuorixError::IllegalArgument { reason }
            if reason == quorix_painless::SELF_REFERENCE_MESSAGE
                && matches!(hint, None | Some(Target::Keyword)) =>
        {
            QuorixError::IllegalArgument {
                reason: format!("{reason} (ScriptBytesValues value)"),
            }
        }
        other => other,
    }
}

fn raw_param(value: &Raw) -> ScriptParam {
    match value {
        Raw::Long(v) => ScriptParam::Int(*v),
        Raw::Double(v) => ScriptParam::Float(*v),
        Raw::Text(v) => ScriptParam::String(v.clone()),
        Raw::Bool(v) => ScriptParam::Bool(*v),
        Raw::Packed(v) => ScriptParam::Int(*v as i64),
    }
}

fn push_script_value(value: &ScriptValue, out: &mut Vec<Raw>) -> QuorixResult<()> {
    match value {
        ScriptValue::Null => {}
        ScriptValue::Bool(v) => out.push(Raw::Bool(*v)),
        ScriptValue::Int(v) => out.push(Raw::Long(*v)),
        ScriptValue::Float(v) => out.push(Raw::Double(*v)),
        ScriptValue::String(v) => out.push(Raw::Text(v.clone())),
        ScriptValue::Array(items) => {
            for item in items {
                push_script_value(item, out)?;
            }
        }
        ScriptValue::Object(_) => {
            return Err(script_error(
                "a value source script must return a number, a string, a boolean or a list of them",
            ));
        }
    }
    Ok(())
}

fn read_field_values(
    dv: &ScopedDocValues<'_>,
    doc: u32,
    out: &mut Vec<Raw>,
    geo: bool,
) -> QuorixResult<()> {
    let bad = |err: quorix_index::DocValuesError| script_error(format!("doc values: {err}"));
    match dv.column_kind() {
        ColumnKind::NumericI64 if geo => {
            out.extend(
                dv.iter_doc_values_i64(doc)
                    .map_err(bad)?
                    .map(|v| Raw::Packed(v as u64)),
            );
        }
        ColumnKind::NumericU64 if geo => {
            out.extend(dv.iter_doc_values_u64(doc).map_err(bad)?.map(Raw::Packed));
        }
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            out.extend(dv.iter_doc_values_i64(doc).map_err(bad)?.map(Raw::Long));
        }
        ColumnKind::NumericU64 => {
            out.extend(
                dv.iter_doc_values_u64(doc)
                    .map_err(bad)?
                    .map(|v| i64::try_from(v).map_or(Raw::Double(v as f64), Raw::Long)),
            );
        }
        ColumnKind::NumericF64 => {
            out.extend(dv.iter_doc_values_f64(doc).map_err(bad)?.map(Raw::Double));
        }
        ColumnKind::Boolean => {
            out.extend(dv.iter_doc_values_bool(doc).map_err(bad)?.map(Raw::Bool));
        }
        ColumnKind::SortedKeyword => {
            for term in dv.doc_terms(doc).map_err(bad)? {
                out.push(Raw::Text(String::from_utf8_lossy(&term).into_owned()));
            }
        }
    }
    Ok(())
}

/// The type a column gets: the hint, else what the field holds, else what the values are.
fn decide_target(def: &ColumnDef, source: Option<ColumnKind>, values: &[Raw]) -> Target {
    if def.expect == Expect::Geo {
        return Target::Geo;
    }
    if let Some(hint) = def.hint {
        return hint;
    }
    let from_source = source.map(|kind| match kind {
        ColumnKind::NumericI64 | ColumnKind::NumericU64 => Target::Long,
        ColumnKind::NumericF64 => Target::Double,
        ColumnKind::DateMillis => Target::Date,
        ColumnKind::Boolean => Target::Bool,
        ColumnKind::SortedKeyword => Target::Keyword,
    });
    if def.script.is_none() {
        return from_source.unwrap_or_else(|| match values.first() {
            Some(Raw::Long(_)) => Target::Long,
            Some(Raw::Double(_)) => Target::Double,
            Some(Raw::Bool(_)) => Target::Bool,
            _ => match def.missing {
                Some(serde_json::Value::Number(_)) if def.expect == Expect::Numeric => {
                    Target::Double
                }
                _ => Target::Keyword,
            },
        });
    }
    if def.expect == Expect::Date {
        return Target::Date;
    }
    if values.iter().any(|v| matches!(v, Raw::Text(_))) {
        return Target::Keyword;
    }
    if def.expect == Expect::Numeric || def.uses_value || def.expect == Expect::Any {
        return Target::Double;
    }
    if !values.is_empty() && values.iter().all(|v| matches!(v, Raw::Bool(_))) {
        return Target::Bool;
    }
    Target::Keyword
}

fn coerce_missing(
    missing: &serde_json::Value,
    target: Target,
    source: Option<ColumnKind>,
    date_format: Option<&str>,
) -> QuorixResult<Raw> {
    let bad = || QuorixError::IllegalArgument {
        reason: format!("Failed to parse the missing value [{missing}]"),
    };
    let text = match missing {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        serde_json::Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
    .ok_or_else(bad)?;
    match target {
        Target::Geo => parse_point(&text).map(Raw::Packed).ok_or_else(bad),
        Target::Keyword => Ok(Raw::Text(text)),
        Target::Long => text
            .trim()
            .parse::<i64>()
            .ok()
            .or_else(|| text.trim().parse::<f64>().ok().map(|f| f as i64))
            .map(Raw::Long)
            .ok_or_else(bad),
        Target::Double => text
            .trim()
            .parse::<f64>()
            .ok()
            .map(Raw::Double)
            .ok_or_else(bad),
        Target::Bool => match text.as_str() {
            "true" => Ok(Raw::Bool(true)),
            "false" => Ok(Raw::Bool(false)),
            _ => Err(bad()),
        },
        Target::Date => {
            if let Ok(millis) = text.trim().parse::<i64>()
                && date_format.is_none()
            {
                return Ok(Raw::Long(millis));
            }
            let _ = source;
            crate::histogram::parse_date_math_ms_with_format(
                &text,
                &TimeZone::UTC,
                quorix_query::moment::now_millis(),
                date_format,
            )
            .map(Raw::Long)
        }
    }
}

fn to_long(value: &Raw) -> QuorixResult<i64> {
    match value {
        Raw::Packed(v) => Ok(*v as i64),
        Raw::Long(v) => Ok(*v),
        Raw::Double(v) => Ok(*v as i64),
        Raw::Bool(v) => Ok(i64::from(*v)),
        Raw::Text(v) => v
            .trim()
            .parse::<i64>()
            .or_else(|_| v.trim().parse::<f64>().map(|f| f as i64))
            .map_err(|_| script_error(format!("cannot read [{v}] as a number"))),
    }
}

fn to_double(value: &Raw) -> QuorixResult<f64> {
    match value {
        Raw::Packed(v) => Ok(*v as f64),
        Raw::Long(v) => Ok(*v as f64),
        Raw::Double(v) => Ok(*v),
        Raw::Bool(v) => Ok(f64::from(u8::from(*v))),
        Raw::Text(v) => v
            .trim()
            .parse::<f64>()
            .map_err(|_| script_error(format!("cannot read [{v}] as a number"))),
    }
}

fn to_text(value: &Raw) -> String {
    match value {
        Raw::Long(v) => v.to_string(),
        Raw::Double(v) => {
            if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e7 {
                format!("{v:.1}")
            } else {
                v.to_string()
            }
        }
        Raw::Bool(v) => v.to_string(),
        Raw::Text(v) => v.clone(),
        Raw::Packed(v) => v.to_string(),
    }
}

/// A point given as `"lat,lon"` or as a geohash, packed like the doc values of a `geo_point`.
fn parse_point(text: &str) -> Option<u64> {
    let (lat, lon) = match text.split_once(',') {
        Some((lat, lon)) => (
            lat.trim().parse::<f64>().ok()?,
            lon.trim().parse::<f64>().ok()?,
        ),
        None => {
            let cell = quorix_query::decode_geohash_bbox(text).ok()?;
            (
                (cell.min_lat + cell.max_lat) / 2.0,
                (cell.min_lon + cell.max_lon) / 2.0,
            )
        }
    };
    quorix_index::encode_geo_point(lat, lon)
        .ok()
        .map(u64::from_be_bytes)
}

fn store(
    id: FieldId,
    target: Target,
    values: &[Raw],
    ends: &[u32],
    date_format: Option<&str>,
) -> QuorixResult<MemoryColumn> {
    let slices = |len: usize| -> Vec<(usize, usize)> {
        let mut prev = 0_usize;
        let mut out = Vec::with_capacity(len);
        for &end in ends {
            out.push((prev, end as usize));
            prev = end as usize;
        }
        out
    };
    let ranges = slices(ends.len());
    let built = match target {
        Target::Long | Target::Date => {
            let flat = values
                .iter()
                .map(|v| match (v, target) {
                    (Raw::Text(text), Target::Date) => {
                        crate::histogram::parse_date_math_ms_with_format(
                            text,
                            &TimeZone::UTC,
                            quorix_query::moment::now_millis(),
                            date_format,
                        )
                    }
                    _ => to_long(v),
                })
                .collect::<QuorixResult<Vec<i64>>>()?;
            let docs: Vec<&[i64]> = ranges.iter().map(|&(a, b)| &flat[a..b]).collect();
            MemoryColumn::from_i64(id, target == Target::Date, &docs)
        }
        Target::Geo => {
            let flat = values
                .iter()
                .map(|v| match v {
                    Raw::Packed(p) => Ok(*p as i64),
                    Raw::Text(text) => parse_point(text)
                        .map(|p| p as i64)
                        .ok_or_else(|| script_error(format!("cannot read [{text}] as a point"))),
                    other => to_long(other),
                })
                .collect::<QuorixResult<Vec<i64>>>()?;
            let docs: Vec<&[i64]> = ranges.iter().map(|&(a, b)| &flat[a..b]).collect();
            MemoryColumn::from_i64(id, false, &docs)
        }
        Target::Double => {
            let flat = values
                .iter()
                .map(to_double)
                .collect::<QuorixResult<Vec<f64>>>()?;
            let docs: Vec<&[f64]> = ranges.iter().map(|&(a, b)| &flat[a..b]).collect();
            MemoryColumn::from_f64(id, &docs)
        }
        Target::Bool => {
            let flat: Vec<bool> = values
                .iter()
                .map(|v| match v {
                    Raw::Bool(b) => *b,
                    Raw::Text(t) => t == "true",
                    other => to_double(other).is_ok_and(|n| n != 0.0),
                })
                .collect();
            let docs: Vec<&[bool]> = ranges.iter().map(|&(a, b)| &flat[a..b]).collect();
            MemoryColumn::from_bool(id, &docs)
        }
        Target::Keyword => {
            let flat: Vec<Vec<u8>> = values.iter().map(|v| to_text(v).into_bytes()).collect();
            let docs: Vec<Vec<Vec<u8>>> = ranges
                .iter()
                .map(|&(a, b)| {
                    let mut terms = flat[a..b].to_vec();
                    terms.sort();
                    terms.dedup();
                    terms
                })
                .collect();
            MemoryColumn::from_keywords(id, &docs)
        }
    };
    built.map_err(|err| script_error(format!("value source column: {err}")))
}
