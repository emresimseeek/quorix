use super::*;

pub(super) fn script_uses_score(spec: &quorix_query::ScriptSpec) -> bool {
    let source = spec.source.as_bytes();
    let needle = b"_score";
    let mut from = 0;
    while let Some(pos) = source[from..]
        .windows(needle.len())
        .position(|window| window == needle)
    {
        let start = from + pos;
        let end = start + needle.len();
        let left_ok = start == 0 || !is_script_ident_byte(source[start - 1]);
        let right_ok = end == source.len() || !is_script_ident_byte(source[end]);
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

pub(super) fn is_script_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub(super) fn agg_tree_needs_scores(tree: &quorix_agg::AggTree) -> bool {
    use quorix_agg::{AggKind, MetricAggSpec};
    tree.iter().any(|(_, spec)| {
        let value_source_score = spec
            .value_sources
            .iter()
            .any(|vs| vs.script.as_ref().is_some_and(script_uses_score));
        let self_needs = value_source_score
            || match &spec.kind {
                AggKind::Metric(MetricAggSpec::TopHits(_) | MetricAggSpec::TopMetrics(_))
                | AggKind::Sampler(_)
                | AggKind::DiversifiedSampler(_) => true,
                AggKind::Metric(
                    MetricAggSpec::Avg(s)
                    | MetricAggSpec::Sum(s)
                    | MetricAggSpec::Min(s)
                    | MetricAggSpec::Max(s)
                    | MetricAggSpec::ValueCount(s)
                    | MetricAggSpec::Stats(s),
                ) => s.script.as_ref().is_some_and(script_uses_score),
                AggKind::Metric(MetricAggSpec::Cardinality(s)) => {
                    s.script.as_ref().is_some_and(script_uses_score)
                }
                AggKind::ScriptedMetric(s) => script_uses_score(&s.map_script),
                AggKind::Terms(s) => s.script.as_ref().is_some_and(script_uses_score),
                AggKind::Histogram(s) => s.script.as_ref().is_some_and(script_uses_score),
                _ => false,
            };
        self_needs || agg_tree_needs_scores(&spec.sub_aggs)
    })
}

pub(super) fn too_many_buckets_error(limit: u64, actual: u64) -> QuorixError {
    quorix_agg::too_many_buckets_error(limit, actual)
}

pub(super) fn declared_bucket_count(tree: &quorix_agg::AggTree) -> u64 {
    use quorix_agg::{AggKind, AggTree};

    fn walk(tree: &AggTree) -> u64 {
        let mut total = 0u64;
        for (_, spec) in tree.iter() {
            let own: u64 = match &spec.kind {
                AggKind::Terms(spec) => spec.size as u64,
                AggKind::MultiTerms(spec) => spec.size as u64,
                AggKind::SignificantTerms(spec) => spec.size as u64,
                AggKind::SignificantText(spec) => spec.size as u64,
                AggKind::AdjacencyMatrix(spec) => {
                    let n = spec.filters.len() as u64;
                    n.saturating_add(n.saturating_mul(n.saturating_sub(1)) / 2)
                }
                AggKind::Histogram(spec) => spec.extended_bounds.as_ref().map_or(0, |bounds| {
                    if spec.interval > 0.0
                        && spec.interval.is_finite()
                        && bounds.min.is_finite()
                        && bounds.max.is_finite()
                    {
                        let span = (bounds.max - bounds.min).max(0.0);
                        (span / spec.interval).ceil() as u64 + 1
                    } else {
                        0
                    }
                }),
                AggKind::DateHistogram(spec) => {
                    match (spec.fixed_interval.as_ref(), spec.extended_bounds.as_ref()) {
                        (Some(interval), Some(bounds)) if interval.millis > 0 => {
                            match (&bounds.min, &bounds.max) {
                                (
                                    quorix_agg::DateBound::EpochMillis(min),
                                    quorix_agg::DateBound::EpochMillis(max),
                                ) => {
                                    let span = max.saturating_sub(*min).max(0);
                                    (span / interval.millis) as u64 + 1
                                }
                                _ => 0,
                            }
                        }
                        _ => 0,
                    }
                }
                AggKind::AutoDateHistogram(spec) => spec.buckets as u64,
                AggKind::Range(spec) => spec.ranges.len() as u64,
                AggKind::DateRange(spec) => spec.ranges.len() as u64,
                AggKind::IpRange(spec) => spec.ranges.len() as u64,
                AggKind::Composite(spec) => spec.size as u64,
                AggKind::GeoDistance(spec) => spec.ranges.len() as u64,
                AggKind::GeohashGrid(spec) => spec.size as u64,
                AggKind::GeotileGrid(spec) => spec.size as u64,
                AggKind::GeohexGrid(spec) => spec.size as u64,
                AggKind::Filter(_)
                | AggKind::Missing(_)
                | AggKind::Global(_)
                | AggKind::Sampler(_)
                | AggKind::DiversifiedSampler(_)
                | AggKind::Nested(_)
                | AggKind::ReverseNested(_)
                | AggKind::Children(_)
                | AggKind::Parent(_) => 1,
                _ => 0,
            };
            total = total
                .saturating_add(own)
                .saturating_add(walk(&spec.sub_aggs));
        }
        total
    }

    walk(tree)
}

pub(super) fn returned_bucket_count_map(map: &BTreeMap<String, quorix_agg::AggResult>) -> u64 {
    map.values()
        .map(returned_bucket_count)
        .fold(0u64, u64::saturating_add)
}

pub(super) fn returned_bucket_count(result: &quorix_agg::AggResult) -> u64 {
    use quorix_agg::AggResult;
    match result {
        AggResult::Terms(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::MultiTerms(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::RareTerms(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::SignificantTerms(res) | AggResult::SignificantText(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::AdjacencyMatrix(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Histogram(quorix_agg::HistogramResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Histogram(quorix_agg::HistogramResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::DateHistogram(quorix_agg::DateHistogramResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::DateHistogram(quorix_agg::DateHistogramResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::AutoDateHistogram(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Range(quorix_agg::RangeResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Range(quorix_agg::RangeResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::DateRange(quorix_agg::DateRangeResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::DateRange(quorix_agg::DateRangeResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::IpRange(quorix_agg::IpRangeResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::IpRange(quorix_agg::IpRangeResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Composite(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Filter(res)
        | AggResult::Missing(res)
        | AggResult::Global(res)
        | AggResult::Sampler(res)
        | AggResult::DiversifiedSampler(res)
        | AggResult::Nested(res)
        | AggResult::ReverseNested(res)
        | AggResult::Children(res)
        | AggResult::Parent(res) => 1u64.saturating_add(returned_bucket_count_map(&res.sub_aggs)),
        AggResult::Filters(quorix_agg::FiltersResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Filters(quorix_agg::FiltersResult::Anonymous { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::GeoDistance(quorix_agg::GeoDistanceResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::GeoDistance(quorix_agg::GeoDistanceResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::GeohashGrid(res) | AggResult::GeotileGrid(res) | AggResult::GeohexGrid(res) => {
            res.buckets
                .iter()
                .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
                .sum()
        }
        AggResult::Metric(_) | AggResult::Pipeline(_) | AggResult::ScriptedMetric(_) => 0,
    }
}

pub(crate) fn enforce_returned_bucket_limit(
    results: &BTreeMap<String, quorix_agg::AggResult>,
    limit: u64,
) -> QuorixResult<()> {
    let total = returned_bucket_count_map(results);
    if total > limit {
        Err(too_many_buckets_error(limit, total))
    } else {
        Ok(())
    }
}

/// `random_score` salt of a shard: Java `String.hashCode` of the index name shifted left by 10,
/// or-ed with the shard id.
pub(super) fn random_score_salt(index: &str, shard: u32) -> i32 {
    let hash = index.encode_utf16().fold(0_i32, |h, unit| {
        h.wrapping_mul(31).wrapping_add(i32::from(unit))
    });
    (hash << 10) | i32::try_from(shard).unwrap_or(0)
}

pub(crate) fn wrap_query_with_alias_filters(
    user_query: &Query,
    filters: &[String],
) -> QuorixResult<Query> {
    if filters.is_empty() {
        return Ok(user_query.clone());
    }
    let filter_clause = if filters.len() == 1 {
        parse_query_dsl(&filters[0])?
    } else {
        let mut should = Vec::with_capacity(filters.len());
        for f in filters {
            should.push(parse_query_dsl(f)?);
        }
        Query::Bool(BoolQuery {
            must: Vec::new(),
            filter: Vec::new(),
            should,
            must_not: Vec::new(),
            minimum_should_match: Some(quorix_query::MinimumShouldMatch::Simple(
                quorix_query::MsmSimple::Integer(1),
            )),
            boost: 1.0,
        })
    };
    Ok(Query::Bool(BoolQuery {
        must: vec![user_query.clone()],
        filter: vec![filter_clause],
        should: Vec::new(),
        must_not: Vec::new(),
        minimum_should_match: None,
        boost: 1.0,
    }))
}

pub(crate) fn wrap_json_query_with_alias_filters(
    query: serde_json::Value,
    filters: &[String],
) -> QuorixResult<serde_json::Value> {
    if filters.is_empty() {
        return Ok(query);
    }
    let parse = |raw: &str| {
        serde_json::from_str::<serde_json::Value>(raw).map_err(|err| QuorixError::Parsing {
            reason: format!("invalid alias filter query: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })
    };
    let filter_clause = if filters.len() == 1 {
        parse(&filters[0])?
    } else {
        let mut should = Vec::with_capacity(filters.len());
        for f in filters {
            should.push(parse(f)?);
        }
        serde_json::json!({
            "bool": {
                "should": should,
                "minimum_should_match": 1,
            }
        })
    };
    Ok(serde_json::json!({
        "bool": {
            "must": [query],
            "filter": [filter_clause],
        }
    }))
}

/// Fields of the aggregations that cannot read a derived field, with the aggregation name.
pub(super) fn collect_derived_restricted_aggs(
    tree: &quorix_agg::AggTree,
    out: &mut Vec<(String, &'static str)>,
) {
    use quorix_agg::AggKind;
    for (_, spec) in tree.iter() {
        match &spec.kind {
            AggKind::SignificantTerms(s) => out.push((s.field.clone(), "significant_terms")),
            AggKind::SignificantText(s) => out.push((s.field.clone(), "significant_text")),
            AggKind::GeoDistance(s) => out.push((s.field.clone(), "geo_distance")),
            _ => {}
        }
        collect_derived_restricted_aggs(&spec.sub_aggs, out);
    }
}

/// Fields of `terms` aggregations that ask for the `global_ordinals` execution hint.
pub(super) fn collect_global_ordinal_fields(tree: &quorix_agg::AggTree, out: &mut Vec<String>) {
    for (_, spec) in tree.iter() {
        if let quorix_agg::AggKind::Terms(terms) = &spec.kind
            && terms.global_ordinals
        {
            out.push(terms.field.clone());
        }
        collect_global_ordinal_fields(&spec.sub_aggs, out);
    }
}

pub(super) fn collect_agg_field_names(tree: &quorix_agg::AggTree, out: &mut Vec<String>) {
    use quorix_agg::{AggKind, CompositeSourceSpec, MetricAggSpec};
    for (_, spec) in tree.iter() {
        match &spec.kind {
            AggKind::Terms(s) => out.push(s.field.clone()),
            AggKind::MultiTerms(s) => {
                for term in &s.terms {
                    out.push(term.field.clone());
                }
            }
            AggKind::RareTerms(s) => out.push(s.field.clone()),
            AggKind::SignificantTerms(s) => out.push(s.field.clone()),
            AggKind::Histogram(s) => out.push(s.field.clone()),
            AggKind::DateHistogram(s) => out.push(s.field.clone()),
            AggKind::AutoDateHistogram(s) => out.push(s.field.clone()),
            AggKind::Range(s) => out.push(s.field.clone()),
            AggKind::DateRange(s) => out.push(s.field.clone()),
            AggKind::IpRange(s) => out.push(s.field.clone()),
            AggKind::Composite(s) => {
                for source in &s.sources {
                    match &source.spec {
                        CompositeSourceSpec::Terms(x) => out.push(x.field.clone()),
                        CompositeSourceSpec::Histogram(x) => out.push(x.field.clone()),
                        CompositeSourceSpec::DateHistogram(x) => out.push(x.field.clone()),
                        CompositeSourceSpec::GeotileGrid(x) => out.push(x.field.clone()),
                    }
                }
            }
            AggKind::Missing(s) => out.push(s.field.clone()),
            AggKind::GeoDistance(s) => out.push(s.field.clone()),
            AggKind::GeohashGrid(s) => out.push(s.field.clone()),
            AggKind::GeotileGrid(s) => out.push(s.field.clone()),
            AggKind::GeohexGrid(s) => out.push(s.field.clone()),
            AggKind::DiversifiedSampler(s) => {
                if let Some(field) = &s.field {
                    out.push(field.clone());
                }
            }
            AggKind::Metric(metric) => match metric {
                MetricAggSpec::Avg(s)
                | MetricAggSpec::Sum(s)
                | MetricAggSpec::Min(s)
                | MetricAggSpec::Max(s)
                | MetricAggSpec::ValueCount(s)
                | MetricAggSpec::Stats(s) => out.push(s.field.clone()),
                MetricAggSpec::ExtendedStats(s) => out.push(s.field_spec.field.clone()),
                MetricAggSpec::WeightedAvg(s) => {
                    out.push(s.value.field.clone());
                    out.push(s.weight.field.clone());
                }
                MetricAggSpec::Cardinality(s) => out.push(s.field.clone()),
                MetricAggSpec::Percentiles(s) => out.push(s.field.clone()),
                MetricAggSpec::PercentileRanks(s) => out.push(s.field.clone()),
                MetricAggSpec::GeoBounds(s) => out.push(s.field.clone()),
                MetricAggSpec::GeoCentroid(s) => out.push(s.field.clone()),
                MetricAggSpec::MatrixStats(s) => out.extend(s.fields.iter().cloned()),
                _ => {}
            },
            _ => {}
        }
        collect_agg_field_names(&spec.sub_aggs, out);
    }
}

pub(super) const QUORIX_ROOT_FIELD: &str = "_quorix_root";

pub(super) fn mapping_has_nested_fields(mapping: &IndexMapping) -> bool {
    fn walk(fields: &BTreeMap<String, FieldMapping>) -> bool {
        fields
            .values()
            .any(|f| f.field_type == FieldType::Nested || walk(&f.sub_fields))
    }
    walk(&mapping.fields)
}

pub(super) fn mapping_has_join_or_nested_fields(mapping: &IndexMapping) -> bool {
    fn walk(fields: &BTreeMap<String, FieldMapping>) -> bool {
        fields.values().any(|f| {
            matches!(f.field_type, FieldType::Join | FieldType::Nested) || walk(&f.sub_fields)
        })
    }
    walk(&mapping.fields)
}

pub(crate) fn lookup_mapping_field<'a>(
    mapping: &'a IndexMapping,
    path: &str,
) -> Option<&'a FieldMapping> {
    if path.ends_with('.')
        && let Some(exact) = mapping.fields.get(path)
    {
        return Some(exact);
    }
    let mut parts = path.split('.');
    let first = parts.next()?;
    let mut cur = mapping.fields.get(first)?;
    for part in parts {
        cur = cur.sub_fields.get(part)?;
    }
    Some(cur)
}

/// Collects `field path -> scaling_factor` for every `scaled_float` field of `mapping`,
/// including object properties and multi-fields.
pub(super) fn scaled_field_factors(mapping: &IndexMapping) -> BTreeMap<String, f64> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut BTreeMap<String, f64>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if field.field_type == FieldType::ScaledFloat {
                out.insert(path.clone(), field.scaling_factor.unwrap_or(1.0));
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = BTreeMap::new();
    walk("", &mapping.fields, &mut out);
    out
}

/// Collects `field path -> explicit date format` for every `date` field of `mapping` that maps a
/// `format`, including object properties and multi-fields.
pub(super) fn date_field_formats(mapping: &IndexMapping) -> BTreeMap<String, String> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut BTreeMap<String, String>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if matches!(
                field.field_type,
                FieldType::Date | FieldType::DateNanos | FieldType::DateRange
            ) && let Some(fmt) = quorix_index::field_date_format(field)
            {
                out.insert(path.clone(), fmt.to_owned());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = BTreeMap::new();
    walk("", &mapping.fields, &mut out);
    out
}

/// Collects `field path -> normalizer filter list` of every normalized `keyword` field,
/// including multi-fields.
pub(super) fn keyword_normalizer_filters(
    mapping: &IndexMapping,
    extra: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut BTreeMap<String, String>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if matches!(field.field_type, FieldType::Keyword | FieldType::Wildcard)
                && quorix_index::field_normalizer(field).is_some()
                && let Some(filters) = quorix_index::field_normalizer_filters(field)
            {
                out.insert(path.clone(), filters.to_owned());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let snapshot = quorix_index::mapping_with_normalizer_filters(mapping, extra);
    let mut out = BTreeMap::new();
    walk("", &snapshot.fields, &mut out);
    out
}

/// Collects `field path -> value` of every `constant_keyword` field with a value.
pub(super) fn constant_keyword_values(mapping: &IndexMapping) -> BTreeMap<String, String> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut BTreeMap<String, String>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if field.field_type == FieldType::ConstantKeyword
                && let Some(value) = field.constant_value.as_deref()
            {
                out.insert(path.clone(), value.to_owned());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = BTreeMap::new();
    walk("", &mapping.fields, &mut out);
    out
}

pub(super) fn flat_object_root_doc_values_error(field: &str) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!(
            "Field [{field}] of type [flat_object] does not support doc_value in root field"
        ),
    }
}

/// Collects `alias path -> target path` for every `alias` field of `mapping`, including object
/// properties and multi-fields.
pub(super) fn alias_field_targets(mapping: &IndexMapping) -> BTreeMap<String, String> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut BTreeMap<String, String>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if field.field_type == FieldType::Alias
                && let Some(target) = field.alias_path.as_deref()
            {
                out.insert(path.clone(), target.to_owned());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = BTreeMap::new();
    walk("", &mapping.fields, &mut out);
    out
}

/// Records on every sort clause over a mapped field what the search layer cannot read from the
/// segments: the type, and the `scaling_factor` of a `scaled_float` field, whose sort values and
/// `search_after` cursors are exchanged as decoded doubles. The type of a field that `rules` hide
/// stays unknown, so that the field answers like one that does not exist.
pub(crate) fn annotate_mapped_sorts(
    sort: &mut [quorix_search::SortSpec],
    mapping: &IndexMapping,
    rules: &crate::field_rules::FieldRules<'_>,
) {
    for spec in sort {
        if let quorix_search::SortField::Field(name) = &spec.field
            && let Some(f) = lookup_mapping_field(mapping, name)
        {
            if rules.is_allowed(name) {
                spec.mapped_type = Some(f.field_type.as_str().to_owned());
            }
            if f.field_type == FieldType::ScaledFloat {
                spec.scaled_float_factor = Some(f.scaling_factor.unwrap_or(1.0));
            }
        }
    }
}

/// Turns the `missing` value of a sort over a `date` field into epoch milliseconds, the way the
/// field reads its own values.
pub(crate) fn convert_sort_missing(sort: &mut [quorix_search::SortSpec], mapping: &IndexMapping) {
    use quorix_search::SortValue;
    for spec in sort {
        let quorix_search::SortField::Field(name) = &spec.field else {
            continue;
        };
        let quorix_search::SortMissing::Custom(value) = &spec.missing else {
            continue;
        };
        let Some(field) = lookup_mapping_field(mapping, name) else {
            continue;
        };
        let converted = match (field.field_type, value) {
            (FieldType::Date, SortValue::Keyword(text)) => {
                quorix_index::mapping::date::parse_explicit_date_str(text).map(SortValue::I64)
            }
            // A boolean column sorts `false` before `true`; numbers and text read as booleans.
            (FieldType::Boolean, SortValue::I64(n)) => Some(SortValue::Bool(*n != 0)),
            (FieldType::Boolean, SortValue::U64(n)) => Some(SortValue::Bool(*n != 0)),
            (FieldType::Boolean, SortValue::F64(n)) => Some(SortValue::Bool(*n != 0.0)),
            (FieldType::Boolean, SortValue::Keyword(text)) => match text.as_str() {
                "true" => Some(SortValue::Bool(true)),
                "false" | "" => Some(SortValue::Bool(false)),
                _ => None,
            },
            _ => None,
        };
        if let Some(converted) = converted {
            spec.missing = quorix_search::SortMissing::Custom(converted);
        }
    }
}

pub(super) fn is_under_nested_path(mapping: &IndexMapping, path: &str) -> bool {
    let mut cur_map = &mapping.fields;
    let mut chain = Vec::new();
    let parts: Vec<&str> = path.split('.').collect();
    for (at, part) in parts.iter().enumerate() {
        let Some(field) = cur_map.get(*part) else {
            break;
        };
        if field.field_type == FieldType::Nested {
            if at + 1 == parts.len() {
                return true;
            }
            chain.push((
                field.include_in_parent == Some(true),
                field.include_in_root == Some(true),
            ));
        }
        cur_map = &field.sub_fields;
    }
    // The root document carries copies of what the `include_in_*` flags pass up.
    !chain.is_empty() && !crate::nested_split::reaches_root(&chain)
}

/// The `search_as_you_type` field that `field` is, or whose `_<n>gram` sub-field it is.
pub(super) fn search_as_you_type_parent<'a>(
    mapping: &IndexMapping,
    field: &'a str,
) -> Option<&'a str> {
    let is_sayt = |path: &str| {
        lookup_mapping_field(mapping, path)
            .is_some_and(|f| f.field_type == FieldType::SearchAsYouType)
    };
    if is_sayt(field) {
        return Some(field);
    }
    let (parent, suffix) = field.rsplit_once("._")?;
    let size = suffix.strip_suffix("gram")?;
    (matches!(size, "2" | "3" | "4") && is_sayt(parent)).then_some(parent)
}

/// Returns the mapping of `path` when it is a keyword field with a `normalizer`.
pub(super) fn normalized_keyword_field<'a>(
    mapping: &'a IndexMapping,
    path: &str,
) -> Option<&'a FieldMapping> {
    lookup_mapping_field(mapping, path).filter(|f| {
        matches!(f.field_type, FieldType::Keyword | FieldType::Wildcard)
            && quorix_index::field_normalizer(f).is_some()
    })
}

/// Turns the single-token text of a phrase-like query on a `keyword` or `boolean` field into
/// the `term` query on it: neither field type indexes positions, so the phrase is a term.
pub(super) fn single_token_term_on_exact_field(
    mapping: &IndexMapping,
    path: &str,
    text: &str,
    boost: f32,
) -> Option<quorix_query::Query> {
    let field = lookup_mapping_field(mapping, path)?;
    if !matches!(field.field_type, FieldType::Keyword | FieldType::Boolean) {
        return None;
    }
    let token = text.trim();
    if token.is_empty() || token.chars().any(char::is_whitespace) {
        return None;
    }
    let value = if field.field_type == FieldType::Boolean {
        match token {
            "true" | "false" => token.to_owned(),
            _ => return None,
        }
    } else {
        token.to_owned()
    };
    Some(quorix_query::Query::Term(quorix_query::TermQuery {
        doc_freq: None,
        field: path.to_owned(),
        value: quorix_query::TermValue::String(value),
        boost,
    }))
}

/// Answers a leaf query on a `constant_keyword` field: every document carries the mapped value,
/// so the query matches all documents or none, with the query boost as the score.
pub(super) fn constant_keyword_leaf(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
) -> Option<quorix_query::Query> {
    let field = quorix_query::constant_keyword_leaf_field(query)?;
    let mapped = lookup_mapping_field(mapping, field)
        .filter(|f| f.field_type == FieldType::ConstantKeyword)?;
    let value = mapped.constant_value.as_deref()?;
    quorix_query::constant_keyword_answer(query, value)
}

/// Applies the `boost` mapping parameter of the field to `term` and `match` queries on it; `terms`
/// and `range` queries ignore it, as in OpenSearch.
pub(super) fn rewrite_scaled_and_root_nested(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
    in_nested: bool,
) -> QuorixResult<quorix_query::Query> {
    use quorix_query::Query;
    let mut out = rewrite_scaled_and_root_nested_inner(query, mapping, in_nested)?;
    split_keyword_match(mapping, &mut out);
    let field = match &out {
        Query::Term(q) => &q.field,
        Query::Match(q) => &q.field,
        _ => return Ok(out),
    };
    let boost = lookup_mapping_field(mapping, field).map_or(1.0, |f| {
        let params = quorix_index::field_params(f);
        if params.boost.to_bits() == 1.0_f32.to_bits() {
            1.0
        } else {
            params.boost
        }
    });
    if boost.to_bits() == 1.0_f32.to_bits() {
        return Ok(out);
    }
    match &mut out {
        Query::Term(q) => q.boost *= boost,
        Query::Match(q) => q.boost *= boost,
        _ => {}
    }
    Ok(out)
}

/// Makes `match` on a keyword field with `split_queries_on_whitespace` analyze the query text
/// into whitespace separated terms.
pub(super) fn split_keyword_match(mapping: &IndexMapping, out: &mut quorix_query::Query) {
    let splits = |field: &str| {
        let name = field.split('^').next().unwrap_or(field);
        lookup_mapping_field(mapping, name).is_some_and(|f| {
            f.field_type == FieldType::Keyword
                && quorix_index::field_params(f).split_queries_on_whitespace
        })
    };
    match out {
        quorix_query::Query::Match(q) if q.analyzer.is_none() && splits(&q.field) => {
            q.analyzer = Some("whitespace".to_owned());
        }
        quorix_query::Query::MatchPhrase(q) if q.analyzer.is_none() && splits(&q.field) => {
            q.analyzer = Some("whitespace".to_owned());
        }
        quorix_query::Query::MatchBoolPrefix(q) if q.analyzer.is_none() && splits(&q.field) => {
            q.analyzer = Some("whitespace".to_owned());
        }
        quorix_query::Query::MultiMatch(q)
            if q.analyzer.is_none()
                && !q.fields.is_empty()
                && q.fields.iter().all(|f| splits(f)) =>
        {
            q.analyzer = Some("whitespace".to_owned());
        }
        quorix_query::Query::QueryString(q) if q.analyzer.is_none() => {
            let targets: Vec<&str> = if q.fields.is_empty() {
                q.default_field.iter().map(String::as_str).collect()
            } else {
                q.fields.iter().map(String::as_str).collect()
            };
            if !targets.is_empty() && targets.iter().all(|f| splits(f)) {
                q.analyzer = Some("whitespace".to_owned());
            }
        }
        quorix_query::Query::SimpleQueryString(q)
            if q.analyzer.is_none()
                && !q.fields.is_empty()
                && q.fields.iter().all(|f| splits(f)) =>
        {
            q.analyzer = Some("whitespace".to_owned());
        }
        _ => {}
    }
}

pub(super) fn rewrite_scaled_and_root_nested_inner(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
    in_nested: bool,
) -> QuorixResult<quorix_query::Query> {
    use quorix_query::{MatchNoneQuery, Query};
    let match_none = || Query::MatchNone(MatchNoneQuery);
    if let Some(answer) = constant_keyword_leaf(query, mapping) {
        return Ok(answer);
    }
    if let Some(with_boosts) = crate::mapping_boost::attach(query, mapping) {
        return Ok(with_boosts);
    }
    match query {
        Query::Term(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::ScaledFloat
            {
                let sf = f.scaling_factor.unwrap_or(1.0);
                let mut out = q.clone();
                out.value = quorix_query::scaled::encode_term_value(&q.value, sf)?;
                return Ok(Query::Term(out));
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field)
                && let quorix_query::TermValue::String(text) = &q.value
            {
                let mut out = q.clone();
                out.value = quorix_query::TermValue::String(
                    quorix_index::normalize_keyword_query_value(f, text).into_owned(),
                );
                return Ok(Query::Term(out));
            }
            Ok(query.clone())
        }
        Query::Terms(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::ScaledFloat
            {
                let sf = f.scaling_factor.unwrap_or(1.0);
                let mut out = q.clone();
                out.values = q
                    .values
                    .iter()
                    .map(|v| quorix_query::scaled::encode_term_value(v, sf))
                    .collect::<QuorixResult<_>>()?;
                return Ok(Query::Terms(out));
            }
            if q.values.len() == 1
                && lookup_mapping_field(mapping, &q.field)
                    .is_some_and(|f| f.field_type == FieldType::Boolean)
            {
                return Ok(Query::Term(quorix_query::TermQuery {
                    doc_freq: None,
                    field: q.field.clone(),
                    value: q.values[0].clone(),
                    boost: q.boost,
                }));
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let mut out = q.clone();
                for v in &mut out.values {
                    if let quorix_query::TermValue::String(text) = v {
                        *text = quorix_index::normalize_keyword_query_value(f, text).into_owned();
                    }
                }
                return Ok(Query::Terms(out));
            }
            Ok(query.clone())
        }
        Query::Range(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::ScaledFloat
            {
                let sf = f.scaling_factor.unwrap_or(1.0);
                let mut out = q.clone();
                out.lower = quorix_query::scaled::encode_range_bound(&q.lower, sf)?;
                out.upper = quorix_query::scaled::encode_range_bound(&q.upper, sf)?;
                return Ok(Query::Range(out));
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let norm = |b: &quorix_query::RangeBound| match b {
                    quorix_query::RangeBound::Included(quorix_query::RangeValue::Keyword(t)) => {
                        quorix_query::RangeBound::Included(quorix_query::RangeValue::Keyword(
                            quorix_index::normalize_keyword_query_value(f, t).into_owned(),
                        ))
                    }
                    quorix_query::RangeBound::Excluded(quorix_query::RangeValue::Keyword(t)) => {
                        quorix_query::RangeBound::Excluded(quorix_query::RangeValue::Keyword(
                            quorix_index::normalize_keyword_query_value(f, t).into_owned(),
                        ))
                    }
                    other => other.clone(),
                };
                let mut out = q.clone();
                out.lower = norm(&q.lower);
                out.upper = norm(&q.upper);
                return Ok(Query::Range(out));
            }
            Ok(query.clone())
        }
        Query::Exists(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            Ok(query.clone())
        }
        Query::Match(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if q.fuzzy.is_none()
                && let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::ScaledFloat
            {
                match quorix_query::scaled::single_token_term(
                    &q.field,
                    &q.query,
                    q.boost,
                    f.scaling_factor.unwrap_or(1.0),
                ) {
                    Ok(Some(term)) => return Ok(term),
                    Ok(None) => {}
                    Err(_) if q.lenient => return Ok(match_none()),
                    Err(err) => return Err(err),
                }
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let mut out = q.clone();
                out.query = quorix_index::normalize_keyword_query_value(f, &q.query).into_owned();
                return Ok(Query::Match(out));
            }
            if q.analyzer.is_none()
                && let Some(field) = lookup_mapping_field(mapping, &q.field)
                && let Some(sa) = quorix_index::field_search_analyzer(field)
            {
                let mut out = q.clone();
                out.analyzer = Some(sa.to_owned());
                return Ok(Query::Match(out));
            }
            Ok(query.clone())
        }
        Query::MatchPhrase(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::ScaledFloat
                && let Some(term) = quorix_query::scaled::single_token_term(
                    &q.field,
                    &q.query,
                    q.boost,
                    f.scaling_factor.unwrap_or(1.0),
                )?
            {
                return Ok(term);
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let mut out = q.clone();
                out.query = quorix_index::normalize_keyword_query_value(f, &q.query).into_owned();
                return Ok(Query::MatchPhrase(out));
            }
            if let Some(term) =
                single_token_term_on_exact_field(mapping, &q.field, &q.query, q.boost)
            {
                return Ok(term);
            }
            if q.analyzer.is_none()
                && let Some(field) = lookup_mapping_field(mapping, &q.field)
                && let Some(sa) = quorix_index::field_search_analyzer(field)
            {
                let mut out = q.clone();
                out.analyzer = Some(sa.to_owned());
                return Ok(Query::MatchPhrase(out));
            }
            Ok(query.clone())
        }
        Query::MatchPhrasePrefix(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if q.analyzer.is_none()
                && let Some(field) = lookup_mapping_field(mapping, &q.field)
                && let Some(sa) = quorix_index::field_search_analyzer(field)
            {
                let mut out = q.clone();
                out.analyzer = Some(sa.to_owned());
                return Ok(Query::MatchPhrasePrefix(out));
            }
            Ok(query.clone())
        }
        Query::MatchBoolPrefix(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::Boolean
                && let Some(term) =
                    single_token_term_on_exact_field(mapping, &q.field, &q.query, q.boost)
            {
                return Ok(term);
            }
            let mut out = q.clone();
            if let Some(field) = lookup_mapping_field(mapping, &q.field) {
                if q.analyzer.is_none()
                    && let Some(sa) = quorix_index::field_search_analyzer(field)
                {
                    out.analyzer = Some(sa.to_owned());
                }
                if let Some(boost) = crate::mapping_boost::field_boost(mapping, &q.field) {
                    out.mapping_boost *= boost;
                }
            }
            Ok(Query::MatchBoolPrefix(out))
        }
        Query::Prefix(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(parent) = search_as_you_type_parent(mapping, &q.field)
                && (1..=20).contains(&q.value.chars().count())
            {
                // A prefix of a `search_as_you_type` field is a term of its `_index_prefix` field.
                return Ok(Query::ConstantScore(quorix_query::ConstantScoreQuery {
                    filter: Box::new(Query::Term(quorix_query::TermQuery {
                        field: format!("{parent}._index_prefix"),
                        value: quorix_query::TermValue::String(q.value.clone()),
                        doc_freq: None,
                        boost: 1.0,
                    })),
                    boost: q.boost,
                }));
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let mut out = q.clone();
                out.value = quorix_index::normalize_keyword_query_value(f, &q.value).into_owned();
                return Ok(Query::Prefix(out));
            }
            Ok(query.clone())
        }
        Query::Wildcard(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let mut out = q.clone();
                out.value = quorix_index::normalize_keyword_query_value(f, &q.value).into_owned();
                return Ok(Query::Wildcard(out));
            }
            Ok(query.clone())
        }
        Query::Regexp(q) if !in_nested && is_under_nested_path(mapping, &q.field) => {
            Ok(match_none())
        }
        Query::Regexp(q)
            if normalized_keyword_field(mapping, &q.field)
                .is_some_and(|f| f.field_type == FieldType::Wildcard) =>
        {
            // Only a `wildcard` field normalizes the pattern of a regexp query.
            let f = normalized_keyword_field(mapping, &q.field).expect("checked above");
            let mut out = q.clone();
            out.value = quorix_index::normalize_keyword_query_value(f, &q.value).into_owned();
            Ok(Query::Regexp(out))
        }
        Query::Fuzzy(q) if !in_nested && is_under_nested_path(mapping, &q.field) => {
            Ok(match_none())
        }
        Query::Bool(q) => {
            let mut out = q.clone();
            out.must = q
                .must
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            out.filter = q
                .filter
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            out.should = q
                .should
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            out.must_not = q
                .must_not
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            Ok(Query::Bool(out))
        }
        Query::ConstantScore(q) => {
            let mut out = q.clone();
            out.filter = Box::new(rewrite_scaled_and_root_nested(
                &q.filter, mapping, in_nested,
            )?);
            Ok(Query::ConstantScore(out))
        }
        Query::Boosting(q) => {
            let mut out = q.clone();
            out.positive = Box::new(rewrite_scaled_and_root_nested(
                &q.positive,
                mapping,
                in_nested,
            )?);
            out.negative = Box::new(rewrite_scaled_and_root_nested(
                &q.negative,
                mapping,
                in_nested,
            )?);
            Ok(Query::Boosting(out))
        }
        Query::DisMax(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            Ok(Query::DisMax(out))
        }
        Query::FunctionScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_scaled_and_root_nested(
                &q.query, mapping, in_nested,
            )?);
            for f in &mut out.functions {
                if let Some(filter) = &f.filter {
                    f.filter = Some(rewrite_scaled_and_root_nested(filter, mapping, in_nested)?);
                }
            }
            Ok(Query::FunctionScore(out))
        }
        Query::ScriptScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_scaled_and_root_nested(
                &q.query, mapping, in_nested,
            )?);
            Ok(Query::ScriptScore(out))
        }
        Query::Sltr(q) => Ok(Query::Sltr(q.try_map_queries(|inner| {
            rewrite_scaled_and_root_nested(inner, mapping, in_nested)
        })?)),
        Query::Pinned(q) => {
            let mut out = q.clone();
            out.organic = Box::new(rewrite_scaled_and_root_nested(
                &q.organic, mapping, in_nested,
            )?);
            Ok(Query::Pinned(out))
        }
        Query::HasChild(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_scaled_and_root_nested(
                &q.query, mapping, in_nested,
            )?);
            Ok(Query::HasChild(out))
        }
        Query::HasParent(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_scaled_and_root_nested(
                &q.query, mapping, in_nested,
            )?);
            Ok(Query::HasParent(out))
        }
        Query::Knn(q) => {
            let mut out = q.clone();
            if let Some(filter) = &q.filter {
                out.filter = Some(Box::new(rewrite_scaled_and_root_nested(
                    filter, mapping, in_nested,
                )?));
            }
            Ok(Query::Knn(out))
        }
        Query::Hybrid(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            if let Some(filter) = &q.filter {
                out.filter = Some(Box::new(rewrite_scaled_and_root_nested(
                    filter, mapping, in_nested,
                )?));
            }
            Ok(Query::Hybrid(out))
        }
        Query::Nested(q) => {
            let is_nested = lookup_mapping_field(mapping, &q.path)
                .is_some_and(|f| f.field_type == FieldType::Nested);
            if !is_nested {
                if q.ignore_unmapped {
                    return Ok(match_none());
                }
                return Err(QuorixError::QueryShard {
                    reason: format!(
                        "failed to create query: [nested] failed to find nested object under path [{}]",
                        q.path
                    ),
                    cause: None,
                });
            }
            let mut out = q.clone();
            out.query = Box::new(rewrite_scaled_and_root_nested(&q.query, mapping, true)?);
            Ok(Query::Nested(out))
        }
        Query::GeoBoundingBox(q) => check_geo_field(
            query,
            mapping,
            &q.field,
            q.ignore_unmapped,
            "geo_bounding_box",
        ),
        Query::GeoDistance(q) => {
            check_geo_field(query, mapping, &q.field, q.ignore_unmapped, "geo_distance")
        }
        Query::GeoPolygon(q) => {
            check_geo_field(query, mapping, &q.field, q.ignore_unmapped, "geo_polygon")
        }
        Query::GeoGrid(q) => {
            check_geo_field(query, mapping, &q.field, q.ignore_unmapped, "geo_grid")
        }
        Query::GeoShape(q) => {
            check_geo_field(query, mapping, &q.field, q.ignore_unmapped, "geo_shape")
        }
        Query::XyShape(q) => {
            check_geo_field(query, mapping, &q.field, q.ignore_unmapped, "xy_shape")
        }
        _ => Ok(query.clone()),
    }
}

/// Checks that the field of a spatial query is mapped with a type the query can read. An unmapped
/// field matches nothing with `ignore_unmapped` and fails the request without it.
pub(super) fn check_geo_field(
    query: &Query,
    mapping: &IndexMapping,
    field: &str,
    ignore_unmapped: bool,
    query_name: &str,
) -> QuorixResult<Query> {
    let Some(mapped) = lookup_mapping_field(mapping, field) else {
        if ignore_unmapped {
            return Ok(Query::MatchNone(quorix_query::MatchNoneQuery));
        }
        if field == "_id" && matches!(query_name, "geo_shape" | "xy_shape") {
            return Err(QuorixError::QueryShard {
                reason: format!(
                    "Field [_id] is of unsupported type [_id] for [{query_name}] query"
                ),
                cause: None,
            });
        }
        let reason = match query_name {
            "geo_polygon" => format!("failed to find geo_point field [{field}]"),
            "geo_shape" | "xy_shape" => format!("failed to find type for field [{field}]"),
            _ => format!("failed to find geo field [{field}]"),
        };
        return Err(QuorixError::QueryShard {
            reason,
            cause: None,
        });
    };
    let field_type = mapped.field_type;
    let supported = match query_name {
        "geo_polygon" => field_type == FieldType::GeoPoint,
        "xy_shape" => matches!(field_type, FieldType::XyPoint | FieldType::XyShape),
        // A derived field computes its geometry from a script.
        _ => matches!(
            field_type,
            FieldType::GeoPoint | FieldType::GeoShape | FieldType::Derived
        ),
    };
    if supported {
        return Ok(query.clone());
    }
    let type_name = field_type.as_str();
    Err(QuorixError::QueryShard {
        reason: match query_name {
            "geo_polygon" => format!("field [{field}] is not a geo_point field"),
            "geo_shape" | "xy_shape" => format!(
                "Field [{field}] is of unsupported type [{type_name}] for [{query_name}] query"
            ),
            _ => format!(
                "type [{type_name}] for field [{field}] is not supported for [{query_name}] queries. Must be one of [geo_point] or [geo_shape]"
            ),
        },
        cause: None,
    })
}

pub(crate) fn extract_mapped_derived_fields(
    mapping: &IndexMapping,
) -> BTreeMap<String, quorix_index::DerivedFieldSpec> {
    use quorix_index::mapping::schema::{
        FIELD_META_DERIVED_FORMAT, FIELD_META_DERIVED_IGNORE_MALFORMED,
        FIELD_META_DERIVED_PREFILTER_FIELD, FIELD_META_DERIVED_PROPERTIES,
        FIELD_META_DERIVED_SCRIPT_LANG, FIELD_META_DERIVED_SCRIPT_SOURCE, FIELD_META_DERIVED_TYPE,
    };
    let mut out = BTreeMap::new();
    for (name, fm) in &mapping.fields {
        if fm.field_type != FieldType::Derived {
            continue;
        }
        let Some(meta) = fm.meta.as_ref() else {
            continue;
        };
        let Some(type_str) = meta.get(FIELD_META_DERIVED_TYPE).map(String::as_str) else {
            continue;
        };
        let Some(source) = meta.get(FIELD_META_DERIVED_SCRIPT_SOURCE).cloned() else {
            continue;
        };
        let Ok(field_type) = quorix_index::DerivedFieldType::parse(type_str) else {
            continue;
        };
        let mut spec = quorix_index::DerivedFieldSpec::new(field_type, source);
        if let Some(lang) = meta.get(FIELD_META_DERIVED_SCRIPT_LANG) {
            spec.script.lang.clone_from(lang);
        }
        spec.prefilter_field = meta.get(FIELD_META_DERIVED_PREFILTER_FIELD).cloned();
        spec.format = meta.get(FIELD_META_DERIVED_FORMAT).cloned();
        if let Some(ign) = meta.get(FIELD_META_DERIVED_IGNORE_MALFORMED) {
            spec.ignore_malformed = ign.eq_ignore_ascii_case("true");
        }
        if let Some(raw) = meta.get(FIELD_META_DERIVED_PROPERTIES) {
            spec.properties = serde_json::from_str(raw).unwrap_or_default();
        }
        out.insert(name.clone(), spec);
    }
    out
}

/// Encodes `scaled_float` literals inside the queries of `filter` / `filters`
/// aggregations (recursively through sub-aggregations), which never pass
/// through [`rewrite_query_for_index`].
pub(super) fn rewrite_agg_tree_scaled(
    tree: &quorix_agg::AggTree,
    mapping: &IndexMapping,
) -> QuorixResult<quorix_agg::AggTree> {
    use quorix_agg::{AggKind, FiltersInput};
    let mut out = tree.clone();
    for spec in out.aggs.values_mut() {
        match &mut spec.kind {
            AggKind::Terms(t) => {
                // An `ip` terms aggregation can only substitute a valid IP literal for missing.
                if let Some(quorix_agg::TermsMissing::String(m)) = &t.missing
                    && lookup_mapping_field(mapping, &t.field)
                        .is_some_and(|f| f.field_type == FieldType::Ip)
                    && m.parse::<std::net::IpAddr>().is_err()
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("'{m}' is not an IP string literal."),
                    });
                }
            }
            AggKind::Filter(f) => {
                f.filter = rewrite_scaled_and_root_nested(&f.filter, mapping, true)?;
            }
            AggKind::Filters(f) => match &mut f.filters {
                FiltersInput::Keyed(m) => {
                    for q in m.values_mut() {
                        *q = rewrite_scaled_and_root_nested(q, mapping, true)?;
                    }
                }
                FiltersInput::Anonymous(v) => {
                    for q in v.iter_mut() {
                        *q = rewrite_scaled_and_root_nested(q, mapping, true)?;
                    }
                }
            },
            _ => {}
        }
        if !spec.sub_aggs.is_empty() {
            spec.sub_aggs = rewrite_agg_tree_scaled(&spec.sub_aggs, mapping)?;
        }
    }
    Ok(out)
}

/// Tells each sort of a `top_hits` whether `mapping` has its field.
pub(super) fn mark_mapped_sort_fields(tree: &mut quorix_agg::AggTree, mapping: &IndexMapping) {
    for spec in tree.aggs.values_mut() {
        if let quorix_agg::AggKind::Metric(quorix_agg::MetricAggSpec::TopHits(hits)) =
            &mut spec.kind
        {
            for sort in &mut hits.sort {
                sort.mapped |= lookup_mapping_field(mapping, &sort.field).is_some()
                    || below_flat_object(mapping, &sort.field);
            }
        }
        mark_mapped_sort_fields(&mut spec.sub_aggs, mapping);
    }
}

/// Records on every `significant_terms` that the index `index` maps its field.
pub(super) fn mark_mapped_significant_fields(
    tree: &mut quorix_agg::AggTree,
    mapping: &IndexMapping,
    index: &str,
) {
    for spec in tree.aggs.values_mut() {
        if let quorix_agg::AggKind::SignificantTerms(significant) = &mut spec.kind
            && lookup_mapping_field(mapping, &significant.field).is_some()
        {
            significant.mapped_by.push(index.to_owned());
        }
        mark_mapped_significant_fields(&mut spec.sub_aggs, mapping, index);
    }
}

/// Column kinds of the date and boolean fields of the targets, for aggregations over indices
/// without a document. Fields that the user cannot see stay unknown.
pub(super) fn declared_fields(
    _engine: &SingleNodeEngine,
    scope: &SearchScope,
    shards: &[Arc<IndexShard>],
    sec: &SecurityContext,
) -> quorix_agg::DeclaredFields {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        rules: &crate::field_rules::FieldRules<'_>,
        out: &mut quorix_agg::DeclaredFields,
    ) {
        for (name, field) in fields {
            let path = format!("{prefix}{name}");
            let kind = match field.field_type {
                FieldType::Date | FieldType::DateNanos => {
                    Some(quorix_index::ColumnKind::DateMillis)
                }
                FieldType::Boolean => Some(quorix_index::ColumnKind::Boolean),
                _ => None,
            };
            if let Some(kind) = kind
                && rules.is_allowed(&path)
            {
                let format = quorix_index::field_date_format(field).map(str::to_owned);
                out.entry(path.clone()).or_insert((kind, format));
            }
            walk(&format!("{path}."), &field.sub_fields, rules, out);
        }
    }
    let mut out = quorix_agg::DeclaredFields::new();
    for (owner, shard) in shards.iter().enumerate() {
        let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, owner);
        walk("", &shard.unscoped_mapping.load().fields, &rules, &mut out);
    }
    out
}

/// Refuses a sort of `top_hits` that would have to calculate with text.
pub(super) fn check_top_hits_modes(
    hits: &quorix_agg::TopHitsSpec,
    mapping: &IndexMapping,
) -> QuorixResult<()> {
    use quorix_search::SortMode;
    for sort in &hits.sort {
        let calculated = matches!(
            sort.mode,
            Some(SortMode::Sum | SortMode::Avg | SortMode::Median)
        );
        if calculated
            && lookup_mapping_field(mapping, &sort.field).is_some_and(|field| {
                matches!(
                    field.field_type,
                    FieldType::Keyword
                        | FieldType::ConstantKeyword
                        | FieldType::Wildcard
                        | FieldType::Ip
                )
            })
        {
            return Err(QuorixError::QueryShard {
                reason: "we only support AVG, MEDIAN and SUM on number based fields".to_owned(),
                cause: None,
            });
        }
    }
    Ok(())
}

/// Refuses an aggregation on a field type it cannot read, also where no document holds the field.
pub(super) fn check_agg_field_type(
    spec: &quorix_agg::AggSpec,
    mapping: &IndexMapping,
    derived: &BTreeMap<String, quorix_index::DerivedFieldSpec>,
    rules: &crate::field_rules::FieldRules<'_>,
) -> QuorixResult<()> {
    use FieldType as T;
    use quorix_agg::{AggKind, MetricAggSpec};
    if let AggKind::Metric(
        MetricAggSpec::Avg(m)
        | MetricAggSpec::Sum(m)
        | MetricAggSpec::Min(m)
        | MetricAggSpec::Max(m),
    ) = &spec.kind
        && let Some(serde_json::Value::String(raw)) = spec
            .value_sources
            .first()
            .and_then(|vs| vs.missing.as_ref())
        && let Some(fm) = lookup_mapping_field(mapping, &m.field)
        && matches!(
            fm.field_type,
            T::Byte
                | T::Short
                | T::Integer
                | T::Long
                | T::UnsignedLong
                | T::Float
                | T::Double
                | T::HalfFloat
                | T::ScaledFloat
        )
        && raw.trim().parse::<f64>().is_err()
    {
        return Err(QuorixError::Parsing {
            reason: format!("__number_format: For input string: \"{raw}\""),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let (agg, field) = match &spec.kind {
        AggKind::Terms(t) => ("terms", &t.field),
        AggKind::RareTerms(t) => ("rare_terms", &t.field),
        AggKind::SignificantTerms(t) => ("significant_terms", &t.field),
        AggKind::Histogram(h) => ("histogram", &h.field),
        AggKind::Metric(MetricAggSpec::Percentiles(m)) => ("percentiles", &m.field),
        AggKind::Metric(MetricAggSpec::PercentileRanks(m)) => ("percentile_ranks", &m.field),
        AggKind::Metric(MetricAggSpec::GeoBounds(m)) => ("geo_bounds", &m.field),
        AggKind::GeohashGrid(g) => ("geohash_grid", &g.field),
        AggKind::GeotileGrid(g) => ("geotile_grid", &g.field),
        AggKind::GeohexGrid(g) => ("geohex_grid", &g.field),
        AggKind::Metric(MetricAggSpec::MedianAbsoluteDeviation(m)) => {
            ("median_absolute_deviation", &m.field)
        }
        _ => return Ok(()),
    };
    if !spec.value_sources.is_empty() || derived.contains_key(field) || !rules.is_allowed(field) {
        return Ok(());
    }
    let Some(field_mapping) = lookup_mapping_field(mapping, field) else {
        return Ok(());
    };
    let kind = field_mapping.field_type;
    if agg == "median_absolute_deviation" {
        // The other types are refused with those of the plain metrics.
        if matches!(kind, T::Text | T::MatchOnlyText | T::SearchAsYouType)
            && !quorix_index::field_params(field_mapping).fielddata
        {
            return Err(QuorixError::IllegalArgument {
                reason: crate::field_query_checks::no_text_fielddata(field),
            });
        }
        return Ok(());
    }
    let geo = matches!(kind, T::GeoPoint | T::GeoShape);
    let range = matches!(
        kind,
        T::IntegerRange | T::FloatRange | T::LongRange | T::DoubleRange | T::DateRange | T::IpRange
    );
    let refused = match agg {
        "geo_bounds" => !geo && !matches!(kind, T::Text | T::MatchOnlyText | T::Binary),
        "geohash_grid" | "geotile_grid" | "geohex_grid" => !geo,
        "histogram" => geo,
        "percentiles"
            if matches!(
                &spec.kind,
                AggKind::Metric(MetricAggSpec::Percentiles(p))
                    if matches!(p.method, quorix_agg::PercentileMethod::Hdr { .. })
            ) && !matches!(
                kind,
                T::Byte
                    | T::Short
                    | T::Integer
                    | T::Long
                    | T::UnsignedLong
                    | T::HalfFloat
                    | T::Float
                    | T::Double
                    | T::ScaledFloat
                    | T::Date
                    | T::DateNanos
            ) =>
        {
            true
        }
        _ => geo || range,
    };
    if refused {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Field [{field}] of type [{}] is not supported for aggregation [{agg}]",
                kind.as_str()
            ),
        });
    }
    Ok(())
}

/// Refuses what the mapping alone decides: a metric over a field without numbers, also where no
/// document holds the field, and `variable_width_histogram` below a `missing` of an unmapped
/// field, which collects like several buckets.
pub(super) fn check_aggs_against_mapping(
    tree: &quorix_agg::AggTree,
    mapping: &IndexMapping,
    derived: &BTreeMap<String, quorix_index::DerivedFieldSpec>,
    rules: &crate::field_rules::FieldRules<'_>,
) -> QuorixResult<()> {
    use quorix_agg::{AggKind, MetricAggSpec};
    for (_, spec) in tree.iter() {
        let metric = match &spec.kind {
            AggKind::Metric(metric) => match metric {
                MetricAggSpec::Min(f) => Some(("min", &f.field, f.script.is_some())),
                MetricAggSpec::Max(f) => Some(("max", &f.field, f.script.is_some())),
                MetricAggSpec::Sum(f) => Some(("sum", &f.field, f.script.is_some())),
                MetricAggSpec::Avg(f) => Some(("avg", &f.field, f.script.is_some())),
                MetricAggSpec::Stats(f) => Some(("stats", &f.field, f.script.is_some())),
                MetricAggSpec::ExtendedStats(e) => Some((
                    "extended_stats",
                    &e.field_spec.field,
                    e.field_spec.script.is_some(),
                )),
                MetricAggSpec::MedianAbsoluteDeviation(m) => {
                    Some(("median_absolute_deviation", &m.field, false))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((agg, field, false)) = metric
            && !derived.contains_key(field)
            && rules.is_allowed(field)
            && let Some(kind) = lookup_mapping_field(mapping, field).map(|f| f.field_type)
        {
            use FieldType as T;
            let no_numbers = matches!(
                kind,
                T::Keyword
                    | T::ConstantKeyword
                    | T::Wildcard
                    | T::Ip
                    | T::GeoPoint
                    | T::GeoShape
                    | T::IntegerRange
                    | T::FloatRange
                    | T::LongRange
                    | T::DoubleRange
                    | T::DateRange
                    | T::IpRange
            ) || (agg == "median_absolute_deviation"
                && matches!(kind, T::Boolean | T::Date | T::DateNanos));
            if kind == T::Binary {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Can't load fielddata on [{field}] because fielddata is unsupported on fields of type [binary]. Use doc values instead."
                    ),
                });
            }
            if no_numbers {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Field [{field}] of type [{}] is not supported for aggregation [{agg}]",
                        kind.as_str()
                    ),
                });
            }
        }
        check_agg_field_type(spec, mapping, derived, rules)?;
        if let AggKind::Metric(MetricAggSpec::TopHits(hits)) = &spec.kind {
            check_top_hits_modes(hits, mapping)?;
        }
        if let AggKind::Metric(MetricAggSpec::GeoCentroid(gc)) = &spec.kind
            && let Some(meta) = lookup_mapping_field(mapping, &gc.field)
            && !matches!(meta.field_type, FieldType::GeoPoint)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Field [{}] of type [{}] is not supported for aggregation [geo_centroid]",
                    gc.field,
                    meta.field_type.as_str()
                ),
            });
        }
        if let AggKind::Missing(missing) = &spec.kind
            // A `missing` value or script would give the field values.
            && spec.value_sources.is_empty()
            && !missing.field.is_empty()
            && !missing.field.starts_with('_')
            && !derived.contains_key(&missing.field)
            && lookup_mapping_field(mapping, &missing.field).is_none()
            && !below_flat_object(mapping, &missing.field)
            && spec.sub_aggs.iter().any(|(_, sub)| {
                matches!(
                    sub.kind,
                    AggKind::Metric(MetricAggSpec::VariableWidthHistogram(_))
                )
            })
        {
            return Err(QuorixError::IllegalArgument {
                reason: "[variable_width_histogram] cannot be nested inside an aggregation that collects more than a single bucket.".to_owned(),
            });
        }
        check_aggs_against_mapping(&spec.sub_aggs, mapping, derived, rules)?;
    }
    Ok(())
}

/// Whether `path` names a value inside a `flat_object`, which the mapping does not list.
pub(super) fn below_flat_object(mapping: &IndexMapping, path: &str) -> bool {
    path.match_indices('.').any(|(at, _)| {
        lookup_mapping_field(mapping, &path[..at])
            .is_some_and(|f| f.field_type == FieldType::FlatObject)
    })
}

/// Fails a query with a value its field cannot take, for an index without segments, where the
/// execution does not see the mapping. Fields that `sec` hides count as unmapped.
pub(super) fn check_values_against_mapping(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    let rules = crate::field_rules::FieldRules::from_resolved(sec);
    quorix_query::reject_unfit_values(query, &|field| {
        if !rules.is_allowed(field) {
            return None;
        }
        lookup_mapping_field(mapping, field).map(|f| f.field_type.as_str().to_owned())
    })
}

/// Resolves `field` through `mapping`'s aliases only when `rules` allows unmasked access to
/// `field`, leaving restricted aliases intact so segment readers enforce their rules.
pub(crate) fn resolve_alias_with_rules<'a>(
    mapping: &'a IndexMapping,
    field: &'a str,
    rules: Option<&SecurityContext>,
) -> QuorixResult<&'a str> {
    let target = resolve_field_alias(mapping, field)?;
    if target != field
        && rules.is_some_and(|r| {
            let fr = crate::field_rules::FieldRules::from_resolved(r);
            !fr.is_field_and_target_unmasked(field, target)
        })
    {
        return Ok(field);
    }
    Ok(target)
}

pub(crate) fn rewrite_query_for_index(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
) -> QuorixResult<quorix_query::Query> {
    rewrite_query_for_index_with_rules(query, mapping, None)
}

pub(crate) fn rewrite_query_for_index_with_rules(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
    rules: Option<&SecurityContext>,
) -> QuorixResult<quorix_query::Query> {
    let aliased = rewrite_query_aliases(query, mapping, rules)?;
    let visible = rules
        .map(|r| crate::field_rules::FieldRules::from_resolved(r).visible_mapping_cow(mapping));
    let check_mapping = visible.as_deref().unwrap_or(mapping);
    let rewritten = rewrite_scaled_and_root_nested(&aliased, check_mapping, false)?;
    if mapping_has_nested_fields(mapping) {
        let root_filter = quorix_query::Query::Term(quorix_query::TermQuery {
            doc_freq: None,
            field: QUORIX_ROOT_FIELD.to_owned(),
            value: quorix_query::TermValue::String("1".to_owned()),
            boost: 1.0,
        });
        let wrapped = quorix_query::Query::Bool(quorix_query::BoolQuery {
            must: vec![rewritten],
            filter: vec![root_filter],
            should: Vec::new(),
            must_not: Vec::new(),
            minimum_should_match: None,
            boost: 1.0,
        });
        Ok(wrapped)
    } else {
        Ok(rewritten)
    }
}

pub(super) fn rank_feature_fielddata_error(kind: FieldType) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!(
            "[{}] fields do not support sorting, scripting or aggregating",
            kind.as_str()
        ),
    }
}

pub(super) fn rewrite_query_aliases(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
    rules: Option<&SecurityContext>,
) -> QuorixResult<quorix_query::Query> {
    use quorix_query::Query;
    let resolve = |field: &str| -> QuorixResult<String> {
        // `_routing` is answered from the hidden field that holds the routing of a document.
        if field == "_routing" {
            return Ok(crate::join_field::ROUTING_FIELD.to_owned());
        }
        resolve_alias_with_rules(mapping, field, rules).map(str::to_owned)
    };
    let resolve_field_spec = |spec: &str| -> QuorixResult<String> {
        if let Some((pat, boost)) = spec.rsplit_once('^') {
            if pat.contains(['*', '?']) {
                return Ok(spec.to_owned());
            }
            let target = resolve(pat)?;
            Ok(format!("{target}^{boost}"))
        } else if spec.contains(['*', '?']) {
            Ok(spec.to_owned())
        } else {
            resolve(spec)
        }
    };
    Ok(match query {
        Query::MatchAll(_) | Query::MatchNone(_) | Query::Ids(_) | Query::Script(_) => {
            query.clone()
        }
        Query::Slice(q) => {
            let mut out = q.clone();
            if out.field != "_id" {
                out.field = resolve(&q.field)?;
            }
            Query::Slice(out)
        }
        Query::ScriptScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_query_aliases(&q.query, mapping, rules)?);
            Query::ScriptScore(out)
        }
        Query::Sltr(q) => {
            Query::Sltr(q.try_map_queries(|inner| rewrite_query_aliases(inner, mapping, rules))?)
        }
        Query::Term(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Term(out)
        }
        Query::Terms(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Terms(out)
        }
        Query::Exists(q) => {
            let unrestricted = SecurityContext::unrestricted();
            let resolved_sec = rules.unwrap_or(&unrestricted);
            let visible = crate::field_rules::FieldRules::from_resolved(resolved_sec)
                .visible_mapping(mapping);
            if let Some(expanded) = crate::exists_expand::expand(q, &visible)? {
                return Ok(expanded);
            }
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            out.is_leaf = visible
                .as_mapping()
                .get_field_path(&out.field)
                .is_some_and(|field| {
                    !matches!(
                        field.field_type,
                        FieldType::Object | FieldType::Nested | FieldType::FlatObject
                    )
                });
            Query::Exists(out)
        }
        Query::Prefix(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Prefix(out)
        }
        Query::Range(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Range(out)
        }
        Query::Match(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Match(out)
        }
        Query::MatchPhrase(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::MatchPhrase(out)
        }
        Query::MatchPhrasePrefix(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::MatchPhrasePrefix(out)
        }
        Query::MatchBoolPrefix(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::MatchBoolPrefix(out)
        }
        Query::MultiMatch(q) => {
            let mut out = q.clone();
            out.fields = q
                .fields
                .iter()
                .map(|f| resolve_field_spec(f))
                .collect::<QuorixResult<_>>()?;
            Query::MultiMatch(out)
        }
        Query::CombinedFields(q) => {
            let mut out = q.clone();
            out.fields = q
                .fields
                .iter()
                .map(|f| resolve_field_spec(f))
                .collect::<QuorixResult<_>>()?;
            Query::CombinedFields(out)
        }
        Query::CommonTerms(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::CommonTerms(out)
        }
        Query::TermsSet(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            if let Some(ref msm_field) = q.minimum_should_match_field {
                out.minimum_should_match_field = Some(resolve(msm_field)?);
            }
            Query::TermsSet(out)
        }
        Query::Wildcard(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Wildcard(out)
        }
        Query::Regexp(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Regexp(out)
        }
        Query::Fuzzy(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Fuzzy(out)
        }
        Query::QueryString(q) => {
            let mut out = q.clone();
            if let Some(ref df) = q.default_field
                && df != "*"
                && !df.contains(['*', '?'])
            {
                out.default_field = Some(resolve(df)?);
            }
            out.fields = q
                .fields
                .iter()
                .map(|f| resolve_field_spec(f))
                .collect::<QuorixResult<_>>()?;
            Query::QueryString(out)
        }
        Query::SimpleQueryString(q) => {
            let mut out = q.clone();
            out.fields = q
                .fields
                .iter()
                .map(|f| resolve_field_spec(f))
                .collect::<QuorixResult<_>>()?;
            Query::SimpleQueryString(out)
        }
        Query::Bool(q) => {
            let mut out = q.clone();
            out.must = q
                .must
                .iter()
                .map(|c| rewrite_query_aliases(c, mapping, rules))
                .collect::<QuorixResult<_>>()?;
            out.filter = q
                .filter
                .iter()
                .map(|c| rewrite_query_aliases(c, mapping, rules))
                .collect::<QuorixResult<_>>()?;
            out.should = q
                .should
                .iter()
                .map(|c| rewrite_query_aliases(c, mapping, rules))
                .collect::<QuorixResult<_>>()?;
            out.must_not = q
                .must_not
                .iter()
                .map(|c| rewrite_query_aliases(c, mapping, rules))
                .collect::<QuorixResult<_>>()?;
            Query::Bool(out)
        }
        Query::ConstantScore(q) => {
            let mut out = q.clone();
            out.filter = Box::new(rewrite_query_aliases(&q.filter, mapping, rules)?);
            Query::ConstantScore(out)
        }
        Query::Boosting(q) => {
            let mut out = q.clone();
            out.positive = Box::new(rewrite_query_aliases(&q.positive, mapping, rules)?);
            out.negative = Box::new(rewrite_query_aliases(&q.negative, mapping, rules)?);
            Query::Boosting(out)
        }
        Query::DisMax(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(|c| rewrite_query_aliases(c, mapping, rules))
                .collect::<QuorixResult<_>>()?;
            Query::DisMax(out)
        }
        Query::FunctionScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_query_aliases(&q.query, mapping, rules)?);
            Query::FunctionScore(out)
        }
        Query::Intervals(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            rewrite_interval_rule_aliases(&mut out.rule, &resolve)?;
            Query::Intervals(out)
        }
        Query::Span(q) => Query::Span(q.try_map_fields(&resolve)?),
        Query::GeoBoundingBox(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::GeoBoundingBox(out)
        }
        Query::GeoDistance(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::GeoDistance(out)
        }
        Query::GeoPolygon(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::GeoPolygon(out)
        }
        Query::GeoGrid(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::GeoGrid(out)
        }
        Query::GeoShape(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::GeoShape(out)
        }
        Query::XyShape(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::XyShape(out)
        }
        Query::MoreLikeThis(q) => {
            let mut out = q.clone();
            out.fields = q
                .fields
                .iter()
                .map(|f| resolve(f))
                .collect::<QuorixResult<_>>()?;
            Query::MoreLikeThis(out)
        }
        Query::Pinned(q) => {
            let mut out = q.clone();
            out.organic = Box::new(rewrite_query_aliases(&q.organic, mapping, rules)?);
            Query::Pinned(out)
        }
        Query::DistanceFeature(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::DistanceFeature(out)
        }
        Query::RankFeature(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::RankFeature(out)
        }
        Query::RankFeatures(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::RankFeatures(out)
        }
        Query::Nested(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_query_aliases(&q.query, mapping, rules)?);
            Query::Nested(out)
        }
        Query::HasChild(q) => {
            let mut out = q.clone();
            *out.query = rewrite_query_aliases(&q.query, mapping, rules)?;
            crate::join_field::resolve_has_child(mapping, &out)?
        }
        Query::HasParent(q) => {
            let mut out = q.clone();
            *out.query = rewrite_query_aliases(&q.query, mapping, rules)?;
            crate::join_field::resolve_has_parent(mapping, &out)?
        }
        Query::ParentId(q) => crate::join_field::resolve_parent_id(mapping, q)?,
        Query::Knn(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            if let Some(filter) = q.filter.as_deref() {
                out.filter = Some(Box::new(rewrite_query_aliases(filter, mapping, rules)?));
            }
            Query::Knn(out)
        }
        Query::KnnResolved(_) => {
            return Err(QuorixError::Internal {
                reason: "resolved knn query must not be rewritten for field aliases".to_owned(),
                caused_by: None,
            });
        }
        Query::Neural(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            if let Some(filter) = q.filter.as_deref() {
                out.filter = Some(Box::new(rewrite_query_aliases(filter, mapping, rules)?));
            }
            Query::Neural(out)
        }
        Query::TermsLookup(_) => query.clone(),
        Query::Hybrid(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(|sub| rewrite_query_aliases(sub, mapping, rules))
                .collect::<QuorixResult<Vec<_>>>()?;
            if let Some(filter) = q.filter.as_deref() {
                out.filter = Some(Box::new(rewrite_query_aliases(filter, mapping, rules)?));
            }
            Query::Hybrid(out)
        }
        Query::NeuralSparse(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::NeuralSparse(out)
        }
    })
}

pub(super) fn rewrite_interval_rule_aliases(
    rule: &mut quorix_query::IntervalRule,
    resolve: &impl Fn(&str) -> QuorixResult<String>,
) -> QuorixResult<()> {
    use quorix_query::IntervalRule;
    match rule {
        IntervalRule::Match(r) => {
            if let Some(ref mut uf) = r.use_field {
                *uf = resolve(uf)?;
            }
            if let Some(ref mut f) = r.filter
                && let Some(inner) = f.rule_mut()
            {
                rewrite_interval_rule_aliases(inner, resolve)?;
            }
        }
        IntervalRule::Prefix(r) => {
            if let Some(ref mut uf) = r.use_field {
                *uf = resolve(uf)?;
            }
        }
        IntervalRule::Wildcard(r) => {
            if let Some(ref mut uf) = r.use_field {
                *uf = resolve(uf)?;
            }
        }
        IntervalRule::Fuzzy(r) => {
            if let Some(ref mut uf) = r.use_field {
                *uf = resolve(uf)?;
            }
        }
        IntervalRule::Regexp(r) => {
            if let Some(ref mut uf) = r.use_field {
                *uf = resolve(uf)?;
            }
        }
        IntervalRule::AllOf(r) => {
            for child in &mut r.intervals {
                rewrite_interval_rule_aliases(child, resolve)?;
            }
            if let Some(ref mut f) = r.filter
                && let Some(inner) = f.rule_mut()
            {
                rewrite_interval_rule_aliases(inner, resolve)?;
            }
        }
        IntervalRule::AnyOf(r) => {
            for child in &mut r.intervals {
                rewrite_interval_rule_aliases(child, resolve)?;
            }
            if let Some(ref mut f) = r.filter
                && let Some(inner) = f.rule_mut()
            {
                rewrite_interval_rule_aliases(inner, resolve)?;
            }
        }
    }
    Ok(())
}
