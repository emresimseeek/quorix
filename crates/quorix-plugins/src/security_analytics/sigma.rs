//! Pure-Rust Sigma rule parser (YAML & JSON), boolean condition evaluator,
//! and Security Analytics findings/alerts/correlations engine.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`), zero external dependencies.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::json::{SecAnaJson, parse_json};

/// Match operator extracted from a Sigma field key modifier (e.g. `CommandLine|contains|all`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldMatchOp {
    Exact,
    Contains,
    StartsWith,
    EndsWith,
}

/// Single field matcher inside a Sigma `selection*` or `filter*` block.
#[derive(Debug, Clone)]
pub struct SigmaFieldMatcher {
    pub field: String,
    pub op: FieldMatchOp,
    pub match_all: bool,
    pub values: Vec<String>,
}

impl SigmaFieldMatcher {
    #[must_use]
    pub fn matches_doc(&self, doc: &SecAnaJson) -> bool {
        let Some(field_val) = lookup_field(doc, &self.field) else {
            return false;
        };
        let candidates: Vec<String> = match field_val {
            SecAnaJson::Array(items) => items.iter().map(SecAnaJson::to_display_string).collect(),
            other => vec![other.to_display_string()],
        };
        if self.match_all {
            self.values
                .iter()
                .all(|needle| candidates.iter().any(|c| match_value(c, needle, self.op)))
        } else {
            self.values
                .iter()
                .any(|needle| candidates.iter().any(|c| match_value(c, needle, self.op)))
        }
    }
}

/// Parsed Sigma detection rule.
#[derive(Debug, Clone)]
pub struct SigmaRule {
    pub id: String,
    pub title: String,
    pub level: String,
    pub logsource: BTreeMap<String, String>,
    /// Named detection blocks (`selection`, `selection_1`, `filter`, etc.).
    /// Within a block, all field matchers must match (logical AND).
    pub selections: BTreeMap<String, Vec<SigmaFieldMatcher>>,
    /// Raw Sigma boolean condition expression (e.g. `"selection and not filter"`).
    pub condition: String,
}

impl SigmaRule {
    /// Parses a Sigma rule from either JSON or YAML text.
    pub fn parse(input: &str) -> Result<Self, String> {
        let trimmed = input.trim();
        let json = if trimmed.starts_with('{') {
            parse_json(trimmed.as_bytes())?
        } else {
            parse_sigma_yaml(trimmed)?
        };
        Self::from_json(&json)
    }

    /// Builds a [`SigmaRule`] from a parsed [`SecAnaJson`] object.
    pub fn from_json(json: &SecAnaJson) -> Result<Self, String> {
        let Some(root) = json.as_object() else {
            return Err("Sigma rule must be an object".to_owned());
        };
        let id = root
            .get("id")
            .and_then(SecAnaJson::as_str)
            .unwrap_or("sigma-unnamed")
            .to_owned();
        let title = root
            .get("title")
            .and_then(SecAnaJson::as_str)
            .ok_or_else(|| "Sigma rule requires [title]".to_owned())?
            .to_owned();
        let level = root
            .get("level")
            .and_then(SecAnaJson::as_str)
            .unwrap_or("medium")
            .to_owned();
        let mut logsource = BTreeMap::new();
        if let Some(ls) = root.get("logsource").and_then(SecAnaJson::as_object) {
            for (k, v) in ls {
                logsource.insert(k.clone(), v.to_display_string());
            }
        }
        let Some(detection) = root.get("detection").and_then(SecAnaJson::as_object) else {
            return Err("Sigma rule requires [detection] section".to_owned());
        };
        let condition = detection
            .get("condition")
            .and_then(SecAnaJson::as_str)
            .ok_or_else(|| "Sigma rule detection requires [condition]".to_owned())?
            .to_owned();
        validate_condition_depth(&condition)?;

        let mut selections = BTreeMap::new();
        for (name, val) in detection {
            if name == "condition" || name == "timeframe" {
                continue;
            }
            let Some(map) = val.as_object() else {
                return Err(format!("Sigma detection block [{name}] must be an object"));
            };
            let mut matchers = Vec::new();
            for (raw_key, raw_val) in map {
                matchers.push(parse_field_matcher(raw_key, raw_val));
            }
            selections.insert(name.clone(), matchers);
        }

        Ok(Self {
            id,
            title,
            level,
            logsource,
            selections,
            condition,
        })
    }

    /// Evaluates this Sigma rule against a JSON log document.
    #[must_use]
    pub fn evaluate(&self, doc: &SecAnaJson) -> bool {
        let mut results = BTreeMap::new();
        for (name, matchers) in &self.selections {
            let matched = matchers.iter().all(|m| m.matches_doc(doc));
            results.insert(name.as_str(), matched);
        }
        eval_condition(&self.condition, &results)
    }
}

fn parse_field_matcher(raw_key: &str, raw_val: &SecAnaJson) -> SigmaFieldMatcher {
    let mut parts = raw_key.split('|');
    let field = parts.next().unwrap_or(raw_key).trim().to_owned();
    let mut op = FieldMatchOp::Exact;
    let mut match_all = false;
    for modifier in parts {
        match modifier.trim().to_ascii_lowercase().as_str() {
            "contains" => op = FieldMatchOp::Contains,
            "startswith" => op = FieldMatchOp::StartsWith,
            "endswith" => op = FieldMatchOp::EndsWith,
            "all" => match_all = true,
            _ => {}
        }
    }
    let values = match raw_val {
        SecAnaJson::Array(arr) => arr.iter().map(SecAnaJson::to_display_string).collect(),
        other => vec![other.to_display_string()],
    };
    SigmaFieldMatcher {
        field,
        op,
        match_all,
        values,
    }
}

fn lookup_field<'a>(doc: &'a SecAnaJson, path: &str) -> Option<&'a SecAnaJson> {
    if let Some(direct) = doc.get(path) {
        return Some(direct);
    }
    let mut current = doc;
    for segment in path.split('.') {
        current = current.get(segment)?;
    }
    Some(current)
}

#[inline]
fn match_value(candidate: &str, pattern: &str, op: FieldMatchOp) -> bool {
    let cand = candidate.to_ascii_lowercase();
    let pat = pattern.to_ascii_lowercase();
    match op {
        FieldMatchOp::Contains => {
            if pat.contains('*') || pat.contains('?') {
                wildcard_match(&cand, &format!("*{pat}*"))
            } else {
                cand.contains(&pat)
            }
        }
        FieldMatchOp::StartsWith => cand.starts_with(&pat),
        FieldMatchOp::EndsWith => cand.ends_with(&pat),
        FieldMatchOp::Exact => {
            if pat.contains('*') || pat.contains('?') {
                wildcard_match(&cand, &pat)
            } else {
                cand == pat
            }
        }
    }
}

fn wildcard_match(text: &str, pattern: &str) -> bool {
    let t = text.as_bytes();
    let p = pattern.as_bytes();
    let (mut ti, mut pi) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            ti += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(s) = star_idx {
            pi = s + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

const MAX_CONDITION_DEPTH: usize = 64;
const MAX_YAML_DEPTH: usize = 64;

/// Tokenizes and evaluates a Sigma boolean `condition` expression.
fn eval_condition(expr: &str, results: &BTreeMap<&str, bool>) -> bool {
    let tokens = tokenize_condition(expr);
    let mut parser = CondParser {
        tokens: &tokens,
        pos: 0,
        results,
        depth: 0,
    };
    parser.parse_or()
}

fn validate_condition_depth(expr: &str) -> Result<(), String> {
    let tokens = tokenize_condition(expr);
    let mut paren_depth = 0usize;
    let mut not_run = 0usize;
    for tok in &tokens {
        match tok {
            CondTok::LParen => {
                paren_depth += 1;
                if paren_depth + not_run > MAX_CONDITION_DEPTH {
                    return Err(format!(
                        "Sigma condition nesting depth exceeded maximum ({MAX_CONDITION_DEPTH})"
                    ));
                }
            }
            CondTok::RParen => {
                paren_depth = paren_depth.saturating_sub(1);
                not_run = 0;
            }
            CondTok::Word(w) if w.eq_ignore_ascii_case("not") => {
                not_run += 1;
                if paren_depth + not_run > MAX_CONDITION_DEPTH {
                    return Err(format!(
                        "Sigma condition nesting depth exceeded maximum ({MAX_CONDITION_DEPTH})"
                    ));
                }
            }
            CondTok::Word(_) => not_run = 0,
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CondTok {
    LParen,
    RParen,
    Word(String),
}

fn tokenize_condition(expr: &str) -> Vec<CondTok> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    for ch in expr.chars() {
        match ch {
            '(' => {
                if !cur.is_empty() {
                    toks.push(CondTok::Word(std::mem::take(&mut cur)));
                }
                toks.push(CondTok::LParen);
            }
            ')' => {
                if !cur.is_empty() {
                    toks.push(CondTok::Word(std::mem::take(&mut cur)));
                }
                toks.push(CondTok::RParen);
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    toks.push(CondTok::Word(std::mem::take(&mut cur)));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        toks.push(CondTok::Word(cur));
    }
    toks
}

struct CondParser<'a> {
    tokens: &'a [CondTok],
    pos: usize,
    results: &'a BTreeMap<&'a str, bool>,
    depth: usize,
}

impl<'a> CondParser<'a> {
    fn with_depth(&mut self, f: impl FnOnce(&mut Self) -> bool) -> bool {
        if self.depth >= MAX_CONDITION_DEPTH {
            return false;
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    fn peek(&self) -> Option<&CondTok> {
        self.tokens.get(self.pos)
    }

    fn parse_or(&mut self) -> bool {
        let mut lhs = self.parse_and();
        while matches!(self.peek(), Some(CondTok::Word(w)) if w.eq_ignore_ascii_case("or")) {
            self.pos += 1;
            let rhs = self.parse_and();
            lhs = lhs || rhs;
        }
        lhs
    }

    fn parse_and(&mut self) -> bool {
        let mut lhs = self.parse_not();
        while matches!(self.peek(), Some(CondTok::Word(w)) if w.eq_ignore_ascii_case("and")) {
            self.pos += 1;
            let rhs = self.parse_not();
            lhs = lhs && rhs;
        }
        lhs
    }

    fn parse_not(&mut self) -> bool {
        if matches!(self.peek(), Some(CondTok::Word(w)) if w.eq_ignore_ascii_case("not")) {
            self.pos += 1;
            return !self.with_depth(Self::parse_not);
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> bool {
        match self.peek().cloned() {
            Some(CondTok::LParen) => {
                self.pos += 1;
                let v = self.with_depth(Self::parse_or);
                if matches!(self.peek(), Some(CondTok::RParen)) {
                    self.pos += 1;
                }
                v
            }
            Some(CondTok::Word(w)) => {
                self.pos += 1;
                if (w == "1" || w.eq_ignore_ascii_case("all"))
                    && matches!(self.peek(), Some(CondTok::Word(of)) if of.eq_ignore_ascii_case("of"))
                {
                    self.pos += 1; // consume "of"
                    let target = match self.peek().cloned() {
                        Some(CondTok::Word(t)) => {
                            self.pos += 1;
                            t
                        }
                        _ => return false,
                    };
                    let is_all = w.eq_ignore_ascii_case("all");
                    let matched_iter = self.results.iter().filter(|(k, _)| {
                        if target.eq_ignore_ascii_case("them") {
                            true
                        } else if target.contains('*') || target.contains('?') {
                            wildcard_match(&k.to_ascii_lowercase(), &target.to_ascii_lowercase())
                        } else {
                            **k == target
                        }
                    });
                    let vals: Vec<bool> = matched_iter.map(|(_, v)| *v).collect();
                    if vals.is_empty() {
                        return false;
                    }
                    if is_all {
                        vals.into_iter().all(|v| v)
                    } else {
                        vals.into_iter().any(|v| v)
                    }
                } else {
                    self.results.get(w.as_str()).copied().unwrap_or(false)
                }
            }
            _ => false,
        }
    }
}

/// Minimal indentation-based YAML parser sufficient for Sigma detection rules.
fn parse_sigma_yaml(input: &str) -> Result<SecAnaJson, String> {
    let lines: Vec<(usize, &str)> = input
        .lines()
        .filter_map(|raw| {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed == "---" {
                return None;
            }
            let indent = raw.len() - raw.trim_start().len();
            Some((indent, trimmed))
        })
        .collect();
    if lines.is_empty() {
        return Err("empty Sigma YAML rule".to_owned());
    }
    let mut idx = 0usize;
    parse_yaml_map(&lines, &mut idx, lines[0].0, 0)
}

fn parse_yaml_map(
    lines: &[(usize, &str)],
    idx: &mut usize,
    base_indent: usize,
    depth: usize,
) -> Result<SecAnaJson, String> {
    if depth >= MAX_YAML_DEPTH {
        return Err(format!(
            "Sigma YAML nesting depth exceeded maximum ({MAX_YAML_DEPTH})"
        ));
    }
    let mut map = BTreeMap::new();
    while *idx < lines.len() {
        let (indent, content) = lines[*idx];
        if indent < base_indent {
            break;
        }
        if indent > base_indent {
            return Err(format!("unexpected YAML indentation on line: {content}"));
        }
        let Some((raw_key, raw_rest)) = content.split_once(':') else {
            return Err(format!("expected key: value in YAML line: {content}"));
        };
        let key = unquote_yaml(raw_key.trim());
        let rest = raw_rest.trim();
        *idx += 1;
        if rest.is_empty() {
            if *idx < lines.len() && lines[*idx].0 > indent {
                let child_indent = lines[*idx].0;
                if lines[*idx].1.starts_with("- ") || lines[*idx].1 == "-" {
                    let list = parse_yaml_list(lines, idx, child_indent);
                    map.insert(key, list);
                } else {
                    let sub = parse_yaml_map(lines, idx, child_indent, depth + 1)?;
                    map.insert(key, sub);
                }
            } else {
                map.insert(key, SecAnaJson::Null);
            }
        } else {
            map.insert(key, SecAnaJson::string(unquote_yaml(rest)));
        }
    }
    Ok(SecAnaJson::Object(map))
}

fn parse_yaml_list(lines: &[(usize, &str)], idx: &mut usize, base_indent: usize) -> SecAnaJson {
    let mut items = Vec::new();
    while *idx < lines.len() {
        let (indent, content) = lines[*idx];
        if indent < base_indent {
            break;
        }
        if let Some(rest) = content.strip_prefix("- ") {
            items.push(SecAnaJson::string(unquote_yaml(rest.trim())));
            *idx += 1;
        } else {
            break;
        }
    }
    SecAnaJson::Array(items)
}

fn unquote_yaml(s: &str) -> String {
    if ((s.starts_with('\'') && s.ends_with('\'')) || (s.starts_with('"') && s.ends_with('"')))
        && s.len() >= 2
    {
        s[1..s.len() - 1].to_owned()
    } else {
        s.to_owned()
    }
}

/// Security finding emitted when a Sigma rule matches a log document.
#[derive(Debug, Clone)]
pub struct SecurityFinding {
    pub id: String,
    pub detector_id: String,
    pub rule_id: String,
    pub rule_title: String,
    pub severity: String,
    pub index: String,
    pub timestamp_ms: u64,
    pub entity: Option<String>,
    pub document: SecAnaJson,
}

impl SecurityFinding {
    #[must_use]
    pub fn to_json(&self) -> SecAnaJson {
        let mut obj = SecAnaJson::object();
        obj.insert("id", SecAnaJson::string(self.id.as_str()));
        obj.insert("detectorId", SecAnaJson::string(self.detector_id.as_str()));
        obj.insert("ruleId", SecAnaJson::string(self.rule_id.as_str()));
        obj.insert("ruleTitle", SecAnaJson::string(self.rule_title.as_str()));
        obj.insert("severity", SecAnaJson::string(self.severity.as_str()));
        obj.insert("index", SecAnaJson::string(self.index.as_str()));
        obj.insert("timestamp", SecAnaJson::u64(self.timestamp_ms));
        if let Some(ref ent) = self.entity {
            obj.insert("entity", SecAnaJson::string(ent.as_str()));
        }
        obj.insert("document", self.document.clone());
        obj
    }
}

/// Security alert emitted when a Sigma rule matches a log document.
#[derive(Debug, Clone)]
pub struct SecurityAlert {
    pub id: String,
    pub detector_id: String,
    pub finding_id: String,
    pub rule_id: String,
    pub rule_title: String,
    pub severity: String,
    pub state: String,
    pub start_time_ms: u64,
}

impl SecurityAlert {
    #[must_use]
    pub fn to_json(&self) -> SecAnaJson {
        let mut obj = SecAnaJson::object();
        obj.insert("id", SecAnaJson::string(self.id.as_str()));
        obj.insert("detector_id", SecAnaJson::string(self.detector_id.as_str()));
        obj.insert("finding_id", SecAnaJson::string(self.finding_id.as_str()));
        obj.insert("rule_id", SecAnaJson::string(self.rule_id.as_str()));
        obj.insert("rule_title", SecAnaJson::string(self.rule_title.as_str()));
        obj.insert("severity", SecAnaJson::string(self.severity.as_str()));
        obj.insert("state", SecAnaJson::string(self.state.as_str()));
        obj.insert("start_time", SecAnaJson::u64(self.start_time_ms));
        obj
    }
}

#[derive(Default)]
struct EngineState {
    rules: Vec<(String, SigmaRule)>,
    findings: Vec<SecurityFinding>,
    alerts: Vec<SecurityAlert>,
}

/// Thread-safe in-memory Security Analytics engine backing Sigma rule evaluation,
/// findings search, alerts listing, and correlation queries.
#[derive(Default)]
pub struct SecurityAnalyticsEngine {
    state: RwLock<EngineState>,
    next_id: AtomicU64,
}

impl SecurityAnalyticsEngine {
    /// Creates an empty [`SecurityAnalyticsEngine`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a parsed [`SigmaRule`] under `detector_id`.
    pub fn register_rule(&self, detector_id: impl Into<String>, rule: SigmaRule) {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.rules.push((detector_id.into(), rule));
    }

    /// Evaluates a JSON log document against all registered Sigma rules and stores any
    /// emitted [`SecurityFinding`] and [`SecurityAlert`] records.
    pub fn evaluate_document(&self, index: &str, doc: &SecAnaJson) -> Vec<SecurityFinding> {
        let now = now_ms();
        let entity = extract_entity(doc);
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut emitted = Vec::new();
        let rules: Vec<(String, SigmaRule)> = state.rules.clone();
        for (detector_id, rule) in rules {
            if rule.evaluate(doc) {
                let f_seq = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
                let a_seq = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
                let finding_id = format!("finding-{f_seq:08}");
                let alert_id = format!("alert-{a_seq:08}");
                let finding = SecurityFinding {
                    id: finding_id.clone(),
                    detector_id: detector_id.clone(),
                    rule_id: rule.id.clone(),
                    rule_title: rule.title.clone(),
                    severity: rule.level.clone(),
                    index: index.to_owned(),
                    timestamp_ms: now,
                    entity: entity.clone(),
                    document: doc.clone(),
                };
                let alert = SecurityAlert {
                    id: alert_id,
                    detector_id,
                    finding_id,
                    rule_id: rule.id,
                    rule_title: rule.title,
                    severity: rule.level,
                    state: "ACTIVE".to_owned(),
                    start_time_ms: now,
                };
                emitted.push(finding.clone());
                state.findings.push(finding);
                state.alerts.push(alert);
            }
        }
        emitted
    }

    /// Returns stored alerts optionally filtered by `detector_id` and `severity`.
    #[must_use]
    pub fn list_alerts(
        &self,
        detector_id: Option<&str>,
        severity: Option<&str>,
    ) -> Vec<SecurityAlert> {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state
            .alerts
            .iter()
            .filter(|a| {
                if let Some(d) = detector_id
                    && a.detector_id != d
                {
                    return false;
                }
                if let Some(s) = severity
                    && !a.severity.eq_ignore_ascii_case(s)
                {
                    return false;
                }
                true
            })
            .cloned()
            .collect()
    }

    /// Returns stored findings optionally filtered by `detector_id` and `severity`.
    #[must_use]
    pub fn list_findings(
        &self,
        detector_id: Option<&str>,
        severity: Option<&str>,
    ) -> Vec<SecurityFinding> {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state
            .findings
            .iter()
            .filter(|f| {
                if let Some(d) = detector_id
                    && f.detector_id != d
                {
                    return false;
                }
                if let Some(s) = severity
                    && !f.severity.eq_ignore_ascii_case(s)
                {
                    return false;
                }
                true
            })
            .cloned()
            .collect()
    }

    /// Returns correlated finding pairs sharing the same `entity` or within `time_window_ms`.
    #[must_use]
    pub fn correlate_findings(&self, target_finding_id: Option<&str>) -> Vec<SecAnaJson> {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut by_entity: BTreeMap<&str, Vec<&SecurityFinding>> = BTreeMap::new();
        for f in &state.findings {
            if let Some(ref ent) = f.entity {
                by_entity.entry(ent.as_str()).or_default().push(f);
            }
        }
        let mut out = Vec::new();
        for (entity, group) in by_entity {
            if group.len() < 2 {
                continue;
            }
            if let Some(target) = target_finding_id
                && !group.iter().any(|f| f.id == target)
            {
                continue;
            }
            let mut corr = SecAnaJson::object();
            corr.insert("entity", SecAnaJson::string(entity));
            corr.insert(
                "findings",
                SecAnaJson::Array(
                    group
                        .iter()
                        .map(|f| SecAnaJson::string(f.id.as_str()))
                        .collect(),
                ),
            );
            corr.insert("score", SecAnaJson::u64(group.len() as u64));
            out.push(corr);
        }
        out
    }
}

fn extract_entity(doc: &SecAnaJson) -> Option<String> {
    for key in ["src_ip", "client_ip", "ip", "user", "username", "host"] {
        if let Some(val) = lookup_field(doc, key) {
            let s = val.to_display_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
    }
    None
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod depth_tests {
    use super::*;

    #[test]
    fn rejects_deeply_nested_conditions_and_yaml() {
        let cond = format!("{}a{}", "(".repeat(200), ")".repeat(200));
        let json = SecAnaJson::Object(BTreeMap::from([
            ("title".to_owned(), SecAnaJson::string("t")),
            (
                "detection".to_owned(),
                SecAnaJson::Object(BTreeMap::from([(
                    "condition".to_owned(),
                    SecAnaJson::string(cond),
                )])),
            ),
        ]));
        let err = SigmaRule::from_json(&json).expect_err("deep condition must fail");
        assert!(err.contains("depth"), "unexpected: {err}");

        let mut yaml = String::new();
        for i in 0..100 {
            yaml.push_str(&"  ".repeat(i));
            yaml.push_str(&format!("k{i}:\n"));
        }
        let err = parse_sigma_yaml(&yaml).expect_err("deep YAML must fail");
        assert!(err.contains("depth"), "unexpected: {err}");
    }
}
