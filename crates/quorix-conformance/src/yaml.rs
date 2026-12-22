//! Fast, safe, zero-dependency YAML 1.2 subset parser for OpenSearch conformance suites.
//!
//! Supports multi-document streams (`---` / `...`), `#` comments, block & flow mappings/sequences,
//! single- and double-quoted strings with standard escapes, literal (`|`) and folded (`>`) block
//! scalars with `-`/`+` chomping, ints/floats/booleans/null, and strict depth/alias safety bounds.

use std::collections::BTreeMap;
use std::fmt;

/// Maximum nesting depth permitted by the YAML parser.
pub const MAX_YAML_DEPTH: usize = 64;

/// Maximum number of alias expansions allowed per YAML stream.
pub const MAX_ALIAS_EXPANSIONS: usize = 64;

/// Maximum total number of AST nodes produced per YAML stream.
pub const MAX_YAML_NODES: usize = 100_000;

/// Error returned when parsing invalid or unsafe YAML input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YamlError {
    pub line: usize,
    pub message: String,
}

impl YamlError {
    fn new(line: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for YamlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "YAML parse error at line {}: {}",
            self.line, self.message
        )
    }
}

impl std::error::Error for YamlError {}

/// Ordered YAML value representation preserving map key insertion order.
#[derive(Debug, Clone, PartialEq)]
pub enum YamlValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Seq(Vec<YamlValue>),
    Map(Vec<(String, YamlValue)>),
}

impl YamlValue {
    /// Returns the string value if this node is a [`YamlValue::String`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the boolean value if this node is a [`YamlValue::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns the integer value if this node is a [`YamlValue::Int`].
    #[must_use]
    pub const fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            _ => None,
        }
    }

    /// Returns the float value (widening ints) if numeric.
    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    /// Returns the sequence slice if this node is a [`YamlValue::Seq`].
    #[must_use]
    pub fn as_seq(&self) -> Option<&[YamlValue]> {
        match self {
            Self::Seq(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Returns the ordered key-value entries if this node is a [`YamlValue::Map`].
    #[must_use]
    pub fn as_map(&self) -> Option<&[(String, YamlValue)]> {
        match self {
            Self::Map(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }

    /// Looks up a key in a [`YamlValue::Map`].
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&YamlValue> {
        self.as_map()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    /// Returns `true` if this node is [`YamlValue::Null`].
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Converts this YAML value into an equivalent [`serde_json::Value`].
    #[must_use]
    pub fn to_json_value(&self) -> serde_json::Value {
        match self {
            Self::Null => serde_json::Value::Null,
            Self::Bool(b) => serde_json::Value::Bool(*b),
            Self::Int(i) => serde_json::Value::Number((*i).into()),
            Self::Float(f) => serde_json::Number::from_f64(*f)
                .map_or(serde_json::Value::Null, serde_json::Value::Number),
            Self::String(s) => serde_json::Value::String(s.clone()),
            Self::Seq(items) => {
                serde_json::Value::Array(items.iter().map(Self::to_json_value).collect())
            }
            Self::Map(entries) => {
                let mut obj = serde_json::Map::with_capacity(entries.len());
                for (k, v) in entries {
                    obj.insert(k.clone(), v.to_json_value());
                }
                serde_json::Value::Object(obj)
            }
        }
    }

    /// Converts this YAML value into a scalar string representation suitable for query params.
    #[must_use]
    pub fn to_param_string(&self) -> String {
        match self {
            Self::Null => String::new(),
            Self::Bool(b) => b.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => f.to_string(),
            Self::String(s) => s.clone(),
            Self::Seq(items) => items
                .iter()
                .map(Self::to_param_string)
                .collect::<Vec<_>>()
                .join(","),
            Self::Map(_) => serde_json::to_string(&self.to_json_value()).unwrap_or_default(),
        }
    }
}

/// Parses a single YAML document or multi-document stream (`---` / `...`) into [`YamlValue`]s.
pub fn parse_yaml_documents(input: &str) -> Result<Vec<YamlValue>, YamlError> {
    let lines: Vec<&str> = input.split('\n').collect();
    let mut doc_ranges: Vec<Vec<(usize, &str)>> = Vec::new();
    let mut current: Vec<(usize, &str)> = Vec::new();

    for (idx, raw_line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed = line.trim_end();

        if is_doc_start(trimmed) {
            if !current.is_empty() && has_content(&current) {
                doc_ranges.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            // Support content after `---` on the same line (e.g., `--- foo`).
            let after = trimmed[3..].trim_start();
            if !after.is_empty() && !after.starts_with('#') {
                current.push((line_no, after));
            }
            continue;
        }

        if is_doc_end(trimmed) {
            if !current.is_empty() && has_content(&current) {
                doc_ranges.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            continue;
        }

        current.push((line_no, line));
    }

    if !current.is_empty() && has_content(&current) {
        doc_ranges.push(current);
    }

    let mut docs = Vec::with_capacity(doc_ranges.len());
    for range in doc_ranges {
        let mut parser = Parser::new(range);
        let val = parser.parse_root()?;
        docs.push(val);
    }
    Ok(docs)
}

/// Parses a YAML string expecting exactly one document (empty input yields `Null`).
pub fn parse_yaml(input: &str) -> Result<YamlValue, YamlError> {
    let mut docs = parse_yaml_documents(input)?;
    if docs.is_empty() {
        return Ok(YamlValue::Null);
    }
    Ok(docs.remove(0))
}

fn is_doc_start(trimmed: &str) -> bool {
    if let Some(rest) = trimmed.strip_prefix("---") {
        return rest.is_empty() || rest.starts_with(' ') || rest.starts_with('\t');
    }
    false
}

fn is_doc_end(trimmed: &str) -> bool {
    if let Some(rest) = trimmed.strip_prefix("...") {
        return rest.is_empty()
            || rest.starts_with(' ')
            || rest.starts_with('\t')
            || rest.starts_with('#');
    }
    false
}

fn has_content(lines: &[(usize, &str)]) -> bool {
    lines.iter().any(|(_, line)| {
        let t = line.trim();
        !t.is_empty() && !t.starts_with('#')
    })
}

struct Parser<'a> {
    lines: Vec<(usize, &'a str)>,
    pos: usize,
    node_count: usize,
    alias_expansions: usize,
    anchors: BTreeMap<String, YamlValue>,
}

impl<'a> Parser<'a> {
    fn new(lines: Vec<(usize, &'a str)>) -> Self {
        Self {
            lines,
            pos: 0,
            node_count: 0,
            alias_expansions: 0,
            anchors: BTreeMap::new(),
        }
    }

    fn bump_node(&mut self, line: usize) -> Result<(), YamlError> {
        self.node_count += 1;
        if self.node_count > MAX_YAML_NODES {
            return Err(YamlError::new(
                line,
                format!("YAML node limit exceeded (max {MAX_YAML_NODES})"),
            ));
        }
        Ok(())
    }

    fn check_depth(&self, line: usize, depth: usize) -> Result<(), YamlError> {
        if depth > MAX_YAML_DEPTH {
            return Err(YamlError::new(
                line,
                format!("YAML nesting depth exceeded (max {MAX_YAML_DEPTH})"),
            ));
        }
        Ok(())
    }

    fn skip_blanks_and_comments(&mut self) {
        while self.pos < self.lines.len() {
            let trimmed = self.lines[self.pos].1.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn current_indent(&self) -> Option<usize> {
        let (_, line) = self.lines.get(self.pos)?;
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        Some(i)
    }

    fn parse_root(&mut self) -> Result<YamlValue, YamlError> {
        self.skip_blanks_and_comments();
        if self.pos >= self.lines.len() {
            return Ok(YamlValue::Null);
        }
        let indent = self.current_indent().unwrap_or(0);
        self.parse_block_node(indent, 0)
    }

    fn parse_block_node(
        &mut self,
        min_indent: usize,
        depth: usize,
    ) -> Result<YamlValue, YamlError> {
        self.skip_blanks_and_comments();
        let Some(&(line_no, raw)) = self.lines.get(self.pos) else {
            return Ok(YamlValue::Null);
        };
        self.check_depth(line_no, depth)?;
        let indent = count_leading_spaces(raw);
        if indent < min_indent {
            return Ok(YamlValue::Null);
        }
        let content = &raw[indent..];

        // Sequence item.
        if is_seq_indicator(content) {
            return self.parse_block_seq(indent, depth);
        }

        // Flow node on its own line.
        if content.starts_with('{') || content.starts_with('[') {
            return self.parse_flow_from_lines(depth);
        }

        // Alias node.
        if content.starts_with('*') {
            let alias = strip_inline_comment(content).trim();
            self.pos += 1;
            return self.resolve_alias(line_no, &alias[1..]);
        }

        // Mapping?
        if split_mapping_entry(content).is_some() {
            return self.parse_block_map(indent, depth);
        }

        // Block scalar?
        let stripped = strip_inline_comment(content).trim();
        if stripped.starts_with('|') || stripped.starts_with('>') {
            self.pos += 1;
            return self.parse_block_scalar(line_no, indent, stripped);
        }

        // Anchor prefix?
        if let Some((anchor_name, rest)) = extract_anchor(stripped) {
            let val = if rest.is_empty() {
                self.pos += 1;
                self.parse_block_node(indent + 1, depth + 1)?
            } else {
                self.pos += 1;
                self.parse_inline_value(line_no, indent, rest, depth + 1)?
            };
            self.anchors.insert(anchor_name, val.clone());
            return Ok(val);
        }

        // Plain/quoted scalar.
        self.pos += 1;
        self.bump_node(line_no)?;
        parse_scalar(line_no, content)
    }

    fn parse_block_seq(&mut self, seq_indent: usize, depth: usize) -> Result<YamlValue, YamlError> {
        let start_line = self.lines[self.pos].0;
        self.check_depth(start_line, depth)?;
        self.bump_node(start_line)?;

        let mut items = Vec::new();
        while self.pos < self.lines.len() {
            self.skip_blanks_and_comments();
            let Some(&(line_no, raw)) = self.lines.get(self.pos) else {
                break;
            };
            let indent = count_leading_spaces(raw);
            if indent < seq_indent {
                break;
            }
            if indent > seq_indent {
                return Err(YamlError::new(
                    line_no,
                    "unexpected indentation in block sequence",
                ));
            }
            let content = &raw[indent..];
            if !is_seq_indicator(content) {
                break;
            }

            let after_dash = content[1..].trim_start();
            let spaces_after_dash = content.len() - 1 - after_dash.len();
            let item_indent = indent + 1 + spaces_after_dash;

            if after_dash.is_empty() || after_dash.starts_with('#') {
                self.pos += 1;
                self.skip_blanks_and_comments();
                let next_indent = self.current_indent().unwrap_or(0);
                if next_indent > seq_indent {
                    items.push(self.parse_block_node(next_indent, depth + 1)?);
                } else {
                    items.push(YamlValue::Null);
                }
            } else if after_dash.starts_with('|') || after_dash.starts_with('>') {
                let header = strip_inline_comment(after_dash).trim();
                self.pos += 1;
                items.push(self.parse_block_scalar(line_no, seq_indent, header)?);
            } else if after_dash.starts_with('{') || after_dash.starts_with('[') {
                self.pos += 1;
                let val = self.parse_inline_or_multiline_flow(line_no, after_dash, depth + 1)?;
                items.push(val);
            } else if is_seq_indicator(after_dash) {
                // Nested inline sequence: `- - foo`.
                let mut inner_line = String::with_capacity(item_indent + after_dash.len());
                for _ in 0..item_indent {
                    inner_line.push(' ');
                }
                inner_line.push_str(after_dash);
                self.pos += 1;
                let mut sub = Vec::new();
                // Push synthetic first item followed by remaining lines indented deeper.
                let mut sub_lines = vec![(line_no, inner_line.as_str())];
                let start_pos = self.pos;
                while self.pos < self.lines.len() {
                    let next_raw = self.lines[self.pos].1;
                    let t = next_raw.trim();
                    if t.is_empty() || t.starts_with('#') {
                        self.pos += 1;
                        continue;
                    }
                    if count_leading_spaces(next_raw) >= item_indent {
                        sub_lines.push(self.lines[self.pos]);
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let mut sub_parser = Parser::new(sub_lines);
                sub_parser.node_count = self.node_count;
                sub_parser.alias_expansions = self.alias_expansions;
                sub_parser.anchors = self.anchors.clone();
                let val = sub_parser.parse_block_seq(item_indent, depth + 1)?;
                self.node_count = sub_parser.node_count;
                self.alias_expansions = sub_parser.alias_expansions;
                let _ = start_pos;
                sub.push(val);
                items.extend(sub);
            } else if let Some((key, val_rest)) = split_mapping_entry(after_dash) {
                // Inline mapping starting on the `- ` line: `- key: value`
                self.pos += 1;
                let key_str = unquote_key(line_no, key)?;
                let mut entries = Vec::new();
                let first_val = self.parse_map_value(line_no, item_indent, val_rest, depth + 1)?;
                entries.push((key_str, first_val));

                // Collect continuation mapping entries at `item_indent`.
                loop {
                    self.skip_blanks_and_comments();
                    let Some(&(next_line, next_raw)) = self.lines.get(self.pos) else {
                        break;
                    };
                    let next_indent = count_leading_spaces(next_raw);
                    if next_indent < item_indent {
                        break;
                    }
                    if next_indent > item_indent {
                        return Err(YamlError::new(
                            next_line,
                            "unexpected indentation in inline sequence mapping",
                        ));
                    }
                    let next_content = &next_raw[next_indent..];
                    let Some((nk, nv)) = split_mapping_entry(next_content) else {
                        break;
                    };
                    self.pos += 1;
                    let nk_str = unquote_key(next_line, nk)?;
                    let parsed_v = self.parse_map_value(next_line, next_indent, nv, depth + 1)?;
                    entries.push((nk_str, parsed_v));
                }
                self.bump_node(line_no)?;
                items.push(YamlValue::Map(entries));
            } else {
                self.pos += 1;
                let val = self.parse_inline_value(line_no, seq_indent, after_dash, depth + 1)?;
                items.push(val);
            }
        }

        Ok(YamlValue::Seq(items))
    }

    fn parse_block_map(&mut self, map_indent: usize, depth: usize) -> Result<YamlValue, YamlError> {
        let start_line = self.lines[self.pos].0;
        self.check_depth(start_line, depth)?;
        self.bump_node(start_line)?;

        let mut entries = Vec::new();
        while self.pos < self.lines.len() {
            self.skip_blanks_and_comments();
            let Some(&(line_no, raw)) = self.lines.get(self.pos) else {
                break;
            };
            let indent = count_leading_spaces(raw);
            if indent < map_indent {
                break;
            }
            if indent > map_indent {
                return Err(YamlError::new(
                    line_no,
                    "unexpected indentation in block mapping",
                ));
            }
            let content = &raw[indent..];
            let Some((key, val_rest)) = split_mapping_entry(content) else {
                return Err(YamlError::new(
                    line_no,
                    format!("expected mapping entry `key: value`, found `{content}`"),
                ));
            };
            self.pos += 1;
            let key_str = unquote_key(line_no, key)?;
            let val = self.parse_map_value(line_no, map_indent, val_rest, depth + 1)?;
            entries.push((key_str, val));
        }
        Ok(YamlValue::Map(entries))
    }

    fn parse_map_value(
        &mut self,
        line_no: usize,
        key_indent: usize,
        val_rest: &str,
        depth: usize,
    ) -> Result<YamlValue, YamlError> {
        let trimmed = val_rest.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            self.skip_blanks_and_comments();
            let Some(&(next_line, next_raw)) = self.lines.get(self.pos) else {
                return Ok(YamlValue::Null);
            };
            let next_indent = count_leading_spaces(next_raw);
            if next_indent > key_indent {
                return self.parse_block_node(next_indent, depth);
            }
            // YAML allows block sequences aligned at the same indent as their mapping key.
            let next_content = &next_raw[next_indent..];
            if next_indent == key_indent && is_seq_indicator(next_content) {
                let _ = next_line;
                return self.parse_block_seq(next_indent, depth);
            }
            return Ok(YamlValue::Null);
        }

        self.parse_inline_value(line_no, key_indent, trimmed, depth)
    }

    fn parse_inline_value(
        &mut self,
        line_no: usize,
        parent_indent: usize,
        raw: &str,
        depth: usize,
    ) -> Result<YamlValue, YamlError> {
        self.check_depth(line_no, depth)?;

        // Anchor prefix: `&name value` or `&name` followed by block.
        let stripped = strip_inline_comment(raw).trim();
        if let Some((anchor_name, rest)) = extract_anchor(stripped) {
            let val = if rest.is_empty() {
                self.skip_blanks_and_comments();
                let next_indent = self.current_indent().unwrap_or(0);
                if next_indent > parent_indent {
                    self.parse_block_node(next_indent, depth)?
                } else {
                    YamlValue::Null
                }
            } else {
                self.parse_inline_value(line_no, parent_indent, rest, depth)?
            };
            self.anchors.insert(anchor_name, val.clone());
            return Ok(val);
        }

        // Alias reference: `*name`.
        if let Some(name) = stripped.strip_prefix('*') {
            return self.resolve_alias(line_no, name);
        }

        // Block scalar header.
        if stripped.starts_with('|') || stripped.starts_with('>') {
            return self.parse_block_scalar(line_no, parent_indent, stripped);
        }

        // Flow mapping or sequence.
        if raw.starts_with('{') || raw.starts_with('[') {
            return self.parse_inline_or_multiline_flow(line_no, raw, depth);
        }

        self.bump_node(line_no)?;
        parse_scalar(line_no, raw)
    }

    fn resolve_alias(&mut self, line_no: usize, name: &str) -> Result<YamlValue, YamlError> {
        let name = name.trim();
        self.alias_expansions += 1;
        if self.alias_expansions > MAX_ALIAS_EXPANSIONS {
            return Err(YamlError::new(
                line_no,
                format!("YAML alias expansion limit exceeded (max {MAX_ALIAS_EXPANSIONS})"),
            ));
        }
        let Some(val) = self.anchors.get(name).cloned() else {
            return Err(YamlError::new(
                line_no,
                format!("unknown or cyclic YAML alias `*{name}`"),
            ));
        };
        Ok(val)
    }

    fn parse_block_scalar(
        &mut self,
        header_line: usize,
        parent_indent: usize,
        header: &str,
    ) -> Result<YamlValue, YamlError> {
        let mut chars = header.chars();
        let style = chars.next().unwrap_or('|');
        let folded = style == '>';
        let mut chomp = Chomp::Clip;
        let mut explicit_indent: Option<usize> = None;

        for ch in chars {
            match ch {
                '-' => chomp = Chomp::Strip,
                '+' => chomp = Chomp::Keep,
                '1'..='9' => {
                    explicit_indent = Some((ch as u8 - b'0') as usize);
                }
                ' ' | '\t' => {}
                other => {
                    return Err(YamlError::new(
                        header_line,
                        format!("invalid block scalar indicator `{other}`"),
                    ));
                }
            }
        }

        let content_indent = explicit_indent.map(|d| parent_indent + d);
        let mut determined_indent = content_indent;
        let mut raw_lines: Vec<&str> = Vec::new();

        while self.pos < self.lines.len() {
            let line = self.lines[self.pos].1;
            if line.trim().is_empty() {
                raw_lines.push("");
                self.pos += 1;
                continue;
            }
            let indent = count_leading_spaces(line);
            if let Some(target) = determined_indent {
                if indent < target {
                    break;
                }
                raw_lines.push(&line[target..]);
                self.pos += 1;
            } else {
                if indent <= parent_indent {
                    break;
                }
                determined_indent = Some(indent);
                raw_lines.push(&line[indent..]);
                self.pos += 1;
            }
        }

        // Count trailing empty lines for chomping.
        let mut trailing_blanks = 0usize;
        while raw_lines.last().is_some_and(|l| l.is_empty()) {
            raw_lines.pop();
            trailing_blanks += 1;
        }

        let mut out = String::new();
        if folded {
            for (i, line) in raw_lines.iter().enumerate() {
                if i > 0 {
                    let prev = raw_lines[i - 1];
                    if line.is_empty() {
                        // In YAML 1.2 folded scalars, each blank line preserves one `\n`
                        // without adding an extra fold newline before the next paragraph.
                        out.push('\n');
                    } else if prev.is_empty() {
                        // Previous empty line already emitted the line break.
                    } else if line.starts_with(' ') || prev.starts_with(' ') {
                        out.push('\n');
                    } else {
                        out.push(' ');
                    }
                }
                out.push_str(line);
            }
        } else {
            for (i, line) in raw_lines.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                }
                out.push_str(line);
            }
        }

        match chomp {
            Chomp::Strip => {}
            Chomp::Clip => {
                if !raw_lines.is_empty() {
                    out.push('\n');
                }
            }
            Chomp::Keep => {
                if !raw_lines.is_empty() {
                    out.push('\n');
                }
                for _ in 0..trailing_blanks {
                    out.push('\n');
                }
            }
        }

        self.bump_node(header_line)?;
        Ok(YamlValue::String(out))
    }

    fn parse_flow_from_lines(&mut self, depth: usize) -> Result<YamlValue, YamlError> {
        let (line_no, raw) = self.lines[self.pos];
        let indent = count_leading_spaces(raw);
        let content = &raw[indent..];
        self.pos += 1;
        self.parse_inline_or_multiline_flow(line_no, content, depth)
    }

    fn parse_inline_or_multiline_flow(
        &mut self,
        start_line: usize,
        first_chunk: &str,
        depth: usize,
    ) -> Result<YamlValue, YamlError> {
        let mut buf = first_chunk.to_owned();
        loop {
            if flow_balanced(&buf) {
                break;
            }
            if self.pos >= self.lines.len() {
                return Err(YamlError::new(start_line, "unterminated flow collection"));
            }
            buf.push('\n');
            buf.push_str(self.lines[self.pos].1);
            self.pos += 1;
        }
        let mut flow = FlowParser::new(&buf, start_line, &mut self.node_count);
        let val = flow.parse_value(depth)?;
        flow.skip_ws_and_comments();
        if !flow.is_eof() {
            return Err(YamlError::new(
                start_line,
                format!(
                    "unexpected trailing tokens in flow value: `{}`",
                    flow.rest()
                ),
            ));
        }
        Ok(val)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Chomp {
    Clip,
    Strip,
    Keep,
}

fn count_leading_spaces(s: &str) -> usize {
    s.bytes().take_while(|b| *b == b' ').count()
}

fn is_seq_indicator(content: &str) -> bool {
    content == "-" || content.starts_with("- ") || content.starts_with("-\t")
}

fn extract_anchor(s: &str) -> Option<(String, &str)> {
    let rest = s.strip_prefix('&')?;
    let end = rest
        .find(|c: char| c.is_whitespace() || matches!(c, ',' | '[' | ']' | '{' | '}'))
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    let name = rest[..end].to_owned();
    let tail = rest[end..].trim_start();
    Some((name, tail))
}

fn split_mapping_entry(content: &str) -> Option<(&str, &str)> {
    let bytes = content.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    // Quoted key.
    if bytes[0] == b'"' || bytes[0] == b'\'' {
        let quote = bytes[0];
        let mut i = 1;
        while i < bytes.len() {
            if quote == b'"' && bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == quote {
                if quote == b'\'' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                i += 1;
                break;
            }
            i += 1;
        }
        if i <= bytes.len() {
            let after_quote = &content[i..];
            let trimmed_after = after_quote.trim_start();
            if let Some(rest) = trimmed_after.strip_prefix(':')
                && (rest.is_empty() || rest.starts_with(' ') || rest.starts_with('\t'))
            {
                return Some((&content[..i], rest));
            }
        }
        return None;
    }

    // Flow indicator starts a value, not a plain key.
    if matches!(bytes[0], b'{' | b'[' | b'-' | b'*' | b'&' | b'|' | b'>') {
        return None;
    }

    // Plain key: find `:` followed by whitespace or EOL, outside `#` comment.
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'#' && i > 0 && bytes[i - 1].is_ascii_whitespace() {
            return None;
        }
        if bytes[i] == b':' {
            let next = bytes.get(i + 1).copied();
            if next.is_none() || next == Some(b' ') || next == Some(b'\t') {
                let key = content[..i].trim_end();
                if key.is_empty() {
                    return None;
                }
                return Some((key, &content[i + 1..]));
            }
        }
        i += 1;
    }
    None
}

fn unquote_key(line_no: usize, key: &str) -> Result<String, YamlError> {
    let trimmed = key.trim();
    if trimmed.starts_with('"') {
        parse_double_quoted(line_no, trimmed)
    } else if trimmed.starts_with('\'') {
        parse_single_quoted(line_no, trimmed)
    } else {
        Ok(trimmed.to_owned())
    }
}

fn strip_inline_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else {
            match b {
                b'"' if i == 0 || bytes[i - 1].is_ascii_whitespace() => in_double = true,
                b'\'' if i == 0 || bytes[i - 1].is_ascii_whitespace() => in_single = true,
                b'#' if i == 0 || bytes[i - 1].is_ascii_whitespace() => return &s[..i],
                _ => {}
            }
        }
        i += 1;
    }
    s
}

fn parse_scalar(line_no: usize, raw: &str) -> Result<YamlValue, YamlError> {
    let s = strip_inline_comment(raw).trim();
    if s.is_empty() {
        return Ok(YamlValue::Null);
    }
    if s.starts_with('"') {
        return Ok(YamlValue::String(parse_double_quoted(line_no, s)?));
    }
    if s.starts_with('\'') {
        return Ok(YamlValue::String(parse_single_quoted(line_no, s)?));
    }
    Ok(parse_plain_scalar(s))
}

fn parse_plain_scalar(s: &str) -> YamlValue {
    match s {
        "null" | "Null" | "NULL" | "~" => return YamlValue::Null,
        "true" | "True" | "TRUE" => return YamlValue::Bool(true),
        "false" | "False" | "FALSE" => return YamlValue::Bool(false),
        _ => {}
    }

    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))
        && let Ok(v) = i64::from_str_radix(hex, 16)
    {
        return YamlValue::Int(v);
    }
    if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O"))
        && let Ok(v) = i64::from_str_radix(oct, 8)
    {
        return YamlValue::Int(v);
    }
    if is_decimal_int(s)
        && let Ok(v) = s.parse::<i64>()
    {
        return YamlValue::Int(v);
    }
    if is_decimal_float(s)
        && let Ok(v) = s.parse::<f64>()
        && v.is_finite()
    {
        return YamlValue::Float(v);
    }

    YamlValue::String(s.to_owned())
}

fn is_decimal_int(s: &str) -> bool {
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn is_decimal_float(s: &str) -> bool {
    let s = s.strip_prefix(['+', '-']).unwrap_or(s);
    if s.is_empty() {
        return false;
    }
    let has_dot = s.contains('.');
    let has_exp = s.contains('e') || s.contains('E');
    if !has_dot && !has_exp {
        return false;
    }
    s.bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-'))
}

fn parse_single_quoted(line_no: usize, s: &str) -> Result<String, YamlError> {
    let rest = s
        .strip_prefix('\'')
        .ok_or_else(|| YamlError::new(line_no, "expected opening single quote"))?;
    let mut out = String::new();
    let mut chars = rest.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\'' {
            if chars.peek() == Some(&'\'') {
                chars.next();
                out.push('\'');
            } else {
                let trailing: String = chars.collect();
                if !trailing.trim().is_empty() {
                    return Err(YamlError::new(
                        line_no,
                        "unexpected trailing characters after single-quoted string",
                    ));
                }
                return Ok(out);
            }
        } else {
            out.push(ch);
        }
    }
    Err(YamlError::new(line_no, "unterminated single-quoted string"))
}

fn parse_double_quoted(line_no: usize, s: &str) -> Result<String, YamlError> {
    let rest = s
        .strip_prefix('"')
        .ok_or_else(|| YamlError::new(line_no, "expected opening double quote"))?;
    let mut out = String::new();
    let mut chars = rest.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                let trailing: String = chars.collect();
                if !trailing.trim().is_empty() {
                    return Err(YamlError::new(
                        line_no,
                        "unexpected trailing characters after double-quoted string",
                    ));
                }
                return Ok(out);
            }
            '\\' => {
                let esc = chars
                    .next()
                    .ok_or_else(|| YamlError::new(line_no, "unterminated escape sequence"))?;
                match esc {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\x08'),
                    'f' => out.push('\x0c'),
                    '0' => out.push('\0'),
                    ' ' => out.push(' '),
                    'u' => {
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            let h = chars.next().ok_or_else(|| {
                                YamlError::new(line_no, "incomplete \\uXXXX escape")
                            })?;
                            hex.push(h);
                        }
                        let code = u32::from_str_radix(&hex, 16)
                            .map_err(|_| YamlError::new(line_no, "invalid \\uXXXX escape"))?;
                        let decoded = char::from_u32(code)
                            .ok_or_else(|| YamlError::new(line_no, "invalid unicode scalar"))?;
                        out.push(decoded);
                    }
                    other => {
                        return Err(YamlError::new(
                            line_no,
                            format!("unsupported escape sequence `\\{other}`"),
                        ));
                    }
                }
            }
            other => out.push(other),
        }
    }
    Err(YamlError::new(line_no, "unterminated double-quoted string"))
}

fn flow_balanced(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => depth -= 1,
                b'#' if i == 0 || bytes[i - 1].is_ascii_whitespace() => {
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                    continue;
                }
                _ => {}
            }
        }
        i += 1;
    }
    !in_single && !in_double && depth <= 0
}

struct FlowParser<'a> {
    src: &'a str,
    pos: usize,
    line_no: usize,
    node_count: &'a mut usize,
}

impl<'a> FlowParser<'a> {
    fn new(src: &'a str, line_no: usize, node_count: &'a mut usize) -> Self {
        Self {
            src,
            pos: 0,
            line_no,
            node_count,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn rest(&self) -> &str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn bump_node(&mut self) -> Result<(), YamlError> {
        *self.node_count += 1;
        if *self.node_count > MAX_YAML_NODES {
            return Err(YamlError::new(
                self.line_no,
                format!("YAML node limit exceeded (max {MAX_YAML_NODES})"),
            ));
        }
        Ok(())
    }

    fn skip_ws_and_comments(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.bump();
            } else if ch == '#' {
                while let Some(c) = self.bump() {
                    if c == '\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<YamlValue, YamlError> {
        if depth > MAX_YAML_DEPTH {
            return Err(YamlError::new(
                self.line_no,
                format!("YAML nesting depth exceeded (max {MAX_YAML_DEPTH})"),
            ));
        }
        self.skip_ws_and_comments();
        match self.peek() {
            Some('{') => self.parse_map(depth + 1),
            Some('[') => self.parse_seq(depth + 1),
            Some('"') => {
                self.bump_node()?;
                Ok(YamlValue::String(self.parse_double_quoted()?))
            }
            Some('\'') => {
                self.bump_node()?;
                Ok(YamlValue::String(self.parse_single_quoted()?))
            }
            Some(_) => {
                self.bump_node()?;
                let start = self.pos;
                while let Some(ch) = self.peek() {
                    if matches!(ch, ',' | ']' | '}' | ':') {
                        break;
                    }
                    self.bump();
                }
                let token = self.src[start..self.pos].trim();
                Ok(parse_plain_scalar(token))
            }
            None => Err(YamlError::new(self.line_no, "unexpected end of flow value")),
        }
    }

    fn parse_seq(&mut self, depth: usize) -> Result<YamlValue, YamlError> {
        self.bump_node()?;
        let _ = self.bump(); // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(']') {
                self.bump();
                return Ok(YamlValue::Seq(items));
            }
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some(']') => {
                    self.bump();
                    return Ok(YamlValue::Seq(items));
                }
                other => {
                    return Err(YamlError::new(
                        self.line_no,
                        format!("expected `,` or `]` in flow sequence, got {other:?}"),
                    ));
                }
            }
        }
    }

    fn parse_map(&mut self, depth: usize) -> Result<YamlValue, YamlError> {
        self.bump_node()?;
        let _ = self.bump(); // '{'
        let mut entries = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some('}') {
                self.bump();
                return Ok(YamlValue::Map(entries));
            }
            let key = match self.peek() {
                Some('"') => self.parse_double_quoted()?,
                Some('\'') => self.parse_single_quoted()?,
                _ => {
                    let start = self.pos;
                    while let Some(ch) = self.peek() {
                        if matches!(ch, ':' | ',' | '}') {
                            break;
                        }
                        self.bump();
                    }
                    self.src[start..self.pos].trim().to_owned()
                }
            };
            self.skip_ws_and_comments();
            let val = if self.peek() == Some(':') {
                self.bump();
                self.skip_ws_and_comments();
                if matches!(self.peek(), Some(',' | '}')) {
                    YamlValue::Null
                } else {
                    self.parse_value(depth)?
                }
            } else {
                YamlValue::Null
            };
            entries.push((key, val));
            self.skip_ws_and_comments();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some('}') => {
                    self.bump();
                    return Ok(YamlValue::Map(entries));
                }
                other => {
                    return Err(YamlError::new(
                        self.line_no,
                        format!("expected `,` or `}}` in flow mapping, got {other:?}"),
                    ));
                }
            }
        }
    }

    fn parse_single_quoted(&mut self) -> Result<String, YamlError> {
        let _ = self.bump(); // '\''
        let mut out = String::new();
        while let Some(ch) = self.bump() {
            if ch == '\'' {
                if self.peek() == Some('\'') {
                    self.bump();
                    out.push('\'');
                } else {
                    return Ok(out);
                }
            } else {
                out.push(ch);
            }
        }
        Err(YamlError::new(
            self.line_no,
            "unterminated single-quoted flow string",
        ))
    }

    fn parse_double_quoted(&mut self) -> Result<String, YamlError> {
        let _ = self.bump(); // '"'
        let mut out = String::new();
        while let Some(ch) = self.bump() {
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let esc = self.bump().ok_or_else(|| {
                        YamlError::new(self.line_no, "unterminated escape in flow string")
                    })?;
                    match esc {
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\x08'),
                        'f' => out.push('\x0c'),
                        '0' => out.push('\0'),
                        ' ' => out.push(' '),
                        'u' => {
                            let mut hex = String::with_capacity(4);
                            for _ in 0..4 {
                                let h = self.bump().ok_or_else(|| {
                                    YamlError::new(self.line_no, "incomplete \\uXXXX escape")
                                })?;
                                hex.push(h);
                            }
                            let code = u32::from_str_radix(&hex, 16)
                                .map_err(|_| YamlError::new(self.line_no, "invalid \\uXXXX"))?;
                            let c = char::from_u32(code).ok_or_else(|| {
                                YamlError::new(self.line_no, "invalid unicode scalar")
                            })?;
                            out.push(c);
                        }
                        other => {
                            return Err(YamlError::new(
                                self.line_no,
                                format!("unsupported escape `\\{other}`"),
                            ));
                        }
                    }
                }
                other => out.push(other),
            }
        }
        Err(YamlError::new(
            self.line_no,
            "unterminated double-quoted flow string",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multi_document_classic_rest_yaml() {
        let input = r#"
# Classic OpenSearch REST test
---
setup:
  - do:
      indices.create:
        index: test_idx
---
"basic search":
  - do:
      search:
        index: test_idx
        body: { query: { match_all: {} } }
  - match: { hits.total.value: 0 }
  - is_false: timed_out
...
"#;
        let docs = parse_yaml_documents(input).expect("should parse multi-doc YAML");
        assert_eq!(docs.len(), 2);
        assert!(docs[0].get("setup").is_some());
        assert!(docs[1].get("basic search").is_some());
    }

    #[test]
    fn parses_block_scalars_with_chomping() {
        let input = r#"
literal_clip: |
  line1
  line2
literal_strip: |-
  line1
  line2
literal_keep: |+
  line1

folded: >
  hello
  world

  para2
"#;
        let doc = parse_yaml(input).expect("parse block scalars");
        assert_eq!(
            doc.get("literal_clip").and_then(YamlValue::as_str),
            Some("line1\nline2\n")
        );
        assert_eq!(
            doc.get("literal_strip").and_then(YamlValue::as_str),
            Some("line1\nline2")
        );
        assert_eq!(
            doc.get("literal_keep").and_then(YamlValue::as_str),
            Some("line1\n\n")
        );
        assert_eq!(
            doc.get("folded").and_then(YamlValue::as_str),
            Some("hello world\npara2\n")
        );
    }

    #[test]
    fn parses_flow_collections_and_scalars() {
        let input = r#"
int_val: 42
neg_int: -7
hex_int: 0x10
float_val: 2.5
bool_t: true
bool_f: false
null_val: null
tilde_null: ~
seq: [1, "two", 'it''s', { a: true, b: [10, 20] }]
"#;
        let doc = parse_yaml(input).expect("parse scalars");
        assert_eq!(doc.get("int_val").and_then(YamlValue::as_i64), Some(42));
        assert_eq!(doc.get("neg_int").and_then(YamlValue::as_i64), Some(-7));
        assert_eq!(doc.get("hex_int").and_then(YamlValue::as_i64), Some(16));
        assert!((doc.get("float_val").and_then(YamlValue::as_f64).unwrap() - 2.5).abs() < 1e-9);
        assert_eq!(doc.get("bool_t").and_then(YamlValue::as_bool), Some(true));
        assert_eq!(doc.get("bool_f").and_then(YamlValue::as_bool), Some(false));
        assert!(doc.get("null_val").unwrap().is_null());
        assert!(doc.get("tilde_null").unwrap().is_null());
        let seq = doc.get("seq").and_then(YamlValue::as_seq).unwrap();
        assert_eq!(seq.len(), 4);
        assert_eq!(seq[2].as_str(), Some("it's"));
        assert_eq!(
            seq[3].get("b").and_then(YamlValue::as_seq).unwrap()[1].as_i64(),
            Some(20)
        );
    }

    #[test]
    fn parses_double_quoted_escapes() {
        let input = "msg: \"a\\nb\\t\\\"c\\\"\\\\\\u0041\"";
        let doc = parse_yaml(input).expect("parse escapes");
        assert_eq!(
            doc.get("msg").and_then(YamlValue::as_str),
            Some("a\nb\t\"c\"\\A")
        );
    }

    #[test]
    fn rejects_excessive_nesting_and_unknown_alias() {
        let deep = "[".repeat(MAX_YAML_DEPTH + 5) + &"]".repeat(MAX_YAML_DEPTH + 5);
        assert!(parse_yaml(&deep).is_err());

        let unknown_alias = "a: *nonexistent\n";
        assert!(parse_yaml(unknown_alias).is_err());
    }
}
