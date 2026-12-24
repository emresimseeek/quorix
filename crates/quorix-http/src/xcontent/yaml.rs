//! Pure safe Rust YAML 1.2 subset parser & emitter (`application/yaml`) with strict DoS caps.
//!
//! Hard caps enforced during parsing and alias expansion:
//! - [`YAML_MAX_DEPTH`] (`64`)
//! - [`YAML_MAX_ALIAS_EXPANSIONS`] (`64`)
//! - [`YAML_MAX_OUTPUT_BYTES`] (`16 MiB`)
//!
//! Billion-laughs exponential alias bombs are rejected immediately with
//! [`QuorixError::Parsing`] (HTTP `400`) in microseconds.

use hashbrown::HashMap;
use quorix_common::{QuorixError, QuorixResult};

use super::json_stream::{JsonEventSink, JsonScalar, walk_json};
use super::{MAX_XCONTENT_DEPTH, MAX_XCONTENT_OUTPUT_BYTES};
use crate::json_out::write_json_str;

/// Maximum YAML nesting depth (containers and alias expansion depth).
pub const YAML_MAX_DEPTH: usize = MAX_XCONTENT_DEPTH;
/// Maximum total alias expansions permitted in a single YAML document.
pub const YAML_MAX_ALIAS_EXPANSIONS: usize = 64;
/// Maximum expanded canonical JSON byte size emitted from a single YAML document.
pub const YAML_MAX_OUTPUT_BYTES: usize = MAX_XCONTENT_OUTPUT_BYTES;

/// Decodes a single YAML 1.2 document into canonical UTF-8 JSON bytes.
pub fn decode_yaml_to_json(input: &[u8]) -> QuorixResult<Vec<u8>> {
    let text = std::str::from_utf8(input).map_err(|_| yaml_err("invalid UTF-8 in YAML payload"))?;
    let docs = split_yaml_documents(text);
    if docs.is_empty() {
        return Err(yaml_err("empty YAML payload"));
    }
    if docs.len() > 1 {
        return Err(yaml_err(
            "multiple YAML documents are not allowed on a single-document endpoint",
        ));
    }
    parse_single_doc_to_json(docs[0])
}

/// Decodes one or more YAML documents (separated by `---` / `...`) into NDJSON lines.
pub fn decode_yaml_docs_to_ndjson(input: &[u8]) -> QuorixResult<Vec<u8>> {
    let text = std::str::from_utf8(input).map_err(|_| yaml_err("invalid UTF-8 in YAML payload"))?;
    let docs = split_yaml_documents(text);
    if docs.is_empty() {
        return Err(yaml_err("empty YAML payload"));
    }
    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(64 * 1024));
    for doc in docs {
        let json = parse_single_doc_to_json(doc)?;
        out.extend_from_slice(&json);
        out.push(b'\n');
        if out.len() > YAML_MAX_OUTPUT_BYTES {
            return Err(yaml_err(format!(
                "YAML output exceeded maximum size ({YAML_MAX_OUTPUT_BYTES} bytes)"
            )));
        }
    }
    Ok(out)
}

/// Encodes canonical UTF-8 JSON bytes into YAML 1.2 text that starts a document with `---`.
pub fn encode_json_to_yaml(json: &[u8]) -> QuorixResult<Vec<u8>> {
    let mut emitter = YamlEmitter::new();
    emitter.out.push_str("---\n");
    walk_json(json, &mut emitter)?;
    Ok(emitter.finish())
}

// ---------------------------------------------------------------------------------------------
// Document splitting & AST
// ---------------------------------------------------------------------------------------------

fn split_yaml_documents(text: &str) -> Vec<&str> {
    let mut docs = Vec::new();
    let mut start = 0usize;
    let mut pos = 0usize;
    let mut has_content = false;

    for raw_line in text.split_inclusive('\n') {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let is_doc_start = line == "---" || line.starts_with("--- ");
        let is_doc_end = line == "..." || line.starts_with("... ");
        if is_doc_start || is_doc_end {
            if has_content {
                docs.push(&text[start..pos]);
                has_content = false;
            }
            // The value may start on the line of the marker: `--- []`.
            let inline = is_doc_start && !line[3..].trim_ascii().is_empty();
            has_content = inline;
            start = if inline {
                pos + 3
            } else {
                pos + raw_line.len()
            };
            pos += raw_line.len();
            continue;
        }
        let trimmed = line.trim_ascii();
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            has_content = true;
        }
        pos += raw_line.len();
    }
    if has_content {
        docs.push(&text[start..]);
    }
    docs
}

#[derive(Debug, Clone)]
enum YamlNode {
    Null,
    Bool(bool),
    Number(String),
    Str(String),
    Seq(Vec<YamlNode>),
    Map(Vec<(String, YamlNode)>),
    Alias(String),
}

fn parse_single_doc_to_json(text: &str) -> QuorixResult<Vec<u8>> {
    let mut parser = YamlParser::new(text);
    let node = parser.parse_document()?;
    let mut out = Vec::with_capacity(text.len().saturating_mul(2).min(64 * 1024));
    let mut expander = YamlExpander {
        anchors: &parser.anchors,
        expansions: 0,
        active_anchors: Vec::new(),
    };
    expander.write_node(&node, &mut out, 0)?;
    Ok(out)
}

struct YamlExpander<'a> {
    anchors: &'a HashMap<String, YamlNode>,
    expansions: usize,
    active_anchors: Vec<String>,
}

impl YamlExpander<'_> {
    fn write_node(&mut self, node: &YamlNode, out: &mut Vec<u8>, depth: usize) -> QuorixResult<()> {
        if depth > YAML_MAX_DEPTH {
            return Err(yaml_err(format!(
                "YAML nesting depth exceeded maximum ({YAML_MAX_DEPTH})"
            )));
        }
        if out.len() > YAML_MAX_OUTPUT_BYTES {
            return Err(yaml_err(format!(
                "YAML expanded output exceeded maximum size ({YAML_MAX_OUTPUT_BYTES} bytes)"
            )));
        }

        match node {
            YamlNode::Null => out.extend_from_slice(b"null"),
            YamlNode::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
            YamlNode::Number(raw) => out.extend_from_slice(raw.as_bytes()),
            YamlNode::Str(s) => write_json_str(out, s),
            YamlNode::Seq(items) => {
                out.push(b'[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    self.write_node(item, out, depth + 1)?;
                }
                out.push(b']');
            }
            YamlNode::Map(entries) => {
                out.push(b'{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    write_json_str(out, k);
                    out.push(b':');
                    self.write_node(v, out, depth + 1)?;
                }
                out.push(b'}');
            }
            YamlNode::Alias(name) => {
                self.expansions += 1;
                if self.expansions > YAML_MAX_ALIAS_EXPANSIONS {
                    return Err(yaml_err(format!(
                        "YAML alias expansion limit exceeded (max {YAML_MAX_ALIAS_EXPANSIONS})"
                    )));
                }
                if self.active_anchors.iter().any(|a| a == name) {
                    return Err(yaml_err(format!("recursive YAML alias [*{name}] detected")));
                }
                let target = self
                    .anchors
                    .get(name)
                    .ok_or_else(|| yaml_err(format!("unknown YAML alias [*{name}]")))?;
                self.active_anchors.push(name.clone());
                let res = self.write_node(target, out, depth + 1);
                self.active_anchors.pop();
                res?;
            }
        }

        if out.len() > YAML_MAX_OUTPUT_BYTES {
            return Err(yaml_err(format!(
                "YAML expanded output exceeded maximum size ({YAML_MAX_OUTPUT_BYTES} bytes)"
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Block & Flow Parser
// ---------------------------------------------------------------------------------------------

struct YamlParser<'a> {
    lines: Vec<&'a str>,
    pos: usize,
    anchors: HashMap<String, YamlNode>,
}

impl<'a> YamlParser<'a> {
    fn new(text: &'a str) -> Self {
        let lines = text.lines().collect();
        Self {
            lines,
            pos: 0,
            anchors: HashMap::new(),
        }
    }

    fn skip_blank_and_comments(&mut self) {
        while self.pos < self.lines.len() {
            let trimmed = self.lines[self.pos].trim_ascii();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek_indent(&mut self) -> Option<usize> {
        self.skip_blank_and_comments();
        let line = self.lines.get(self.pos)?;
        Some(count_indent(line))
    }

    fn parse_document(&mut self) -> QuorixResult<YamlNode> {
        let Some(indent) = self.peek_indent() else {
            return Ok(YamlNode::Null);
        };
        let node = self.parse_block(indent, 0)?;
        self.skip_blank_and_comments();
        if self.pos < self.lines.len() {
            return Err(yaml_err(format!(
                "unexpected trailing content at YAML line {}",
                self.pos + 1
            )));
        }
        Ok(node)
    }

    fn parse_block(&mut self, min_indent: usize, depth: usize) -> QuorixResult<YamlNode> {
        if depth > YAML_MAX_DEPTH {
            return Err(yaml_err(format!(
                "YAML nesting depth exceeded maximum ({YAML_MAX_DEPTH})"
            )));
        }
        let Some(indent) = self.peek_indent() else {
            return Ok(YamlNode::Null);
        };
        if indent < min_indent {
            return Ok(YamlNode::Null);
        }
        let line = self.lines[self.pos];
        let rest = &line[indent..];

        if is_sequence_item(rest) {
            self.parse_block_seq(indent, depth)
        } else if rest.starts_with('{') || rest.starts_with('[') {
            self.parse_flow_line(depth)
        } else if find_mapping_colon(rest).is_some() {
            self.parse_block_map(indent, depth)
        } else {
            self.pos += 1;
            let (anchor, val_str) = extract_anchor(rest.trim_end());
            let node = self.parse_inline_value(val_str, indent, depth)?;
            if let Some(name) = anchor {
                self.anchors.insert(name, node.clone());
            }
            Ok(node)
        }
    }

    fn parse_block_seq(&mut self, seq_indent: usize, depth: usize) -> QuorixResult<YamlNode> {
        if depth > YAML_MAX_DEPTH {
            return Err(yaml_err(format!(
                "YAML nesting depth exceeded maximum ({YAML_MAX_DEPTH})"
            )));
        }
        let mut items = Vec::new();
        while let Some(indent) = self.peek_indent() {
            if indent < seq_indent {
                break;
            }
            if indent > seq_indent {
                return Err(yaml_err(format!(
                    "unexpected indentation at YAML line {}",
                    self.pos + 1
                )));
            }
            let line = self.lines[self.pos];
            let rest = &line[indent..];
            if !is_sequence_item(rest) {
                break;
            }
            self.pos += 1;
            let after_dash = rest[1..].trim_start_matches(' ');
            let item_col = indent + (rest.len() - after_dash.len());
            let cleaned = strip_inline_comment(after_dash).trim_end();

            let item = if cleaned.is_empty() {
                if let Some(next_indent) = self.peek_indent()
                    && next_indent > seq_indent
                {
                    self.parse_block(next_indent, depth + 1)?
                } else {
                    YamlNode::Null
                }
            } else if let Some(colon_idx) = find_mapping_colon(cleaned) {
                // Compact mapping inside sequence: `- key: val`
                let mut entries = Vec::new();
                let key = parse_key_token(cleaned[..colon_idx].trim())?;
                let val_part = cleaned[colon_idx + 1..].trim_start_matches(' ');
                let val = self.parse_mapping_value(val_part, item_col, depth + 1)?;
                entries.push((key, val));
                while let Some(next_indent) = self.peek_indent() {
                    if next_indent < item_col {
                        break;
                    }
                    if next_indent > item_col {
                        return Err(yaml_err(format!(
                            "unexpected indentation inside sequence mapping at line {}",
                            self.pos + 1
                        )));
                    }
                    let next_rest = &self.lines[self.pos][next_indent..];
                    let Some(c_idx) = find_mapping_colon(next_rest) else {
                        break;
                    };
                    self.pos += 1;
                    let k = parse_key_token(next_rest[..c_idx].trim())?;
                    let vp = next_rest[c_idx + 1..].trim_start_matches(' ');
                    let v = self.parse_mapping_value(vp, next_indent, depth + 1)?;
                    entries.push((k, v));
                }
                YamlNode::Map(entries)
            } else {
                let (anchor, val_str) = extract_anchor(cleaned);
                let node = self.parse_inline_value(val_str, seq_indent, depth + 1)?;
                if let Some(name) = anchor {
                    self.anchors.insert(name, node.clone());
                }
                node
            };
            items.push(item);
        }
        Ok(YamlNode::Seq(items))
    }

    fn parse_block_map(&mut self, map_indent: usize, depth: usize) -> QuorixResult<YamlNode> {
        if depth > YAML_MAX_DEPTH {
            return Err(yaml_err(format!(
                "YAML nesting depth exceeded maximum ({YAML_MAX_DEPTH})"
            )));
        }
        let mut entries = Vec::new();
        while let Some(indent) = self.peek_indent() {
            if indent < map_indent {
                break;
            }
            if indent > map_indent {
                return Err(yaml_err(format!(
                    "unexpected indentation at YAML line {}",
                    self.pos + 1
                )));
            }
            let line = self.lines[self.pos];
            let rest = &line[indent..];
            if is_sequence_item(rest) {
                break;
            }
            let Some(colon_idx) = find_mapping_colon(rest) else {
                break;
            };
            self.pos += 1;
            let key = parse_key_token(rest[..colon_idx].trim())?;
            let val_part = rest[colon_idx + 1..].trim_start_matches(' ');
            let val = self.parse_mapping_value(val_part, map_indent, depth + 1)?;
            entries.push((key, val));
        }
        Ok(YamlNode::Map(entries))
    }

    fn parse_mapping_value(
        &mut self,
        raw_val: &str,
        parent_indent: usize,
        depth: usize,
    ) -> QuorixResult<YamlNode> {
        let stripped = strip_inline_comment(raw_val).trim_end();
        let (anchor, val_str) = extract_anchor(stripped);
        let node = if val_str.is_empty() {
            if let Some(next_indent) = self.peek_indent()
                && (next_indent > parent_indent
                    || (next_indent == parent_indent
                        && is_sequence_item(&self.lines[self.pos][next_indent..])))
            {
                self.parse_block(next_indent, depth)?
            } else {
                YamlNode::Null
            }
        } else {
            self.parse_inline_value(val_str, parent_indent, depth)?
        };
        if let Some(name) = anchor {
            self.anchors.insert(name, node.clone());
        }
        Ok(node)
    }

    fn parse_inline_value(
        &mut self,
        val: &str,
        parent_indent: usize,
        depth: usize,
    ) -> QuorixResult<YamlNode> {
        let val = val.trim();
        if val.is_empty() {
            return Ok(YamlNode::Null);
        }
        // Multiline block scalar (`|`, `|-`, `|+`, `>`, `>-`, `>+`).
        if let Some(first) = val.chars().next()
            && (first == '|' || first == '>')
            && val[1..].bytes().all(|b| matches!(b, b'-' | b'+'))
        {
            return self.parse_block_scalar(first == '>', val.contains('-'), parent_indent);
        }
        if let Some(alias) = val.strip_prefix('*') {
            let name = alias.trim();
            if name.is_empty() {
                return Err(yaml_err("empty YAML alias name"));
            }
            return Ok(YamlNode::Alias(name.to_owned()));
        }
        if val.starts_with('{') || val.starts_with('[') {
            let mut flow = FlowParser::new(val, &mut self.anchors);
            let node = flow.parse_value(depth)?;
            flow.skip_ws();
            if flow.pos < flow.src.len() {
                return Err(yaml_err("trailing characters after YAML flow value"));
            }
            return Ok(node);
        }
        parse_scalar(strip_inline_comment(val).trim())
    }

    fn parse_flow_line(&mut self, depth: usize) -> QuorixResult<YamlNode> {
        let line = self.lines[self.pos];
        self.pos += 1;
        let trimmed = strip_inline_comment(line.trim()).trim();
        let (anchor, body) = extract_anchor(trimmed);
        let mut flow = FlowParser::new(body, &mut self.anchors);
        let node = flow.parse_value(depth)?;
        flow.skip_ws();
        if flow.pos < flow.src.len() {
            return Err(yaml_err("trailing characters after YAML flow container"));
        }
        if let Some(name) = anchor {
            self.anchors.insert(name, node.clone());
        }
        Ok(node)
    }

    fn parse_block_scalar(
        &mut self,
        folded: bool,
        strip_chomp: bool,
        parent_indent: usize,
    ) -> QuorixResult<YamlNode> {
        let mut collected: Vec<String> = Vec::new();
        let mut base_indent: Option<usize> = None;

        while self.pos < self.lines.len() {
            let raw = self.lines[self.pos];
            if raw.trim_ascii().is_empty() {
                collected.push(String::new());
                self.pos += 1;
                continue;
            }
            let indent = count_indent(raw);
            if indent <= parent_indent {
                break;
            }
            let block_indent = *base_indent.get_or_insert(indent);
            if indent < block_indent {
                break;
            }
            collected.push(raw[block_indent..].to_owned());
            self.pos += 1;
        }

        while collected.last().is_some_and(String::is_empty) {
            collected.pop();
        }
        let mut out = if folded {
            collected.join(" ")
        } else {
            collected.join("\n")
        };
        if !strip_chomp && !out.is_empty() {
            out.push('\n');
        }
        Ok(YamlNode::Str(out))
    }
}

struct FlowParser<'a, 'b> {
    src: &'a str,
    pos: usize,
    anchors: &'b mut HashMap<String, YamlNode>,
}

impl<'a, 'b> FlowParser<'a, 'b> {
    fn new(src: &'a str, anchors: &'b mut HashMap<String, YamlNode>) -> Self {
        Self {
            src,
            pos: 0,
            anchors,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.src.as_bytes().get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> QuorixResult<YamlNode> {
        if depth > YAML_MAX_DEPTH {
            return Err(yaml_err(format!(
                "YAML nesting depth exceeded maximum ({YAML_MAX_DEPTH})"
            )));
        }
        self.skip_ws();
        // Optional anchor inside flow collection.
        let mut anchor_name = None;
        if self.peek() == Some(b'&') {
            self.pos += 1;
            let start = self.pos;
            while let Some(b) = self.peek() {
                if is_anchor_char(b) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == start {
                return Err(yaml_err("empty YAML anchor name"));
            }
            anchor_name = Some(self.src[start..self.pos].to_owned());
            self.skip_ws();
        }

        let node = match self.peek() {
            Some(b'[') => self.parse_seq(depth + 1)?,
            Some(b'{') => self.parse_map(depth + 1)?,
            Some(b'*') => {
                self.pos += 1;
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if is_anchor_char(b) {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.pos == start {
                    return Err(yaml_err("empty YAML alias name"));
                }
                YamlNode::Alias(self.src[start..self.pos].to_owned())
            }
            Some(b'"') => YamlNode::Str(self.parse_double_quoted()?),
            Some(b'\'') => YamlNode::Str(self.parse_single_quoted()?),
            Some(_) => {
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if matches!(b, b',' | b']' | b'}') {
                        break;
                    }
                    self.pos += 1;
                }
                parse_scalar(self.src[start..self.pos].trim())?
            }
            None => return Err(yaml_err("unexpected EOF in YAML flow value")),
        };

        if let Some(name) = anchor_name {
            self.anchors.insert(name, node.clone());
        }
        Ok(node)
    }

    fn parse_seq(&mut self, depth: usize) -> QuorixResult<YamlNode> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(YamlNode::Seq(items));
            }
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(YamlNode::Seq(items));
                }
                _ => return Err(yaml_err("expected `,` or `]` in YAML flow sequence")),
            }
        }
    }

    fn parse_map(&mut self, depth: usize) -> QuorixResult<YamlNode> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(YamlNode::Map(entries));
            }
            let key = match self.peek() {
                Some(b'"') => self.parse_double_quoted()?,
                Some(b'\'') => self.parse_single_quoted()?,
                _ => {
                    let start = self.pos;
                    while let Some(b) = self.peek() {
                        if matches!(b, b':' | b',' | b'}') {
                            break;
                        }
                        self.pos += 1;
                    }
                    self.src[start..self.pos].trim().to_owned()
                }
            };
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(yaml_err("expected `:` after key in YAML flow mapping"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(YamlNode::Map(entries));
                }
                _ => return Err(yaml_err("expected `,` or `}` in YAML flow mapping")),
            }
        }
    }

    fn parse_double_quoted(&mut self) -> QuorixResult<String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        let chars = self.src[self.pos..].char_indices();
        let mut skip_until = 0usize;
        for (rel, ch) in chars {
            if rel < skip_until {
                continue;
            }
            match ch {
                '"' => {
                    self.pos += rel + 1;
                    return Ok(out);
                }
                '\\' => {
                    let next_rel = rel + 1;
                    let esc = self.src[self.pos + next_rel..]
                        .chars()
                        .next()
                        .ok_or_else(|| yaml_err("unterminated escape in YAML string"))?;
                    match esc {
                        '"' => {
                            out.push('"');
                            skip_until = next_rel + 1;
                        }
                        '\\' => {
                            out.push('\\');
                            skip_until = next_rel + 1;
                        }
                        'n' => {
                            out.push('\n');
                            skip_until = next_rel + 1;
                        }
                        'r' => {
                            out.push('\r');
                            skip_until = next_rel + 1;
                        }
                        't' => {
                            out.push('\t');
                            skip_until = next_rel + 1;
                        }
                        '0' => {
                            out.push('\0');
                            skip_until = next_rel + 1;
                        }
                        'u' => {
                            let hex_start = self.pos + next_rel + 1;
                            let hex = self
                                .src
                                .get(hex_start..hex_start + 4)
                                .ok_or_else(|| yaml_err("invalid \\uXXXX escape in YAML"))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| yaml_err("invalid hex in \\uXXXX escape"))?;
                            let c = char::from_u32(code)
                                .ok_or_else(|| yaml_err("invalid Unicode scalar in YAML"))?;
                            out.push(c);
                            skip_until = next_rel + 5;
                        }
                        other => {
                            out.push(other);
                            skip_until = next_rel + other.len_utf8();
                        }
                    }
                }
                other => out.push(other),
            }
        }
        Err(yaml_err("unterminated double-quoted YAML string"))
    }

    fn parse_single_quoted(&mut self) -> QuorixResult<String> {
        self.pos += 1; // opening '\''
        let mut out = String::new();
        let bytes = self.src.as_bytes();
        while self.pos < bytes.len() {
            if bytes[self.pos] == b'\'' {
                if bytes.get(self.pos + 1) == Some(&b'\'') {
                    out.push('\'');
                    self.pos += 2;
                } else {
                    self.pos += 1;
                    return Ok(out);
                }
            } else {
                let ch = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| yaml_err("invalid UTF-8 in YAML single-quoted string"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(yaml_err("unterminated single-quoted YAML string"))
    }
}

// ---------------------------------------------------------------------------------------------
// Scalar & lexical helpers
// ---------------------------------------------------------------------------------------------

fn count_indent(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b' ').count()
}

fn is_sequence_item(rest: &str) -> bool {
    rest == "-" || rest.starts_with("- ")
}

fn is_anchor_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')
}

fn extract_anchor(input: &str) -> (Option<String>, &str) {
    let trimmed = input.trim_start();
    if let Some(after_amp) = trimmed.strip_prefix('&') {
        let end = after_amp
            .bytes()
            .position(|b| !is_anchor_char(b))
            .unwrap_or(after_amp.len());
        if end > 0 {
            let name = after_amp[..end].to_owned();
            let rest = after_amp[end..].trim_start();
            return (Some(name), rest);
        }
    }
    (None, trimmed)
}

fn strip_inline_comment(input: &str) -> &str {
    let bytes = input.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        if in_double {
            if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'#' if i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t' => {
                    return &input[..i];
                }
                _ => {}
            }
        }
    }
    input
}

fn find_mapping_colon(input: &str) -> Option<usize> {
    let bytes = input.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escape = false;
    let mut flow_depth = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        if in_double {
            if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'[' | b'{' => flow_depth += 1,
                b']' | b'}' => flow_depth = flow_depth.saturating_sub(1),
                b':' if flow_depth == 0
                    && (i + 1 == bytes.len() || bytes[i + 1] == b' ' || bytes[i + 1] == b'\t') =>
                {
                    return Some(i);
                }
                b'#' if flow_depth == 0
                    && (i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t') =>
                {
                    return None;
                }
                _ => {}
            }
        }
    }
    None
}

fn parse_key_token(raw: &str) -> QuorixResult<String> {
    if raw.starts_with('"') || raw.starts_with('\'') {
        let mut dummy = HashMap::new();
        let mut fp = FlowParser::new(raw, &mut dummy);
        match fp.parse_value(0)? {
            YamlNode::Str(s) => Ok(s),
            _ => Err(yaml_err("YAML mapping key must be a string")),
        }
    } else {
        Ok(raw.to_owned())
    }
}

fn parse_scalar(raw: &str) -> QuorixResult<YamlNode> {
    if raw.is_empty() || matches!(raw, "null" | "Null" | "NULL" | "~") {
        return Ok(YamlNode::Null);
    }
    if matches!(raw, "true" | "True" | "TRUE") {
        return Ok(YamlNode::Bool(true));
    }
    if matches!(raw, "false" | "False" | "FALSE") {
        return Ok(YamlNode::Bool(false));
    }
    if raw.starts_with('"') {
        let mut dummy = HashMap::new();
        let mut fp = FlowParser::new(raw, &mut dummy);
        return Ok(YamlNode::Str(fp.parse_double_quoted()?));
    }
    if raw.starts_with('\'') {
        let mut dummy = HashMap::new();
        let mut fp = FlowParser::new(raw, &mut dummy);
        return Ok(YamlNode::Str(fp.parse_single_quoted()?));
    }
    // Reject non-finite YAML 1.2 float literals per OpenSearch XContent rules.
    if matches!(
        raw,
        ".nan" | ".NaN" | ".NAN" | ".inf" | ".Inf" | ".INF" | "+.inf" | "+.Inf" | "-.inf" | "-.Inf"
    ) {
        return Err(yaml_err(format!(
            "non-finite IEEE-754 float [{raw}] is not allowed in XContent JSON"
        )));
    }
    // Plain integer / float check.
    if is_json_number(raw) {
        return Ok(YamlNode::Number(raw.to_owned()));
    }
    Ok(YamlNode::Str(raw.to_owned()))
}

fn is_json_number(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0usize;
    if bytes[i] == b'-' {
        i += 1;
        if i == bytes.len() {
            return false;
        }
    }
    if bytes[i] == b'0' {
        i += 1;
        if i < bytes.len() && bytes[i].is_ascii_digit() {
            return false;
        }
    } else if bytes[i].is_ascii_digit() {
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    } else {
        return false;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    i == bytes.len()
}

// ---------------------------------------------------------------------------------------------
// Streaming YAML Emitter (JSON -> YAML)
// ---------------------------------------------------------------------------------------------

enum EmitFrame {
    Object { first: bool },
    Array { first: bool },
}

struct YamlEmitter {
    out: String,
    stack: Vec<EmitFrame>,
    pending_key: bool,
}

impl YamlEmitter {
    fn new() -> Self {
        Self {
            out: String::with_capacity(256),
            stack: Vec::with_capacity(8),
            pending_key: false,
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if !self.out.ends_with('\n') {
            self.out.push('\n');
        }
        self.out.into_bytes()
    }

    fn write_indent(&mut self, levels: usize) {
        for _ in 0..levels {
            self.out.push_str("  ");
        }
    }

    fn before_value(&mut self, is_container: bool) {
        if self.pending_key {
            self.pending_key = false;
            if is_container {
                self.out.push('\n');
            } else {
                self.out.push(' ');
            }
            return;
        }
        if let Some(EmitFrame::Array { first }) = self.stack.last_mut() {
            if !*first {
                self.out.push('\n');
            }
            *first = false;
            let indent = self.stack.len().saturating_sub(1);
            self.write_indent(indent);
            self.out.push_str("- ");
        }
    }
}

impl JsonEventSink for YamlEmitter {
    fn begin_object(&mut self) -> QuorixResult<()> {
        let was_seq_item =
            matches!(self.stack.last(), Some(EmitFrame::Array { .. })) && !self.pending_key;
        if self.pending_key {
            self.pending_key = false;
            self.out.push('\n');
        } else if was_seq_item {
            if let Some(EmitFrame::Array { first }) = self.stack.last_mut() {
                if !*first {
                    self.out.push('\n');
                }
                *first = false;
            }
            let indent = self.stack.len().saturating_sub(1);
            self.write_indent(indent);
            self.out.push_str("- ");
        }
        self.stack.push(EmitFrame::Object { first: true });
        Ok(())
    }

    fn object_key(&mut self, key: &str) -> QuorixResult<()> {
        if let Some(EmitFrame::Object { first }) = self.stack.last_mut() {
            if !*first {
                self.out.push('\n');
                let indent = self.stack.len().saturating_sub(1);
                self.write_indent(indent);
            } else {
                *first = false;
                if self.out.ends_with('\n') {
                    let indent = self.stack.len().saturating_sub(1);
                    self.write_indent(indent);
                }
            }
        }
        write_yaml_str(&mut self.out, key);
        self.out.push(':');
        self.pending_key = true;
        Ok(())
    }

    fn end_object(&mut self) -> QuorixResult<()> {
        if let Some(EmitFrame::Object { first }) = self.stack.pop()
            && first
        {
            if self.pending_key {
                self.pending_key = false;
                self.out.push(' ');
            } else if self.stack.is_empty() && self.out.ends_with('\n') {
                self.out.pop();
                self.out.push(' ');
            }
            self.out.push_str("{}");
        }
        Ok(())
    }

    fn begin_array(&mut self) -> QuorixResult<()> {
        self.before_value(true);
        self.stack.push(EmitFrame::Array { first: true });
        Ok(())
    }

    fn end_array(&mut self) -> QuorixResult<()> {
        if let Some(EmitFrame::Array { first }) = self.stack.pop()
            && first
        {
            if self.out.ends_with('\n') {
                self.out.pop();
                self.out.push_str(" []");
            } else {
                self.out.push_str("[]");
            }
        }
        Ok(())
    }

    fn scalar(&mut self, scalar: JsonScalar<'_>) -> QuorixResult<()> {
        self.before_value(false);
        match scalar {
            JsonScalar::Null => self.out.push_str("null"),
            JsonScalar::Bool(b) => self.out.push_str(if b { "true" } else { "false" }),
            JsonScalar::Number(raw) => self.out.push_str(raw),
            JsonScalar::Str(s) => write_yaml_str(&mut self.out, s),
        }
        Ok(())
    }
}

fn write_yaml_str(out: &mut String, s: &str) {
    if !needs_yaml_quoting(s) {
        out.push_str(s);
        return;
    }
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn needs_yaml_quoting(s: &str) -> bool {
    if s.is_empty()
        || s.starts_with(' ')
        || s.ends_with(' ')
        || s == "-"
        || s == "?"
        || s.starts_with("- ")
        || s.starts_with("? ")
        || matches!(
            s,
            "null" | "Null" | "NULL" | "~" | "true" | "True" | "TRUE" | "false" | "False" | "FALSE"
        )
        || is_json_number(s)
    {
        return true;
    }
    s.chars().any(|c| {
        matches!(
            c,
            ':' | '#'
                | '['
                | ']'
                | '{'
                | '}'
                | ','
                | '&'
                | '*'
                | '!'
                | '|'
                | '>'
                | '\''
                | '"'
                | '%'
                | '@'
                | '`'
                | '\n'
                | '\r'
                | '\t'
        ) || (c as u32) < 0x20
    })
}

fn yaml_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}
