//! Mustache subset of the `mustache` script language used by search templates.
//!
//! Supports value tags (escaped, `{{{x}}}`, `{{&x}}`), sections and inverted sections over lists,
//! maps and booleans, dotted names, the implicit iterator, comments, set delimiters and the
//! `toJson`, `join`, `join delimiter='..'` and `url` functions. Partials are rejected.

#![deny(unsafe_code)]

use std::borrow::Cow;

use serde_json::{Map, Value};

const FILE: &str = "query-template";

/// How values written by `{{name}}` are escaped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoder {
    /// JSON string escaping (the default, `application/json`).
    Json,
    /// No escaping (`text/plain`).
    Plain,
    /// Form URL encoding (`application/x-www-form-urlencoded`).
    Url,
}

impl Encoder {
    /// Encoder for the `content_type` option of a template.
    pub fn for_mime(mime: &str) -> Result<Self, String> {
        match mime {
            "application/json; charset=UTF-8" | "application/json" => Ok(Self::Json),
            "text/plain" => Ok(Self::Plain),
            "application/x-www-form-urlencoded" => Ok(Self::Url),
            other => Err(format!("No encoder found for MIME type [{other}]")),
        }
    }

    fn encode(self, value: &str, out: &mut String) {
        match self {
            Self::Plain => out.push_str(value),
            Self::Json => json_escape(value, out),
            Self::Url => url_encode(value, out),
        }
    }
}

fn json_escape(value: &str, out: &mut String) {
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04X}", c as u32));
            }
            c => out.push(c),
        }
    }
}

fn url_encode(value: &str, out: &mut String) {
    for byte in value.bytes() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'.' | b'-' | b'*' | b'_' => {
                out.push(char::from(byte));
            }
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
}

#[derive(Debug, Clone)]
enum Kind {
    Write,
    Noop,
    Comment(String),
    Value {
        name: String,
        escaped: bool,
        delimiters: (String, String),
    },
    Section {
        name: String,
        inverted: bool,
        body: Vec<Code>,
        delimiters: (String, String),
    },
    ToJson {
        var: String,
    },
    Join {
        var: String,
        delimiter: String,
    },
    Url {
        body: Vec<Code>,
    },
}

#[derive(Debug, Clone)]
struct Code {
    kind: Kind,
    /// Text that follows the code in the template.
    appended: String,
}

/// A compiled template.
#[derive(Debug, Clone)]
pub struct Template {
    codes: Vec<Code>,
}

fn write(list: &mut Vec<Code>, text: String) {
    if text.is_empty() {
        return;
    }
    match list.last_mut() {
        Some(last) => last.appended.push_str(&text),
        None => list.push(Code {
            kind: Kind::Write,
            appended: text,
        }),
    }
}

fn java_trim(text: &str) -> &str {
    text.trim_matches(|c: char| c <= ' ')
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
    line: usize,
    line_start: usize,
    partial: Option<String>,
    depth: usize,
}

impl Parser {
    fn next(&mut self) -> Option<char> {
        let c = self.chars.get(self.pos).copied();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }

    fn at(&self, message: &str, line: usize) -> String {
        format!("{message} @[{FILE}:{line}]")
    }

    #[allow(clippy::too_many_lines)]
    fn compile(
        &mut self,
        tag: Option<&str>,
        mut sm: Vec<char>,
        mut em: Vec<char>,
        start_of_line_in: bool,
    ) -> Result<Vec<Code>, String> {
        let mut start_of_line = start_of_line_in;
        let start_line = self.line;
        let mut list: Vec<Code> = Vec::new();
        let mut only_ws = true;
        let mut iterable = self.line != 0;
        if self.line == 0 {
            self.line = 1;
        }
        let mut out = String::new();
        let mut saw_cr = false;
        while let Some(c) = self.next() {
            if c == '\r' {
                saw_cr = true;
                continue;
            }
            if c == '\n' {
                self.line += 1;
                self.line_start = self.pos;
                if !iterable || !only_ws {
                    if saw_cr {
                        out.push('\r');
                    }
                    out.push('\n');
                }
                write(&mut list, std::mem::take(&mut out));
                iterable = false;
                only_ws = true;
                start_of_line = true;
                continue;
            }
            saw_cr = false;
            if c == sm[0] {
                let saved = self.pos;
                if sm.len() == 1 || self.next() == Some(sm[1]) {
                    let mut sb = String::new();
                    let after_open = self.pos;
                    let mut delimiter = self.next() == Some('=');
                    if delimiter {
                        sb.push('=');
                    } else {
                        self.pos = after_open;
                    }
                    let mut reached_eof = false;
                    loop {
                        let Some(c) = self.next() else {
                            reached_eof = true;
                            break;
                        };
                        if delimiter {
                            if c == '=' {
                                delimiter = false;
                            } else {
                                sb.push(c);
                            }
                            continue;
                        }
                        if c == em[0] {
                            if em.len() > 1 {
                                let mark = self.pos;
                                if self.next() == Some(em[1]) {
                                    break;
                                }
                                self.pos = mark;
                            } else {
                                break;
                            }
                        }
                        sb.push(c);
                    }
                    let command = sb;
                    let line = self.line;
                    let Some(ch) = command.chars().next() else {
                        return Err(self.at("Empty mustache", line));
                    };
                    let variable = java_trim(&command[ch.len_utf8()..]).to_owned();
                    let delimiters = (sm.iter().collect::<String>(), em.iter().collect::<String>());
                    match ch {
                        '#' | '^' | '<' | '?' | '$' => {
                            start_of_line = start_of_line && only_ws;
                            let open_line = self.line;
                            if self.depth >= MAX_DEPTH {
                                return Err(self.at("Sections are nested too deeply", open_line));
                            }
                            self.depth += 1;
                            let body = self.compile(
                                Some(&variable),
                                sm.clone(),
                                em.clone(),
                                start_of_line,
                            )?;
                            self.depth -= 1;
                            let lines = self.line - open_line;
                            if !only_ws || lines == 0 {
                                write(&mut list, std::mem::take(&mut out));
                            }
                            out = String::new();
                            match ch {
                                '#' => list.push(section(variable, false, body, delimiters)?),
                                '^' => list.push(section_plain(variable, true, body, delimiters)),
                                '<' => {
                                    self.partial.get_or_insert_with(|| variable.clone());
                                    list.push(noop());
                                }
                                _ => list.push(section_plain(
                                    ".block".to_owned(),
                                    false,
                                    body,
                                    delimiters,
                                )),
                            }
                            iterable = lines != 0;
                        }
                        '/' => {
                            if !start_of_line || !only_ws {
                                write(&mut list, std::mem::take(&mut out));
                            }
                            if Some(variable.as_str()) != tag {
                                let message = format!(
                                    "Mismatched start/end tags: {} != {} in {FILE}:{}",
                                    tag.unwrap_or("null"),
                                    variable,
                                    self.line
                                );
                                return Err(self.at(&message, self.line));
                            }
                            return Ok(list);
                        }
                        '>' => {
                            write(&mut list, std::mem::take(&mut out));
                            self.partial.get_or_insert_with(|| variable.clone());
                            list.push(noop());
                        }
                        '{' => {
                            write(&mut list, std::mem::take(&mut out));
                            let name = if em.get(1) == Some(&'}') {
                                if self.next() != Some('}') {
                                    let n = (self.pos - self.line_start).saturating_sub(1);
                                    return Err(self.at(
                                        &format!(
                                            "Improperly closed variable: {variable} in {FILE}:{}@{n}",
                                            self.line
                                        ),
                                        self.line,
                                    ));
                                }
                                variable
                            } else {
                                let mut name = variable;
                                name.pop();
                                name
                            };
                            list.push(value(name, false, delimiters));
                        }
                        '&' => {
                            write(&mut list, std::mem::take(&mut out));
                            list.push(value(variable, false, delimiters));
                        }
                        '%' => {
                            write(&mut list, std::mem::take(&mut out));
                            list.push(noop());
                        }
                        '!' => {
                            list.push(Code {
                                kind: Kind::Comment(variable),
                                appended: String::new(),
                            });
                            write(&mut list, std::mem::take(&mut out));
                        }
                        '=' => {
                            write(&mut list, std::mem::take(&mut out));
                            let trimmed = java_trim(&command[1..]).to_owned();
                            let parts: Vec<&str> = trimmed.split_whitespace().collect();
                            if parts.len() != 2 {
                                return Err(self.at(
                                    &format!("Invalid delimiter string: {trimmed}"),
                                    self.line,
                                ));
                            }
                            sm = parts[0].chars().collect();
                            em = parts[1].chars().collect();
                        }
                        _ => {
                            if reached_eof {
                                return Err(self.at("Improperly closed variable", self.line));
                            }
                            write(&mut list, std::mem::take(&mut out));
                            list.push(value(java_trim(&command).to_owned(), true, delimiters));
                        }
                    }
                    start_of_line = false;
                    continue;
                }
                self.pos = saved;
            }
            only_ws = only_ws && (c == ' ' || c == '\t' || c == '\r');
            out.push(c);
        }
        write(&mut list, out);
        if let Some(tag) = tag {
            return Err(self.at(&format!("Failed to close '{tag}' tag"), start_line));
        }
        list.push(noop());
        Ok(list)
    }
}

fn noop() -> Code {
    Code {
        kind: Kind::Noop,
        appended: String::new(),
    }
}

fn value(name: String, escaped: bool, delimiters: (String, String)) -> Code {
    Code {
        kind: Kind::Value {
            name,
            escaped,
            delimiters,
        },
        appended: String::new(),
    }
}

fn section_plain(
    name: String,
    inverted: bool,
    body: Vec<Code>,
    delimiters: (String, String),
) -> Code {
    Code {
        kind: Kind::Section {
            name,
            inverted,
            body,
            delimiters,
        },
        appended: String::new(),
    }
}

/// Builds a `{{#variable}}` code, recognising the template functions.
fn section(
    variable: String,
    inverted: bool,
    body: Vec<Code>,
    delimiters: (String, String),
) -> Result<Code, String> {
    let function = |name: &str| -> Result<String, String> {
        if body.len() != 1 {
            return Err(format!(
                "Mustache function [{name}] must contain one and only one identifier"
            ));
        }
        Ok(identity(&body[0]))
    };
    let kind = if variable.eq_ignore_ascii_case("toJson") {
        Kind::ToJson {
            var: function("toJson")?,
        }
    } else if variable.eq_ignore_ascii_case("join") {
        Kind::Join {
            var: function("join")?,
            delimiter: ",".to_owned(),
        }
    } else if let Some(delimiter) = variable
        .strip_prefix("join delimiter='")
        .and_then(|rest| rest.strip_suffix('\''))
        .filter(|delimiter| !delimiter.contains('\n'))
    {
        Kind::Join {
            var: function("join")?,
            delimiter: delimiter.to_owned(),
        }
    } else if variable.eq_ignore_ascii_case("url") {
        Kind::Url { body }
    } else {
        return Ok(section_plain(variable, inverted, body, delimiters));
    };
    Ok(Code {
        kind,
        appended: String::new(),
    })
}

/// The template text a code stands for (used as the variable name of functions).
fn identity(code: &Code) -> String {
    let mut text = String::new();
    match &code.kind {
        Kind::Value {
            name,
            escaped,
            delimiters,
        } => {
            text.push_str(&delimiters.0);
            if !escaped {
                text.push('{');
            }
            text.push_str(name);
            if !escaped {
                text.push('}');
            }
            text.push_str(&delimiters.1);
        }
        Kind::Section {
            name,
            inverted,
            body,
            delimiters,
        } => {
            let marker = if *inverted { '^' } else { '#' };
            text.push_str(&format!("{}{marker}{name}{}", delimiters.0, delimiters.1));
            for inner in body {
                text.push_str(&identity(inner));
            }
            text.push_str(&format!("{}/{name}{}", delimiters.0, delimiters.1));
        }
        Kind::Comment(comment) => text.push_str(&format!("{{{{!{comment}}}}}")),
        _ => {}
    }
    text.push_str(&code.appended);
    text
}

/// Compiles `source`. Errors carry the message of the Mustache exception.
pub fn compile(source: &str) -> Result<Template, String> {
    let mut parser = Parser {
        chars: source.chars().collect(),
        pos: 0,
        line: 0,
        line_start: 0,
        partial: None,
        depth: 0,
    };
    let codes = parser.compile(None, vec!['{', '{'], vec!['}', '}'], true)?;
    if let Some(name) = parser.partial {
        return Err(format!(
            "Partial templates are not supported in OpenSearch Mustache scripts: [{name}]"
        ));
    }
    Ok(Template { codes })
}

/// Limits that keep one template from using unbounded time or memory.
const MAX_STEPS: usize = 5_000_000;
const MAX_OUTPUT: usize = 32 * 1024 * 1024;
const MAX_DEPTH: usize = 128;

static NULL: Value = Value::Null;
static TRUE: Value = Value::Bool(true);

/// A value of a scope: a reference into the parameters, or the size of a list.
#[derive(Clone, Copy)]
enum Res<'a> {
    Ref(&'a Value),
    Size(usize),
}

impl<'a> Res<'a> {
    fn is_null(self) -> bool {
        matches!(self, Self::Ref(Value::Null))
    }

    fn value(self) -> Cow<'a, Value> {
        match self {
            Self::Ref(value) => Cow::Borrowed(value),
            Self::Size(size) => Cow::Owned(Value::from(size)),
        }
    }
}

struct Renderer {
    encoder: Encoder,
    steps: usize,
    out: String,
    failed: Option<String>,
}

impl Template {
    /// Renders the template with `params` as the only scope.
    pub fn render(&self, params: &Map<String, Value>, encoder: Encoder) -> Result<String, String> {
        let root = Value::Object(params.clone());
        let mut scopes = vec![Res::Ref(&root)];
        let mut renderer = Renderer {
            encoder,
            steps: 0,
            out: String::new(),
            failed: None,
        };
        run(&self.codes, &mut scopes, &mut renderer);
        match renderer.failed {
            Some(reason) => Err(reason),
            None => Ok(renderer.out),
        }
    }
}

fn run<'a>(codes: &[Code], scopes: &mut Vec<Res<'a>>, r: &mut Renderer) {
    for code in codes {
        r.steps += 1;
        if r.steps > MAX_STEPS || r.out.len() > MAX_OUTPUT {
            r.failed.get_or_insert_with(|| {
                "The mustache template needs too much time or memory to render".to_owned()
            });
        }
        if r.failed.is_some() {
            return;
        }
        execute(code, scopes, r);
        r.out.push_str(&code.appended);
    }
}

fn execute<'a>(code: &Code, scopes: &mut Vec<Res<'a>>, r: &mut Renderer) {
    match &code.kind {
        Kind::Write | Kind::Noop | Kind::Comment(_) => {}
        Kind::Value { name, escaped, .. } => {
            let resolved = get(name, scopes);
            if !resolved.is_null() {
                let text = stringify(&resolved.value());
                if *escaped {
                    r.encoder.encode(&text, &mut r.out);
                } else {
                    r.out.push_str(&text);
                }
            }
        }
        Kind::Section {
            name,
            inverted,
            body,
            ..
        } => {
            let resolved = if name == ".block" {
                Res::Ref(&TRUE)
            } else {
                get(name, scopes)
            };
            if *inverted {
                if is_falsey(resolved) {
                    run(body, scopes, r);
                }
            } else {
                iterate(resolved, body, scopes, r);
            }
        }
        Kind::ToJson { var } => {
            let resolved = get(var, scopes);
            if !resolved.is_null() {
                let value = resolved.value();
                match value.as_ref() {
                    Value::Array(_) | Value::Object(_) => {
                        r.out
                            .push_str(&serde_json::to_string(value.as_ref()).unwrap_or_default());
                    }
                    other => r.out.push_str(&stringify(other)),
                }
            }
        }
        Kind::Join { var, delimiter } => {
            let resolved = get(var, scopes);
            if let Res::Ref(Value::Array(items)) = resolved {
                let parts: Vec<String> = items.iter().map(stringify_item).collect();
                r.out.push_str(&parts.join(delimiter));
            } else {
                r.out.push_str(var);
            }
        }
        Kind::Url { body } => {
            for inner in body {
                let saved = std::mem::take(&mut r.out);
                execute(inner, scopes, r);
                let mut captured = std::mem::replace(&mut r.out, saved);
                captured.push_str(&inner.appended);
                url_encode(&captured, &mut r.out);
            }
        }
    }
}

fn is_falsey(resolved: Res<'_>) -> bool {
    match resolved {
        Res::Ref(Value::Null) => true,
        Res::Ref(Value::Bool(flag)) => !flag,
        Res::Ref(Value::String(text)) => text.is_empty(),
        Res::Ref(Value::Array(items)) => items.is_empty(),
        _ => false,
    }
}

fn iterate<'a>(resolved: Res<'a>, body: &[Code], scopes: &mut Vec<Res<'a>>, r: &mut Renderer) {
    match resolved {
        Res::Ref(Value::Null | Value::Bool(false)) => {}
        Res::Ref(Value::String(text)) if text.is_empty() => {}
        Res::Ref(Value::Array(items)) => {
            for item in items {
                next(Res::Ref(item), body, scopes, r);
            }
        }
        other => next(other, body, scopes, r),
    }
}

fn next<'a>(item: Res<'a>, body: &[Code], scopes: &mut Vec<Res<'a>>, r: &mut Renderer) {
    let added = !item.is_null();
    if added {
        scopes.push(item);
    }
    run(body, scopes, r);
    if added {
        scopes.pop();
    }
}

/// Finds `key` in one scope. Lists answer `size` and numeric indices.
fn find_in<'a>(scope: Res<'a>, key: &str) -> Option<Res<'a>> {
    match scope {
        Res::Ref(Value::Object(map)) => map.get(key).map(Res::Ref),
        Res::Ref(Value::Array(items)) => {
            if key == "size" {
                return Some(Res::Size(items.len()));
            }
            let index: usize = key.trim().parse().ok()?;
            items
                .get(index)
                .filter(|item| !item.is_null())
                .map(Res::Ref)
        }
        _ => None,
    }
}

fn get<'a>(name: &str, scopes: &[Res<'a>]) -> Res<'a> {
    if name == "." {
        return scopes.last().copied().unwrap_or(Res::Ref(&NULL));
    }
    'scopes: for scope in scopes.iter().rev() {
        if scope.is_null() {
            continue;
        }
        if let Some(found) = find_in(*scope, name) {
            return found;
        }
        let mut current = *scope;
        let mut rest = name;
        let mut walked = false;
        while let Some((head, tail)) = rest.split_once('.') {
            rest = tail;
            let Some(found) = find_in(current, head) else {
                continue 'scopes;
            };
            walked = true;
            current = found;
            if current.is_null() {
                return Res::Ref(&NULL);
            }
        }
        if walked {
            return find_in(current, rest).unwrap_or(Res::Ref(&NULL));
        }
    }
    Res::Ref(&NULL)
}

/// `toString` of a resolved value; lists print like a Java map of their indices.
fn stringify(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let entries: Vec<String> = items
                .iter()
                .enumerate()
                .map(|(index, item)| format!("{index}={}", stringify_item(item)))
                .collect();
            format!("{{{}}}", entries.join(", "))
        }
        other => stringify_item(other),
    }
}

fn stringify_item(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(flag) => flag.to_string(),
        Value::Number(number) => number
            .as_f64()
            .filter(|_| number.is_f64())
            .map_or_else(|| number.to_string(), java_double),
        Value::String(text) => text.clone(),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(stringify_item).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, item)| format!("{key}={}", stringify_item(item)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

fn java_double(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.to_owned();
    }
    let abs = x.abs();
    if (1e-3..1e7).contains(&abs) {
        let plain = format!("{x}");
        if plain.contains('.') {
            plain
        } else {
            format!("{plain}.0")
        }
    } else {
        let scientific = format!("{x:e}");
        let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
        let mantissa = if mantissa.contains('.') {
            mantissa.to_owned()
        } else {
            format!("{mantissa}.0")
        };
        format!("{mantissa}E{exponent}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn render(template: &str, params: &Value) -> String {
        compile(template)
            .expect("compile")
            .render(params.as_object().expect("object"), Encoder::Json)
            .expect("render")
    }

    #[test]
    fn values_escape_json_unless_triple() {
        let params = json!({"q": "a\"b\n", "raw": "x\"y"});
        assert_eq!(
            render("{{q}}|{{{raw}}}|{{&raw}}", &params),
            "a\\\"b\\n|x\"y|x\"y"
        );
    }

    #[test]
    fn sections_inverted_and_dotted_names() {
        let params = json!({"a": {"b": [1, 2]}, "flag": false, "name": ""});
        assert_eq!(render("{{#a.b}}<{{.}}>{{/a.b}}", &params), "<1><2>");
        assert_eq!(
            render("{{^flag}}no{{/flag}}{{^name}}empty{{/name}}", &params),
            "noempty"
        );
        assert_eq!(
            render(
                "{{#missing}}x{{/missing}}{{^missing}}y{{/missing}}",
                &params
            ),
            "y"
        );
    }

    #[test]
    fn functions_to_json_join_and_url() {
        let params = json!({"ids": ["a", "b"], "obj": {"k": 1}, "s": "a b&c"});
        assert_eq!(
            render("{{#toJson}}ids{{/toJson}}", &params),
            "[\"a\",\"b\"]"
        );
        assert_eq!(render("{{#toJson}}obj{{/toJson}}", &params), "{\"k\":1}");
        assert_eq!(render("{{#join}}ids{{/join}}", &params), "a,b");
        assert_eq!(
            render("{{#join delimiter='|'}}ids{{/join delimiter='|'}}", &params),
            "a|b"
        );
        assert_eq!(render("{{#url}}{{s}}{{/url}}", &params), "a+b%26c");
    }

    #[test]
    fn deep_nesting_and_runaway_loops_are_rejected() {
        let deep = "{{#a}}".repeat(MAX_DEPTH + 1);
        assert!(compile(&deep).unwrap_err().contains("nested too deeply"));
        let items: Vec<u32> = (0..2000).collect();
        let params = json!({"a": items});
        let template = compile("{{#a}}{{#a}}{{#a}}x{{/a}}{{/a}}{{/a}}").expect("compile");
        assert!(
            template
                .render(params.as_object().expect("object"), Encoder::Json)
                .is_err()
        );
    }

    #[test]
    fn list_size_and_borrowed_scopes() {
        let params = json!({"a": [1, 2, 3], "o": {"n": {"m": "v"}}});
        assert_eq!(
            render("{{a.size}}|{{o.n.m}}|{{#o}}{{n.m}}{{/o}}", &params),
            "3|v|v"
        );
    }

    #[test]
    fn delimiters_comments_and_errors() {
        let params = json!({"x": 1});
        assert_eq!(
            render("{{! note }}{{=<% %>=}}<%x%>{{x}}", &params),
            "1{{x}}"
        );
        assert_eq!(
            compile("{{#a}}x").unwrap_err(),
            "Failed to close 'a' tag @[query-template:1]"
        );
        assert_eq!(
            compile("{{>p}}").unwrap_err(),
            "Partial templates are not supported in OpenSearch Mustache scripts: [p]"
        );
        assert_eq!(
            compile("{{#toJson}}a{{b}}{{/toJson}}").unwrap_err(),
            "Mustache function [toJson] must contain one and only one identifier"
        );
    }
}
