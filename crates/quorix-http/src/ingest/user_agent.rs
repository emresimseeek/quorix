//! The `user_agent` processor: splits a User-Agent header into browser, operating system and
//! device with the `regexes.yml` rule format. The default rule file is the Apache-2.0 data file
//! of the uap-core project (see `THIRD_PARTY_NOTICES.md`); more files are read from the config
//! directory `ingest-user-agent`.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use fancy_regex::{Regex, RegexBuilder};
use quorix_common::{QuorixError, QuorixResult};

use crate::ingest::doc::{IngestDoc, IngestValue};

const DEFAULT_PARSER: &str = "_default_";
const DEFAULT_RULES: &str = include_str!("user_agent_regexes.yml");
/// Rule files larger than this are refused.
const MAX_RULE_BYTES: u64 = 8 * 1024 * 1024;
/// Backtracking budget of one pattern on one header.
const BACKTRACK_LIMIT: usize = 200_000;
/// Headers kept in the result cache of one parser.
const CACHE_ENTRIES: usize = 1000;
/// Longest header that is parsed.
const MAX_AGENT_BYTES: usize = 16 * 1024;

static CONFIG_DIR: OnceLock<PathBuf> = OnceLock::new();
static PARSERS: LazyLock<Mutex<HashMap<String, Arc<Parser>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Sets the directory `ingest-user-agent` with the extra rule files.
pub fn set_config_dir(dir: PathBuf) {
    let _ = CONFIG_DIR.set(dir);
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

struct Rule {
    source: String,
    case_insensitive: bool,
    regex: OnceLock<Option<Regex>>,
    name: Option<String>,
    v: [Option<String>; 4],
}

impl Rule {
    fn regex(&self) -> Option<&Regex> {
        self.regex
            .get_or_init(|| {
                RegexBuilder::new(&self.source)
                    .case_insensitive(self.case_insensitive)
                    .backtrack_limit(BACKTRACK_LIMIT)
                    .build()
                    .ok()
            })
            .as_ref()
    }

    fn matches(&self, agent: &str) -> Option<Versioned> {
        let caps = self.regex()?.captures(agent).ok()??;
        let group = |i: usize| caps.get(i).map(|m| m.as_str().to_owned());
        let count = caps.len() - 1;
        let name = match &self.name {
            Some(rep) => match group(1) {
                Some(g) if rep.contains("$1") && count >= 1 => Some(rep.replacen("$1", &g, 1)),
                _ => Some(rep.clone()),
            },
            None if count >= 1 => group(1),
            None => None,
        };
        let part = |slot: usize| match &self.v[slot] {
            Some(r) => Some(r.clone()),
            None if count >= slot + 2 => group(slot + 2),
            None => None,
        };
        Some(Versioned {
            name: name?,
            major: part(0),
            minor: part(1),
            patch: part(2),
            build: part(3),
        })
    }
}

#[derive(Clone, Default)]
struct Versioned {
    name: String,
    major: Option<String>,
    minor: Option<String>,
    patch: Option<String>,
    build: Option<String>,
}

impl Versioned {
    /// `major[.minor[.patch[.build]]]`, each part only while the one before it exists.
    fn version(&self) -> Option<String> {
        let mut out = self.major.clone()?;
        for part in [&self.minor, &self.patch, &self.build] {
            let Some(p) = part else { break };
            out.push('.');
            out.push_str(p);
        }
        Some(out)
    }
}

#[derive(Clone)]
struct Details {
    ua: Option<Versioned>,
    os: Option<Versioned>,
    device: Option<Versioned>,
}

struct Parser {
    ua: Vec<Rule>,
    os: Vec<Rule>,
    device: Vec<Rule>,
    cache: Mutex<HashMap<String, Details>>,
}

impl Parser {
    fn find(rules: &[Rule], agent: &str) -> Option<Versioned> {
        rules.iter().find_map(|r| r.matches(agent))
    }

    fn parse(&self, agent: &str) -> Details {
        if let Ok(cache) = self.cache.lock()
            && let Some(hit) = cache.get(agent)
        {
            return hit.clone();
        }
        let details = Details {
            ua: Self::find(&self.ua, agent),
            os: Self::find(&self.os, agent),
            device: Self::find(&self.device, agent),
        };
        if let Ok(mut cache) = self.cache.lock() {
            if cache.len() >= CACHE_ENTRIES {
                cache.clear();
            }
            cache.insert(agent.to_owned(), details.clone());
        }
        details
    }
}

/// One scalar of the rule file: single quoted, double quoted or plain.
fn scalar(text: &str) -> QuorixResult<String> {
    let t = text.trim();
    if let Some(rest) = t.strip_prefix('\'') {
        let mut out = String::new();
        let mut chars = rest.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                    out.push('\'');
                    continue;
                }
                return Ok(out);
            }
            out.push(c);
        }
        return Err(illegal("not a valid regular expression file"));
    }
    if let Some(rest) = t.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => return Ok(out),
                '\\' => match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some(o) => out.push(o),
                    None => break,
                },
                o => out.push(o),
            }
        }
        return Err(illegal("not a valid regular expression file"));
    }
    let plain = t.split(" #").next().unwrap_or(t).trim();
    Ok(plain.to_owned())
}

/// `key: value` of one line.
fn key_value(line: &str) -> Option<(&str, &str)> {
    let (k, v) = line.split_once(':')?;
    let k = k.trim();
    (!k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')).then_some((k, v))
}

type Entry = HashMap<String, String>;

fn read_sections(text: &str) -> QuorixResult<HashMap<String, Vec<Entry>>> {
    let mut sections: HashMap<String, Vec<Entry>> = HashMap::new();
    let mut section: Option<String> = None;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !line.starts_with([' ', '\t']) && !line.starts_with("---") {
            let (k, _) = key_value(line)
                .ok_or_else(|| illegal("malformed regular expression file, expecting 'object'"))?;
            sections.entry(k.to_owned()).or_default();
            section = Some(k.to_owned());
            continue;
        }
        let Some(name) = &section else { continue };
        let entries = sections.entry(name.clone()).or_default();
        let body = if let Some(rest) = trimmed.strip_prefix("- ") {
            entries.push(Entry::new());
            rest
        } else {
            trimmed
        };
        let (k, v) = key_value(body).ok_or_else(|| {
            illegal("malformed regular expression file, should continue with 'field_name' after 'array'")
        })?;
        let entry = entries.last_mut().ok_or_else(|| {
            illegal(
                "malformed regular expression file, should continue with 'array' after 'object'",
            )
        })?;
        entry.insert(k.to_owned(), scalar(v)?);
    }
    Ok(sections)
}

fn rules(entries: Option<&Vec<Entry>>, keys: [&str; 5]) -> QuorixResult<Vec<Rule>> {
    let mut out = Vec::new();
    for e in entries.into_iter().flatten() {
        let source = e
            .get("regex")
            .ok_or_else(|| illegal("malformed regular expression file, missing 'regex'"))?;
        let get = |k: &str| (!k.is_empty()).then(|| e.get(k).cloned()).flatten();
        out.push(Rule {
            source: source.clone(),
            case_insensitive: e.get("regex_flag").is_some_and(|f| f == "i"),
            regex: OnceLock::new(),
            name: get(keys[0]),
            v: [get(keys[1]), get(keys[2]), get(keys[3]), get(keys[4])],
        });
    }
    Ok(out)
}

fn build(text: &str) -> QuorixResult<Parser> {
    let sections = read_sections(text)?;
    let ua = rules(
        sections.get("user_agent_parsers"),
        [
            "family_replacement",
            "v1_replacement",
            "v2_replacement",
            "v3_replacement",
            "v4_replacement",
        ],
    )?;
    let os = rules(
        sections.get("os_parsers"),
        [
            "os_replacement",
            "os_v1_replacement",
            "os_v2_replacement",
            "os_v3_replacement",
            "os_v4_replacement",
        ],
    )?;
    let device = rules(
        sections.get("device_parsers"),
        ["device_replacement", "", "", "", ""],
    )?;
    if ua.is_empty() && os.is_empty() && device.is_empty() {
        return Err(illegal("not a valid regular expression file"));
    }
    Ok(Parser {
        ua,
        os,
        device,
        cache: Mutex::new(HashMap::new()),
    })
}

fn plain_file_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(['/', '\\', '\0']) && name != "." && name != ".."
}

fn parser(name: &str) -> QuorixResult<Arc<Parser>> {
    let missing = || {
        illegal(format!(
            "regex file [{name}] doesn't exist (has to exist at node startup)"
        ))
    };
    if let Ok(map) = PARSERS.lock()
        && let Some(p) = map.get(name)
    {
        return Ok(Arc::clone(p));
    }
    let built = if name == DEFAULT_PARSER {
        build(DEFAULT_RULES)?
    } else {
        if !plain_file_name(name) || !name.ends_with(".yml") {
            return Err(missing());
        }
        let path = CONFIG_DIR.get().ok_or_else(missing)?.join(name);
        let meta = std::fs::metadata(&path).map_err(|_| missing())?;
        if !meta.is_file() || meta.len() > MAX_RULE_BYTES {
            return Err(missing());
        }
        let text = std::fs::read_to_string(&path).map_err(|_| missing())?;
        build(&text)?
    };
    let built = Arc::new(built);
    if let Ok(mut map) = PARSERS.lock() {
        map.insert(name.to_owned(), Arc::clone(&built));
    }
    Ok(built)
}

const ALL: [&str; 12] = [
    "NAME", "MAJOR", "MINOR", "PATCH", "OS", "OS_NAME", "OS_MAJOR", "OS_MINOR", "DEVICE", "BUILD",
    "ORIGINAL", "VERSION",
];

fn properties(params: &BTreeMap<String, IngestValue>) -> Result<Vec<String>, (String, String)> {
    match params.get("properties") {
        Some(IngestValue::Array(list)) => list
            .iter()
            .map(|p| {
                let up = p.to_string_value().to_ascii_uppercase();
                if ALL.contains(&up.as_str()) {
                    Ok(up)
                } else {
                    Err((
                        "properties".to_owned(),
                        format!(
                            "illegal property value [{}]. valid values are [{}]",
                            p.to_string_value(),
                            ALL.join(", ")
                        ),
                    ))
                }
            })
            .collect(),
        _ => Ok(ALL.iter().map(|p| (*p).to_owned()).collect()),
    }
}

/// Checks the options of a `user_agent` processor when a pipeline is stored.
///
/// # Errors
///
/// Returns `(property, reason)` for the first invalid option.
pub fn validate(params: &BTreeMap<String, IngestValue>) -> Result<(), (String, String)> {
    let file = match params.get("regex_file") {
        Some(IngestValue::Str(s)) => s.as_str(),
        _ => DEFAULT_PARSER,
    };
    parser(file).map_err(|e| ("regex_file".to_owned(), e.to_string()))?;
    properties(params).map(|_| ())
}

fn full_os(os: &Versioned) -> String {
    let mut out = os.name.clone();
    if let Some(v) = os.version() {
        out.push(' ');
        out.push_str(&v);
    }
    out
}

fn text(v: &str) -> IngestValue {
    IngestValue::Str(v.to_owned())
}

fn opt(v: Option<&String>) -> Option<IngestValue> {
    v.map(|s| text(s))
}

fn describe(
    details: &Details,
    agent: &str,
    props: &[String],
    ecs: bool,
) -> BTreeMap<String, IngestValue> {
    let mut out = BTreeMap::new();
    let ua = details.ua.as_ref();
    let os = details.os.as_ref();
    let other = || text("Other");
    for p in props {
        match (ecs, p.as_str()) {
            (true, "ORIGINAL") => {
                out.insert("original".to_owned(), text(agent));
            }
            (_, "NAME") => {
                out.insert("name".to_owned(), ua.map_or_else(other, |u| text(&u.name)));
            }
            (true, "VERSION") => {
                if let Some(v) = ua.and_then(Versioned::version) {
                    out.insert("version".to_owned(), IngestValue::Str(v));
                }
            }
            (true, "OS") => {
                if let Some(os) = os {
                    let mut m = BTreeMap::new();
                    m.insert("name".to_owned(), text(&os.name));
                    if let Some(v) = os.version() {
                        m.insert(
                            "full".to_owned(),
                            IngestValue::Str(format!("{} {v}", os.name)),
                        );
                        m.insert("version".to_owned(), IngestValue::Str(v));
                    }
                    out.insert("os".to_owned(), IngestValue::Object(m));
                }
            }
            (true, "DEVICE") => {
                let mut m = BTreeMap::new();
                m.insert(
                    "name".to_owned(),
                    details
                        .device
                        .as_ref()
                        .map_or_else(other, |d| text(&d.name)),
                );
                out.insert("device".to_owned(), IngestValue::Object(m));
            }
            (false, "MAJOR") => {
                if let Some(v) = opt(ua.and_then(|u| u.major.as_ref())) {
                    out.insert("major".to_owned(), v);
                }
            }
            (false, "MINOR") => {
                if let Some(v) = opt(ua.and_then(|u| u.minor.as_ref())) {
                    out.insert("minor".to_owned(), v);
                }
            }
            (false, "PATCH") => {
                if let Some(v) = opt(ua.and_then(|u| u.patch.as_ref())) {
                    out.insert("patch".to_owned(), v);
                }
            }
            (false, "BUILD") => {
                if let Some(v) = opt(ua.and_then(|u| u.build.as_ref())) {
                    out.insert("build".to_owned(), v);
                }
            }
            (false, "OS") => {
                out.insert(
                    "os".to_owned(),
                    os.map_or_else(other, |o| IngestValue::Str(full_os(o))),
                );
            }
            (false, "OS_NAME") => {
                out.insert(
                    "os_name".to_owned(),
                    os.map_or_else(other, |o| text(&o.name)),
                );
            }
            (false, "OS_MAJOR") => {
                if let Some(v) = opt(os.and_then(|o| o.major.as_ref())) {
                    out.insert("os_major".to_owned(), v);
                }
            }
            (false, "OS_MINOR") => {
                if let Some(v) = opt(os.and_then(|o| o.minor.as_ref())) {
                    out.insert("os_minor".to_owned(), v);
                }
            }
            (false, "DEVICE") => {
                out.insert(
                    "device".to_owned(),
                    details
                        .device
                        .as_ref()
                        .map_or_else(other, |d| text(&d.name)),
                );
            }
            _ => {}
        }
    }
    out
}

/// Runs the `user_agent` processor on `doc`.
///
/// # Errors
///
/// Returns the failure of the processor.
pub fn execute(params: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = match params.get("field") {
        Some(IngestValue::Str(s)) => doc.render_template(s),
        _ => return Err(illegal("[field] required property is missing")),
    };
    let target = match params.get("target_field") {
        Some(IngestValue::Str(s)) => doc.render_template(s),
        _ => "user_agent".to_owned(),
    };
    let ignore_missing = matches!(params.get("ignore_missing"), Some(IngestValue::Bool(true)));
    let ecs = !matches!(params.get("ecs"), Some(IngestValue::Bool(false)));
    let file = match params.get("regex_file") {
        Some(IngestValue::Str(s)) => s.as_str(),
        _ => DEFAULT_PARSER,
    };
    let props = properties(params).map_err(|(_, reason)| illegal(reason))?;
    let parser = parser(file)?;
    let agent = match doc.get_field_owned(&field) {
        Some(IngestValue::Null) | None if ignore_missing => return Ok(()),
        None => return Err(super::extra::missing_field(&field)),
        Some(IngestValue::Null) => {
            return Err(illegal(format!(
                "field [{field}] is null, cannot parse user-agent."
            )));
        }
        Some(IngestValue::Str(s)) => s,
        Some(_) => {
            return Err(illegal(format!(
                "field [{field}] of type [java.lang.Object] cannot be cast to [java.lang.String]"
            )));
        }
    };
    let clipped = if agent.len() > MAX_AGENT_BYTES {
        let mut end = MAX_AGENT_BYTES;
        while !agent.is_char_boundary(end) {
            end -= 1;
        }
        &agent[..end]
    } else {
        agent.as_str()
    };
    let details = parser.parse(clipped);
    doc.set_field(
        &target,
        IngestValue::Object(describe(&details, &agent, &props, ecs)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHROME_MAC: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_9_2) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/33.0.1750.149 Safari/537.36";

    #[test]
    fn default_rules_parse_a_browser() {
        let p = parser(DEFAULT_PARSER).unwrap();
        let d = p.parse(CHROME_MAC);
        let ua = d.ua.unwrap();
        assert_eq!(ua.name, "Chrome");
        assert_eq!(ua.version().as_deref(), Some("33.0.1750.149"));
        let os = d.os.unwrap();
        assert_eq!(
            (os.name.as_str(), os.version().as_deref()),
            ("Mac OS X", Some("10.9.2"))
        );
        assert_eq!(d.device.unwrap().name, "Mac");
    }

    #[test]
    fn rule_file_reads_quotes_and_replacements() {
        let text = "user_agent_parsers:\n  # c\n  - regex: '(Foo)/(\\d+)'\n    family_replacement: 'It''s $1'\n    v2_replacement: \"9\"\n";
        let p = build(text).unwrap();
        let d = p.parse("Foo/4");
        let ua = d.ua.unwrap();
        assert_eq!(ua.name, "It's Foo");
        assert_eq!(
            (ua.major.as_deref(), ua.minor.as_deref()),
            (Some("4"), Some("9"))
        );
        assert!(build("nothing: 1\n").is_err());
    }
}
