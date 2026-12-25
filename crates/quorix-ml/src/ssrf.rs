//! SSRF protection for outbound remote ML/LLM connector requests.
//!
//! Enforces:
//! - Allowed URL schemes (`http` or `https` only).
//! - OpenSearch-compatible `trusted_connector_endpoints_regex` allowlist.
//! - Blocking of loopback, private, link-local, metadata, and unspecified IP ranges
//!   (`127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`,
//!   `0.0.0.0/8`, `::`, `::1`, `fc00::/7`, `fe80::/10`, and IPv4-mapped equivalents)
//!   by default.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use quorix_common::{QuorixError, QuorixResult};
use regex::Regex;

/// Parsed components of an outbound HTTP(S) URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedUrl {
    /// Lowercase scheme (`"http"` or `"https"`).
    pub scheme: String,
    /// Hostname or bare IP literal (without brackets for IPv6).
    pub host: String,
    /// Explicit or scheme-default port.
    pub port: u16,
    /// Path starting with `'/'` (defaults to `"/"`).
    pub path: String,
    /// Raw query string without leading `'?'`.
    pub query: String,
}

impl ParsedUrl {
    /// Returns the HTTP `Host` header value (omitting default ports `80`/`443`).
    #[must_use]
    pub fn host_header(&self) -> String {
        let formatted_host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        let is_default = (self.scheme == "http" && self.port == 80)
            || (self.scheme == "https" && self.port == 443);
        if is_default {
            formatted_host
        } else {
            format!("{formatted_host}:{}", self.port)
        }
    }

    /// Returns the request target (`path` plus optional `?query`).
    #[must_use]
    pub fn request_target(&self) -> String {
        if self.query.is_empty() {
            self.path.clone()
        } else {
            format!("{}?{}", self.path, self.query)
        }
    }
}

/// Redacts userinfo, query parameter values, and fragments from a URL before including it in
/// error messages so credential placeholders in query strings never leak.
#[must_use]
pub fn redact_url_for_error(raw: &str) -> String {
    let trimmed = raw.trim();
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return "[invalid-url]".to_owned();
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let after_authority = &rest[authority_end..];
    let safe_authority = match authority.rsplit_once('@') {
        Some((_, host_part)) => format!("[REDACTED]@{host_part}"),
        None => authority.to_owned(),
    };
    let without_frag = after_authority
        .split_once('#')
        .map_or(after_authority, |(before, _)| before);
    let (path, has_query) = match without_frag.split_once('?') {
        Some((p, _)) => (p, true),
        None => (without_frag, false),
    };
    if has_query {
        format!("{scheme}://{safe_authority}{path}?[REDACTED]")
    } else {
        format!("{scheme}://{safe_authority}{path}")
    }
}

fn has_dot_dot_segment(path: &str) -> bool {
    path.split('/').any(|seg| {
        seg == ".."
            || seg.eq_ignore_ascii_case("%2e%2e")
            || seg.eq_ignore_ascii_case(".%2e")
            || seg.eq_ignore_ascii_case("%2e.")
    })
}

fn is_non_canonical_ipv4_literal(host: &str) -> bool {
    let stripped = host.trim_end_matches('.');
    if stripped.is_empty() {
        return false;
    }
    let has_trailing_dot = stripped.len() != host.len();
    if has_trailing_dot && stripped.parse::<Ipv4Addr>().is_ok() {
        return true;
    }
    if stripped.parse::<Ipv4Addr>().is_ok() {
        return false;
    }
    let labels: Vec<&str> = stripped.split('.').collect();
    if labels.len() > 4 {
        return false;
    }
    labels.iter().all(|label| {
        if label.is_empty() {
            return false;
        }
        if let Some(hex) = label
            .strip_prefix("0x")
            .or_else(|| label.strip_prefix("0X"))
        {
            !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit())
        } else {
            label.bytes().all(|b| b.is_ascii_digit())
        }
    })
}

/// Parses an absolute `http://` or `https://` URL without external URL parser dependencies.
pub fn parse_http_url(raw: &str) -> QuorixResult<ParsedUrl> {
    if raw.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'\0')) {
        return Err(QuorixError::IllegalArgument {
            reason: "connector URL must not contain CR, LF, or NUL bytes".to_owned(),
        });
    }
    let trimmed = raw.trim();
    let safe_url = redact_url_for_error(trimmed);
    let (scheme, rest) = trimmed
        .split_once("://")
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("invalid connector URL [{safe_url}]: missing scheme"),
        })?;
    let scheme_lower = scheme.to_ascii_lowercase();
    let default_port = match scheme_lower.as_str() {
        "http" => 80u16,
        "https" => 443u16,
        other => {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "disallowed URL scheme [{other}] in connector URL; only http and https are permitted"
                ),
            });
        }
    };

    // Split authority from path/query/fragment.
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let after_authority = &rest[authority_end..];

    if authority.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("invalid connector URL [{safe_url}]: empty host"),
        });
    }
    if authority.contains('@') {
        return Err(QuorixError::Forbidden {
            reason: "userinfo (@) is forbidden in connector URLs".to_owned(),
        });
    }
    if authority
        .bytes()
        .any(|b| b.is_ascii_whitespace() || b == b'\\')
    {
        return Err(QuorixError::Forbidden {
            reason: "whitespace or backslash is forbidden in connector URL authority".to_owned(),
        });
    }

    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let (ipv6_host, port_part) =
            after_bracket
                .split_once(']')
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("invalid IPv6 host in connector URL [{safe_url}]"),
                })?;
        let port = if port_part.is_empty() {
            default_port
        } else if let Some(port_str) = port_part.strip_prefix(':') {
            port_str
                .parse::<u16>()
                .map_err(|_| QuorixError::IllegalArgument {
                    reason: format!("invalid port [{port_str}] in connector URL [{safe_url}]"),
                })?
        } else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid authority in connector URL [{safe_url}]"),
            });
        };
        (ipv6_host.to_owned(), port)
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        let port = port_str
            .parse::<u16>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("invalid port [{port_str}] in connector URL [{safe_url}]"),
            })?;
        (h.to_owned(), port)
    } else {
        (authority.to_owned(), default_port)
    };

    if host.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("invalid connector URL [{safe_url}]: empty host"),
        });
    }
    if host.contains('%') {
        return Err(QuorixError::Forbidden {
            reason: "percent-encoding and IPv6 zone IDs are forbidden in connector URL host"
                .to_owned(),
        });
    }

    // Strip any fragment.
    let without_fragment = after_authority
        .split_once('#')
        .map_or(after_authority, |(before, _)| before);
    let (raw_path, query) = without_fragment
        .split_once('?')
        .map_or((without_fragment, ""), |(p, q)| (p, q));
    if raw_path.contains('\\') || has_dot_dot_segment(raw_path) {
        return Err(QuorixError::Forbidden {
            reason:
                "backslash and parent-directory (..) path segments are forbidden in connector URLs"
                    .to_owned(),
        });
    }
    let path = if raw_path.is_empty() {
        "/".to_owned()
    } else if raw_path.starts_with('/') {
        raw_path.to_owned()
    } else {
        format!("/{raw_path}")
    };

    Ok(ParsedUrl {
        scheme: scheme_lower,
        host,
        port,
        path,
        query: query.to_owned(),
    })
}

fn compile_anchored_allowlist_regex(pattern: &str, setting_name: &str) -> QuorixResult<Regex> {
    // Validate the raw pattern first so syntax errors report the user's original expression.
    Regex::new(pattern).map_err(|err| QuorixError::IllegalArgument {
        reason: format!("invalid {setting_name} [{pattern}]: {err}"),
    })?;
    let anchored = format!("^(?:{pattern})$");
    Regex::new(&anchored).map_err(|err| QuorixError::IllegalArgument {
        reason: format!("invalid {setting_name} [{pattern}]: {err}"),
    })
}

/// Outbound SSRF enforcement policy mirroring OpenSearch's
/// `plugins.ml_commons.trusted_connector_endpoints_regex` and
/// `plugins.ml_commons.connector.private_ip_enabled`.
#[derive(Debug, Clone)]
pub struct SsrfPolicy {
    trusted_endpoint_regexes: Vec<Regex>,
    trusted_private_endpoint_regexes: Vec<Regex>,
    restricted_ip_patterns: Vec<Regex>,
    /// When `true`, an empty allowlist fails closed instead of permitting every public host.
    require_allowlist: bool,
    /// Mirrors `plugins.ml_commons.connector.private_ip_enabled` (default `false`).
    pub private_ip_enabled: bool,
    /// Explicit test-only opt-in allowing loopback/private IPs. Always `false` by default.
    pub allow_private_ip_for_tests: bool,
}

impl Default for SsrfPolicy {
    fn default() -> Self {
        Self {
            trusted_endpoint_regexes: default_trusted_endpoint_regexes(),
            trusted_private_endpoint_regexes: Vec::new(),
            restricted_ip_patterns: Vec::new(),
            require_allowlist: true,
            private_ip_enabled: false,
            allow_private_ip_for_tests: false,
        }
    }
}

impl SsrfPolicy {
    /// Constructs a policy from raw regex pattern strings.
    pub fn from_patterns<I, S>(patterns: I) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut compiled = Vec::new();
        for pat in patterns {
            compiled.push(compile_anchored_allowlist_regex(
                pat.as_ref(),
                "trusted_connector_endpoints_regex",
            )?);
        }
        Ok(Self {
            trusted_endpoint_regexes: compiled,
            trusted_private_endpoint_regexes: Vec::new(),
            restricted_ip_patterns: Vec::new(),
            require_allowlist: false,
            private_ip_enabled: false,
            allow_private_ip_for_tests: false,
        })
    }

    /// Requires at least one allowlist regex to match (fail closed when allowlists are empty).
    #[must_use]
    pub const fn with_require_allowlist(mut self, require: bool) -> Self {
        self.require_allowlist = require;
        self
    }

    /// Sets `plugins.ml_commons.connector.private_ip_enabled`.
    #[must_use]
    pub const fn with_private_ip_enabled(mut self, enabled: bool) -> Self {
        self.private_ip_enabled = enabled;
        self
    }

    /// Sets `plugins.ml_commons.trusted_connector_private_endpoints_regex`.
    pub fn with_trusted_private_patterns<I, S>(mut self, patterns: I) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut compiled = Vec::new();
        for pat in patterns {
            compiled.push(compile_anchored_allowlist_regex(
                pat.as_ref(),
                "trusted_connector_private_endpoints_regex",
            )?);
        }
        self.trusted_private_endpoint_regexes = compiled;
        Ok(self)
    }

    /// Sets `plugins.ml_commons.connector.restricted_ip_patterns`.
    pub fn with_restricted_ip_patterns<I, S>(mut self, patterns: I) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut compiled = Vec::new();
        for pat in patterns {
            let re = Regex::new(pat.as_ref()).map_err(|err| QuorixError::IllegalArgument {
                reason: format!(
                    "invalid connector.restricted_ip_patterns [{}]: {err}",
                    pat.as_ref()
                ),
            })?;
            compiled.push(re);
        }
        self.restricted_ip_patterns = compiled;
        Ok(self)
    }

    /// Creates a policy that permits all hosts matching `patterns` and enables private IPs
    /// explicitly for unit/integration tests against local mock servers.
    pub fn for_tests_with_patterns<I, S>(patterns: I) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut policy = Self::from_patterns(patterns)?;
        policy.allow_private_ip_for_tests = true;
        Ok(policy)
    }

    /// Returns a slice of the compiled trusted endpoint regex patterns.
    #[must_use]
    pub fn trusted_endpoint_regexes(&self) -> &[Regex] {
        &self.trusted_endpoint_regexes
    }

    /// Returns whether private/loopback IPs are allowed globally.
    #[must_use]
    pub const fn allows_private_ip(&self) -> bool {
        self.private_ip_enabled || self.allow_private_ip_for_tests
    }

    /// Validates an outbound URL against scheme rules, `trusted_connector_endpoints_regex`,
    /// `trusted_connector_private_endpoints_regex`, and private/loopback/link-local IP blocking.
    pub fn validate_url(&self, raw_url: &str) -> QuorixResult<ParsedUrl> {
        self.validate_url_for_request(raw_url).map(|(url, _)| url)
    }

    /// Validates an outbound URL and returns whether it matched
    /// `trusted_connector_private_endpoints_regex` (allowing private IPs for that URL only).
    pub fn validate_url_for_request(&self, raw_url: &str) -> QuorixResult<(ParsedUrl, bool)> {
        let parsed = parse_http_url(raw_url)?;
        let canonical_url = format!(
            "{}://{}{}",
            parsed.scheme,
            parsed.host_header(),
            parsed.request_target()
        );

        let private_matched = self
            .trusted_private_endpoint_regexes
            .iter()
            .any(|re| re.is_match(&canonical_url));

        let private_explicit_matched = self.trusted_private_endpoint_regexes.iter().any(|re| {
            re.is_match(&canonical_url)
                && !re.is_match("http://example.invalid/")
                && !re.is_match("https://example.invalid/")
        });

        let public_matched = !self.trusted_endpoint_regexes.is_empty()
            && self
                .trusted_endpoint_regexes
                .iter()
                .any(|re| re.is_match(&canonical_url));

        if (self.require_allowlist || !self.trusted_endpoint_regexes.is_empty())
            && !public_matched
            && !private_matched
        {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "connector endpoint [{}] is not matched by trusted_connector_endpoints_regex",
                    redact_url_for_error(raw_url)
                ),
            });
        }

        if is_non_canonical_ipv4_literal(&parsed.host) {
            return Err(QuorixError::Forbidden {
                reason: "non-canonical numeric IPv4 host literals are forbidden in connector URLs"
                    .to_owned(),
            });
        }
        if let Ok(ip) = parsed.host.parse::<IpAddr>() {
            self.validate_ip_for_request_explicit(ip, private_matched, private_explicit_matched)?;
        } else if !self.allows_private_ip()
            && !private_matched
            && parsed
                .host
                .trim_end_matches('.')
                .eq_ignore_ascii_case("localhost")
        {
            return Err(QuorixError::Forbidden {
                reason: "connector endpoint host [localhost] is blocked by SSRF policy".to_owned(),
            });
        }

        Ok((parsed, private_matched))
    }

    /// Returns whether a validated URL matched a non-wildcard private-endpoint allowlist entry.
    #[must_use]
    pub fn matches_explicit_private_pattern(&self, parsed: &ParsedUrl) -> bool {
        let canonical_url = format!(
            "{}://{}{}",
            parsed.scheme,
            parsed.host_header(),
            parsed.request_target()
        );
        self.trusted_private_endpoint_regexes.iter().any(|re| {
            re.is_match(&canonical_url)
                && !re.is_match("http://example.invalid/")
                && !re.is_match("https://example.invalid/")
        })
    }

    /// Checks a resolved IP address against the private/loopback/link-local blocklist and
    /// `connector.restricted_ip_patterns`.
    pub fn validate_ip(&self, ip: IpAddr) -> QuorixResult<()> {
        self.validate_ip_for_request_explicit(ip, false, false)
    }

    /// Checks a resolved IP address, permitting private ranges only when
    /// `private_ip_enabled`, `allow_private_ip_for_tests`, or `private_pattern_matched` is true.
    /// Cloud metadata / link-local addresses stay blocked even with `private_ip_enabled: true`
    /// unless explicitly matched by a non-wildcard `trusted_connector_private_endpoints_regex`.
    /// `connector.restricted_ip_patterns` is always enforced.
    pub fn validate_ip_for_request(
        &self,
        ip: IpAddr,
        private_pattern_matched: bool,
    ) -> QuorixResult<()> {
        self.validate_ip_for_request_explicit(ip, private_pattern_matched, private_pattern_matched)
    }

    /// Checks a resolved IP address distinguishing explicit non-wildcard private-endpoint matches.
    pub fn validate_ip_for_request_explicit(
        &self,
        ip: IpAddr,
        private_pattern_matched: bool,
        private_explicit_matched: bool,
    ) -> QuorixResult<()> {
        if !self.restricted_ip_patterns.is_empty() {
            let ip_text = ip.to_string();
            if self
                .restricted_ip_patterns
                .iter()
                .any(|re| re.is_match(&ip_text))
            {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "connector endpoint IP [{ip}] is blocked by connector.restricted_ip_patterns"
                    ),
                });
            }
        }
        if is_cloud_metadata_ip(ip) && !private_explicit_matched {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "connector endpoint IP [{ip}] is a link-local/cloud metadata address and is blocked unless explicitly allowed in trusted_connector_private_endpoints_regex"
                ),
            });
        }
        if self.allows_private_ip() || private_pattern_matched {
            return Ok(());
        }
        if is_blocked_ip(ip) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "connector endpoint IP [{ip}] is blocked by SSRF policy (private/loopback/link-local/metadata range)"
                ),
            });
        }
        Ok(())
    }
}

/// Returns `true` if `ip` is a cloud instance metadata or link-local address that must remain
/// blocked even when `private_ip_enabled` is `true`, unless explicitly allowlisted by name.
#[must_use]
pub fn is_cloud_metadata_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_cloud_metadata_ipv4(v4),
        IpAddr::V6(v6) => {
            if let Some(embedded) = v6.to_ipv4() {
                return is_cloud_metadata_ipv4(embedded);
            }
            let segments = v6.segments();
            // IPv4-translated ::ffff:0:a.b.c.d
            if segments[0] == 0
                && segments[1] == 0
                && segments[2] == 0
                && segments[3] == 0
                && segments[4] == 0xffff
                && segments[5] == 0
            {
                let octets = v6.octets();
                return is_cloud_metadata_ipv4(Ipv4Addr::new(
                    octets[12], octets[13], octets[14], octets[15],
                ));
            }
            // NAT64 well-known prefix 64:ff9b::/96
            if segments[0] == 0x0064
                && segments[1] == 0xff9b
                && segments[2] == 0
                && segments[3] == 0
                && segments[4] == 0
                && segments[5] == 0
            {
                let octets = v6.octets();
                return is_cloud_metadata_ipv4(Ipv4Addr::new(
                    octets[12], octets[13], octets[14], octets[15],
                ));
            }
            // AWS IPv6 IMDS fd00:ec2::254 and IPv6 link-local fe80::/10.
            (segments[0] == 0xfd00
                && segments[1] == 0x0ec2
                && segments[2] == 0
                && segments[3] == 0
                && segments[4] == 0
                && segments[5] == 0
                && segments[6] == 0
                && segments[7] == 0x0254)
                || (segments[0] & 0xffc0) == 0xfe80
        }
    }
}

const fn is_cloud_metadata_ipv4(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    // 169.254.0.0/16 (link-local & AWS/GCP/Azure/Oracle/DO metadata)
    (octets[0] == 169 && octets[1] == 254)
        // 168.63.129.16 (Azure WireServer / IMDS helper virtual IP)
        || (octets[0] == 168 && octets[1] == 63 && octets[2] == 129 && octets[3] == 16)
        // 100.100.100.200 (Alibaba Cloud instance metadata)
        || (octets[0] == 100 && octets[1] == 100 && octets[2] == 100 && octets[3] == 200)
}

/// Returns `true` if `ip` falls inside a blocked private, loopback, link-local, metadata, or
/// unspecified range.
#[must_use]
pub fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_ipv4(v4),
        IpAddr::V6(v6) => is_blocked_ipv6(v6),
    }
}

fn is_blocked_ipv4(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    // 0.0.0.0/8 (unspecified / "this host on this network")
    octets[0] == 0
        // 10.0.0.0/8 (RFC 1918 private)
        || octets[0] == 10
        // 100.64.0.0/10 (RFC 6598 CGNAT shared address space)
        || (octets[0] == 100 && (64..=127).contains(&octets[1]))
        // 127.0.0.0/8 (loopback)
        || octets[0] == 127
        // 169.254.0.0/16 (link-local & cloud instance metadata 169.254.169.254)
        || (octets[0] == 169 && octets[1] == 254)
        // 172.16.0.0/12 (RFC 1918 private)
        || (octets[0] == 172 && (16..=31).contains(&octets[1]))
        // 192.168.0.0/16 (RFC 1918 private)
        || (octets[0] == 192 && octets[1] == 168)
        // 224.0.0.0/4 (multicast) and 240.0.0.0/4 (reserved / broadcast 255.255.255.255)
        || octets[0] >= 224
}

fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
    // Covers both IPv4-mapped (::ffff:a.b.c.d) and deprecated IPv4-compatible (::a.b.c.d).
    if let Some(embedded_v4) = ip.to_ipv4() {
        return is_blocked_ipv4(embedded_v4);
    }
    let segments = ip.segments();
    // IPv4-translated addresses ::ffff:0:a.b.c.d (RFC 2765)
    if segments[0] == 0
        && segments[1] == 0
        && segments[2] == 0
        && segments[3] == 0
        && segments[4] == 0xffff
        && segments[5] == 0
    {
        let octets = ip.octets();
        return is_blocked_ipv4(Ipv4Addr::new(
            octets[12], octets[13], octets[14], octets[15],
        ));
    }
    // :: (unspecified) or ::1 (loopback)
    ip.is_unspecified()
        || ip.is_loopback()
        // fc00::/7 (unique local address)
        || (segments[0] & 0xfe00) == 0xfc00
        // fe80::/10 (link-local)
        || (segments[0] & 0xffc0) == 0xfe80
        // ff00::/8 (multicast)
        || (segments[0] & 0xff00) == 0xff00
        // 64:ff9b::/96 (RFC 6052 NAT64 well-known prefix)
        || (segments[0] == 0x0064
            && segments[1] == 0xff9b
            && segments[2] == 0
            && segments[3] == 0
            && segments[4] == 0
            && segments[5] == 0)
        // 64:ff9b:1::/48 (RFC 8215 local-use NAT64)
        || (segments[0] == 0x0064 && segments[1] == 0xff9b && segments[2] == 1)
        // 2001:0000::/32 (RFC 4380 Teredo)
        || (segments[0] == 0x2001 && segments[1] == 0x0000)
        // 2002::/16 (RFC 3056 6to4)
        || segments[0] == 0x2002
}

/// Default trusted endpoint regex allowlist matching OpenSearch 3.10.1
/// `plugins.ml_commons.trusted_connector_endpoints_regex`.
#[must_use]
pub fn default_trusted_endpoint_regexes() -> Vec<Regex> {
    [
        r"^https://runtime\.sagemaker\.[a-z]{2,4}-[a-z]+(-[a-z]+)?-[0-9]+\.amazonaws\.com/.*$",
        r"^https://api\.sagemaker\.[a-z]{2,4}-[a-z]+(-[a-z]+)?-[0-9]+\.amazonaws\.com/.*$",
        r"^https://api\.openai\.com/.*$",
        r"^https://api\.cohere\.ai/.*$",
        r"^https://api\.deepseek\.com/.*$",
        r"^https://generativelanguage\.googleapis\.com/.*$",
        r"^https://([a-z0-9][a-z0-9-]*-)?aiplatform\.googleapis\.com/.*$",
        r"^https://bedrock-runtime\.[a-z]{2,4}-[a-z]+(-[a-z]+)?-[0-9]+\.amazonaws\.com/.*$",
        r"^https://bedrock-agent-runtime\.[a-z]{2,4}-[a-z]+(-[a-z]+)?-[0-9]+\.amazonaws\.com/.*$",
        r"^https://bedrock\.[a-z]{2,4}-[a-z]+(-[a-z]+)?-[0-9]+\.amazonaws\.com/.*$",
        r"^https://textract\.[a-z]{2,4}-[a-z]+(-[a-z]+)?-[0-9]+\.amazonaws\.com$",
        r"^https://comprehend\.[a-z]{2,4}-[a-z]+(-[a-z]+)?-[0-9]+\.amazonaws\.com$",
        r"^https://rekognition(-fips)?\.[a-z]{2,4}-[a-z]+(-[a-z]+)?-[0-9]+\.amazonaws\.com$",
    ]
    .into_iter()
    .filter_map(|p| Regex::new(p).ok())
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_cgnat_nat64_and_6to4_ranges() {
        for ip_str in [
            "100.64.0.1",
            "100.127.255.254",
            "64:ff9b::169.254.169.254",
            "64:ff9b::127.0.0.1",
            "2002:7f00:1::1",
            "2002:a9fe:a9fe::1",
        ] {
            let ip: IpAddr = ip_str.parse().expect("valid ip");
            assert!(is_blocked_ip(ip), "IP {ip_str} must be blocked");
        }
        let public_v4: IpAddr = "100.128.0.1".parse().expect("valid ip");
        assert!(!is_blocked_ip(public_v4));
    }

    #[test]
    fn rejects_allowlist_host_confusion_and_crlf() {
        let policy = SsrfPolicy::default();
        for bad in [
            "https://runtime.sagemaker.evil.com/?x=.amazonaws.com/foo",
            "https://runtime.sagemaker.us-east-1.evil.com/.amazonaws.com/foo",
            "https://bedrock-runtime.evil.example/a.amazonaws.com/b",
            "https://api.openai.com@evil.com/v1/embeddings",
            "https://api.openai.com/v1/\r\nX-Injected: 1",
            "https://api.openai.com/v1/\0bad",
        ] {
            assert!(policy.validate_url(bad).is_err(), "URL {bad:?} must fail");
        }

        assert!(
            policy
                .validate_url(
                    "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/m/invocations"
                )
                .is_ok()
        );
        assert!(
            policy
                .validate_url("https://bedrock-runtime.eu-central-1.amazonaws.com/model/x/invoke")
                .is_ok()
        );
    }

    #[test]
    fn blocks_extended_ipv6_and_non_canonical_ipv4_forms() {
        for ip_str in [
            "::127.0.0.1",
            "::169.254.169.254",
            "::10.0.0.1",
            "::ffff:0:127.0.0.1",
            "::ffff:0:169.254.169.254",
            "64:ff9b:1::1",
            "2001::1",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
            "ff02::1",
        ] {
            let ip: IpAddr = ip_str.parse().expect("valid ip");
            assert!(is_blocked_ip(ip), "IP {ip_str} must be blocked");
        }

        let open_policy = SsrfPolicy::from_patterns([r"https?://.*"]).expect("policy");
        for bad in [
            "http://2130706433/",
            "http://0x7f000001/",
            "http://0177.0.0.1/",
            "http://127.1/",
            "http://127.0.0.1./",
            "http://[fe80::1%25lo0]/",
            "https://api.example.com/v1/../admin",
            "https://api.example.com/v1/%2e%2e/admin",
            "https://api.example.com/v1\\admin",
        ] {
            assert!(
                open_policy.validate_url(bad).is_err(),
                "URL {bad:?} must fail"
            );
        }
    }

    #[test]
    fn anchors_allowlist_regexes_enforces_empty_and_redacts_url_errors() {
        let policy = SsrfPolicy::from_patterns([r"https://api\.example\.com/.*"])
            .expect("policy")
            .with_trusted_private_patterns([r"http://10\.0\.0\.5:8000/.*"])
            .expect("private policy");
        assert!(
            policy
                .validate_url("https://api.example.com/v1/embed")
                .is_ok()
        );
        assert!(
            policy
                .validate_url("https://evil.com/?u=https://api.example.com/v1/embed")
                .is_err()
        );
        assert!(
            policy
                .validate_url("http://169.254.169.254/?u=http://10.0.0.5:8000/v1")
                .is_err()
        );

        let empty_required = SsrfPolicy::from_patterns(std::iter::empty::<&str>())
            .expect("empty")
            .with_require_allowlist(true);
        assert!(
            empty_required
                .validate_url("https://api.example.com/v1")
                .is_err()
        );

        let err = policy
            .validate_url("https://evil.example/v1?key=super-secret-value")
            .expect_err("must reject untrusted host")
            .to_string();
        assert!(
            !err.contains("super-secret-value"),
            "error leaked query secret: {err}"
        );
        assert!(err.contains("?[REDACTED]"), "unexpected error: {err}");
    }

    #[test]
    fn cloud_metadata_stays_blocked_even_with_private_ip_enabled() {
        let policy = SsrfPolicy::from_patterns([r"https?://.*"])
            .expect("policy")
            .with_private_ip_enabled(true);
        assert!(policy.validate_url("http://127.0.0.1:8080/v1").is_ok());
        assert!(policy.validate_url("http://10.0.0.5:8080/v1").is_ok());

        for meta in [
            "http://169.254.169.254/latest/meta-data/",
            "http://168.63.129.16/metadata/instance",
            "http://100.100.100.200/latest/meta-data/",
            "http://[fd00:ec2::254]/latest/meta-data/",
            "http://[fe80::1]/",
            "http://[::ffff:169.254.169.254]/latest/meta-data/",
        ] {
            assert!(
                policy.validate_url(meta).is_err(),
                "metadata endpoint {meta} must stay blocked"
            );
        }

        // Wildcard private pattern must not unlock metadata.
        let wildcard_private = SsrfPolicy::from_patterns(std::iter::empty::<&str>())
            .expect("empty")
            .with_require_allowlist(true)
            .with_trusted_private_patterns([r"http://.*"])
            .expect("wildcard")
            .with_private_ip_enabled(true);
        assert!(
            wildcard_private
                .validate_url("http://169.254.169.254/latest/meta-data/")
                .is_err()
        );

        // Explicit named private pattern allows it.
        let explicit_private = SsrfPolicy::from_patterns([r"https?://.*"])
            .expect("policy")
            .with_private_ip_enabled(true)
            .with_trusted_private_patterns([r"http://169\.254\.169\.254/.*"])
            .expect("explicit");
        assert!(
            explicit_private
                .validate_url("http://169.254.169.254/latest/meta-data/")
                .is_ok()
        );
    }
}
