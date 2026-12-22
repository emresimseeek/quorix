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

/// Parses an absolute `http://` or `https://` URL without external URL parser dependencies.
pub fn parse_http_url(raw: &str) -> QuorixResult<ParsedUrl> {
    if raw.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'\0')) {
        return Err(QuorixError::IllegalArgument {
            reason: "connector URL must not contain CR, LF, or NUL bytes".to_owned(),
        });
    }
    let trimmed = raw.trim();
    let (scheme, rest) = trimmed
        .split_once("://")
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("invalid connector URL [{trimmed}]: missing scheme"),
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
            reason: format!("invalid connector URL [{trimmed}]: empty host"),
        });
    }
    if authority.contains('@') {
        return Err(QuorixError::Forbidden {
            reason: "userinfo (@) is forbidden in connector URLs".to_owned(),
        });
    }

    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let (ipv6_host, port_part) =
            after_bracket
                .split_once(']')
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("invalid IPv6 host in connector URL [{trimmed}]"),
                })?;
        let port = if port_part.is_empty() {
            default_port
        } else if let Some(port_str) = port_part.strip_prefix(':') {
            port_str
                .parse::<u16>()
                .map_err(|_| QuorixError::IllegalArgument {
                    reason: format!("invalid port [{port_str}] in connector URL [{trimmed}]"),
                })?
        } else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid authority [{authority}] in connector URL [{trimmed}]"),
            });
        };
        (ipv6_host.to_owned(), port)
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        let port = port_str
            .parse::<u16>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("invalid port [{port_str}] in connector URL [{trimmed}]"),
            })?;
        (h.to_owned(), port)
    } else {
        (authority.to_owned(), default_port)
    };

    if host.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("invalid connector URL [{trimmed}]: empty host"),
        });
    }

    // Strip any fragment.
    let without_fragment = after_authority
        .split_once('#')
        .map_or(after_authority, |(before, _)| before);
    let (raw_path, query) = without_fragment
        .split_once('?')
        .map_or((without_fragment, ""), |(p, q)| (p, q));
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

/// Outbound SSRF enforcement policy mirroring OpenSearch's
/// `plugins.ml_commons.trusted_connector_endpoints_regex`.
#[derive(Debug, Clone)]
pub struct SsrfPolicy {
    trusted_endpoint_regexes: Vec<Regex>,
    /// Explicit test-only opt-in allowing loopback/private IPs. Always `false` by default.
    pub allow_private_ip_for_tests: bool,
}

impl Default for SsrfPolicy {
    fn default() -> Self {
        Self {
            trusted_endpoint_regexes: default_trusted_endpoint_regexes(),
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
            let re = Regex::new(pat.as_ref()).map_err(|err| QuorixError::IllegalArgument {
                reason: format!(
                    "invalid trusted_connector_endpoints_regex [{}]: {err}",
                    pat.as_ref()
                ),
            })?;
            compiled.push(re);
        }
        Ok(Self {
            trusted_endpoint_regexes: compiled,
            allow_private_ip_for_tests: false,
        })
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

    /// Validates an outbound URL against scheme rules, `trusted_connector_endpoints_regex`,
    /// and private/loopback/link-local IP literal blocking.
    pub fn validate_url(&self, raw_url: &str) -> QuorixResult<ParsedUrl> {
        let parsed = parse_http_url(raw_url)?;
        let canonical_url = format!(
            "{}://{}{}",
            parsed.scheme,
            parsed.host_header(),
            parsed.request_target()
        );

        if !self.trusted_endpoint_regexes.is_empty()
            && !self
                .trusted_endpoint_regexes
                .iter()
                .any(|re| re.is_match(&canonical_url))
        {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "connector endpoint [{raw_url}] is not matched by trusted_connector_endpoints_regex"
                ),
            });
        }

        if let Ok(ip) = parsed.host.parse::<IpAddr>() {
            self.validate_ip(ip)?;
        } else if !self.allow_private_ip_for_tests && parsed.host.eq_ignore_ascii_case("localhost")
        {
            return Err(QuorixError::Forbidden {
                reason: "connector endpoint host [localhost] is blocked by SSRF policy".to_owned(),
            });
        }

        Ok(parsed)
    }

    /// Checks a resolved IP address against the private/loopback/link-local blocklist.
    pub fn validate_ip(&self, ip: IpAddr) -> QuorixResult<()> {
        if self.allow_private_ip_for_tests {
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
}

fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(mapped_v4) = ip.to_ipv4_mapped() {
        return is_blocked_ipv4(mapped_v4);
    }
    let segments = ip.segments();
    // :: (unspecified) or ::1 (loopback)
    ip.is_unspecified()
        || ip.is_loopback()
        // fc00::/7 (unique local address)
        || (segments[0] & 0xfe00) == 0xfc00
        // fe80::/10 (link-local)
        || (segments[0] & 0xffc0) == 0xfe80
        // 64:ff9b::/96 (RFC 6052 NAT64 well-known prefix)
        || (segments[0] == 0x0064
            && segments[1] == 0xff9b
            && segments[2] == 0
            && segments[3] == 0
            && segments[4] == 0
            && segments[5] == 0)
        // 2002::/16 (RFC 3056 6to4)
        || segments[0] == 0x2002
}

/// Default trusted endpoint regex allowlist; other hosts need an explicit setting.
#[must_use]
pub fn default_trusted_endpoint_regexes() -> Vec<Regex> {
    [
        r"^https://runtime\.sagemaker\.[a-z0-9-]+\.amazonaws\.com/.*$",
        r"^https://bedrock-runtime\.[a-z0-9-]+\.amazonaws\.com/.*$",
        r"^https://api\.openai\.com/.*$",
        r"^https://api\.cohere\.ai/.*$",
        r"^https://api\.cohere\.com/.*$",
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
}
