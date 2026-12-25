//! On-behalf-of tokens: HS512-signed JWTs that carry a user's mapped roles.
//!
//! Settings live in `config.dynamic.on_behalf_of` (`enabled`, `signing_key`, `encryption_key`,
//! both keys Base64). When an `encryption_key` is set the roles are sealed with AES-256-GCM under
//! a key derived with HKDF-SHA256; otherwise they travel in the clear `roles` claim.

use ring::aead::{AES_256_GCM, Aad, LessSafeKey, NONCE_LEN, Nonce, UnboundKey};
use ring::hkdf::{HKDF_SHA256, Salt};
use ring::hmac;
use ring::rand::{SecureRandom, SystemRandom};
use serde_json::{Map, Value, json};
use zeroize::Zeroizing;

use crate::auth_domains::{base64_decode, base64_encode, base64url_decode, base64url_encode};

/// Lifetime when the request names none.
pub const DEFAULT_DURATION_SECS: u64 = 300;
/// Longest lifetime of a token.
pub const MAX_DURATION_SECS: u64 = 600;
/// Audience when the request names no service.
pub const DEFAULT_SERVICE: &str = "self-issued";
/// Principal attribute that marks a request authenticated by a token.
pub const AUTHENTICATED_BY_ATTRIBUTE: &str = "authenticated_by";
/// Value of [`AUTHENTICATED_BY_ATTRIBUTE`] for on-behalf-of tokens.
pub const AUTHENTICATED_BY_TOKEN: &str = "onbehalfof_jwt";

/// Longest token that is parsed at all.
pub const MAX_TOKEN_BYTES: usize = 16 * 1024;

/// Shortest accepted signing key.
const MIN_SIGNING_KEY_BYTES: usize = 64;
const INTERNAL_USER_CLAIM: &str = "internal_user";
const HKDF_INFO: &[u8] = b"opensearch-obo-jwt-encryption";

/// Why a token cannot be issued or checked with the configured keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyError {
    /// No `signing_key` is configured.
    MissingSigningKey,
    /// The `signing_key` is not Base64 or shorter than 512 bits.
    InvalidSigningKey,
    /// The `encryption_key` is not Base64.
    InvalidEncryptionKey,
}

/// Keys of the `on_behalf_of` section.
pub struct OnBehalfOfKeys {
    signing: hmac::Key,
    encryption: Option<LessSafeKey>,
}

impl std::fmt::Debug for OnBehalfOfKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OnBehalfOfKeys([REDACTED])")
    }
}

fn flag(section: &Value, name: &str) -> Option<bool> {
    match section.get(name)? {
        Value::Bool(value) => Some(*value),
        Value::String(text) if text.eq_ignore_ascii_case("true") => Some(true),
        Value::String(text) if text.eq_ignore_ascii_case("false") => Some(false),
        _ => None,
    }
}

/// Tokens may be issued only when the section says `enabled: true`.
#[must_use]
pub fn issuing_enabled(section: &Value) -> bool {
    flag(section, "enabled") == Some(true)
}

/// Tokens are accepted when a `signing_key` is set and `enabled` is not `false`.
#[must_use]
pub fn verification_enabled(section: &Value) -> bool {
    section.get("signing_key").is_some_and(|key| !key.is_null())
        && flag(section, "enabled") != Some(false)
}

impl OnBehalfOfKeys {
    /// Reads and checks the keys of the `on_behalf_of` section.
    pub fn from_section(section: &Value) -> Result<Self, KeyError> {
        let signing = section
            .get("signing_key")
            .and_then(Value::as_str)
            .ok_or(KeyError::MissingSigningKey)?;
        let signing =
            Zeroizing::new(base64_decode(signing).map_err(|_| KeyError::InvalidSigningKey)?);
        if signing.len() < MIN_SIGNING_KEY_BYTES {
            return Err(KeyError::InvalidSigningKey);
        }
        let encryption = match section.get("encryption_key").filter(|key| !key.is_null()) {
            None => None,
            Some(Value::String(text)) => {
                let secret = Zeroizing::new(
                    base64_decode(text).map_err(|_| KeyError::InvalidEncryptionKey)?,
                );
                Some(derive_sealing_key(&secret)?)
            }
            Some(_) => return Err(KeyError::InvalidEncryptionKey),
        };
        Ok(Self {
            signing: hmac::Key::new(hmac::HMAC_SHA512, &signing),
            encryption,
        })
    }
}

fn derive_sealing_key(secret: &[u8]) -> Result<LessSafeKey, KeyError> {
    struct Len32;
    impl ring::hkdf::KeyType for Len32 {
        fn len(&self) -> usize {
            32
        }
    }
    let mut derived = Zeroizing::new([0u8; 32]);
    Salt::new(HKDF_SHA256, &[])
        .extract(secret)
        .expand(&[HKDF_INFO], Len32)
        .and_then(|okm| okm.fill(derived.as_mut_slice()))
        .map_err(|_| KeyError::InvalidEncryptionKey)?;
    let unbound = UnboundKey::new(&AES_256_GCM, derived.as_slice())
        .map_err(|_| KeyError::InvalidEncryptionKey)?;
    Ok(LessSafeKey::new(unbound))
}

/// What a token is issued for.
#[derive(Debug, Clone, Copy)]
pub struct TokenRequest<'a> {
    /// Cluster name (`iss`).
    pub issuer: &'a str,
    /// User name (`sub`).
    pub subject: &'a str,
    /// Target service (`aud`).
    pub audience: &'a str,
    /// Mapped roles of the user.
    pub roles: &'a [String],
    /// Whether `subject` is an internal user; the check at use time then needs that user to exist.
    pub internal_user: bool,
    /// Lifetime in seconds, already limited to [`MAX_DURATION_SECS`].
    pub duration_secs: u64,
    /// Issue time in seconds since the epoch.
    pub now_secs: u64,
}

/// A fresh random nonce for [`issue`].
pub fn random_nonce() -> Option<[u8; NONCE_LEN]> {
    let mut nonce = [0u8; NONCE_LEN];
    SystemRandom::new().fill(&mut nonce).ok()?;
    Some(nonce)
}

/// Builds and signs a token. `nonce` must be unique per call; see [`random_nonce`].
#[must_use]
pub fn issue(
    keys: &OnBehalfOfKeys,
    request: &TokenRequest<'_>,
    nonce: [u8; NONCE_LEN],
) -> Option<String> {
    let joined = request.roles.join(",");
    let mut claims = Map::new();
    claims.insert("iss".into(), json!(request.issuer));
    claims.insert("iat".into(), json!(request.now_secs));
    claims.insert("sub".into(), json!(request.subject));
    claims.insert("aud".into(), json!(request.audience));
    claims.insert("nbf".into(), json!(request.now_secs));
    claims.insert(
        "exp".into(),
        json!(request.now_secs.checked_add(request.duration_secs)?),
    );
    if request.internal_user {
        claims.insert(INTERNAL_USER_CLAIM.into(), json!(true));
    }
    match &keys.encryption {
        Some(key) => {
            let mut sealed = joined.into_bytes();
            key.seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                Aad::empty(),
                &mut sealed,
            )
            .ok()?;
            let mut out = nonce.to_vec();
            out.extend_from_slice(&sealed);
            claims.insert("encrypted_roles".into(), json!(base64_encode(&out)));
        }
        None => {
            claims.insert("roles".into(), json!(joined));
        }
    }
    let header = base64url_encode(br#"{"alg":"HS512"}"#);
    let payload = base64url_encode(Value::Object(claims).to_string().as_bytes());
    let signing_input = format!("{header}.{payload}");
    let signature = hmac::sign(&keys.signing, signing_input.as_bytes());
    Some(format!(
        "{signing_input}.{}",
        base64url_encode(signature.as_ref())
    ))
}

/// A token that passed every check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedToken {
    /// User name (`sub`).
    pub subject: String,
    /// Roles carried by the token.
    pub roles: Vec<String>,
    /// The subject was an internal user when the token was issued.
    pub internal_user: bool,
    /// Expiration timestamp (seconds since the epoch).
    pub exp: u64,
}

/// Checks signature, validity window, issuer, subject, audience and roles of `token`.
#[must_use]
pub fn verify(
    keys: &OnBehalfOfKeys,
    token: &str,
    issuer: &str,
    now_secs: u64,
) -> Option<VerifiedToken> {
    if token.len() > MAX_TOKEN_BYTES {
        return None;
    }
    let mut parts = token.split('.');
    let (header, payload, signature) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let header: Value = serde_json::from_slice(&base64url_decode(header).ok()?).ok()?;
    if header.get("alg").and_then(Value::as_str) != Some("HS512") {
        return None;
    }
    let signing_input = &token[..header_len(token)?];
    hmac::verify(
        &keys.signing,
        signing_input.as_bytes(),
        &base64url_decode(signature).ok()?,
    )
    .ok()?;
    let claims: Value = serde_json::from_slice(&base64url_decode(payload).ok()?).ok()?;
    let seconds = |name: &str| claims.get(name).and_then(Value::as_u64);
    let exp = seconds("exp")?;
    if now_secs >= exp || seconds("nbf").is_some_and(|nbf| now_secs < nbf) {
        return None;
    }
    if claims.get("iss").and_then(Value::as_str) != Some(issuer) {
        return None;
    }
    let subject = claims.get("sub").and_then(Value::as_str)?;
    let has_audience = match claims.get("aud")? {
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => items
            .iter()
            .any(|item| item.as_str().is_some_and(|s| !s.is_empty())),
        _ => false,
    };
    if subject.is_empty() || !has_audience {
        return None;
    }
    let joined = if let Some(sealed) = claims.get("encrypted_roles") {
        open_roles(keys.encryption.as_ref()?, sealed.as_str()?)?
    } else {
        claims.get("roles")?.as_str()?.to_owned()
    };
    let roles = joined
        .split(',')
        .map(str::trim)
        .filter(|role| !role.is_empty())
        .map(str::to_owned)
        .collect();
    Some(VerifiedToken {
        subject: subject.to_owned(),
        roles,
        internal_user: claims.get(INTERNAL_USER_CLAIM) == Some(&Value::Bool(true)),
        exp,
    })
}

fn header_len(token: &str) -> Option<usize> {
    token.rfind('.')
}

fn open_roles(key: &LessSafeKey, sealed: &str) -> Option<String> {
    let bytes = base64_decode(sealed).ok()?;
    if bytes.len() < NONCE_LEN {
        return None;
    }
    let (nonce, rest) = bytes.split_at(NONCE_LEN);
    let mut buffer = rest.to_vec();
    let plain = key
        .open_in_place(
            Nonce::try_assume_unique_for_key(nonce).ok()?,
            Aad::empty(),
            &mut buffer,
        )
        .ok()?;
    String::from_utf8(plain.to_vec()).ok()
}
