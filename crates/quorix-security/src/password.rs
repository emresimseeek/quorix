//! OpenSearch-compatible password hashing and constant-time verification.
//!
//! Supported formats:
//! - **BCrypt:** `$2a$`, `$2y$`, `$2b$` (normalizes `$2y$` -> `$2b$` for Java/OpenSearch parity).
//! - **PBKDF2-HMAC-SHA256:** `$pbkdf2-sha256$i=<iter>$<salt_b64>$<hash_b64>` (FIPS `ring::pbkdf2`).
//! - **PBKDF2-HMAC-SHA512:** `$pbkdf2-sha512$i=<iter>$<salt_b64>$<hash_b64>` (FIPS `ring::pbkdf2`).
//! - **Argon2id:** PHC string `$argon2id$v=19$m=<mem>,t=<time>,p=<par>$<salt>$<hash>`.
//!
//! All hash comparisons we control use `ring::constant_time::verify_slices_are_equal`, and all
//! derived key buffers are wrapped in `zeroize::Zeroizing` so sensitive material is cleared on drop.

use std::fmt;
use std::num::NonZeroU32;
use std::sync::OnceLock;

use argon2::{Algorithm, Argon2, Params, Version};
use ring::digest;
use ring::pbkdf2;
use ring::rand::{SecureRandom, SystemRandom};
use zeroize::Zeroizing;

#[allow(deprecated)]
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    ring::constant_time::verify_slices_are_equal(a, b).is_ok()
}

/// Default BCrypt cost factor used by [`hash_password`].
pub const DEFAULT_BCRYPT_COST: u32 = 10;

/// Minimum accepted BCrypt cost factor during verification.
pub const MIN_BCRYPT_COST: u32 = 4;

/// Maximum accepted BCrypt cost factor during verification to prevent CPU DoS.
pub const MAX_BCRYPT_COST: u32 = 14;

/// Default PBKDF2 iteration count used by [`hash_password`].
pub const DEFAULT_PBKDF2_ITERATIONS: u32 = 100_000;

/// Upper bound on accepted PBKDF2 iterations to prevent CPU DoS via malformed hashes.
pub const MAX_PBKDF2_ITERATIONS: u32 = 10_000_000;

/// Default Argon2id memory cost in KiB (19 MiB, OWASP baseline).
pub const DEFAULT_ARGON2_MEM_KIB: u32 = 19_456;

/// Maximum accepted Argon2id memory cost in KiB (256 MiB) to prevent memory exhaustion DoS.
pub const MAX_ARGON2_MEM_KIB: u32 = 262_144;

/// Default Argon2id time cost (iterations).
pub const DEFAULT_ARGON2_TIME: u32 = 2;

/// Maximum accepted Argon2id time cost (iterations) to prevent CPU DoS.
pub const MAX_ARGON2_TIME: u32 = 16;

/// Default Argon2id parallelism (lanes).
pub const DEFAULT_ARGON2_PARALLELISM: u32 = 1;

/// Maximum accepted Argon2id parallelism (lanes) to prevent resource exhaustion DoS.
pub const MAX_ARGON2_PARALLELISM: u32 = 16;

/// Random salt length in bytes for PBKDF2 and Argon2id hashes.
const SALT_LEN_BYTES: usize = 16;

/// Supported password hashing algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PasswordAlgorithm {
    /// BCrypt (`$2b$` output; verifies `$2a$`, `$2y$`, `$2b$`).
    Bcrypt,
    /// PBKDF2-HMAC-SHA256 (`ring::pbkdf2`, 32-byte derived key).
    Pbkdf2Sha256,
    /// PBKDF2-HMAC-SHA512 (`ring::pbkdf2`, 64-byte derived key).
    Pbkdf2Sha512,
    /// Argon2id (PHC v=19 string format).
    Argon2id,
}

/// Errors produced during password hashing or verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PasswordError {
    /// The stored hash string has an unsupported prefix or malformed structure.
    InvalidHashFormat(String),
    /// Random salt generation failed.
    RngFailure,
    /// BCrypt hashing or verification failed.
    BcryptError(String),
    /// Argon2id parameter or execution error.
    Argon2Error(String),
    /// PBKDF2 parameter validation error.
    InvalidParameters(String),
}

impl fmt::Display for PasswordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHashFormat(msg) => write!(f, "invalid password hash format: {msg}"),
            Self::RngFailure => f.write_str("cryptographic RNG failure while generating salt"),
            Self::BcryptError(msg) => write!(f, "bcrypt error: {msg}"),
            Self::Argon2Error(msg) => write!(f, "argon2id error: {msg}"),
            Self::InvalidParameters(msg) => write!(f, "invalid password hash parameters: {msg}"),
        }
    }
}

impl std::error::Error for PasswordError {}

/// Precomputed dummy BCrypt hash used when a username does not exist to prevent timing oracles.
static DUMMY_BCRYPT_HASH: OnceLock<String> = OnceLock::new();

fn dummy_bcrypt_hash() -> &'static str {
    DUMMY_BCRYPT_HASH.get_or_init(|| {
        bcrypt::hash("quorix-dummy-timing-guard", DEFAULT_BCRYPT_COST).unwrap_or_else(|_| {
            // Static valid BCrypt hash fallback (cost 10) if RNG were unavailable.
            "$2b$10$N9qo8uLOickgx2ZMRZoMyeIjZAgcfl7p92ldGxad68LJZdL17lhWy".to_owned()
        })
    })
}

/// Hashes `password` using the requested [`PasswordAlgorithm`] with default parameters.
pub fn hash_password(password: &str, alg: PasswordAlgorithm) -> Result<String, PasswordError> {
    match alg {
        PasswordAlgorithm::Bcrypt => bcrypt::hash(password, DEFAULT_BCRYPT_COST)
            .map_err(|e| PasswordError::BcryptError(e.to_string())),
        PasswordAlgorithm::Pbkdf2Sha256 => hash_pbkdf2(
            password,
            pbkdf2::PBKDF2_HMAC_SHA256,
            "pbkdf2-sha256",
            32,
            DEFAULT_PBKDF2_ITERATIONS,
        ),
        PasswordAlgorithm::Pbkdf2Sha512 => hash_pbkdf2(
            password,
            pbkdf2::PBKDF2_HMAC_SHA512,
            "pbkdf2-sha512",
            64,
            DEFAULT_PBKDF2_ITERATIONS,
        ),
        PasswordAlgorithm::Argon2id => hash_argon2id(
            password,
            DEFAULT_ARGON2_MEM_KIB,
            DEFAULT_ARGON2_TIME,
            DEFAULT_ARGON2_PARALLELISM,
        ),
    }
}

/// Verifies `password` against an OpenSearch-compatible `stored_hash`.
///
/// Uses constant-time equality verification for all supported algorithms.
pub fn verify_password(password: &str, stored_hash: &str) -> Result<bool, PasswordError> {
    if stored_hash.starts_with("$2a$")
        || stored_hash.starts_with("$2y$")
        || stored_hash.starts_with("$2b$")
    {
        return verify_bcrypt(password, stored_hash);
    }

    if let Some(rest) = stored_hash.strip_prefix("$pbkdf2-sha256$") {
        return verify_pbkdf2(password, rest, pbkdf2::PBKDF2_HMAC_SHA256, 32);
    }

    if let Some(rest) = stored_hash.strip_prefix("$pbkdf2-sha512$") {
        return verify_pbkdf2(password, rest, pbkdf2::PBKDF2_HMAC_SHA512, 64);
    }

    if let Some(rest) = stored_hash.strip_prefix("$argon2id$") {
        return verify_argon2id(password, rest);
    }

    Err(PasswordError::InvalidHashFormat(
        "unrecognized hash prefix (expected $2a$/$2y$/$2b$, $pbkdf2-sha256$, $pbkdf2-sha512$, or $argon2id$)"
            .to_owned(),
    ))
}

/// Executes a constant-time dummy password verification when a user is not found.
///
/// Always returns `false` while consuming roughly the same CPU work as a real verification to
/// prevent username enumeration timing side channels.
#[must_use]
pub fn verify_dummy_password(password: &str) -> bool {
    let _ = verify_password(password, dummy_bcrypt_hash());
    false
}

/// Computes a SHA-256 digest of `data` (used to bind cache keys to the active stored hash
/// without storing the hash string itself inside cache keys).
#[must_use]
pub(crate) fn sha256_digest(data: &[u8]) -> [u8; 32] {
    let d = digest::digest(&digest::SHA256, data);
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_ref());
    out
}

fn verify_bcrypt(password: &str, stored_hash: &str) -> Result<bool, PasswordError> {
    // Normalize OpenSearch/Java `$2y$` prefix to `$2b$` (identical algorithm for 72-byte UTF-8).
    let normalized;
    let hash_to_check = if let Some(rest) = stored_hash.strip_prefix("$2y$") {
        normalized = format!("$2b${rest}");
        normalized.as_str()
    } else {
        stored_hash
    };

    let cost_str = hash_to_check
        .get(4..6)
        .ok_or_else(|| PasswordError::InvalidHashFormat("missing BCrypt cost".to_owned()))?;
    let sep = hash_to_check.as_bytes().get(6).copied();
    if sep != Some(b'$') {
        return Err(PasswordError::InvalidHashFormat(
            "malformed BCrypt cost delimiter".to_owned(),
        ));
    }
    let cost: u32 = cost_str
        .parse()
        .map_err(|_| PasswordError::InvalidHashFormat("invalid BCrypt cost integer".to_owned()))?;
    if !(MIN_BCRYPT_COST..=MAX_BCRYPT_COST).contains(&cost) {
        return Err(PasswordError::InvalidParameters(format!(
            "BCrypt cost {cost} out of allowed range {MIN_BCRYPT_COST}..={MAX_BCRYPT_COST}"
        )));
    }

    bcrypt::verify(password, hash_to_check).map_err(|e| PasswordError::BcryptError(e.to_string()))
}

fn hash_pbkdf2(
    password: &str,
    alg: pbkdf2::Algorithm,
    label: &str,
    key_len: usize,
    iterations: u32,
) -> Result<String, PasswordError> {
    let nz_iter = NonZeroU32::new(iterations).ok_or_else(|| {
        PasswordError::InvalidParameters("PBKDF2 iteration count must be >= 1".to_owned())
    })?;

    let mut salt = [0u8; SALT_LEN_BYTES];
    SystemRandom::new()
        .fill(&mut salt)
        .map_err(|_| PasswordError::RngFailure)?;

    let mut derived = Zeroizing::new(vec![0u8; key_len]);
    pbkdf2::derive(alg, nz_iter, &salt, password.as_bytes(), &mut derived);

    let salt_b64 = b64_encode_nopad(&salt);
    let hash_b64 = b64_encode_nopad(&derived);
    Ok(format!("${label}$i={iterations}${salt_b64}${hash_b64}"))
}

fn verify_pbkdf2(
    password: &str,
    rest: &str,
    alg: pbkdf2::Algorithm,
    expected_default_len: usize,
) -> Result<bool, PasswordError> {
    let mut parts = rest.split('$');
    let iter_part = parts
        .next()
        .ok_or_else(|| PasswordError::InvalidHashFormat("missing PBKDF2 iterations".to_owned()))?;
    let salt_b64 = parts
        .next()
        .ok_or_else(|| PasswordError::InvalidHashFormat("missing PBKDF2 salt".to_owned()))?;
    let hash_b64 = parts
        .next()
        .ok_or_else(|| PasswordError::InvalidHashFormat("missing PBKDF2 hash".to_owned()))?;
    if parts.next().is_some() {
        return Err(PasswordError::InvalidHashFormat(
            "unexpected trailing segments in PBKDF2 hash".to_owned(),
        ));
    }

    let iter_str = iter_part.strip_prefix("i=").ok_or_else(|| {
        PasswordError::InvalidHashFormat("PBKDF2 iterations must start with 'i='".to_owned())
    })?;
    let iterations: u32 = iter_str.parse().map_err(|_| {
        PasswordError::InvalidHashFormat("invalid PBKDF2 iteration integer".to_owned())
    })?;
    if iterations == 0 || iterations > MAX_PBKDF2_ITERATIONS {
        return Err(PasswordError::InvalidParameters(format!(
            "PBKDF2 iterations {iterations} out of allowed range 1..={MAX_PBKDF2_ITERATIONS}"
        )));
    }
    let nz_iter = NonZeroU32::new(iterations).ok_or_else(|| {
        PasswordError::InvalidParameters("PBKDF2 iteration count must be >= 1".to_owned())
    })?;

    let salt = b64_decode_nopad(salt_b64)?;
    let expected = b64_decode_nopad(hash_b64)?;
    if salt.is_empty() || expected.is_empty() {
        return Err(PasswordError::InvalidHashFormat(
            "PBKDF2 salt and hash must be non-empty".to_owned(),
        ));
    }

    let key_len = if expected.len() == expected_default_len {
        expected_default_len
    } else {
        expected.len()
    };
    let mut derived = Zeroizing::new(vec![0u8; key_len]);
    pbkdf2::derive(alg, nz_iter, &salt, password.as_bytes(), &mut derived);

    Ok(ct_eq(&derived, &expected))
}

fn hash_argon2id(
    password: &str,
    mem_kib: u32,
    time: u32,
    parallelism: u32,
) -> Result<String, PasswordError> {
    let mut salt = [0u8; SALT_LEN_BYTES];
    SystemRandom::new()
        .fill(&mut salt)
        .map_err(|_| PasswordError::RngFailure)?;

    let params = Params::new(mem_kib, time, parallelism, Some(32))
        .map_err(|e| PasswordError::Argon2Error(e.to_string()))?;
    let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);

    let mut derived = Zeroizing::new([0u8; 32]);
    argon2
        .hash_password_into(password.as_bytes(), &salt, derived.as_mut())
        .map_err(|e| PasswordError::Argon2Error(e.to_string()))?;

    let salt_b64 = b64_encode_nopad(&salt);
    let hash_b64 = b64_encode_nopad(derived.as_ref());
    Ok(format!(
        "$argon2id$v=19$m={mem_kib},t={time},p={parallelism}${salt_b64}${hash_b64}"
    ))
}

fn verify_argon2id(password: &str, rest: &str) -> Result<bool, PasswordError> {
    let mut parts = rest.split('$');
    let ver_part = parts
        .next()
        .ok_or_else(|| PasswordError::InvalidHashFormat("missing Argon2id version".to_owned()))?;
    if ver_part != "v=19" {
        return Err(PasswordError::InvalidHashFormat(format!(
            "unsupported Argon2id version '{ver_part}' (expected v=19)"
        )));
    }

    let param_part = parts.next().ok_or_else(|| {
        PasswordError::InvalidHashFormat("missing Argon2id parameters".to_owned())
    })?;
    let salt_b64 = parts
        .next()
        .ok_or_else(|| PasswordError::InvalidHashFormat("missing Argon2id salt".to_owned()))?;
    let hash_b64 = parts
        .next()
        .ok_or_else(|| PasswordError::InvalidHashFormat("missing Argon2id hash".to_owned()))?;
    if parts.next().is_some() {
        return Err(PasswordError::InvalidHashFormat(
            "unexpected trailing segments in Argon2id hash".to_owned(),
        ));
    }

    let mut mem_kib: Option<u32> = None;
    let mut time: Option<u32> = None;
    let mut parallelism: Option<u32> = None;
    for kv in param_part.split(',') {
        if let Some(v) = kv.strip_prefix("m=") {
            mem_kib = Some(v.parse().map_err(|_| {
                PasswordError::InvalidHashFormat("invalid Argon2id m= parameter".to_owned())
            })?);
        } else if let Some(v) = kv.strip_prefix("t=") {
            time = Some(v.parse().map_err(|_| {
                PasswordError::InvalidHashFormat("invalid Argon2id t= parameter".to_owned())
            })?);
        } else if let Some(v) = kv.strip_prefix("p=") {
            parallelism = Some(v.parse().map_err(|_| {
                PasswordError::InvalidHashFormat("invalid Argon2id p= parameter".to_owned())
            })?);
        } else {
            return Err(PasswordError::InvalidHashFormat(format!(
                "unknown Argon2id parameter '{kv}'"
            )));
        }
    }

    let m = mem_kib
        .ok_or_else(|| PasswordError::InvalidHashFormat("missing Argon2id m=".to_owned()))?;
    let t =
        time.ok_or_else(|| PasswordError::InvalidHashFormat("missing Argon2id t=".to_owned()))?;
    let p = parallelism
        .ok_or_else(|| PasswordError::InvalidHashFormat("missing Argon2id p=".to_owned()))?;

    if m == 0 || m > MAX_ARGON2_MEM_KIB {
        return Err(PasswordError::InvalidParameters(format!(
            "Argon2id m_cost {m} out of allowed range 1..={MAX_ARGON2_MEM_KIB}"
        )));
    }
    if t == 0 || t > MAX_ARGON2_TIME {
        return Err(PasswordError::InvalidParameters(format!(
            "Argon2id t_cost {t} out of allowed range 1..={MAX_ARGON2_TIME}"
        )));
    }
    if p == 0 || p > MAX_ARGON2_PARALLELISM {
        return Err(PasswordError::InvalidParameters(format!(
            "Argon2id p_cost {p} out of allowed range 1..={MAX_ARGON2_PARALLELISM}"
        )));
    }

    let salt = b64_decode_nopad(salt_b64)?;
    let expected = b64_decode_nopad(hash_b64)?;
    if expected.is_empty() {
        return Err(PasswordError::InvalidHashFormat(
            "Argon2id hash must be non-empty".to_owned(),
        ));
    }

    let params = Params::new(m, t, p, Some(expected.len()))
        .map_err(|e| PasswordError::Argon2Error(e.to_string()))?;
    let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);

    let mut derived = Zeroizing::new(vec![0u8; expected.len()]);
    argon2
        .hash_password_into(password.as_bytes(), &salt, &mut derived)
        .map_err(|e| PasswordError::Argon2Error(e.to_string()))?;

    Ok(ct_eq(&derived, &expected))
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes `input` using standard RFC 4648 base64 without trailing `=` padding.
fn b64_encode_nopad(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for c in chunks {
        let n = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64_TABLE[(n & 0x3f) as usize] as char);
    }
    if rem.len() == 1 {
        let n = (rem[0] as u32) << 16;
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
    } else if rem.len() == 2 {
        let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decodes standard RFC 4648 base64 (accepting optional trailing `=` padding).
fn b64_decode_nopad(input: &str) -> Result<Vec<u8>, PasswordError> {
    let stripped = input.trim_end_matches('=');
    let bytes = stripped.as_bytes();
    if bytes.len() % 4 == 1 {
        return Err(PasswordError::InvalidHashFormat(
            "invalid base64 length".to_owned(),
        ));
    }

    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= bytes.len() {
        let a = b64_val(bytes[i])
            .ok_or_else(|| PasswordError::InvalidHashFormat("invalid base64 char".to_owned()))?;
        let b = b64_val(bytes[i + 1])
            .ok_or_else(|| PasswordError::InvalidHashFormat("invalid base64 char".to_owned()))?;
        let c = b64_val(bytes[i + 2])
            .ok_or_else(|| PasswordError::InvalidHashFormat("invalid base64 char".to_owned()))?;
        let d = b64_val(bytes[i + 3])
            .ok_or_else(|| PasswordError::InvalidHashFormat("invalid base64 char".to_owned()))?;
        let n = ((a as u32) << 18) | ((b as u32) << 12) | ((c as u32) << 6) | (d as u32);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
        out.push((n & 0xff) as u8);
        i += 4;
    }

    let rem = bytes.len() - i;
    if rem == 2 {
        let a = b64_val(bytes[i])
            .ok_or_else(|| PasswordError::InvalidHashFormat("invalid base64 char".to_owned()))?;
        let b = b64_val(bytes[i + 1])
            .ok_or_else(|| PasswordError::InvalidHashFormat("invalid base64 char".to_owned()))?;
        let n = ((a as u32) << 18) | ((b as u32) << 12);
        out.push(((n >> 16) & 0xff) as u8);
    } else if rem == 3 {
        let a = b64_val(bytes[i])
            .ok_or_else(|| PasswordError::InvalidHashFormat("invalid base64 char".to_owned()))?;
        let b = b64_val(bytes[i + 1])
            .ok_or_else(|| PasswordError::InvalidHashFormat("invalid base64 char".to_owned()))?;
        let c = b64_val(bytes[i + 2])
            .ok_or_else(|| PasswordError::InvalidHashFormat("invalid base64 char".to_owned()))?;
        let n = ((a as u32) << 18) | ((b as u32) << 12) | ((c as u32) << 6);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
    }

    Ok(out)
}

/// A random alphanumeric password of 32 characters.
#[must_use]
pub fn generate_password() -> Option<String> {
    use ring::rand::{SecureRandom, SystemRandom};
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    const LEN: usize = 32;
    // Bytes at or above this limit would favour the first characters.
    const LIMIT: usize = 256 - (256 % ALPHABET.len());
    let rng = SystemRandom::new();
    let mut password = String::with_capacity(LEN);
    let mut byte = [0u8; 1];
    while password.len() < LEN {
        rng.fill(&mut byte).ok()?;
        let value = usize::from(byte[0]);
        if value < LIMIT {
            password.push(char::from(ALPHABET[value % ALPHABET.len()]));
        }
    }
    Some(password)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_excessive_bcrypt_cost() {
        let high_cost = "$2b$31$N9qo8uLOickgx2ZMRZoMyeIjZAgcfl7p92ldGxad68LJZdL17lhWy";
        let err = verify_password("pw", high_cost).expect_err("cost 31 must be rejected");
        assert!(matches!(err, PasswordError::InvalidParameters(_)));

        let too_low = "$2b$03$N9qo8uLOickgx2ZMRZoMyeIjZAgcfl7p92ldGxad68LJZdL17lhWy";
        let err = verify_password("pw", too_low).expect_err("cost 3 must be rejected");
        assert!(matches!(err, PasswordError::InvalidParameters(_)));
    }

    #[test]
    fn rejects_excessive_argon2id_cost_params() {
        for bad_hash in [
            "$argon2id$v=19$m=1048576,t=2,p=1$c2FsdHNhbHRzYWx0$aGFzaGhhc2hoYXNo",
            "$argon2id$v=19$m=19456,t=100,p=1$c2FsdHNhbHRzYWx0$aGFzaGhhc2hoYXNo",
            "$argon2id$v=19$m=19456,t=2,p=64$c2FsdHNhbHRzYWx0$aGFzaGhhc2hoYXNo",
        ] {
            let err = verify_password("pw", bad_hash).expect_err("excessive argon2 params");
            assert!(
                matches!(err, PasswordError::InvalidParameters(_)),
                "hash {bad_hash}: got {err:?}"
            );
        }
    }
}
