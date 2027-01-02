//! Pure safe Rust standard Base64 encoder (RFC 4648) for CBOR/Smile binary payloads.

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Appends standard Base64 (with `=` padding) for `input` directly onto `out`.
pub fn encode_base64_into(input: &[u8], out: &mut Vec<u8>) {
    let encoded_len = input.len().div_ceil(3).saturating_mul(4);
    out.reserve(encoded_len);

    let (chunks, remainder) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(ALPHABET[((n >> 18) & 0x3F) as usize]);
        out.push(ALPHABET[((n >> 12) & 0x3F) as usize]);
        out.push(ALPHABET[((n >> 6) & 0x3F) as usize]);
        out.push(ALPHABET[(n & 0x3F) as usize]);
    }

    match remainder {
        [a] => {
            let n = u32::from(*a) << 16;
            out.push(ALPHABET[((n >> 18) & 0x3F) as usize]);
            out.push(ALPHABET[((n >> 12) & 0x3F) as usize]);
            out.push(b'=');
            out.push(b'=');
        }
        [a, b] => {
            let n = (u32::from(*a) << 16) | (u32::from(*b) << 8);
            out.push(ALPHABET[((n >> 18) & 0x3F) as usize]);
            out.push(ALPHABET[((n >> 12) & 0x3F) as usize]);
            out.push(ALPHABET[((n >> 6) & 0x3F) as usize]);
            out.push(b'=');
        }
        _ => {}
    }
}

/// Appends `input` Base64-encoded inside JSON double quotes (`"..."`) onto `out`.
pub fn write_base64_json_str(out: &mut Vec<u8>, input: &[u8]) {
    out.push(b'"');
    encode_base64_into(input, out);
    out.push(b'"');
}

/// Encodes `input` into a new standard Base64 [`String`].
#[must_use]
pub fn encode_base64(input: &[u8]) -> String {
    let mut out = Vec::with_capacity(input.len().div_ceil(3).saturating_mul(4));
    encode_base64_into(input, &mut out);
    // SAFETY-free: `ALPHABET` and `=` are strictly ASCII.
    String::from_utf8(out).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
        assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode_base64(&[0xDE, 0xAD, 0xBE, 0xEF]), "3q2+7w==");
    }
}
