//! The frame Lucene and OpenSearch put around a file: a header that names it, and a footer with
//! the CRC32 of all that comes before.

use std::io::Read;

use quorix_http::{XContentType, decode_to_json};
use serde_json::Value;

const HEADER_MAGIC: [u8; 4] = [0x3f, 0xd7, 0x6c, 0x17];
const FOOTER_MAGIC: [u8; 4] = [0xc0, 0x28, 0x93, 0xe8];
const FOOTER_LEN: usize = 16;
/// The most a compressed blob of metadata may unpack to.
const MAX_UNPACKED: u64 = 256 * 1024 * 1024;

/// What stands between the header with the name `codec` and the footer of `bytes`, after the
/// checksum of the whole file matched.
pub fn payload<'a>(path: &str, codec: &str, bytes: &'a [u8]) -> Result<&'a [u8], String> {
    let broken = |why: &str| format!("{path}: {why}");
    if !bytes.starts_with(&HEADER_MAGIC) {
        return Err(broken(
            "no header of a Lucene file (an encrypted repository, or not one of OpenSearch)",
        ));
    }
    let end = bytes
        .len()
        .checked_sub(FOOTER_LEN)
        .ok_or_else(|| broken("cut short"))?;
    let footer = &bytes[end..];
    if footer[..4] != FOOTER_MAGIC || footer[4..8] != [0; 4] {
        return Err(broken("cut short or damaged: no footer"));
    }
    let mut crc = flate2::Crc::new();
    crc.update(&bytes[..end + 8]);
    if footer[8..] != u64::from(crc.sum()).to_be_bytes() {
        return Err(broken("damaged: the checksum does not match"));
    }
    // The name: one byte of length (all codec names are short), then the version, 4 bytes.
    let name_len = usize::from(*bytes.get(4).ok_or_else(|| broken("cut short"))?);
    let start = 5 + name_len + 4;
    if bytes.get(5..5 + name_len) != Some(codec.as_bytes()) || start > end {
        return Err(broken(&format!("not a file of the kind [{codec}]")));
    }
    Ok(&bytes[start..end])
}

fn unpack(path: &str, data: &[u8]) -> Result<Vec<u8>, String> {
    let Some(deflated) = data.strip_prefix(b"DFL\0") else {
        if data.starts_with(b"ZSTD") {
            return Err(format!(
                "{path}: metadata compressed with zstd is not read; the repository must be written with the default compression"
            ));
        }
        return Ok(data.to_vec());
    };
    let mut out = Vec::new();
    flate2::read::DeflateDecoder::new(deflated)
        .take(MAX_UNPACKED + 1)
        .read_to_end(&mut out)
        .map_err(|err| format!("{path}: {err}"))?;
    if out.len() as u64 > MAX_UNPACKED {
        return Err(format!("{path}: unpacks to more than {MAX_UNPACKED} bytes"));
    }
    Ok(out)
}

/// A metadata blob of the repository as JSON.
pub fn decode_metadata(path: &str, codec: &str, bytes: &[u8]) -> Result<Value, String> {
    let smile = unpack(path, payload(path, codec, bytes)?)?;
    let json =
        decode_to_json(XContentType::Smile, &smile).map_err(|err| format!("{path}: {err}"))?;
    serde_json::from_slice(&json).map_err(|err| format!("{path}: {err}"))
}
