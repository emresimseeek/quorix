//! A stored document as the `_bulk` request that creates it.

use quorix_http::{XContentType, decode_to_json};
use serde_json::{Map, Value, json};

use super::lucene::fields::Document;

/// The text of an `_id` from the bytes Lucene stores, which `Uid` of OpenSearch packs.
pub fn id(bytes: &[u8]) -> Result<String, String> {
    const URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let (&first, rest) = bytes.split_first().ok_or("an empty id")?;
    match first {
        // Digits, two to a byte; a last half of 15 is no digit.
        0xfe => {
            let mut out = String::with_capacity(rest.len() * 2);
            for (at, byte) in rest.iter().enumerate() {
                for (half, digit) in [byte >> 4, byte & 0x0f].into_iter().enumerate() {
                    if digit < 10 {
                        out.push(char::from(b'0' + digit));
                    } else if digit != 15 || half != 1 || at + 1 != rest.len() {
                        return Err("an id of digits with another value".to_owned());
                    }
                }
            }
            Ok(out)
        }
        0xff => String::from_utf8(rest.to_vec()).map_err(|_| "an id that is not UTF-8".to_owned()),
        // Base64 of the URL kind, kept as its bytes; the marker is not part of them.
        _ => {
            let raw = if first == 0xfd { rest } else { bytes };
            let mut out = String::with_capacity(raw.len().div_ceil(3) * 4);
            for chunk in raw.chunks(3) {
                let bits = chunk.iter().enumerate().fold(0_u32, |all, (i, byte)| {
                    all | u32::from(*byte) << (16 - 8 * i)
                });
                for i in 0..=chunk.len() {
                    out.push(char::from(URL[(bits >> (18 - 6 * i) & 63) as usize]));
                }
            }
            Ok(out)
        }
    }
}

/// The source on one line. JSON is kept byte for byte: a line break can only stand between its
/// values, where a space says the same.
fn source(bytes: Vec<u8>) -> Result<Vec<u8>, String> {
    let form = if bytes.starts_with(b":)\n") {
        Some(XContentType::Smile)
    } else if bytes.starts_with(b"---") {
        Some(XContentType::Yaml)
    } else if bytes.first().is_some_and(|b| (0xa0..=0xbf).contains(b)) {
        Some(XContentType::Cbor)
    } else {
        None
    };
    let mut json = match form {
        Some(form) => decode_to_json(form, &bytes).map_err(|err| err.to_string())?,
        None => bytes,
    };
    for byte in &mut json {
        if matches!(byte, b'\n' | b'\r') {
            *byte = b' ';
        }
    }
    Ok(json)
}

/// The two lines that create `document` in `index`, and its id.
pub fn create(index: &str, document: Document, body: &mut Vec<u8>) -> Result<String, String> {
    let id = id(&document.id.ok_or("a document without an id")?)?;
    let mut action = Map::new();
    action.insert("_index".to_owned(), Value::String(index.to_owned()));
    action.insert("_id".to_owned(), Value::String(id.clone()));
    if let Some(routing) = document.routing {
        action.insert("routing".to_owned(), Value::String(routing));
    }
    let source = source(
        document
            .source
            .ok_or_else(|| format!("document [{id}] has no source"))?,
    )
    .map_err(|err| format!("document [{id}]: {err}"))?;
    body.extend_from_slice(json!({ "create": action }).to_string().as_bytes());
    body.push(b'\n');
    body.extend_from_slice(&source);
    body.push(b'\n');
    Ok(id)
}
