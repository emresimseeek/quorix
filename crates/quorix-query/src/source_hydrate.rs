//! Zero-DOM streaming hydration of stored JSON `_source` bytes into Painless [`ScriptArena`]
//! values with fail-closed [`SecurityContext`] FLS and masking enforcement.
//!
//! Uses `sonic_rs::LazyValue`, `sonic_rs::to_object_iter`, and `sonic_rs::to_array_iter` —
//! **never** allocates `sonic_rs::Value` or `serde_json::Value`.

#![deny(unsafe_code)]

use quorix_common::{
    FieldMaskingRule, MaskingAlgorithm, QuorixError, QuorixResult, SecurityContext,
};
use quorix_painless::{DefValue, ScriptArena, ValueTag};
use sonic_rs::{JsonType, JsonValueTrait, LazyValue, to_array_iter, to_object_iter};

/// Default JSON string placed into `ScriptArena` when a field matches [`MaskingAlgorithm::Redact`].
pub const REDACTED_VALUE: &str = "[REDACTED]";

/// Fail-closed fallback marker used when a non-redact masking rule matches and the caller did not
/// supply a custom masking callback (ensuring raw values never enter `ScriptArena`).
pub const MASKED_FALLBACK_VALUE: &str = "[MASKED]";

/// Optional callback applying a [`FieldMaskingRule`] to a raw unmasked field value string.
pub type MaskValueFn<'a> = dyn Fn(&FieldMaskingRule, &str) -> String + 'a;

/// Fast scanner returning `true` if a Painless script references `params._source`,
/// `params['_source']`, `params["_source"]`, or standalone `_source`.
///
/// Used to gate lazy `_source` decoding so scripts that only access `doc[...]` / `params.<other>`
/// never read or deserialize stored `_source` bytes.
#[must_use]
pub fn script_references_source(source: &str) -> bool {
    let bytes = source.as_bytes();
    let needle = b"_source";
    if bytes.len() < needle.len() {
        return false;
    }

    let mut i = 0usize;
    let mut in_line_comment = false;
    let mut in_block_comment = false;
    let mut quote: Option<u8> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if in_line_comment {
            if b == b'\n' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }
        if in_block_comment {
            if b == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                in_block_comment = false;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
                i += 1;
                continue;
            }
            // Allow bracket lookups: params['_source'] / params["_source"].
            if bytes[i..].starts_with(needle)
                && i + needle.len() < bytes.len()
                && bytes[i + needle.len()] == q
                && i > 0
                && bytes[i - 1] == q
            {
                return true;
            }
            i += 1;
            continue;
        }

        if b == b'/' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'/' {
                in_line_comment = true;
                i += 2;
                continue;
            }
            if bytes[i + 1] == b'*' {
                in_block_comment = true;
                i += 2;
                continue;
            }
        }
        if b == b'\'' || b == b'"' {
            quote = Some(b);
            i += 1;
            continue;
        }

        if bytes[i..].starts_with(needle) {
            let prev_is_ident = i > 0 && is_ident_char(bytes[i - 1]);
            let next_pos = i + needle.len();
            let next_is_ident = next_pos < bytes.len() && is_ident_char(bytes[next_pos]);
            if !prev_is_ident && !next_is_ident {
                return true;
            }
        }
        i += 1;
    }

    false
}

#[inline]
const fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

/// Hydrates raw stored `_source` JSON bytes directly into `arena` as a [`DefValue`], enforcing
/// fail-closed [`SecurityContext`] FLS and field masking during traversal.
///
/// Any field rejected by `security.is_field_allowed(path)` is skipped completely and **never**
/// allocated in `arena`. Any field matching `security.masking_rule_for(path)` is masked before
/// allocation so raw sensitive bytes never enter `arena`.
pub fn hydrate_json_bytes_to_arena(
    bytes: &[u8],
    arena: &mut ScriptArena,
    security: Option<&SecurityContext>,
    mask_fn: Option<&MaskValueFn<'_>>,
) -> QuorixResult<DefValue> {
    let trimmed = bytes.trim_ascii();
    if trimmed.is_empty() {
        return Ok(DefValue::null());
    }
    let mut path_buf = String::new();
    hydrate_raw_slice(trimmed, arena, security, mask_fn, &mut path_buf)
}

/// Hydrates raw JSON bytes into `arena` without FLS/masking filtering (used for internal write
/// paths such as `_update`, `_update_by_query`, `_reindex`, and ingest script processors).
pub fn hydrate_json_bytes_unrestricted(
    bytes: &[u8],
    arena: &mut ScriptArena,
) -> QuorixResult<DefValue> {
    hydrate_json_bytes_to_arena(bytes, arena, None, None)
}

/// Hydrates raw JSON bytes into `arena` and binds it under `params._source` in the provided
/// `params_map` handle (if `params_map` is a `Map`).
pub fn bind_params_source(
    arena: &mut ScriptArena,
    params_map: DefValue,
    source_bytes: &[u8],
    security: Option<&SecurityContext>,
    mask_fn: Option<&MaskValueFn<'_>>,
) -> QuorixResult<()> {
    let Some(map_handle) = params_map.as_chunk_ref() else {
        return Err(QuorixError::Internal {
            reason: "params map missing chunk handle".to_owned(),
            caused_by: None,
        });
    };
    let source_dv = hydrate_json_bytes_to_arena(source_bytes, arena, security, mask_fn)?;
    let key_dv = arena.alloc_str("_source").map_err(map_arena_err)?;
    arena
        .map_insert(map_handle, key_dv, source_dv)
        .map_err(map_arena_err)?;
    Ok(())
}

fn hydrate_raw_slice(
    raw: &[u8],
    arena: &mut ScriptArena,
    security: Option<&SecurityContext>,
    mask_fn: Option<&MaskValueFn<'_>>,
    path_buf: &mut String,
) -> QuorixResult<DefValue> {
    let lazy: LazyValue<'_> = sonic_rs::from_slice(raw).map_err(|err| QuorixError::Parsing {
        reason: format!("failed to parse _source JSON for script hydration: {err}"),
        line: None,
        col: None,
        caused_by: None,
    })?;
    hydrate_lazy_value(&lazy, arena, security, mask_fn, None, path_buf)
}

fn hydrate_lazy_value(
    lazy: &LazyValue<'_>,
    arena: &mut ScriptArena,
    security: Option<&SecurityContext>,
    mask_fn: Option<&MaskValueFn<'_>>,
    active_mask: Option<&FieldMaskingRule>,
    path_buf: &mut String,
) -> QuorixResult<DefValue> {
    match lazy.get_type() {
        JsonType::Null => Ok(DefValue::null()),
        JsonType::Boolean => match active_mask {
            Some(rule) => arena
                .alloc_str(&apply_mask(rule, lazy, mask_fn))
                .map_err(map_arena_err),
            None => Ok(DefValue::from_bool(lazy.as_bool().unwrap_or(false))),
        },
        JsonType::Number => {
            if let Some(rule) = active_mask {
                return arena
                    .alloc_str(&apply_mask(rule, lazy, mask_fn))
                    .map_err(map_arena_err);
            }
            if let Some(i) = lazy.as_i64() {
                Ok(DefValue::from_i64(i))
            } else if let Some(u) = lazy.as_u64() {
                if let Ok(i) = i64::try_from(u) {
                    Ok(DefValue::from_i64(i))
                } else {
                    Ok(DefValue::from_f64(u as f64))
                }
            } else if let Some(f) = lazy.as_f64() {
                Ok(DefValue::from_f64(f))
            } else {
                Ok(DefValue::null())
            }
        }
        JsonType::String => {
            if let Some(rule) = active_mask {
                return arena
                    .alloc_str(&apply_mask(rule, lazy, mask_fn))
                    .map_err(map_arena_err);
            }
            let s = lazy.as_str().unwrap_or("");
            arena.alloc_str(s).map_err(map_arena_err)
        }
        JsonType::Array => {
            let list = arena.alloc_list().map_err(map_arena_err)?;
            let handle = list.as_chunk_ref().ok_or_else(|| QuorixError::Internal {
                reason: "allocated script list missing chunk handle".to_owned(),
                caused_by: None,
            })?;
            let raw = lazy.as_raw_str();
            for item_res in to_array_iter(raw) {
                let item = item_res.map_err(|err| QuorixError::Parsing {
                    reason: format!("failed to iterate JSON array in _source: {err}"),
                    line: None,
                    col: None,
                    caused_by: None,
                })?;
                if matches!(item.get_type(), JsonType::Object | JsonType::Array)
                    && let Some(sec) = security
                    && !sec.is_field_allowed(path_buf.as_str())
                    && !could_have_allowed_descendant(sec, path_buf.as_str())
                {
                    continue;
                }
                let dv =
                    hydrate_lazy_value(&item, arena, security, mask_fn, active_mask, path_buf)?;
                if matches!(item.get_type(), JsonType::Object)
                    && let Some(sec) = security
                    && !sec.is_field_allowed(path_buf.as_str())
                {
                    let len = dv
                        .as_chunk_ref()
                        .and_then(|h| arena.map_len(h))
                        .unwrap_or(0);
                    if len == 0 {
                        continue;
                    }
                }
                arena.list_push(handle, dv).map_err(map_arena_err)?;
            }
            Ok(list)
        }
        JsonType::Object => {
            let map = arena.alloc_map().map_err(map_arena_err)?;
            let handle = map.as_chunk_ref().ok_or_else(|| QuorixError::Internal {
                reason: "allocated script map missing chunk handle".to_owned(),
                caused_by: None,
            })?;
            let raw = lazy.as_raw_str();
            let base_len = path_buf.len();
            for entry_res in to_object_iter(raw) {
                let (key_cow, val_lazy) = entry_res.map_err(|err| QuorixError::Parsing {
                    reason: format!("failed to iterate JSON object in _source: {err}"),
                    line: None,
                    col: None,
                    caused_by: None,
                })?;
                let key_str = key_cow.as_ref();

                path_buf.truncate(base_len);
                if base_len > 0 {
                    path_buf.push('.');
                }
                path_buf.push_str(key_str);

                let mut next_mask = active_mask;
                if let Some(sec) = security {
                    let kind = val_lazy.get_type();
                    let is_container = matches!(kind, JsonType::Object | JsonType::Array);
                    if !sec.is_field_allowed(path_buf.as_str()) {
                        if !is_container || !could_have_allowed_descendant(sec, path_buf.as_str()) {
                            continue;
                        }
                        let child_mask = sec.masking_rule_for(path_buf.as_str()).or(active_mask);
                        let child_dv = hydrate_lazy_value(
                            &val_lazy, arena, security, mask_fn, child_mask, path_buf,
                        )?;
                        let child_len = if kind == JsonType::Object {
                            child_dv
                                .as_chunk_ref()
                                .and_then(|h| arena.map_len(h))
                                .unwrap_or(0)
                        } else {
                            child_dv
                                .as_chunk_ref()
                                .and_then(|h| arena.list_len(h))
                                .unwrap_or(0)
                        };
                        if child_len > 0 {
                            let key_dv = arena.alloc_str(key_str).map_err(map_arena_err)?;
                            arena
                                .map_insert(handle, key_dv, child_dv)
                                .map_err(map_arena_err)?;
                        }
                        continue;
                    }

                    next_mask = sec.masking_rule_for(path_buf.as_str()).or(active_mask);
                }

                let val_dv =
                    hydrate_lazy_value(&val_lazy, arena, security, mask_fn, next_mask, path_buf)?;
                let key_dv = arena.alloc_str(key_str).map_err(map_arena_err)?;
                arena
                    .map_insert(handle, key_dv, val_dv)
                    .map_err(map_arena_err)?;
            }
            path_buf.truncate(base_len);
            Ok(map)
        }
    }
}

fn could_have_allowed_descendant(sec: &SecurityContext, parent_path: &str) -> bool {
    fls_could_allow_descendant(&sec.fls, parent_path)
}

fn fls_could_allow_descendant(policy: &quorix_common::FlsPolicy, parent_path: &str) -> bool {
    match policy {
        quorix_common::FlsPolicy::Unrestricted => true,
        // An excluded object hides everything below it.
        quorix_common::FlsPolicy::Exclude(_) => policy.is_field_allowed(parent_path),
        quorix_common::FlsPolicy::AllOf(policies) => policies
            .iter()
            .all(|p| fls_could_allow_descendant(p, parent_path)),
        quorix_common::FlsPolicy::Include(patterns) => {
            let prefix = format!("{parent_path}.");
            patterns.iter().any(|p| {
                p.starts_with(&prefix)
                    || p.contains('*') && {
                        // Conservative check: any wildcard before a dot or trailing star could match.
                        let star_pos = p.find('*').unwrap_or(p.len());
                        let p_prefix = &p[..star_pos];
                        parent_path.starts_with(p_prefix) || p_prefix.starts_with(parent_path)
                    }
            })
        }
    }
}

fn apply_mask(
    rule: &FieldMaskingRule,
    val_lazy: &LazyValue<'_>,
    mask_fn: Option<&MaskValueFn<'_>>,
) -> String {
    if matches!(rule.algorithm, MaskingAlgorithm::Redact) {
        return REDACTED_VALUE.to_owned();
    }
    let raw_text = match val_lazy.get_type() {
        JsonType::String => val_lazy.as_str().unwrap_or(""),
        _ => val_lazy.as_raw_str(),
    };
    if let Some(cb) = mask_fn {
        return cb(rule, raw_text);
    }
    MASKED_FALLBACK_VALUE.to_owned()
}

/// Streaming zero-DOM serializer writing a Painless [`DefValue`] from `arena` directly into `out`
/// as RFC 8259 JSON.
pub fn write_def_value_json(value: DefValue, arena: &ScriptArena, out: &mut Vec<u8>) {
    match value.tag() {
        ValueTag::Null => out.extend_from_slice(b"null"),
        ValueTag::Bool => {
            if value.as_bool().unwrap_or(false) {
                out.extend_from_slice(b"true");
            } else {
                out.extend_from_slice(b"false");
            }
        }
        ValueTag::I32 | ValueTag::I64 => {
            let v = value.as_i64().unwrap_or(0);
            out.extend_from_slice(v.to_string().as_bytes());
        }
        ValueTag::F64 => {
            let v = value.as_f64().unwrap_or(0.0);
            if v.is_finite() {
                out.extend_from_slice(v.to_string().as_bytes());
            } else {
                out.extend_from_slice(b"null");
            }
        }
        ValueTag::Str => {
            let s = value
                .as_chunk_ref()
                .and_then(|h| arena.get_str(h))
                .unwrap_or("");
            write_json_string(s, out);
        }
        ValueTag::List => {
            out.push(b'[');
            if let Some(handle) = value.as_chunk_ref() {
                let len = arena.list_len(handle).unwrap_or(0);
                for idx in 0..len {
                    if idx > 0 {
                        out.push(b',');
                    }
                    if let Some(item) = arena.list_get(handle, idx) {
                        write_def_value_json(item, arena, out);
                    } else {
                        out.extend_from_slice(b"null");
                    }
                }
            }
            out.push(b']');
        }
        ValueTag::Map => {
            out.push(b'{');
            if let Some(handle) = value.as_chunk_ref()
                && let Some(entries) = arena.map_entries(handle)
            {
                let mut first = true;
                for (k, v) in entries {
                    if !first {
                        out.push(b',');
                    }
                    first = false;
                    match k.tag() {
                        ValueTag::Str => {
                            let s = k
                                .as_chunk_ref()
                                .and_then(|h| arena.get_str(h))
                                .unwrap_or("");
                            write_json_string(s, out);
                        }
                        ValueTag::I32 | ValueTag::I64 => {
                            let s = k.as_i64().unwrap_or(0).to_string();
                            write_json_string(&s, out);
                        }
                        ValueTag::F64 => {
                            let s = k.as_f64().unwrap_or(0.0).to_string();
                            write_json_string(&s, out);
                        }
                        ValueTag::Bool => {
                            let s = if k.as_bool().unwrap_or(false) {
                                "true"
                            } else {
                                "false"
                            };
                            write_json_string(s, out);
                        }
                        _ => {
                            write_json_string("", out);
                        }
                    }
                    out.push(b':');
                    write_def_value_json(v, arena, out);
                }
            }
            out.push(b'}');
        }
        _ => out.extend_from_slice(b"null"),
    }
}

/// Writes an RFC 8259 escaped JSON string directly into `out`.
pub fn write_json_string(s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for b in s.bytes() {
        match b {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\x08' => out.extend_from_slice(b"\\b"),
            b'\x0c' => out.extend_from_slice(b"\\f"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x00..=0x1f => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.extend_from_slice(b"\\u00");
                out.push(HEX[(b >> 4) as usize]);
                out.push(HEX[(b & 0x0f) as usize]);
            }
            _ => out.push(b),
        }
    }
    out.push(b'"');
}

fn map_arena_err(err: impl std::fmt::Display) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("painless arena error during _source hydration: {err}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::FlsPolicy;

    #[test]
    fn hydrate_handles_array_include_and_masking_shapes() {
        let raw =
            br#"{"pay":[{"who":"alice","iban":"DE111","cards":["4111-2222",null],"note":null}]}"#;
        let sec = SecurityContext::unrestricted()
            .with_fls(FlsPolicy::Include(vec![
                "pay.who".into(),
                "pay.cards".into(),
                "pay.note".into(),
            ]))
            .with_masking_rule(FieldMaskingRule::new("pay.cards", MaskingAlgorithm::Redact))
            .with_masking_rule(FieldMaskingRule::new("pay.note", MaskingAlgorithm::Redact));
        let mut arena = ScriptArena::new(64).expect("arena");
        let dv = hydrate_json_bytes_to_arena(raw, &mut arena, Some(&sec), None).expect("hydrate");
        let mut out = Vec::new();
        write_def_value_json(dv, &arena, &mut out);
        assert_eq!(
            String::from_utf8(out).expect("utf8"),
            r#"{"pay":[{"who":"alice","cards":["[REDACTED]",null],"note":null}]}"#
        );
    }
}
