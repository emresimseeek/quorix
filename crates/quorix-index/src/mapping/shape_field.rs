//! Values of `geo_shape`, `xy_shape` and `xy_point` fields as the mapper stores them.

use super::schema::{field_ignore_z, field_right_handed};
use crate::lucene_shape::{
    Coder, ShapeOptions, encode_tris_payload, parse_for_index, triangles_of,
};
use quorix_common::FieldMapping;

/// Pre-tessellated triangle payload of a shape value, `None` when the value holds no shape
/// (`EMPTY`). Tessellating here validates the shape once and avoids re-tessellating at flush.
///
/// # Errors
/// The reason the shape is refused.
pub(crate) fn canonical_shape(
    text: &str,
    field: &FieldMapping,
    cartesian: bool,
) -> Result<Option<String>, String> {
    let opts = ShapeOptions {
        cartesian,
        right_handed: field_right_handed(field),
        coerce: field.coerce.unwrap_or(false),
        ignore_z: field_ignore_z(field),
        for_index: true,
        lenient: false,
    };
    let parts = parse_for_index(text, &opts)?;
    if parts.is_empty() {
        return Ok(None);
    }
    let tris = triangles_of(&parts, if cartesian { Coder::XY } else { Coder::GEO })?;
    if tris.is_empty() {
        return Ok(None);
    }
    Ok(Some(encode_tris_payload(&tris)))
}

/// An `xy_point` from `x,y`, WKT `POINT (x y)` or the `x` and `y` of an object, as text `x,y`.
pub(crate) fn xy_point_text(text: &str, ignore_z: bool) -> Option<String> {
    let t = text.trim();
    let pair = |a: &str, b: &str| -> Option<String> {
        let (x, y) = (a.trim().parse::<f32>().ok()?, b.trim().parse::<f32>().ok()?);
        (x.is_finite() && y.is_finite()).then(|| format!("{x},{y}"))
    };
    if t.starts_with('{') {
        let v: serde_json::Value = serde_json::from_str(t).ok()?;
        let (x, y) = (v.get("x")?.as_f64()?, v.get("y")?.as_f64()?);
        return pair(&x.to_string(), &y.to_string());
    }
    if let Some(rest) = t.strip_prefix("POINT").or_else(|| t.strip_prefix("point")) {
        let inner = rest.trim().strip_prefix('(')?.strip_suffix(')')?;
        let mut it = inner.split_whitespace();
        let (x, y) = (it.next()?, it.next()?);
        if it.next().is_some() && !ignore_z {
            return None;
        }
        return pair(x, y);
    }
    let mut it = t.split(',');
    let (x, y) = (it.next()?, it.next()?);
    if it.next().is_some() {
        return None;
    }
    pair(x, y)
}
