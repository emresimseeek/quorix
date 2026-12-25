//! Reads the values of `geo_point` fields: which forms a point can have, and what OpenSearch 3.10.1
//! says about the ones it refuses.

use quorix_common::CausedBy;

/// One value of a document as it stands in the JSON.
#[derive(Debug, Clone, PartialEq)]
pub enum PointValue<'a> {
    /// `null`
    Null,
    /// `true` or `false`
    Bool(bool),
    /// A number.
    Number(f64),
    /// A string.
    Text(&'a str),
    /// A list.
    Array(Vec<PointValue<'a>>),
    /// An object with its keys in order.
    Object(Vec<(&'a str, PointValue<'a>)>),
}

/// How the values of a field are read.
#[derive(Debug, Clone, Copy, Default)]
pub struct PointRules {
    /// A third coordinate is skipped instead of refused.
    pub ignore_z: bool,
    /// Values that are no points are left out, and coordinates outside of the range wrap around.
    pub ignore_malformed: bool,
    /// Takes what versions before 1.0.3 took, for documents that were written by them.
    pub lenient: bool,
}

/// The points of a field, as latitude and longitude, and why a value was left out or refused.
#[derive(Debug, Default)]
pub struct Points {
    /// Latitude and longitude of every point.
    pub points: Vec<(f64, f64)>,
    /// The first value that is no point.
    pub failure: Option<Box<CausedBy>>,
}

const BASE32: &[u8; 32] = b"0123456789bcdefghjkmnpqrstuvwxyz";
/// More characters of a geohash are not read.
const GEOHASH_LEVELS: usize = 12;

fn cause(error_type: &str, reason: impl Into<String>) -> Box<CausedBy> {
    Box::new(CausedBy::new(error_type, reason))
}

/// `failure` with what caused it.
fn because_of(failure: Box<CausedBy>, inner: Box<CausedBy>) -> Box<CausedBy> {
    Box::new(failure.with_cause(*inner))
}

fn parse_failure(reason: impl Into<String>) -> Box<CausedBy> {
    cause("parse_exception", reason)
}

fn argument(reason: impl Into<String>) -> Box<CausedBy> {
    cause("illegal_argument_exception", reason)
}

/// `Double.toString` for the numbers that appear in messages.
fn number_text(value: f64) -> String {
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    let text = format!("{value:?}");
    match text.split_once('e') {
        Some((mantissa, exponent)) if mantissa.contains('.') => format!("{mantissa}E{exponent}"),
        Some((mantissa, exponent)) => format!("{mantissa}.0E{exponent}"),
        None => text,
    }
}

/// `Double.parseDouble`: blanks around the number and a type letter behind it are allowed.
pub fn parse_double_text(text: &str) -> Result<f64, Box<CausedBy>> {
    parse_double(text)
}

/// Geohash precision levels needed so cells do not exceed `meters` in diagonal, matching
/// OpenSearch `GeoUtils.geoHashLevelsForPrecision`.
#[must_use]
pub fn geohash_levels_for_precision(meters: f64) -> i32 {
    const EARTH_SEMI_MAJOR_AXIS: f64 = 6_378_137.0;
    const EARTH_SEMI_MINOR_AXIS: f64 = 6_356_752.314_245;
    const EARTH_EQUATOR: f64 = 2.0 * std::f64::consts::PI * EARTH_SEMI_MAJOR_AXIS;
    const EARTH_POLAR_DISTANCE: f64 = std::f64::consts::PI * EARTH_SEMI_MINOR_AXIS;
    if meters <= 0.0 {
        return GEOHASH_LEVELS as i32;
    }
    let ratio = 1.0 + (EARTH_POLAR_DISTANCE / EARTH_EQUATOR);
    let width = ((meters * meters) / (ratio * ratio)).sqrt();
    let part = (EARTH_EQUATOR / width).ceil();
    if part == 1.0 {
        return 1;
    }
    let bits = (part.ln() / 2.0_f64.ln()).ceil().round() as i32;
    let full = bits / 5;
    let left = bits - full * 5;
    let even = full + i32::from(left > 0);
    let odd = full + i32::from(left > 3);
    even + odd
}

/// `Double.parseDouble`: blanks around the number and a type letter behind it are allowed.
fn parse_double(text: &str) -> Result<f64, Box<CausedBy>> {
    let trimmed = text.trim_matches(|c: char| c <= ' ');
    let unsigned = trimmed.trim_start_matches(['+', '-']);
    let digits = trimmed
        .strip_suffix(['d', 'D', 'f', 'F'])
        .filter(|rest| rest.ends_with(|c: char| c.is_ascii_digit() || c == '.'))
        .unwrap_or(trimmed);
    let is_word = matches!(unsigned, "NaN" | "Infinity");
    let is_number = digits
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E'));
    if (is_word || is_number)
        && let Ok(value) = digits.parse()
    {
        return Ok(value);
    }
    Err(cause(
        "number_format_exception",
        if trimmed.is_empty() {
            "empty String".to_owned()
        } else {
            format!("For input string: \"{trimmed}\"")
        },
    ))
}

/// Which corner of a geohash cell represents a point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EffectivePoint {
    /// North-west corner (`max_lat`, `min_lon`).
    TopLeft,
    /// North-east corner (`max_lat`, `max_lon`).
    TopRight,
    /// South-west corner (`min_lat`, `min_lon`), the OpenSearch default.
    #[default]
    BottomLeft,
    /// South-east corner (`min_lat`, `max_lon`).
    BottomRight,
}

/// The bounding box `(min_lat, max_lat, min_lon, max_lon)` of a geohash cell.
pub fn geohash_bbox(hash: &str) -> Result<(f64, f64, f64, f64), Box<CausedBy>> {
    let refuse = |reason: String| Err(because_of(parse_failure(reason.clone()), argument(reason)));
    if hash.is_empty() {
        return refuse("empty geohash".to_owned());
    }
    let (mut lat, mut lon) = (-90.0_f64, -180.0_f64);
    let (mut lat_step, mut lon_step) = (180.0_f64, 360.0_f64);
    let mut is_lon = true;
    for symbol in hash.chars().take(GEOHASH_LEVELS) {
        let Some(value) = BASE32.iter().position(|b| char::from(*b) == symbol) else {
            return refuse(format!("unsupported symbol [{symbol}] in geohash [{hash}]"));
        };
        for shift in (0..5).rev() {
            let (corner, step) = if is_lon {
                (&mut lon, &mut lon_step)
            } else {
                (&mut lat, &mut lat_step)
            };
            *step /= 2.0;
            if (value >> shift) & 1 == 1 {
                *corner += *step;
            }
            is_lon = !is_lon;
        }
    }
    Ok((lat, lat + lat_step, lon, lon + lon_step))
}

/// The chosen corner of a geohash cell.
pub fn geohash_effective_point(
    hash: &str,
    corner: EffectivePoint,
) -> Result<(f64, f64), Box<CausedBy>> {
    let (min_lat, max_lat, min_lon, max_lon) = geohash_bbox(hash)?;
    Ok(match corner {
        EffectivePoint::TopLeft => (max_lat, min_lon),
        EffectivePoint::TopRight => (max_lat, max_lon),
        EffectivePoint::BottomLeft => (min_lat, min_lon),
        EffectivePoint::BottomRight => (min_lat, max_lon),
    })
}

/// The lower left corner of a geohash cell, which is where OpenSearch puts a point that is given as
/// a geohash.
pub fn geohash_corner(hash: &str) -> Result<(f64, f64), Box<CausedBy>> {
    geohash_effective_point(hash, EffectivePoint::BottomLeft)
}

/// Refuses a third coordinate unless the field ignores it.
fn check_altitude(z: f64, ignore_z: bool) -> Result<(), Box<CausedBy>> {
    if ignore_z {
        return Ok(());
    }
    Err(parse_failure(format!(
        "Exception parsing coordinates: found Z value [{}] but [ignore_z_value] parameter is [false]",
        number_text(z)
    )))
}

/// Reads `"lat,lon"`, `"POINT (lon lat)"` and geohashes using the lower-left corner.
pub fn parse_point_text(text: &str, ignore_z: bool) -> Result<(f64, f64), Box<CausedBy>> {
    parse_point_text_at(text, ignore_z, EffectivePoint::BottomLeft)
}

/// Reads `"lat,lon"`, `"POINT (lon lat)"` and geohashes using the chosen cell corner.
pub fn parse_point_text_at(
    text: &str,
    ignore_z: bool,
    corner: EffectivePoint,
) -> Result<(f64, f64), Box<CausedBy>> {
    if text.len() >= 5
        && text
            .as_bytes()
            .windows(5)
            .any(|part| part.eq_ignore_ascii_case(b"point"))
    {
        return well_known_text(text, ignore_z);
    }
    if !text.contains(',') {
        return geohash_effective_point(text, corner);
    }
    // Empty parts at the end do not count.
    let kept = text.trim_end_matches(',');
    let parts: Vec<&str> = if kept.is_empty() {
        Vec::new()
    } else {
        kept.split(',').collect()
    };
    if parts.len() > 3 {
        return Err(parse_failure(format!(
            "failed to parse [{text}], expected 2 or 3 coordinates but found: [{}]",
            parts.len()
        )));
    }
    let part = |at: usize| {
        parts.get(at).copied().ok_or_else(|| {
            cause(
                "array_index_out_of_bounds_exception",
                format!("Index {at} out of bounds for length {}", parts.len()),
            )
        })
    };
    let lat = parse_double(part(0)?).map_err(|_| parse_failure("latitude must be a number"))?;
    let lon = parse_double(part(1)?).map_err(|_| parse_failure("longitude must be a number"))?;
    if let Some(z) = parts.get(2) {
        check_altitude(parse_double(z)?, ignore_z)?;
    }
    Ok((lat, lon))
}

#[derive(PartialEq)]
enum Token<'a> {
    End,
    Sign(char),
    Word(&'a str),
}

impl std::fmt::Display for Token<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::End => f.write_str("END-OF-STREAM"),
            Self::Sign(sign) => write!(f, "'{sign}'"),
            Self::Word(word) => f.write_str(word),
        }
    }
}

fn next_token<'a>(rest: &mut &'a str) -> Token<'a> {
    *rest = rest.trim_start();
    let Some(first) = rest.chars().next() else {
        return Token::End;
    };
    if matches!(first, '(' | ')' | ',') {
        *rest = &rest[1..];
        return Token::Sign(first);
    }
    let end = rest
        .find(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | ','))
        .unwrap_or(rest.len());
    let (word, tail) = rest.split_at(end);
    *rest = tail;
    Token::Word(word)
}

fn next_number(rest: &mut &str) -> Result<f64, Box<CausedBy>> {
    match next_token(rest) {
        Token::Word(word) => {
            parse_double(word).map_err(|_| parse_failure(format!("invalid number found: {word}")))
        }
        other => Err(parse_failure(format!("expected number but found: {other}"))),
    }
}

fn well_known_text(text: &str, ignore_z: bool) -> Result<(f64, f64), Box<CausedBy>> {
    let invalid = |inner| because_of(parse_failure("Invalid WKT format"), inner);
    let mut rest = text;
    let kind = match next_token(&mut rest) {
        Token::Word(word) => word.to_ascii_lowercase(),
        other => {
            return Err(invalid(parse_failure(format!(
                "expected word but found: {other}"
            ))));
        }
    };
    match kind.as_str() {
        "point" => {}
        "multipoint" | "linestring" | "multilinestring" | "polygon" | "multipolygon" | "bbox"
        | "envelope" | "geometrycollection" | "circle" => {
            return Err(parse_failure(format!(
                "[geo_point] supports only POINT among WKT primitives, but found {}",
                kind.to_ascii_uppercase()
            )));
        }
        _ => return Err(invalid(argument(format!("Unknown geometry type: {kind}")))),
    }
    match next_token(&mut rest) {
        Token::Sign('(') => {}
        Token::Word(word) if word.eq_ignore_ascii_case("empty") => return Ok((0.0, 0.0)),
        // Nothing behind the type.
        Token::End => {
            return Err(invalid(parse_failure(
                "expected word but found: END-OF-STREAM",
            )));
        }
        other => {
            return Err(invalid(parse_failure(format!(
                "expected EMPTY or ( but found: {other}"
            ))));
        }
    }
    let lon = next_number(&mut rest).map_err(invalid)?;
    let lat = next_number(&mut rest).map_err(invalid)?;
    let mut last = next_token(&mut rest);
    if let Token::Word(word) = last {
        let z = parse_double(word)
            .map_err(|_| invalid(parse_failure(format!("invalid number found: {word}"))))?;
        if !ignore_z {
            return Err(invalid(argument(format!(
                "found Z value [{}] but [ignore_z_value] parameter is [false]",
                number_text(z)
            ))));
        }
        last = next_token(&mut rest);
    }
    if last != Token::Sign(')') {
        return Err(invalid(parse_failure(format!(
            "expected ) but found: {last}"
        ))));
    }
    in_range(lat, lon).map_err(invalid)?;
    Ok((lat, lon))
}

fn in_range(lat: f64, lon: f64) -> Result<(), Box<CausedBy>> {
    if !(-90.0..=90.0).contains(&lat) {
        return Err(argument(format!(
            "invalid latitude {}; must be between -90.0 and 90.0",
            number_text(lat)
        )));
    }
    if !(-180.0..=180.0).contains(&lon) {
        return Err(argument(format!(
            "invalid longitude {}; must be between -180.0 and 180.0",
            number_text(lon)
        )));
    }
    Ok(())
}

/// The remainder in `(-divisor / 2, divisor / 2]`.
fn centered_modulus(value: f64, divisor: f64) -> f64 {
    let mut rest = value % divisor;
    if rest <= 0.0 {
        rest += divisor;
    }
    if rest > divisor / 2.0 {
        rest -= divisor;
    }
    rest
}

/// Returns `true` if `lat` is finite and in `[-90.0, 90.0]`.
#[must_use]
pub fn is_valid_lat(lat: f64) -> bool {
    lat.is_finite() && (-90.0..=90.0).contains(&lat)
}

/// Returns `true` if `lon` is finite and in `[-180.0, 180.0]`.
#[must_use]
pub fn is_valid_lon(lon: f64) -> bool {
    lon.is_finite() && (-180.0..=180.0).contains(&lon)
}

/// Top-left `(lat, lon)` and bottom-right `(lat, lon)` corners of a bounding box.
pub type BboxCorners = ((f64, f64), (f64, f64));

/// Reads a WKT `BBOX` / `ENVELOPE` into `((top, left), (bottom, right))`.
pub fn parse_wkt_bbox(text: &str) -> Result<BboxCorners, Box<CausedBy>> {
    use crate::lucene_shape::{Part, ShapeOptions, parse_shape};
    let opts = ShapeOptions {
        cartesian: false,
        right_handed: true,
        coerce: false,
        ignore_z: true,
        for_index: false,
        lenient: true,
    };
    let parts = parse_shape(text, &opts).map_err(|reason| {
        because_of(
            parse_failure("failed to parse WKT bounding box"),
            parse_failure(reason),
        )
    })?;
    match parts.as_slice() {
        [
            Part::Rect {
                min_x,
                max_x,
                min_y,
                max_y,
            },
        ] => Ok(((*max_y, *min_x), (*min_y, *max_x))),
        [other] => {
            let kind = match other {
                Part::Point(_) => "POINT",
                Part::Line(_) => "LINESTRING",
                Part::Polygon { .. } => "POLYGON",
                Part::Rect { .. } => "ENVELOPE",
                Part::Circle { .. } => "CIRCLE",
            };
            Err(parse_failure(format!(
                "failed to parse WKT bounding box. [{kind}] found. expected [ENVELOPE]"
            )))
        }
        _ => Err(parse_failure("failed to parse WKT bounding box")),
    }
}

/// Wraps coordinates outside of the range around the earth following `GeoUtils.normalizePoint`.
/// Over a pole the point continues on the opposite meridian.
#[must_use]
pub fn normalize_point(mut lat: f64, mut lon: f64, norm_lat: bool, norm_lon: bool) -> (f64, f64) {
    let do_lat = norm_lat && !(-90.0..=90.0).contains(&lat);
    let do_lon = norm_lon && (lon > 180.0 || lon < -180.0 || do_lat);
    if do_lat {
        lat = centered_modulus(lat, 360.0);
        let shift = if lat < -90.0 {
            lat = -180.0 - lat;
            true
        } else if lat > 90.0 {
            lat = 180.0 - lat;
            true
        } else {
            false
        };
        if shift {
            if do_lon {
                lon += 180.0;
            } else {
                let mut norm = lon;
                if norm > 180.0 || norm <= -180.0 {
                    norm = centered_modulus(norm, 360.0);
                }
                lon += if norm > 0.0 { -180.0 } else { 180.0 };
            }
        }
    }
    if do_lon {
        lon = centered_modulus(lon, 360.0);
    }
    (lat + 0.0, lon + 0.0)
}

/// Wraps coordinates outside of the range around the earth: over a pole the point continues on the
/// other side.
fn wrap_around(lat: f64, lon: f64) -> (f64, f64) {
    normalize_point(lat, lon, true, true)
}

/// Checks the range of a point, or brings it into the range.
fn finish(field: &str, point: (f64, f64), rules: PointRules) -> Result<(f64, f64), Box<CausedBy>> {
    let (lat, lon) = point;
    if rules.ignore_malformed && lat.is_finite() && lon.is_finite() {
        return Ok(wrap_around(lat, lon));
    }
    if lat.abs() > 90.0 {
        return Err(argument(format!(
            "illegal latitude value [{}] for {field}",
            number_text(lat)
        )));
    }
    if lon.abs() > 180.0 {
        return Err(argument(format!(
            "illegal longitude value [{}] for {field}",
            number_text(lon)
        )));
    }
    in_range(lat, lon)?;
    Ok(point)
}

/// Reads one object, list or string that stands for one point (lower-left geohash corner).
pub fn one_point(value: &PointValue<'_>, rules: PointRules) -> Result<(f64, f64), Box<CausedBy>> {
    one_point_at(value, rules, EffectivePoint::BottomLeft)
}

/// Reads one object, list or string that stands for one point using `corner` for geohashes.
/// Does not check the coordinate range; callers apply their own `validation_method`.
pub fn one_point_at(
    value: &PointValue<'_>,
    rules: PointRules,
    corner: EffectivePoint,
) -> Result<(f64, f64), Box<CausedBy>> {
    match value {
        PointValue::Text(text) if rules.lenient => {
            parse_point_text_at(text, rules.ignore_z, corner).or_else(|_| {
                parse_point_text_at(&text.trim().to_ascii_lowercase(), rules.ignore_z, corner)
            })
        }
        PointValue::Text(text) => parse_point_text_at(text, rules.ignore_z, corner),
        PointValue::Object(entries) => point_object(entries, rules, corner),
        PointValue::Array(items) => geo_json_coordinates(items, rules),
        PointValue::Null | PointValue::Bool(_) | PointValue::Number(_) => {
            Err(parse_failure("geo_point expected"))
        }
    }
}

fn geo_json_coordinates(
    items: &[PointValue<'_>],
    rules: PointRules,
) -> Result<(f64, f64), Box<CausedBy>> {
    let mut numbers = [0.0_f64; 3];
    for (at, item) in items.iter().enumerate() {
        let PointValue::Number(number) = item else {
            return Err(parse_failure("numeric value expected"));
        };
        if at == 2 {
            check_altitude(*number, rules.ignore_z)?;
        }
        *numbers.get_mut(at).ok_or_else(|| {
            parse_failure("[geo_point] field type does not accept more than 3 values")
        })? = *number;
    }
    if items.len() < 2 {
        return Err(parse_failure(
            "[geo_point] field type should have at least two dimensions",
        ));
    }
    Ok((numbers[1], numbers[0]))
}

fn missing(key: &str) -> Box<CausedBy> {
    parse_failure(format!("field [{key}] missing"))
}

fn point_object(
    entries: &[(&str, PointValue<'_>)],
    rules: PointRules,
    corner: EffectivePoint,
) -> Result<(f64, f64), Box<CausedBy>> {
    let unknown =
        || parse_failure("field must be either [lon|lat], [type|coordinates], or [geohash]");
    let mut known = entries.iter().filter(|(key, _)| {
        !rules.lenient || matches!(*key, "lat" | "lon" | "type" | "coordinates" | "geohash")
    });
    let Some((first, _)) = entries.first() else {
        return Err(parse_failure("token [END_OBJECT] not allowed"));
    };
    // The first key decides which form the others belong to.
    let form: &[&str] = match *first {
        _ if rules.lenient && entries.iter().any(|(key, _)| *key == "lat") => &["lat", "lon"],
        "lat" | "lon" => &["lat", "lon"],
        "type" | "coordinates" => &["type", "coordinates"],
        "geohash" => &["geohash"],
        _ if rules.lenient => &["type", "coordinates"],
        _ => return Err(unknown()),
    };
    let (mut lat, mut lon) = (None, None);
    let mut bad_number = None;
    let mut hash = None;
    let mut coordinates = None;
    let mut has_type = false;
    known.try_for_each(|(key, value)| {
        if !form.contains(key) {
            return if rules.lenient {
                Ok(())
            } else {
                Err(unknown())
            };
        }
        match (*key, value) {
            ("lat" | "lon", value) => {
                let number = match value {
                    PointValue::Number(number) => *number,
                    PointValue::Text(text) => match parse_double(text) {
                        Ok(number) => number,
                        Err(cause) => {
                            bad_number.get_or_insert(cause);
                            f64::NAN
                        }
                    },
                    _ => return Err(parse_failure(format!("{key} must be a number"))),
                };
                *(if *key == "lat" { &mut lat } else { &mut lon }) = Some(number);
            }
            ("geohash", PointValue::Text(text)) => hash = Some(*text),
            ("geohash", _) => return Err(parse_failure("geohash must be a string")),
            ("type", PointValue::Text(text)) => {
                if !text.eq_ignore_ascii_case("point") {
                    return Err(parse_failure("type must be Point"));
                }
                has_type = true;
            }
            ("type", _) => return Err(parse_failure("type must be a string")),
            (_, PointValue::Array(items)) => {
                coordinates = Some(geo_json_coordinates(items, rules)?);
            }
            _ => return Err(parse_failure("coordinates must be an array")),
        }
        Ok(())
    })?;
    if let Some(number) = bad_number {
        return Err(because_of(
            parse_failure("[lon] and [lat] must be valid double values"),
            number,
        ));
    }
    match form[0] {
        "geohash" => geohash_effective_point(hash.unwrap_or_default(), corner),
        "lat" => Ok((
            lat.ok_or_else(|| missing("lat"))?,
            lon.ok_or_else(|| missing("lon"))?,
        )),
        _ if !has_type => Err(missing("type")),
        _ => coordinates.ok_or_else(|| missing("coordinates")),
    }
}

/// What `XContentParser.doubleValue` reads from the value at `at` of a list of coordinates.
fn coordinate(items: &[PointValue<'_>], at: usize) -> Result<f64, Box<CausedBy>> {
    let token = match items.get(at) {
        Some(PointValue::Number(number)) => return Ok(*number),
        Some(PointValue::Text(text)) => return parse_double(text),
        Some(PointValue::Null) => "VALUE_NULL",
        Some(PointValue::Bool(true)) => "VALUE_TRUE",
        Some(PointValue::Bool(false)) => "VALUE_FALSE",
        Some(PointValue::Array(_)) => "START_ARRAY",
        Some(PointValue::Object(_)) => "START_OBJECT",
        None => "END_ARRAY",
    };
    Err(cause(
        "input_coercion_exception",
        format!("Current token ({token}) not numeric, cannot use numeric value accessors"),
    ))
}

/// Reads `[lon, lat]` or `[lon, lat, z]` and tells how many values belong to the point.
fn flat_coordinates(
    items: &[PointValue<'_>],
    rules: PointRules,
) -> Result<((f64, f64), usize), Box<CausedBy>> {
    let lon = coordinate(items, 0)?;
    let lat = coordinate(items, 1)?;
    match items.get(2) {
        None => Ok(((lat, lon), 2)),
        Some(PointValue::Number(z)) => {
            check_altitude(*z, rules.ignore_z)?;
            Ok(((lat, lon), 3))
        }
        Some(_) => Err(parse_failure("field type does not accept > 3 dimensions")),
    }
}

/// Reads all points of the field `field`.
#[must_use]
pub fn read_points(field: &str, value: &PointValue<'_>, rules: PointRules) -> Points {
    let mut out = Points::default();
    let read = |value: &PointValue<'_>| {
        one_point(value, rules).and_then(|point| finish(field, point, rules))
    };
    let PointValue::Array(items) = value else {
        match read(value) {
            Ok(point) => out.points.push(point),
            Err(cause) => out.failure = Some(cause),
        }
        return out;
    };
    let mut rest = items.as_slice();
    let mut is_list = true;
    if matches!(rest.first(), Some(PointValue::Number(_))) {
        match flat_coordinates(rest, rules)
            .and_then(|(point, used)| Ok((finish(field, point, rules)?, used)))
        {
            Ok((point, used)) => {
                out.points.push(point);
                rest = &rest[used..];
            }
            Err(cause) => {
                out.failure = Some(cause);
                return out;
            }
        }
        is_list = false;
    }
    for item in rest {
        if rules.lenient && *item == PointValue::Null {
            continue;
        }
        match read(item) {
            Ok(point) => out.points.push(point),
            Err(cause) => {
                // A list fails as a whole; the values behind the bad one are read on their own.
                if is_list {
                    out.points.clear();
                    is_list = false;
                }
                out.failure.get_or_insert(cause);
                if !rules.ignore_malformed {
                    return out;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULES: PointRules = PointRules {
        ignore_z: true,
        ignore_malformed: false,
        lenient: false,
    };

    fn text(value: &str) -> Result<(f64, f64), String> {
        parse_point_text(value, true).map_err(|cause| cause.reason)
    }

    fn numbers(values: &[f64]) -> PointValue<'static> {
        PointValue::Array(values.iter().map(|v| PointValue::Number(*v)).collect())
    }

    #[test]
    fn a_geohash_is_the_lower_left_corner_of_its_cell() {
        assert_eq!(text("u33"), Ok((52.03125, 12.65625)));
        assert_eq!(text("1"), Ok((-90.0, -135.0)));
        // More than twelve characters are not read.
        assert_eq!(text("u33dc0cppjzb!"), text("u33dc0cppjzb"));
        assert_eq!(
            text("U33"),
            Err("unsupported symbol [U] in geohash [U33]".to_owned())
        );
        assert_eq!(text(""), Err("empty geohash".to_owned()));
    }

    #[test]
    fn texts_are_read_as_coordinates_or_well_known_text() {
        assert_eq!(text(" 1 , 2 "), Ok((1.0, 2.0)));
        assert_eq!(text("1d,2,3"), Ok((1.0, 2.0)));
        assert_eq!(text("1,2,"), Ok((1.0, 2.0)));
        assert_eq!(text("point(29.5 41.1 5)"), Ok((41.1, 29.5)));
        assert_eq!(text("POINT EMPTY"), Ok((0.0, 0.0)));
        for (value, reason) in [
            ("x,1", "latitude must be a number"),
            ("1,0x1", "longitude must be a number"),
            ("1,", "Index 1 out of bounds for length 1"),
            (
                "1,2,3,4",
                "failed to parse [1,2,3,4], expected 2 or 3 coordinates but found: [4]",
            ),
            ("POINT (1", "Invalid WKT format"),
        ] {
            assert_eq!(text(value), Err(reason.to_owned()), "{value}");
        }
    }

    #[test]
    fn a_third_coordinate_needs_ignore_z_value() {
        let strict = PointRules {
            ignore_z: false,
            ..RULES
        };
        assert_eq!(
            read_points("g", &numbers(&[1.0, 2.0, 3.0]), RULES).points,
            [(2.0, 1.0)]
        );
        let refused = read_points("g", &numbers(&[1.0, 2.0, 3.0]), strict);
        assert_eq!(
            refused.failure.unwrap().reason,
            "Exception parsing coordinates: found Z value [3.0] but [ignore_z_value] parameter is [false]"
        );
    }

    #[test]
    fn ignored_values_wrap_around_and_leave_the_others() {
        let ignore = PointRules {
            ignore_malformed: true,
            ..RULES
        };
        let object = |lat, lon| {
            PointValue::Object(vec![
                ("lat", PointValue::Number(lat)),
                ("lon", PointValue::Number(lon)),
            ])
        };
        assert_eq!(
            read_points("g", &object(91.0, 181.0), ignore).points,
            [(89.0, 1.0)]
        );
        assert_eq!(
            read_points("g", &object(-91.0, 1.0), ignore).points,
            [(-89.0, -179.0)]
        );
        assert_eq!(
            read_points("g", &object(91.0, 1.0), RULES)
                .failure
                .unwrap()
                .reason,
            "illegal latitude value [91.0] for g"
        );
        let mixed = PointValue::Array(vec![PointValue::Null, PointValue::Text("1,2")]);
        let read = read_points("g", &mixed, ignore);
        assert_eq!(read.points, [(1.0, 2.0)]);
        assert_eq!(read.failure.unwrap().reason, "geo_point expected");
    }

    #[test]
    fn older_documents_stay_readable() {
        let old = PointRules {
            lenient: true,
            ..RULES
        };
        let extra = PointValue::Object(vec![
            ("x", PointValue::Bool(true)),
            ("lat", PointValue::Number(1.0)),
            ("lon", PointValue::Number(2.0)),
        ]);
        assert!(read_points("g", &extra, RULES).failure.is_some());
        assert_eq!(read_points("g", &extra, old).points, [(1.0, 2.0)]);
        let list = PointValue::Array(vec![PointValue::Null, PointValue::Text("U33 ")]);
        assert_eq!(read_points("g", &list, old).points, [(52.03125, 12.65625)]);
    }

    #[test]
    fn geohash_effective_corners_and_wkt_bbox() {
        let (min_lat, max_lat, min_lon, max_lon) = geohash_bbox("u33").unwrap();
        let strict = PointRules::default();
        assert_eq!(
            one_point_at(&PointValue::Text("u33"), strict, EffectivePoint::TopLeft).unwrap(),
            (max_lat, min_lon)
        );
        assert_eq!(
            one_point_at(
                &PointValue::Object(vec![("geohash", PointValue::Text("u33"))]),
                strict,
                EffectivePoint::BottomRight,
            )
            .unwrap(),
            (min_lat, max_lon)
        );
        assert_eq!(
            one_point_at(&PointValue::Text("u33"), strict, EffectivePoint::TopRight).unwrap(),
            (max_lat, max_lon)
        );
        assert_eq!(
            one_point_at(&PointValue::Text("u33"), strict, EffectivePoint::BottomLeft).unwrap(),
            (min_lat, min_lon)
        );
        assert_eq!(
            parse_wkt_bbox("BBOX (10, 30, 60, 40)").unwrap(),
            ((60.0, 10.0), (40.0, 30.0))
        );
        assert_eq!(
            parse_wkt_bbox("bbox (10, 30, 60, 40)").unwrap(),
            ((60.0, 10.0), (40.0, 30.0))
        );
        assert_eq!(
            parse_wkt_bbox("POINT (1 2)").unwrap_err().reason,
            "failed to parse WKT bounding box. [POINT] found. expected [ENVELOPE]"
        );
        assert_eq!(normalize_point(95.0, 10.0, true, true), (85.0, -170.0));
        assert_eq!(normalize_point(10.0, -180.0, true, true), (10.0, -180.0));
        assert!(is_valid_lat(90.0) && !is_valid_lat(91.0) && !is_valid_lat(f64::NAN));
        assert!(is_valid_lon(-180.0) && !is_valid_lon(181.0) && !is_valid_lon(f64::INFINITY));
        assert_eq!(geohash_levels_for_precision(10_000.0), 5);
        assert_eq!(geohash_levels_for_precision(1.0), 11);
        assert_eq!(geohash_levels_for_precision(0.0), 12);
    }
}
