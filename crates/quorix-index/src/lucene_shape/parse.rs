//! Reads GeoJSON and WKT the way the shape mappers and the shape query of OpenSearch do.

use serde_json::Value;

use super::tess::ring_self_intersects;
use super::{P, Part};
use crate::bkd::{Coord2D, Polygon, split_polygon_dateline};

/// How a shape is read.
#[derive(Debug, Clone, Copy)]
pub struct ShapeOptions {
    /// Cartesian (`xy_shape`) rather than geographic.
    pub cartesian: bool,
    /// Rings are right-handed (counterclockwise shells) by default.
    pub right_handed: bool,
    /// Close open rings and accept rings of three points.
    pub coerce: bool,
    /// Accept a third coordinate and drop it.
    pub ignore_z: bool,
    /// Prepare the parts for indexing: normalize points, cut shapes at the date line and refuse
    /// circles.
    pub for_index: bool,
    /// Read stored text back without any check or change.
    pub lenient: bool,
}

impl ShapeOptions {
    /// The options of a shape query.
    #[must_use]
    pub const fn query(cartesian: bool) -> Self {
        Self {
            cartesian,
            right_handed: true,
            coerce: false,
            ignore_z: true,
            for_index: false,
            lenient: false,
        }
    }
}

#[derive(Debug, Clone)]
enum Geo {
    Empty,
    Point(P),
    MultiPoint(Vec<P>),
    Line(Vec<P>),
    MultiLine(Vec<Vec<P>>),
    Polygon(Vec<Vec<P>>),
    MultiPolygon(Vec<Vec<Vec<P>>>),
    Envelope(P, P),
    Circle(P, f64),
    Collection(Vec<Geo>),
}

type R<T> = Result<T, String>;

fn z_check(opts: &ShapeOptions, z: f64) -> R<()> {
    if opts.ignore_z {
        Ok(())
    } else {
        Err(format!(
            "Exception parsing coordinates: found Z value [{z}] but [ignore_z_value] parameter is [false]"
        ))
    }
}

enum Node {
    Coord(P),
    List(Vec<Node>),
}

fn node_of(v: &Value, opts: &ShapeOptions, depth: usize) -> R<Node> {
    if depth > 8 {
        return Err("coordinates are nested too deeply".to_owned());
    }
    match v {
        Value::Object(_) => Err("coordinates cannot be specified as objects".to_owned()),
        Value::Null => Err("coordinates cannot contain NULL values)".to_owned()),
        Value::Array(items) => {
            if items.is_empty() {
                return Ok(Node::List(Vec::new()));
            }
            if !matches!(items[0], Value::Array(_) | Value::Null | Value::Object(_)) {
                let num = |i: usize| items.get(i).and_then(Value::as_f64);
                let (Some(x), Some(y)) = (num(0), num(1)) else {
                    return Err("geo coordinates must be numbers".to_owned());
                };
                if items.len() > 2 {
                    let Some(z) = num(2) else {
                        return Err("geo coordinates must be numbers".to_owned());
                    };
                    z_check(opts, z)?;
                }
                if items.len() > 3 {
                    return Err(
                        "geo coordinates greater than 3 dimensions are not supported".to_owned(),
                    );
                }
                return Ok(Node::Coord((x, y)));
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                if !item.is_array() {
                    if item.is_object() || item.is_null() {
                        node_of(item, opts, depth + 1)?;
                    }
                    return Err("geo coordinates must be numbers".to_owned());
                }
                out.push(node_of(item, opts, depth + 1)?);
            }
            Ok(Node::List(out))
        }
        _ => Err("geo coordinates must be numbers".to_owned()),
    }
}

fn point_of(n: &Node) -> R<P> {
    match n {
        Node::Coord(p) => Ok(*p),
        Node::List(l) if l.is_empty() => Err(
            "invalid number of points (0) provided when expecting a single coordinate ([lat, lng])"
                .to_owned(),
        ),
        Node::List(_) => {
            Err("multipoint data provided when single point data expected.".to_owned())
        }
    }
}

fn list_of(n: &Node) -> R<&Vec<Node>> {
    match n {
        Node::List(l) => Ok(l),
        Node::Coord(_) => Err("coordinates must be an array".to_owned()),
    }
}

fn points_of(n: &Node) -> R<Vec<P>> {
    list_of(n)?.iter().map(point_of).collect()
}

fn line_of(n: &Node) -> R<Vec<P>> {
    let l = list_of(n)?;
    if l.len() < 2 {
        return Err(format!(
            "invalid number of points in LineString (found [{}] - must be >= 2)",
            l.len()
        ));
    }
    points_of(n)
}

fn ring_of(n: &Node, opts: &ShapeOptions) -> R<Vec<P>> {
    let l = match n {
        Node::List(l) if !l.is_empty() => l,
        Node::Coord(_) => {
            return Err("Invalid LinearRing found. Found a single coordinate when expecting a coordinate array".to_owned());
        }
        Node::List(_) => {
            return Err("Invalid LinearRing found. No coordinate array provided".to_owned());
        }
    };
    let need = if opts.coerce { 3 } else { 4 };
    if l.len() < need {
        return Err(format!(
            "invalid number of points in LinearRing (found [{}] - must be >= [{need}])",
            l.len()
        ));
    }
    let mut pts = points_of(n)?;
    close_ring(&mut pts, opts.coerce)?;
    Ok(pts)
}

fn close_ring(pts: &mut Vec<P>, coerce: bool) -> R<()> {
    if pts.first() != pts.last() {
        if !coerce {
            return Err("invalid LinearRing found (coordinates are not closed)".to_owned());
        }
        pts.push(pts[0]);
    }
    if pts.len() < 4 {
        return Err(format!(
            "invalid number of points in LinearRing (found [{}] - must be >= 4)",
            pts.len()
        ));
    }
    Ok(())
}

fn polygon_of(n: &Node, opts: &ShapeOptions) -> R<Vec<Vec<P>>> {
    let l = list_of(n)?;
    if l.is_empty() {
        return Err("invalid LinearRing provided for type polygon. Linear ring must be an array of coordinates".to_owned());
    }
    l.iter().map(|r| ring_of(r, opts)).collect()
}

fn parse_distance(text: &str) -> R<f64> {
    let t = text.trim();
    let split = t
        .find(|c: char| c.is_ascii_alphabetic() && c != 'e' && c != 'E')
        .unwrap_or(t.len());
    let (num, unit) = t.split_at(split);
    let value: f64 = num
        .trim()
        .parse()
        .map_err(|_| format!("For input string: \"{num}\""))?;
    let factor = match unit.trim() {
        "" | "m" | "meters" => 1.0,
        "mi" | "miles" => 1609.344,
        "yd" | "yards" => 0.9144,
        "ft" | "feet" => 0.3048,
        "in" | "inch" => 0.0254,
        "km" | "kilometers" => 1000.0,
        "cm" | "centimeters" => 0.01,
        "mm" | "millimeters" => 0.001,
        "NM" | "nmi" | "nauticalmiles" => 1852.0,
        _ => return Err(format!("For input string: \"{}\"", t)),
    };
    Ok(value * factor)
}

fn geo_type(name: &str) -> R<&'static str> {
    Ok(match name.to_ascii_lowercase().as_str() {
        "point" => "point",
        "multipoint" => "multipoint",
        "linestring" => "linestring",
        "multilinestring" => "multilinestring",
        "polygon" => "polygon",
        "multipolygon" => "multipolygon",
        "envelope" | "bbox" => "envelope",
        "circle" => "circle",
        "geometrycollection" => "geometrycollection",
        _ => return Err(format!("unknown geo_shape [{name}]")),
    })
}

fn geo_from_json(v: &Value, opts: &ShapeOptions, depth: usize) -> R<Geo> {
    if depth > 16 {
        return Err("geometries are nested too deeply".to_owned());
    }
    let Value::Object(map) = v else {
        return Err("shape must be an object consisting of type and coordinates".to_owned());
    };
    let mut ty: Option<&'static str> = None;
    let mut coords: Option<Node> = None;
    let mut geoms: Option<Vec<Geo>> = None;
    let mut radius: Option<f64> = None;
    let mut malformed: Option<String> = None;
    for (key, val) in map {
        match key.as_str() {
            "type" => {
                let t = geo_type(val.as_str().unwrap_or(""))?;
                if ty.is_some_and(|old| old != t) {
                    malformed = Some(format!(
                        "type already parsed as [{}] cannot redefine as [{t}]",
                        ty.unwrap_or("")
                    ));
                } else {
                    ty = Some(t);
                }
            }
            "coordinates" => coords = Some(node_of(val, opts, 0)?),
            "geometries" => {
                match ty {
                    None => ty = Some("geometrycollection"),
                    Some("geometrycollection") => {}
                    Some(t) => {
                        malformed = Some(format!("cannot have [geometries] with type set to [{t}]"))
                    }
                }
                let Value::Array(items) = val else {
                    return Err("geometries must be an array of geojson objects".to_owned());
                };
                geoms = Some(
                    items
                        .iter()
                        .map(|g| geo_from_json(g, opts, depth + 1))
                        .collect::<R<_>>()?,
                );
            }
            "radius" => {
                match ty {
                    None => ty = Some("circle"),
                    Some("circle") => {}
                    Some(t) => {
                        malformed = Some(format!("cannot have [radius] with type set to [{t}]"))
                    }
                }
                radius = Some(match val {
                    Value::String(s) => parse_distance(s)?,
                    Value::Number(n) => n.as_f64().unwrap_or(0.0),
                    _ => return Err("radius must be a string or a number".to_owned()),
                });
            }
            "orientation" if ty.is_some_and(|t| t != "polygon" && t != "multipolygon") => {
                malformed = Some(format!(
                    "cannot have [orientation] with type set to [{}]",
                    ty.unwrap_or("")
                ));
            }
            _ => {}
        }
    }
    if let Some(m) = malformed {
        return Err(m);
    }
    let Some(ty) = ty else {
        return Err("shape type not included".to_owned());
    };
    if coords.is_none() && ty != "geometrycollection" {
        return Err("coordinates not included".to_owned());
    }
    if geoms.is_none() && ty == "geometrycollection" {
        return Err("geometries not included".to_owned());
    }
    if radius.is_some() && ty != "circle" {
        return Err("field [radius] is supported for [circle] only".to_owned());
    }
    if ty == "geometrycollection" {
        return Ok(Geo::Collection(geoms.unwrap_or_default()));
    }
    let n = coords.unwrap_or(Node::List(Vec::new()));
    build(ty, &n, radius, opts)
}

fn build(ty: &str, n: &Node, radius: Option<f64>, opts: &ShapeOptions) -> R<Geo> {
    Ok(match ty {
        "point" => Geo::Point(point_of(n)?),
        "multipoint" => {
            let l = match n {
                Node::List(l) if !l.is_empty() => l,
                Node::Coord(_) => return Err("single coordinate found when expecting an array of coordinates. change type to point or change data to an array of >0 coordinates".to_owned()),
                Node::List(_) => return Err("no data provided for multipoint object when expecting >0 points (e.g., [[lat, lng]] or [[lat, lng], ...])".to_owned()),
            };
            Geo::MultiPoint(l.iter().map(point_of).collect::<R<_>>()?)
        }
        "linestring" => Geo::Line(line_of(n)?),
        "multilinestring" => {
            let l = list_of(n)?;
            if l.is_empty() {
                return Err(
                    "invalid number of lines in MultiLineString (found [0] - must be >= 1)"
                        .to_owned(),
                );
            }
            Geo::MultiLine(l.iter().map(line_of).collect::<R<_>>()?)
        }
        "polygon" => Geo::Polygon(polygon_of(n, opts)?),
        "multipolygon" => Geo::MultiPolygon(
            list_of(n)?
                .iter()
                .map(|p| polygon_of(p, opts))
                .collect::<R<_>>()?,
        ),
        "envelope" => {
            let l = list_of(n)?;
            if l.len() != 2 {
                return Err(format!(
                    "invalid number of points [{}] provided for geo_shape [envelope] when expecting an array of 2 coordinates",
                    l.len()
                ));
            }
            Geo::Envelope(point_of(&l[0])?, point_of(&l[1])?)
        }
        "circle" => match (n, radius) {
            (Node::Coord(c), Some(r)) => Geo::Circle(*c, r),
            _ => return Err("circle needs a center and a radius".to_owned()),
        },
        _ => return Err(format!("unknown geo_shape [{ty}]")),
    })
}

// ---- WKT ----

struct Wkt<'a> {
    toks: Vec<&'a str>,
    pos: usize,
    opts: ShapeOptions,
}

fn wkt_tokens(s: &str) -> R<Vec<&str>> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c <= b' ' {
            i += 1;
        } else if c == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if matches!(c, b'(' | b')' | b',') {
            out.push(&s[i..=i]);
            i += 1;
        } else if c.is_ascii_alphanumeric() || matches!(c, b'-' | b'+' | b'.') {
            let start = i;
            while i < b.len()
                && (b[i].is_ascii_alphanumeric() || matches!(b[i], b'-' | b'+' | b'.'))
            {
                i += 1;
            }
            out.push(&s[start..i]);
        } else {
            return Err(format!("expected word but found: '{}'", char::from(c)));
        }
    }
    Ok(out)
}

impl<'a> Wkt<'a> {
    fn next(&mut self) -> Option<&'a str> {
        let t = self.toks.get(self.pos).copied();
        self.pos += 1;
        t
    }

    fn peek(&self) -> Option<&'a str> {
        self.toks.get(self.pos).copied()
    }

    fn word(&mut self) -> R<&'a str> {
        self.next()
            .ok_or_else(|| "expected word but found: END-OF-STREAM".to_owned())
    }

    fn empty_or_open(&mut self) -> R<bool> {
        let w = self.word()?;
        if w.eq_ignore_ascii_case("empty") {
            Ok(true)
        } else if w == "(" {
            Ok(false)
        } else {
            Err(format!("expected EMPTY or ( but found: {w}"))
        }
    }

    fn closer(&mut self) -> R<()> {
        let w = self.word()?;
        if w == ")" {
            Ok(())
        } else {
            Err(format!("expected ) but found: {w}"))
        }
    }

    fn comma(&mut self) -> R<()> {
        let w = self.word()?;
        if w == "," {
            Ok(())
        } else {
            Err(format!("expected , but found: {w}"))
        }
    }

    fn closer_or_comma(&mut self) -> R<bool> {
        let w = self.word()?;
        match w {
            "," => Ok(true),
            ")" => Ok(false),
            other => Err(format!("expected , or ) but found: {other}")),
        }
    }

    fn number(&mut self) -> R<f64> {
        let w = self.word()?;
        if w.eq_ignore_ascii_case("nan") {
            return Ok(f64::NAN);
        }
        w.parse::<f64>()
            .map_err(|_| format!("invalid number found: {w}"))
    }

    fn number_next(&self) -> bool {
        self.peek().is_some_and(|t| !matches!(t, "(" | ")" | ","))
    }

    fn coordinate(&mut self) -> R<P> {
        let x = self.number()?;
        let y = self.number()?;
        if self.number_next() {
            let z = self.number()?;
            z_check(&self.opts, z)?;
        }
        Ok((x, y))
    }

    fn coordinate_list(&mut self) -> R<Vec<P>> {
        let mut out = Vec::new();
        loop {
            let mut paren = false;
            if self.number_next() || {
                paren = self.peek() == Some("(");
                if paren {
                    self.pos += 1;
                }
                paren
            } {
                out.push(self.coordinate()?);
            }
            if paren {
                self.closer()?;
            }
            if !self.closer_or_comma()? {
                return Ok(out);
            }
        }
    }

    fn ring(&mut self) -> R<Option<Vec<P>>> {
        if self.empty_or_open()? {
            return Ok(None);
        }
        let mut pts = self.coordinate_list()?;
        let need = if self.opts.coerce { 3 } else { 4 };
        if pts.len() >= need && pts.first() != pts.last() {
            if self.opts.coerce {
                pts.push(pts[0]);
            } else {
                return Err("invalid LinearRing found (coordinates are not closed)".to_owned());
            }
        }
        if pts.len() < 4 {
            return Err(format!(
                "invalid number of points in LinearRing (found [{}] - must be >= 4)",
                pts.len()
            ));
        }
        Ok(Some(pts))
    }

    fn polygon(&mut self) -> R<Option<Vec<Vec<P>>>> {
        if self.empty_or_open()? {
            return Ok(None);
        }
        let mut rings = Vec::new();
        loop {
            if let Some(r) = self.ring()? {
                rings.push(r);
            }
            if !self.closer_or_comma()? {
                break;
            }
        }
        Ok(Some(rings))
    }

    fn geometry(&mut self, depth: usize) -> R<Geo> {
        if depth > 16 {
            return Err("geometries are nested too deeply".to_owned());
        }
        let name = self.word()?;
        let ty = geo_type(name)?;
        match ty {
            "point" => {
                if self.empty_or_open()? {
                    return Ok(Geo::Empty);
                }
                let p = self.coordinate()?;
                self.closer()?;
                Ok(Geo::Point(p))
            }
            "multipoint" => {
                if self.empty_or_open()? {
                    return Ok(Geo::Empty);
                }
                Ok(Geo::MultiPoint(self.coordinate_list()?))
            }
            "linestring" => {
                if self.empty_or_open()? {
                    return Ok(Geo::Empty);
                }
                Ok(Geo::Line(self.coordinate_list()?))
            }
            "multilinestring" => {
                if self.empty_or_open()? {
                    return Ok(Geo::Empty);
                }
                let mut lines = Vec::new();
                loop {
                    if !self.empty_or_open()? {
                        lines.push(self.coordinate_list()?);
                    }
                    if !self.closer_or_comma()? {
                        break;
                    }
                }
                Ok(Geo::MultiLine(lines))
            }
            "polygon" => Ok(self.polygon()?.map_or(Geo::Empty, Geo::Polygon)),
            "multipolygon" => {
                if self.empty_or_open()? {
                    return Ok(Geo::Empty);
                }
                let mut polys = Vec::new();
                loop {
                    if let Some(p) = self.polygon()? {
                        polys.push(p);
                    }
                    if !self.closer_or_comma()? {
                        break;
                    }
                }
                Ok(Geo::MultiPolygon(polys))
            }
            "envelope" => {
                if self.empty_or_open()? {
                    return Ok(Geo::Empty);
                }
                let min_x = self.number()?;
                self.comma()?;
                let max_x = self.number()?;
                self.comma()?;
                let max_y = self.number()?;
                self.comma()?;
                let min_y = self.number()?;
                self.closer()?;
                Ok(Geo::Envelope((min_x, max_y), (max_x, min_y)))
            }
            "geometrycollection" => {
                if self.empty_or_open()? {
                    return Ok(Geo::Empty);
                }
                let mut items = Vec::new();
                loop {
                    items.push(self.geometry(depth + 1)?);
                    if !self.closer_or_comma()? {
                        break;
                    }
                }
                Ok(Geo::Collection(items))
            }
            other => Err(format!("Unknown geometry type: {other}")),
        }
    }
}

fn geo_from_wkt(text: &str, opts: &ShapeOptions) -> R<Geo> {
    let mut w = Wkt {
        toks: wkt_tokens(text)?,
        pos: 0,
        opts: *opts,
    };
    let g = w.geometry(0)?;
    if let Some(extra) = w.peek() {
        return Err(format!(
            "expected end of WKT string but found additional text: {extra}"
        ));
    }
    Ok(g)
}

// ---- parts ----

fn check_lat(y: f64) -> R<()> {
    if y.is_nan() || !(-90.0..=90.0).contains(&y) {
        return Err(format!(
            "invalid latitude {y:?}; must be between -90.0 and 90.0"
        ));
    }
    Ok(())
}

fn check_lon(x: f64) -> R<()> {
    if x.is_nan() || !(-180.0..=180.0).contains(&x) {
        return Err(format!(
            "invalid longitude {x:?}; must be between -180.0 and 180.0"
        ));
    }
    Ok(())
}

fn centered_modulus(v: f64, divisor: f64) -> f64 {
    let mut r = v % divisor;
    if r <= 0.0 {
        r += divisor;
    }
    if r > divisor / 2.0 {
        r -= divisor;
    }
    r
}

fn normalize_lon(x: f64) -> f64 {
    if !(-180.0..=180.0).contains(&x) {
        centered_modulus(x, 360.0) + 0.0
    } else {
        x
    }
}

fn normalize_point(mut x: f64, mut y: f64) -> P {
    let norm_lat = !(-90.0..=90.0).contains(&y);
    let norm_lon = x > 180.0 || x < -180.0 || norm_lat;
    if norm_lat {
        y = centered_modulus(y, 360.0);
        let mut shift = true;
        if y < -90.0 {
            y = -180.0 - y;
        } else if y > 90.0 {
            y = 180.0 - y;
        } else {
            shift = false;
        }
        if shift && norm_lon {
            x += 180.0;
        }
    }
    if norm_lon {
        x = centered_modulus(x, 360.0);
    }
    (x + 0.0, y + 0.0)
}

fn finite(p: P, cartesian: bool) -> R<P> {
    if !p.0.is_finite() || !p.1.is_finite() {
        return Err("invalid value; must be finite".to_owned());
    }
    if cartesian {
        let (x, y) = (p.0 as f32, p.1 as f32);
        if !x.is_finite() || !y.is_finite() {
            return Err(
                "invalid value; must be between -Float.MAX_VALUE and Float.MAX_VALUE".to_owned(),
            );
        }
        return Ok((f64::from(x), f64::from(y)));
    }
    Ok(p)
}

fn split_line(points: &[P]) -> Vec<Vec<P>> {
    let mut lines = Vec::new();
    let mut cur = vec![points[0]];
    for w in points.windows(2) {
        let (a, mut b) = (w[0], w[1]);
        if (b.0 - a.0).abs() > 180.0 {
            let shift = if b.0 > a.0 { -360.0 } else { 360.0 };
            b.0 += shift;
            let edge = if a.0 > 0.0 { 180.0 } else { -180.0 };
            let t = (edge - a.0) / (b.0 - a.0);
            let y = a.1 + t * (b.1 - a.1);
            cur.push((edge, y));
            lines.push(std::mem::take(&mut cur));
            cur.push((-edge, y));
            cur.push(w[1]);
        } else {
            cur.push(b);
        }
    }
    lines.push(cur);
    lines.retain(|l| l.len() >= 2);
    lines
}

fn add_polygon(rings: Vec<Vec<P>>, opts: &ShapeOptions, out: &mut Vec<Part>) -> R<()> {
    let mut rings: Vec<Vec<P>> = rings
        .into_iter()
        .map(|r| {
            r.into_iter()
                .map(|p| finite(p, opts.cartesian))
                .collect::<R<Vec<P>>>()
        })
        .collect::<R<_>>()?;
    if opts.lenient {
        let mut it = rings.into_iter();
        if let Some(shell) = it.next() {
            out.push(Part::Polygon {
                shell,
                holes: it.collect(),
            });
        }
        return Ok(());
    }
    if !opts.cartesian {
        for ring in &mut rings {
            for p in ring.iter_mut() {
                check_lat(p.1)?;
                p.0 = normalize_lon(p.0);
                check_lon(p.0)?;
            }
        }
    }
    for ring in &rings {
        if ring_self_intersects(ring) {
            let p = ring[0];
            return Err(format!(
                "Self-intersection at or near point [{},{}]",
                p.0, p.1
            ));
        }
    }
    let mut it = rings.into_iter();
    let Some(shell) = it.next() else {
        return Ok(());
    };
    let holes: Vec<Vec<P>> = it.collect();
    let crosses = !opts.cartesian
        && std::iter::once(&shell)
            .chain(holes.iter())
            .any(|r| r.windows(2).any(|w| (w[1].0 - w[0].0).abs() > 180.0));
    if crosses {
        let poly = Polygon {
            exterior: shell.iter().map(|p| Coord2D::new(p.0, p.1)).collect(),
            holes: holes
                .iter()
                .map(|h| h.iter().map(|p| Coord2D::new(p.0, p.1)).collect())
                .collect(),
        };
        for piece in split_polygon_dateline(&poly) {
            let conv = |r: &Vec<Coord2D>| r.iter().map(|c| (c.x, c.y)).collect::<Vec<P>>();
            out.push(Part::Polygon {
                shell: conv(&piece.exterior),
                holes: piece.holes.iter().map(conv).collect(),
            });
        }
    } else {
        out.push(Part::Polygon { shell, holes });
    }
    Ok(())
}

fn flatten(g: Geo, opts: &ShapeOptions, out: &mut Vec<Part>) -> R<()> {
    match g {
        Geo::Empty => {}
        Geo::Point((x, y)) => {
            let (x, y) = finite((x, y), opts.cartesian)?;
            if opts.cartesian || opts.lenient {
                out.push(Part::Point((x, y)));
            } else if opts.for_index {
                let (nx, ny) = normalize_point(x, y);
                check_lat(ny)?;
                check_lon(nx)?;
                out.push(Part::Point((nx, ny)));
            } else {
                check_lat(y)?;
                check_lon(x)?;
                out.push(Part::Point((x, y)));
            }
        }
        Geo::MultiPoint(points) => {
            for p in points {
                flatten(Geo::Point(p), opts, out)?;
            }
        }
        Geo::Line(points) => {
            let points: Vec<P> = points
                .into_iter()
                .map(|p| finite(p, opts.cartesian))
                .collect::<R<_>>()?;
            if opts.cartesian || opts.lenient {
                out.push(Part::Line(points));
                return Ok(());
            }
            for p in &points {
                check_lat(p.1)?;
            }
            let points: Vec<P> = points
                .into_iter()
                .map(|p| (normalize_lon(p.0), p.1))
                .collect();
            for p in &points {
                check_lon(p.0)?;
            }
            for l in split_line(&points) {
                out.push(Part::Line(l));
            }
        }
        Geo::MultiLine(lines) => {
            for l in lines {
                flatten(Geo::Line(l), opts, out)?;
            }
        }
        Geo::Polygon(rings) => add_polygon(rings, opts, out)?,
        Geo::MultiPolygon(polys) => {
            for p in polys {
                add_polygon(p, opts, out)?;
            }
        }
        Geo::Envelope(ul, lr) => {
            let (ul, lr) = (finite(ul, opts.cartesian)?, finite(lr, opts.cartesian)?);
            if !opts.cartesian && !opts.lenient {
                check_lat(ul.1)?;
                check_lat(lr.1)?;
                check_lon(ul.0)?;
                check_lon(lr.0)?;
            }
            if lr.1 > ul.1 && !opts.lenient {
                return Err(format!("max lat [{}] must be >= min lat [{}]", ul.1, lr.1));
            }
            out.push(Part::Rect {
                min_x: ul.0,
                max_x: lr.0,
                min_y: lr.1,
                max_y: ul.1,
            });
        }
        Geo::Circle(center, radius) => {
            if opts.for_index {
                return Err("CIRCLE geometry is not supported".to_owned());
            }
            let center = finite(center, opts.cartesian)?;
            if !opts.cartesian && !opts.lenient {
                check_lat(center.1)?;
                check_lon(center.0)?;
            }
            if radius.is_nan() || radius < 0.0 {
                return Err(format!("radius must be bigger than 0, got {radius}"));
            }
            out.push(Part::Circle { center, radius });
        }
        Geo::Collection(items) => {
            for g in items {
                flatten(g, opts, out)?;
            }
        }
    }
    Ok(())
}

/// Parses a GeoJSON object or a WKT string into parts.
///
/// # Errors
/// The reason OpenSearch gives for a shape it refuses.
pub fn parse_shape(text: &str, opts: &ShapeOptions) -> Result<Vec<Part>, String> {
    let trimmed = text.trim_start();
    let geo = if trimmed.starts_with('{') {
        let v: Value =
            serde_json::from_str(trimmed).map_err(|e| format!("invalid GeoJSON: {e}"))?;
        geo_from_json(&v, opts, 0)?
    } else {
        geo_from_wkt(trimmed, opts)?
    };
    let mut out = Vec::new();
    flatten(geo, opts, &mut out)?;
    Ok(out)
}

/// Parses the shape of a query: circles are kept and the parts are cut at the date line.
///
/// # Errors
/// The reason OpenSearch gives for a shape it refuses.
pub fn parse_query_shape(text: &str, cartesian: bool) -> Result<Vec<Part>, String> {
    let mut opts = ShapeOptions::query(cartesian);
    opts.for_index = true;
    // A circle is parsed as a circle first; the index preparation refuses it.
    let trimmed = text.trim_start();
    let geo = if trimmed.starts_with('{') {
        let v: Value =
            serde_json::from_str(trimmed).map_err(|e| format!("invalid GeoJSON: {e}"))?;
        geo_from_json(&v, &opts, 0)?
    } else {
        geo_from_wkt(trimmed, &opts)?
    };
    let mut out = Vec::new();
    flatten_query(geo, &opts, &mut out)?;
    Ok(out)
}

fn flatten_query(g: Geo, opts: &ShapeOptions, out: &mut Vec<Part>) -> R<()> {
    match g {
        Geo::Circle(..) => {
            let mut q = *opts;
            q.for_index = false;
            flatten(g, &q, out)
        }
        Geo::Collection(items) => {
            for g in items {
                flatten_query(g, opts, out)?;
            }
            Ok(())
        }
        Geo::Point(_) | Geo::MultiPoint(_) => {
            let mut q = *opts;
            q.for_index = false;
            flatten(g, &q, out)
        }
        other => flatten(other, opts, out),
    }
}

/// The parts of a stored value: GeoJSON of older segments or the canonical text of the mapper.
#[must_use]
pub fn parts_of_stored(text: &str, cartesian: bool) -> Option<Vec<Part>> {
    let opts = ShapeOptions {
        cartesian,
        right_handed: true,
        coerce: true,
        ignore_z: true,
        for_index: false,
        lenient: true,
    };
    let trimmed = text.trim_start();
    let geo = if trimmed.starts_with('{') {
        geo_from_json(&serde_json::from_str::<Value>(trimmed).ok()?, &opts, 0).ok()?
    } else {
        geo_from_wkt(trimmed, &opts).ok()?
    };
    let mut out = Vec::new();
    flatten(geo, &opts, &mut out).ok()?;
    Some(out)
}

/// Canonical text of parts: what the mapper stores and `parts_of_stored` reads back.
#[must_use]
pub fn canonical_text(parts: &[Part]) -> String {
    use std::fmt::Write;
    fn pts(out: &mut String, p: &[P]) {
        for (i, (x, y)) in p.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{x} {y}");
        }
    }
    let mut items = Vec::with_capacity(parts.len());
    for part in parts {
        let mut s = String::new();
        match part {
            Part::Point((x, y)) => {
                let _ = write!(s, "POINT ({x} {y})");
            }
            Part::Line(l) => {
                s.push_str("LINESTRING (");
                pts(&mut s, l);
                s.push(')');
            }
            Part::Polygon { shell, holes } => {
                s.push_str("POLYGON ((");
                pts(&mut s, shell);
                s.push(')');
                for h in holes {
                    s.push_str(", (");
                    pts(&mut s, h);
                    s.push(')');
                }
                s.push(')');
            }
            Part::Rect {
                min_x,
                max_x,
                min_y,
                max_y,
            } => {
                let _ = write!(s, "BBOX ({min_x}, {max_x}, {max_y}, {min_y})");
            }
            Part::Circle { .. } => {}
        }
        items.push(s);
    }
    if items.len() == 1 {
        return items.remove(0);
    }
    format!("GEOMETRYCOLLECTION ({})", items.join(", "))
}

/// Parses a shape for indexing.
///
/// # Errors
/// The reason OpenSearch gives for a shape it refuses.
pub fn parse_for_index(text: &str, opts: &ShapeOptions) -> Result<Vec<Part>, String> {
    let mut o = *opts;
    o.for_index = true;
    parse_shape(text, &o)
}

/// Reads the object of an `indexed_shape`.
///
/// # Errors
/// The reason the object is refused.
pub fn parse_lookup(raw: &str) -> Result<super::ShapeLookup, String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("invalid indexed_shape: {e}"))?;
    let get = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_owned);
    let Some(id) = get("id") else {
        return Err("[indexed_shape] requires an [id]".to_owned());
    };
    Ok(super::ShapeLookup {
        index: get("index").unwrap_or_else(|| "shapes".to_owned()),
        id,
        path: get("path"),
        routing: get("routing"),
    })
}
