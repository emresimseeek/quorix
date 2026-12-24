//! Query side: the relations of Lucene `Component2D` (point, rectangle, line, polygon, circle)
//! evaluated on the decoded triangles of a document.

use super::quant::Coder;
use super::tess::{Tri, TriKind};
use super::{P, Part};

/// Spatial relation of a shape query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Relation {
    /// Some triangle of the document intersects the query shape.
    Intersects,
    /// No triangle intersects the query shape.
    Disjoint,
    /// All triangles lie within the query shape.
    Within,
    /// The document shape contains the query shape.
    Contains,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Wr {
    Candidate,
    NotWithin,
    Disjoint,
}

/// A triangle decoded to coordinates.
struct D {
    kind: TriKind,
    a: P,
    b: P,
    c: P,
    ab: bool,
    bc: bool,
    ca: bool,
    bbox: [f64; 4],
}

fn orient(a: P, b: P, c: P) -> i32 {
    let v1 = (b.0 - a.0) * (c.1 - a.1);
    let v2 = (c.0 - a.0) * (b.1 - a.1);
    if v1 > v2 {
        1
    } else if v1 < v2 {
        -1
    } else {
        0
    }
}

fn cross_with_boundary(a1: P, b1: P, a2: P, b2: P) -> bool {
    orient(a2, b2, a1) * orient(a2, b2, b1) <= 0 && orient(a1, b1, a2) * orient(a1, b1, b2) <= 0
}

fn cross_strict(a1: P, b1: P, a2: P, b2: P) -> bool {
    orient(a2, b2, a1) * orient(a2, b2, b1) < 0 && orient(a1, b1, a2) * orient(a1, b1, b2) < 0
}

fn crosses(a1: P, b1: P, a2: P, b2: P, boundary: bool) -> bool {
    if boundary {
        cross_with_boundary(a1, b1, a2, b2)
    } else {
        cross_strict(a1, b1, a2, b2)
    }
}

/// `[min_x, max_x, min_y, max_y]` boxes.
fn disjoint_box(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[3] < b[2] || a[2] > b[3] || a[1] < b[0] || a[0] > b[1]
}

fn within_box(inner: &[f64; 4], outer: &[f64; 4]) -> bool {
    outer[2] <= inner[2] && outer[3] >= inner[3] && outer[0] <= inner[0] && outer[1] >= inner[1]
}

fn in_box(p: P, b: &[f64; 4]) -> bool {
    p.0 >= b[0] && p.0 <= b[1] && p.1 >= b[2] && p.1 <= b[3]
}

fn point_in_triangle(bbox: &[f64; 4], p: P, a: P, b: P, c: P) -> bool {
    if !in_box(p, bbox) {
        return false;
    }
    let (o1, o2) = (orient(p, a, b), orient(p, b, c));
    if o1 == 0 || o2 == 0 || (o1 < 0) == (o2 < 0) {
        let o3 = orient(p, c, a);
        return o3 == 0 || ((o3 < 0) == (o2 < 0 || o1 < 0));
    }
    false
}

#[derive(Clone)]
struct Edges {
    e: Vec<[f64; 4]>,
    first: P,
}

impl Edges {
    fn new(points: &[P]) -> Self {
        Self {
            e: points.windows(2).map(|w| [w[0].0, w[0].1, w[1].0, w[1].1]).collect(),
            first: points.first().copied().unwrap_or((0.0, 0.0)),
        }
    }

    fn outside(e: &[f64; 4], b: &[f64; 4]) -> bool {
        (e[1] < b[2] && e[3] < b[2])
            || (e[1] > b[3] && e[3] > b[3])
            || (e[0] < b[0] && e[2] < b[0])
            || (e[0] > b[1] && e[2] > b[1])
    }

    fn crosses_line(&self, bb: &[f64; 4], a: P, b: P, boundary: bool) -> bool {
        self.e.iter().any(|e| {
            !Self::outside(e, bb) && crosses((e[0], e[1]), (e[2], e[3]), a, b, boundary)
        })
    }

    fn crosses_triangle(&self, bb: &[f64; 4], a: P, b: P, c: P, boundary: bool) -> bool {
        self.e.iter().any(|e| {
            if Self::outside(e, bb) {
                return false;
            }
            let (d, f) = ((e[0], e[1]), (e[2], e[3]));
            crosses(d, f, a, b, boundary)
                || crosses(d, f, b, c, boundary)
                || crosses(d, f, c, a, boundary)
        })
    }

    fn point_on_line(&self, x: f64, y: f64) -> bool {
        self.e.iter().any(|e| {
            let outside =
                (e[1] < y && e[3] < y) || (e[1] > y && e[3] > y) || (e[0] < x && e[2] < x) || (e[0] > x && e[2] > x);
            !outside && orient((e[0], e[1]), (e[2], e[3]), (x, y)) == 0
        })
    }

    /// Point on an edge, or inside by the crossing parity.
    fn pnpoly(&self, x: f64, y: f64) -> bool {
        let mut inside = false;
        for e in &self.e {
            let (x1, y1, x2, y2) = (e[0], e[1], e[2], e[3]);
            if (y == y1 && y == y2) || ((y <= y1 && y >= y2) != (y >= y1 && y <= y2)) {
                if (x == x1 && x == x2)
                    || (((x <= x1 && x >= x2) != (x >= x1 && x <= x2))
                        && orient((x1, y1), (x2, y2), (x, y)) == 0)
                {
                    return true;
                }
                if (y1 > y) != (y2 > y) {
                    inside ^= x < (x2 - x1) * (y - y1) / (y2 - y1) + x1;
                }
            }
        }
        inside
    }
}

#[derive(Clone)]
struct Circ {
    cx: f64,
    cy: f64,
    cartesian: bool,
    /// Squared radius, or the haversine sort key.
    key: f64,
    bb: [f64; 4],
    crosses: bool,
}

const EARTH_RADIUS: f64 = 6_371_008.771_4;

impl Circ {
    fn geo(cx: f64, cy: f64, radius_m: f64) -> Self {
        let r = radius_m / EARTH_RADIUS;
        let (min_lat, max_lat) = ((cy.to_radians() - r).to_degrees(), (cy.to_radians() + r).to_degrees());
        let (mut lo, mut hi, mut crosses) = (-180.0, 180.0, false);
        if min_lat > -90.0 && max_lat < 90.0 {
            let ratio = r.sin() / cy.to_radians().cos().abs().max(f64::MIN_POSITIVE);
            if ratio < 1.0 {
                let d = ratio.asin().to_degrees();
                lo = cx - d;
                hi = cx + d;
                if lo < -180.0 {
                    lo += 360.0;
                    crosses = true;
                }
                if hi > 180.0 {
                    hi -= 360.0;
                    crosses = true;
                }
            }
        }
        let key = (r / 2.0).sin().powi(2);
        let bb = [lo, hi, min_lat.max(-90.0), max_lat.min(90.0)];
        Self { cx, cy, cartesian: false, key, bb, crosses }
    }

    fn xy(cx: f64, cy: f64, radius: f64) -> Self {
        Self {
            cx,
            cy,
            cartesian: true,
            key: radius * radius,
            bb: [cx - radius, cx + radius, cy - radius, cy + radius],
            crosses: false,
        }
    }

    fn boxes(&self) -> Vec<[f64; 4]> {
        if self.crosses {
            vec![[self.bb[0], 180.0, self.bb[2], self.bb[3]], [-180.0, self.bb[1], self.bb[2], self.bb[3]]]
        } else {
            vec![self.bb]
        }
    }

    fn contains(&self, x: f64, y: f64) -> bool {
        if !self.boxes().iter().any(|b| in_box((x, y), b)) {
            return false;
        }
        if self.cartesian {
            let (dx, dy) = (x - self.cx, y - self.cy);
            return dx * dx + dy * dy <= self.key;
        }
        let (x1, x2) = (y.to_radians(), self.cy.to_radians());
        let h1 = (1.0 - (x1 - x2).cos()) / 2.0;
        let h2 = (1.0 - ((x - self.cx).to_radians()).cos()) / 2.0;
        h1 + x1.cos() * x2.cos() * h2 <= self.key
    }

    fn disjoint(&self, b: &[f64; 4]) -> bool {
        self.boxes().iter().all(|c| disjoint_box(c, b))
    }

    fn proj(&self, cx: f64, a: P, b: P) -> bool {
        let (apx, apy) = (cx - a.0, self.cy - a.1);
        let (abx, aby) = (b.0 - a.0, b.1 - a.1);
        let mag = abx * abx + aby * aby;
        if mag == 0.0 {
            return false;
        }
        let dist = (apx * abx + apy * aby) / mag;
        if dist.is_nan() || !(0.0..=1.0).contains(&dist) {
            return false;
        }
        let (px, py) = (a.0 + abx * dist, a.1 + aby * dist);
        px >= a.0.min(b.0) && px <= a.0.max(b.0) && py >= a.1.min(b.1) && py <= a.1.max(b.1) && self.contains(px, py)
    }

    fn intersects_line(&self, a: P, b: P) -> bool {
        if self.proj(self.cx, a, b) {
            return true;
        }
        if self.crosses && !self.cartesian {
            let c = if self.cx > 0.0 { self.cx - 360.0 } else { self.cx + 360.0 };
            return self.proj(c, a, b);
        }
        false
    }

    fn bbox(&self) -> [f64; 4] {
        if self.crosses { [-180.0, 180.0, self.bb[2], self.bb[3]] } else { self.bb }
    }
}

#[derive(Clone)]
struct Poly {
    edges: Edges,
    bb: [f64; 4],
    holes: Vec<Poly>,
}

fn bbox_of(points: &[P]) -> [f64; 4] {
    let mut b = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
    for p in points {
        b = [b[0].min(p.0), b[1].max(p.0), b[2].min(p.1), b[3].max(p.1)];
    }
    b
}

impl Poly {
    fn new(shell: &[P], holes: &[Vec<P>]) -> Self {
        Self {
            edges: Edges::new(shell),
            bb: bbox_of(shell),
            holes: holes.iter().map(|h| Self::new(h, &[])).collect(),
        }
    }

    fn contains(&self, x: f64, y: f64) -> bool {
        in_box((x, y), &self.bb)
            && self.edges.pnpoly(x, y)
            && !self.holes.iter().any(|h| h.contains(x, y))
    }
}

#[derive(Clone)]
enum Comp {
    Point(P),
    Rect([f64; 4]),
    Line(Edges, [f64; 4]),
    Poly(Poly),
    Circle(Circ),
}

impl Comp {
    fn bbox(&self) -> [f64; 4] {
        match self {
            Self::Point(p) => [p.0, p.0, p.1, p.1],
            Self::Rect(b) | Self::Line(_, b) => *b,
            Self::Poly(p) => p.bb,
            Self::Circle(c) => c.bbox(),
        }
    }

    fn contains(&self, p: P) -> bool {
        match self {
            Self::Point(q) => *q == p,
            Self::Rect(b) => in_box(p, b),
            Self::Line(e, b) => in_box(p, b) && e.point_on_line(p.0, p.1),
            Self::Poly(poly) => poly.contains(p.0, p.1),
            Self::Circle(c) => c.contains(p.0, p.1),
        }
    }

    fn rect_edges_intersect(r: &[f64; 4], a: P, b: P) -> bool {
        if a.0.max(b.0) < r[0] || a.0.min(b.0) > r[1] || a.1.min(b.1) > r[3] || a.1.max(b.1) < r[2] {
            return false;
        }
        let (min_x, max_x, min_y, max_y) = (r[0], r[1], r[2], r[3]);
        cross_with_boundary(a, b, (min_x, max_y), (max_x, max_y))
            || cross_with_boundary(a, b, (max_x, max_y), (max_x, min_y))
            || cross_with_boundary(a, b, (max_x, min_y), (min_x, min_y))
            || cross_with_boundary(a, b, (min_x, min_y), (min_x, max_y))
    }

    fn intersects_line(&self, d: &D) -> bool {
        if disjoint_box(&self.bbox(), &d.bbox) {
            return false;
        }
        let (a, b) = (d.a, d.b);
        match self {
            Self::Point(p) => in_box(*p, &d.bbox) && orient(a, b, *p) == 0,
            Self::Rect(r) => in_box(a, r) || in_box(b, r) || Self::rect_edges_intersect(r, a, b),
            Self::Line(e, _) => e.crosses_line(&d.bbox, a, b, true),
            Self::Poly(p) => {
                (p.contains(a.0, a.1) || p.contains(b.0, b.1) || p.edges.crosses_line(&d.bbox, a, b, true))
                    && !p.holes.iter().any(|h| Self::Poly(h.clone()).contains_line(d))
            }
            Self::Circle(c) => c.contains(a.0, a.1) || c.contains(b.0, b.1) || c.intersects_line(a, b),
        }
    }

    fn intersects_triangle(&self, d: &D) -> bool {
        if disjoint_box(&self.bbox(), &d.bbox) {
            return false;
        }
        let (a, b, c) = (d.a, d.b, d.c);
        match self {
            Self::Point(p) => point_in_triangle(&d.bbox, *p, a, b, c),
            Self::Rect(r) => {
                in_box(a, r)
                    || in_box(b, r)
                    || in_box(c, r)
                    || point_in_triangle(&d.bbox, (r[0], r[2]), a, b, c)
                    || Self::rect_edges_intersect(r, a, b)
                    || Self::rect_edges_intersect(r, b, c)
                    || Self::rect_edges_intersect(r, c, a)
            }
            Self::Line(e, _) => {
                point_in_triangle(&d.bbox, e.first, a, b, c) || e.crosses_triangle(&d.bbox, a, b, c, true)
            }
            Self::Poly(p) => {
                (p.contains(a.0, a.1)
                    || p.contains(b.0, b.1)
                    || p.contains(c.0, c.1)
                    || point_in_triangle(&d.bbox, p.edges.first, a, b, c)
                    || p.edges.crosses_triangle(&d.bbox, a, b, c, true))
                    && !p.holes.iter().any(|h| Self::Poly(h.clone()).contains_triangle(d))
            }
            Self::Circle(ci) => {
                ci.contains(a.0, a.1)
                    || ci.contains(b.0, b.1)
                    || ci.contains(c.0, c.1)
                    || point_in_triangle(&d.bbox, (ci.cx, ci.cy), a, b, c)
                    || ci.intersects_line(a, b)
                    || ci.intersects_line(b, c)
                    || ci.intersects_line(c, a)
            }
        }
    }

    fn contains_line(&self, d: &D) -> bool {
        match self {
            Self::Point(_) | Self::Line(..) => false,
            Self::Rect(r) => within_box(&d.bbox, r),
            Self::Poly(p) => {
                if disjoint_box(&p.bb, &d.bbox) {
                    return false;
                }
                p.contains(d.a.0, d.a.1)
                    && p.contains(d.b.0, d.b.1)
                    && !p.edges.crosses_line(&d.bbox, d.a, d.b, false)
                    && !p.holes.iter().any(|h| Self::Poly(h.clone()).intersects_line(d))
            }
            Self::Circle(c) => {
                !c.disjoint(&d.bbox) && c.contains(d.a.0, d.a.1) && c.contains(d.b.0, d.b.1)
            }
        }
    }

    fn contains_triangle(&self, d: &D) -> bool {
        match self {
            Self::Point(_) | Self::Line(..) => false,
            Self::Rect(r) => within_box(&d.bbox, r),
            Self::Poly(p) => {
                if disjoint_box(&p.bb, &d.bbox) {
                    return false;
                }
                p.contains(d.a.0, d.a.1)
                    && p.contains(d.b.0, d.b.1)
                    && p.contains(d.c.0, d.c.1)
                    && !p.edges.crosses_triangle(&d.bbox, d.a, d.b, d.c, false)
                    && !p.holes.iter().any(|h| Self::Poly(h.clone()).intersects_triangle(d))
            }
            Self::Circle(c) => {
                !c.disjoint(&d.bbox)
                    && c.contains(d.a.0, d.a.1)
                    && c.contains(d.b.0, d.b.1)
                    && c.contains(d.c.0, d.c.1)
            }
        }
    }

    fn within_point(&self, p: P) -> Wr {
        match self {
            Self::Point(q) => {
                if *q == p { Wr::Candidate } else { Wr::Disjoint }
            }
            _ => {
                if self.contains(p) { Wr::NotWithin } else { Wr::Disjoint }
            }
        }
    }

    fn within_line(&self, d: &D) -> Wr {
        match self {
            Self::Point(_) => {
                if self.intersects_line(d) { Wr::Candidate } else { Wr::Disjoint }
            }
            Self::Line(e, _) => {
                if d.ab && self.intersects_line(d) { Wr::NotWithin } else { let _ = e; Wr::Disjoint }
            }
            Self::Rect(_) | Self::Poly(_) | Self::Circle(_) => {
                if disjoint_box(&self.bbox(), &d.bbox) {
                    return Wr::Disjoint;
                }
                if self.contains(d.a) || self.contains(d.b) {
                    return Wr::NotWithin;
                }
                if d.ab && self.edge_crosses(d, d.a, d.b) {
                    return Wr::NotWithin;
                }
                Wr::Disjoint
            }
        }
    }

    /// An edge of the query shape touches the segment.
    fn edge_crosses(&self, d: &D, a: P, b: P) -> bool {
        match self {
            Self::Rect(r) => Self::rect_edges_intersect(r, a, b),
            Self::Poly(p) => p.edges.crosses_line(&d.bbox, a, b, true),
            Self::Line(e, _) => e.crosses_line(&d.bbox, a, b, true),
            Self::Circle(c) => c.intersects_line(a, b),
            Self::Point(_) => false,
        }
    }

    fn within_triangle(&self, d: &D) -> Wr {
        if let Self::Point(p) = self {
            return if point_in_triangle(&d.bbox, *p, d.a, d.b, d.c) { Wr::Candidate } else { Wr::Disjoint };
        }
        if disjoint_box(&self.bbox(), &d.bbox) {
            return Wr::Disjoint;
        }
        let (a, b, c) = (d.a, d.b, d.c);
        let is_line = matches!(self, Self::Line(..));
        if !is_line && (self.contains(a) || self.contains(b) || self.contains(c)) {
            return Wr::NotWithin;
        }
        if let Self::Circle(ci) = self {
            if (d.ab && ci.intersects_line(a, b)) || (d.bc && ci.intersects_line(b, c)) || (d.ca && ci.intersects_line(c, a)) {
                return Wr::NotWithin;
            }
            let center = (ci.cx, ci.cy);
            return if point_in_triangle(&d.bbox, center, a, b, c) { Wr::Candidate } else { Wr::Disjoint };
        }
        let mut relation = Wr::Disjoint;
        for (flag, p, q) in [(d.ab, a, b), (d.bc, b, c), (d.ca, c, a)] {
            if self.edge_crosses(d, p, q) {
                if flag {
                    return Wr::NotWithin;
                }
                relation = Wr::Candidate;
            }
        }
        if relation == Wr::Candidate {
            return relation;
        }
        let probe = match self {
            Self::Rect(r) => (r[0], r[2]),
            Self::Line(e, _) => e.first,
            Self::Poly(p) => p.edges.first,
            _ => (0.0, 0.0),
        };
        if point_in_triangle(&d.bbox, probe, a, b, c) { Wr::Candidate } else { relation }
    }
}

/// A query shape ready to be related to documents.
#[derive(Clone)]
pub struct QueryShape {
    comps: Vec<Comp>,
    coder: Coder,
}

impl QueryShape {
    /// Builds the components of the parts of a query shape.
    ///
    /// # Errors
    /// A part Lucene refuses to build.
    pub fn new(parts: &[Part], coder: Coder) -> Result<Self, String> {
        let mut comps = Vec::new();
        for part in parts {
            match part {
                Part::Point(p) => {
                    comps.push(Comp::Point(if coder.cartesian {
                        *p
                    } else {
                        // The query floors the point first, the component then rounds it up.
                        let (fx, fy) = (coder.dec_x(coder.enc_x(p.0)), coder.dec_y(coder.enc_y(p.1)));
                        (
                            if fx == 180.0 { fx } else { coder.quantize_x_ceil(fx) },
                            if fy == 90.0 { fy } else { coder.quantize_y_ceil(fy) },
                        )
                    }));
                }
                Part::Line(points) => comps.push(Comp::Line(Edges::new(points), bbox_of(points))),
                Part::Polygon { shell, holes } => comps.push(Comp::Poly(Poly::new(shell, holes))),
                Part::Rect { min_x, max_x, min_y, max_y } => {
                    if coder.cartesian {
                        comps.push(Comp::Rect([*min_x, *max_x, *min_y, *max_y]));
                        continue;
                    }
                    let (mut lo, mut crosses) = (*min_x, min_x > max_x);
                    if lo == 180.0 && crosses {
                        lo = -180.0;
                        crosses = false;
                    }
                    let q_min_y = coder.dec_y(coder.enc_y_ceil(*min_y));
                    let q_max_y = coder.dec_y(coder.enc_y(*max_y));
                    let q_min_x = coder.dec_x(coder.enc_x_ceil(lo));
                    let q_max_x = coder.dec_x(coder.enc_x(*max_x));
                    if crosses {
                        let max_incl = coder.dec_x(coder.enc_x(180.0));
                        comps.push(Comp::Rect([-180.0, q_max_x, q_min_y, q_max_y]));
                        comps.push(Comp::Rect([q_min_x, max_incl, q_min_y, q_max_y]));
                    } else {
                        comps.push(Comp::Rect([q_min_x, q_max_x, q_min_y, q_max_y]));
                    }
                }
                Part::Circle { center, radius } => comps.push(Comp::Circle(if coder.cartesian {
                    Circ::xy(center.0, center.1, *radius)
                } else {
                    Circ::geo(center.0, center.1, *radius)
                })),
            }
        }
        if comps.is_empty() {
            return Err("geometries must not be empty".to_owned());
        }
        Ok(Self { comps, coder })
    }

    /// Bounding box `[min_x, max_x, min_y, max_y]` of the whole shape.
    #[must_use]
    pub fn bbox(&self) -> [f64; 4] {
        self.comps.iter().fold(
            [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY],
            |b, c| {
                let c = c.bbox();
                [b[0].min(c[0]), b[1].max(c[1]), b[2].min(c[2]), b[3].max(c[3])]
            },
        )
    }

    /// Whether the shape is a single line or point (the only shapes `within` refuses).
    #[must_use]
    pub fn has_only_lines_or_points(&self) -> bool {
        self.comps.iter().all(|c| matches!(c, Comp::Line(..) | Comp::Point(_)))
    }

    fn decode(&self, t: &Tri) -> D {
        let c = self.coder;
        let pt = |i: usize| (c.dec_x(t.v[i].0), c.dec_y(t.v[i].1));
        let (a, b, cc) = (pt(0), pt(1), pt(2));
        D {
            kind: t.kind,
            a,
            b,
            c: cc,
            ab: t.edge[0],
            bc: t.edge[1],
            ca: t.edge[2],
            bbox: [a.0.min(b.0).min(cc.0), a.0.max(b.0).max(cc.0), a.1.min(b.1).min(cc.1), a.1.max(b.1).max(cc.1)],
        }
    }

    /// Relates a decoded point (of a `geo_point` or `xy_point` field) to the shape.
    #[must_use]
    pub fn matches_point(&self, p: P, relation: Relation) -> bool {
        match relation {
            Relation::Intersects | Relation::Within => self.any(|c| c.contains(p)),
            Relation::Disjoint => !self.any(|c| c.contains(p)),
            Relation::Contains => {
                self.comps.len() == 1 && self.comps[0].within_point(p) == Wr::Candidate
            }
        }
    }

    fn any(&self, f: impl Fn(&Comp) -> bool) -> bool {
        self.comps.iter().any(f)
    }

    /// Whether a document with these triangles relates to the shape by `relation`.
    ///
    /// # Errors
    /// `contains` of a shape with several components, which Lucene refuses.
    pub fn matches(&self, tris: &[Tri], relation: Relation) -> Result<bool, String> {
        if tris.is_empty() {
            return Ok(false);
        }
        let decoded: Vec<D> = tris.iter().map(|t| self.decode(t)).collect();
        let intersects = |d: &D| match d.kind {
            TriKind::Point => self.any(|c| c.contains(d.a)),
            TriKind::Line => self.any(|c| c.intersects_line(d)),
            TriKind::Triangle => self.any(|c| c.intersects_triangle(d)),
        };
        Ok(match relation {
            Relation::Intersects => decoded.iter().any(intersects),
            Relation::Disjoint => !decoded.iter().any(intersects),
            Relation::Within => decoded.iter().all(|d| match d.kind {
                TriKind::Point => self.any(|c| c.contains(d.a)),
                TriKind::Line => self.any(|c| c.contains_line(d)),
                TriKind::Triangle => self.any(|c| c.contains_triangle(d)),
            }),
            Relation::Contains => {
                // Several components: the document has to contain every one of them.
                for comp in &self.comps {
                    let mut candidate = false;
                    let mut within = true;
                    for d in &decoded {
                        let r = match d.kind {
                            TriKind::Point => comp.within_point(d.a),
                            TriKind::Line => comp.within_line(d),
                            TriKind::Triangle => comp.within_triangle(d),
                        };
                        match r {
                            Wr::NotWithin => {
                                within = false;
                                break;
                            }
                            Wr::Candidate => candidate = true,
                            Wr::Disjoint => {}
                        }
                    }
                    if !(within && candidate) {
                        return Ok(false);
                    }
                }
                true
            }
        })
    }
}
