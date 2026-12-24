//! Query side: the relations of Lucene 10.6.0 `Component2D` (point, rectangle, line, polygon,
//! circle) backed by an `EdgeTree` interval tree for edges and a `ComponentTree` spatial tree for
//! multi-component shapes, with zero cloning per triangle.

use super::quant::Coder;
use super::tess::{Tri, TriKind};
use super::{P, Part};

/// Relation of a bounding-box cell to a query shape (matches Lucene `PointValues.Relation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellRelation {
    /// Cell is completely disjoint from the query shape.
    Outside,
    /// Cell is completely contained inside the query shape.
    Inside,
    /// Cell may partially overlap the query shape.
    Crosses,
}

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

#[inline]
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

#[inline]
fn cross_with_boundary(a1: P, b1: P, a2: P, b2: P) -> bool {
    orient(a2, b2, a1) * orient(a2, b2, b1) <= 0 && orient(a1, b1, a2) * orient(a1, b1, b2) <= 0
}

#[inline]
fn cross_strict(a1: P, b1: P, a2: P, b2: P) -> bool {
    orient(a2, b2, a1) * orient(a2, b2, b1) < 0 && orient(a1, b1, a2) * orient(a1, b1, b2) < 0
}

#[inline]
fn crosses(a1: P, b1: P, a2: P, b2: P, boundary: bool) -> bool {
    if boundary {
        cross_with_boundary(a1, b1, a2, b2)
    } else {
        cross_strict(a1, b1, a2, b2)
    }
}

/// `[min_x, max_x, min_y, max_y]` boxes.
#[inline]
fn disjoint_box(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[3] < b[2] || a[2] > b[3] || a[1] < b[0] || a[0] > b[1]
}

#[inline]
fn within_box(inner: &[f64; 4], outer: &[f64; 4]) -> bool {
    outer[2] <= inner[2] && outer[3] >= inner[3] && outer[0] <= inner[0] && outer[1] >= inner[1]
}

#[inline]
fn in_box(p: P, b: &[f64; 4]) -> bool {
    p.0 >= b[0] && p.0 <= b[1] && p.1 >= b[2] && p.1 <= b[3]
}

#[inline]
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

// ---------------------------------------------------------------------------
// EdgeTree (port of Apache Lucene 10.6.0 `org.apache.lucene.geo.EdgeTree`)
// ---------------------------------------------------------------------------

const PN_FALSE: u8 = 0x00;
const PN_TRUE: u8 = 0x01;
const PN_ON_EDGE: u8 = 0x02;

#[derive(Clone, Copy)]
struct EdgeNode {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    /// Min Y of this edge.
    low: f64,
    /// Max Y of this edge or any descendant.
    max: f64,
    left: u32,
    right: u32,
}

const NONE: u32 = u32::MAX;

#[derive(Clone)]
struct EdgeTree {
    nodes: Vec<EdgeNode>,
    root: u32,
    first: P,
}

impl EdgeTree {
    fn new(points: &[P]) -> Self {
        let first = points.first().copied().unwrap_or((0.0, 0.0));
        if points.len() < 2 {
            return Self {
                nodes: Vec::new(),
                root: NONE,
                first,
            };
        }
        let mut nodes: Vec<EdgeNode> = points
            .windows(2)
            .map(|w| {
                let (x1, y1) = w[0];
                let (x2, y2) = w[1];
                EdgeNode {
                    x1,
                    y1,
                    x2,
                    y2,
                    low: y1.min(y2),
                    max: y1.max(y2),
                    left: NONE,
                    right: NONE,
                }
            })
            .collect();
        nodes.sort_by(|a, b| {
            a.low
                .total_cmp(&b.low)
                .then_with(|| a.max.total_cmp(&b.max))
        });
        let len = nodes.len();
        let root = Self::build(&mut nodes, 0, len);
        Self { nodes, root, first }
    }

    fn build(nodes: &mut [EdgeNode], low: usize, high_excl: usize) -> u32 {
        if low >= high_excl {
            return NONE;
        }
        let mid = (low + high_excl - 1) >> 1;
        let left = Self::build(nodes, low, mid);
        let right = Self::build(nodes, mid + 1, high_excl);
        let mut max_y = nodes[mid].max;
        if left != NONE {
            max_y = max_y.max(nodes[left as usize].max);
        }
        if right != NONE {
            max_y = max_y.max(nodes[right as usize].max);
        }
        nodes[mid].left = left;
        nodes[mid].right = right;
        nodes[mid].max = max_y;
        mid as u32
    }

    fn pnpoly(&self, x: f64, y: f64) -> bool {
        self.root != NONE && self.pnpoly_node(self.root, x, y) > PN_FALSE
    }

    fn pnpoly_node(&self, idx: u32, x: f64, y: f64) -> u8 {
        let n = &self.nodes[idx as usize];
        let mut res = PN_FALSE;
        if y <= n.max {
            if (y == n.y1 && y == n.y2) || ((y <= n.y1 && y >= n.y2) != (y >= n.y1 && y <= n.y2)) {
                if (x == n.x1 && x == n.x2)
                    || (((x <= n.x1 && x >= n.x2) != (x >= n.x1 && x <= n.x2))
                        && orient((n.x1, n.y1), (n.x2, n.y2), (x, y)) == 0)
                {
                    return PN_ON_EDGE;
                }
                if (n.y1 > y) != (n.y2 > y) {
                    res = if x < (n.x2 - n.x1) * (y - n.y1) / (n.y2 - n.y1) + n.x1 {
                        PN_TRUE
                    } else {
                        PN_FALSE
                    };
                }
            }
            if n.left != NONE {
                res ^= self.pnpoly_node(n.left, x, y);
                if (res & PN_ON_EDGE) == PN_ON_EDGE {
                    return PN_ON_EDGE;
                }
            }
            if n.right != NONE && y >= n.low {
                res ^= self.pnpoly_node(n.right, x, y);
                if (res & PN_ON_EDGE) == PN_ON_EDGE {
                    return PN_ON_EDGE;
                }
            }
        }
        res
    }

    fn point_on_line(&self, x: f64, y: f64) -> bool {
        self.root != NONE && self.point_on_line_node(self.root, x, y)
    }

    fn point_on_line_node(&self, idx: u32, x: f64, y: f64) -> bool {
        let n = &self.nodes[idx as usize];
        if y <= n.max {
            let outside = (n.y1 < y && n.y2 < y)
                || (n.y1 > y && n.y2 > y)
                || (n.x1 < x && n.x2 < x)
                || (n.x1 > x && n.x2 > x);
            if !outside && orient((n.x1, n.y1), (n.x2, n.y2), (x, y)) == 0 {
                return true;
            }
            if n.left != NONE && self.point_on_line_node(n.left, x, y) {
                return true;
            }
            if n.right != NONE && y >= n.low && self.point_on_line_node(n.right, x, y) {
                return true;
            }
        }
        false
    }

    fn crosses_line(&self, bb: &[f64; 4], a: P, b: P, boundary: bool) -> bool {
        self.root != NONE && self.crosses_line_node(self.root, bb, a, b, boundary)
    }

    fn crosses_line_node(&self, idx: u32, bb: &[f64; 4], a: P, b: P, boundary: bool) -> bool {
        let n = &self.nodes[idx as usize];
        if bb[2] <= n.max {
            let outside = (n.y1 < bb[2] && n.y2 < bb[2])
                || (n.y1 > bb[3] && n.y2 > bb[3])
                || (n.x1 < bb[0] && n.x2 < bb[0])
                || (n.x1 > bb[1] && n.x2 > bb[1]);
            if !outside && crosses((n.x1, n.y1), (n.x2, n.y2), a, b, boundary) {
                return true;
            }
            if n.left != NONE && self.crosses_line_node(n.left, bb, a, b, boundary) {
                return true;
            }
            if n.right != NONE
                && bb[3] >= n.low
                && self.crosses_line_node(n.right, bb, a, b, boundary)
            {
                return true;
            }
        }
        false
    }

    fn crosses_triangle(&self, bb: &[f64; 4], a: P, b: P, c: P, boundary: bool) -> bool {
        self.root != NONE && self.crosses_triangle_node(self.root, bb, a, b, c, boundary)
    }

    fn crosses_triangle_node(
        &self,
        idx: u32,
        bb: &[f64; 4],
        a: P,
        b: P,
        c: P,
        boundary: bool,
    ) -> bool {
        let n = &self.nodes[idx as usize];
        if bb[2] <= n.max {
            let outside = (n.y1 < bb[2] && n.y2 < bb[2])
                || (n.y1 > bb[3] && n.y2 > bb[3])
                || (n.x1 < bb[0] && n.x2 < bb[0])
                || (n.x1 > bb[1] && n.x2 > bb[1]);
            if !outside {
                let (d, f) = ((n.x1, n.y1), (n.x2, n.y2));
                if crosses(d, f, a, b, boundary)
                    || crosses(d, f, b, c, boundary)
                    || crosses(d, f, c, a, boundary)
                {
                    return true;
                }
            }
            if n.left != NONE && self.crosses_triangle_node(n.left, bb, a, b, c, boundary) {
                return true;
            }
            if n.right != NONE
                && bb[3] >= n.low
                && self.crosses_triangle_node(n.right, bb, a, b, c, boundary)
            {
                return true;
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Component implementations
// ---------------------------------------------------------------------------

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
        let (min_lat, max_lat) = (
            (cy.to_radians() - r).to_degrees(),
            (cy.to_radians() + r).to_degrees(),
        );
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
        Self {
            cx,
            cy,
            cartesian: false,
            key,
            bb,
            crosses,
        }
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

    fn in_boxes(&self, x: f64, y: f64) -> bool {
        if self.crosses {
            in_box((x, y), &[self.bb[0], 180.0, self.bb[2], self.bb[3]])
                || in_box((x, y), &[-180.0, self.bb[1], self.bb[2], self.bb[3]])
        } else {
            in_box((x, y), &self.bb)
        }
    }

    fn contains(&self, x: f64, y: f64) -> bool {
        if !self.in_boxes(x, y) {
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
        if self.crosses {
            disjoint_box(&[self.bb[0], 180.0, self.bb[2], self.bb[3]], b)
                && disjoint_box(&[-180.0, self.bb[1], self.bb[2], self.bb[3]], b)
        } else {
            disjoint_box(&self.bb, b)
        }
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
        px >= a.0.min(b.0)
            && px <= a.0.max(b.0)
            && py >= a.1.min(b.1)
            && py <= a.1.max(b.1)
            && self.contains(px, py)
    }

    fn intersects_line(&self, a: P, b: P) -> bool {
        if self.proj(self.cx, a, b) {
            return true;
        }
        if self.crosses && !self.cartesian {
            let c = if self.cx > 0.0 {
                self.cx - 360.0
            } else {
                self.cx + 360.0
            };
            return self.proj(c, a, b);
        }
        false
    }

    fn bbox(&self) -> [f64; 4] {
        if self.crosses {
            [-180.0, 180.0, self.bb[2], self.bb[3]]
        } else {
            self.bb
        }
    }
}

#[derive(Clone)]
struct Poly {
    edges: EdgeTree,
    bb: [f64; 4],
    holes: Vec<Poly>,
}

fn bbox_of(points: &[P]) -> [f64; 4] {
    let mut b = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for p in points {
        b = [b[0].min(p.0), b[1].max(p.0), b[2].min(p.1), b[3].max(p.1)];
    }
    b
}

impl Poly {
    fn new(shell: &[P], holes: &[Vec<P>]) -> Self {
        Self {
            edges: EdgeTree::new(shell),
            bb: bbox_of(shell),
            holes: holes.iter().map(|h| Self::new(h, &[])).collect(),
        }
    }

    fn contains(&self, x: f64, y: f64) -> bool {
        in_box((x, y), &self.bb)
            && self.edges.pnpoly(x, y)
            && !self.holes.iter().any(|h| h.contains(x, y))
    }

    fn intersects_line(&self, d: &D) -> bool {
        if disjoint_box(&self.bb, &d.bbox) {
            return false;
        }
        let (a, b) = (d.a, d.b);
        (self.contains(a.0, a.1)
            || self.contains(b.0, b.1)
            || self.edges.crosses_line(&d.bbox, a, b, true))
            && !self.holes.iter().any(|h| h.contains_line(d))
    }

    fn intersects_triangle(&self, d: &D) -> bool {
        if disjoint_box(&self.bb, &d.bbox) {
            return false;
        }
        let (a, b, c) = (d.a, d.b, d.c);
        (self.contains(a.0, a.1)
            || self.contains(b.0, b.1)
            || self.contains(c.0, c.1)
            || point_in_triangle(&d.bbox, self.edges.first, a, b, c)
            || self.edges.crosses_triangle(&d.bbox, a, b, c, true))
            && !self.holes.iter().any(|h| h.contains_triangle(d))
    }

    fn contains_line(&self, d: &D) -> bool {
        if disjoint_box(&self.bb, &d.bbox) {
            return false;
        }
        self.contains(d.a.0, d.a.1)
            && self.contains(d.b.0, d.b.1)
            && !self.edges.crosses_line(&d.bbox, d.a, d.b, false)
            && !self.holes.iter().any(|h| h.intersects_line(d))
    }

    fn contains_triangle(&self, d: &D) -> bool {
        if disjoint_box(&self.bb, &d.bbox) {
            return false;
        }
        self.contains(d.a.0, d.a.1)
            && self.contains(d.b.0, d.b.1)
            && self.contains(d.c.0, d.c.1)
            && !self.edges.crosses_triangle(&d.bbox, d.a, d.b, d.c, false)
            && !self.holes.iter().any(|h| h.intersects_triangle(d))
    }
}

#[derive(Clone)]
enum Comp {
    Point(P),
    Rect([f64; 4]),
    Line(EdgeTree, [f64; 4]),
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
        if a.0.max(b.0) < r[0] || a.0.min(b.0) > r[1] || a.1.min(b.1) > r[3] || a.1.max(b.1) < r[2]
        {
            return false;
        }
        let (min_x, max_x, min_y, max_y) = (r[0], r[1], r[2], r[3]);
        cross_with_boundary(a, b, (min_x, max_y), (max_x, max_y))
            || cross_with_boundary(a, b, (max_x, max_y), (max_x, min_y))
            || cross_with_boundary(a, b, (max_x, min_y), (min_x, min_y))
            || cross_with_boundary(a, b, (min_x, min_y), (min_x, max_y))
    }

    fn relate_cell(&self, cell: &[f64; 4]) -> CellRelation {
        if disjoint_box(&self.bbox(), cell) {
            return CellRelation::Outside;
        }
        match self {
            Self::Point(_) | Self::Line(..) => CellRelation::Crosses,
            Self::Rect(r) => {
                if within_box(cell, r) {
                    CellRelation::Inside
                } else {
                    CellRelation::Crosses
                }
            }
            Self::Circle(c) => {
                if c.contains(cell[0], cell[2])
                    && c.contains(cell[1], cell[2])
                    && c.contains(cell[0], cell[3])
                    && c.contains(cell[1], cell[3])
                {
                    CellRelation::Inside
                } else {
                    CellRelation::Crosses
                }
            }
            Self::Poly(p) => {
                let (min_x, max_x, min_y, max_y) = (cell[0], cell[1], cell[2], cell[3]);
                let all_in = p.contains(min_x, min_y)
                    && p.contains(max_x, min_y)
                    && p.contains(min_x, max_y)
                    && p.contains(max_x, max_y);
                if !all_in {
                    return CellRelation::Crosses;
                }
                let edges = [
                    ((min_x, min_y), (max_x, min_y)),
                    ((max_x, min_y), (max_x, max_y)),
                    ((max_x, max_y), (min_x, max_y)),
                    ((min_x, max_y), (min_x, min_y)),
                ];
                let crosses_shell = edges
                    .iter()
                    .any(|&(a, b)| p.edges.crosses_line(cell, a, b, true));
                if crosses_shell {
                    return CellRelation::Crosses;
                }
                let hits_hole = p.holes.iter().any(|h| !disjoint_box(&h.bb, cell));
                if hits_hole {
                    CellRelation::Crosses
                } else {
                    CellRelation::Inside
                }
            }
        }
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
            Self::Poly(p) => p.intersects_line(d),
            Self::Circle(c) => {
                c.contains(a.0, a.1) || c.contains(b.0, b.1) || c.intersects_line(a, b)
            }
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
                point_in_triangle(&d.bbox, e.first, a, b, c)
                    || e.crosses_triangle(&d.bbox, a, b, c, true)
            }
            Self::Poly(p) => p.intersects_triangle(d),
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
            Self::Poly(p) => p.contains_line(d),
            Self::Circle(c) => {
                !c.disjoint(&d.bbox) && c.contains(d.a.0, d.a.1) && c.contains(d.b.0, d.b.1)
            }
        }
    }

    fn contains_triangle(&self, d: &D) -> bool {
        match self {
            Self::Point(_) | Self::Line(..) => false,
            Self::Rect(r) => within_box(&d.bbox, r),
            Self::Poly(p) => p.contains_triangle(d),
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
                if *q == p {
                    Wr::Candidate
                } else {
                    Wr::Disjoint
                }
            }
            _ => {
                if self.contains(p) {
                    Wr::NotWithin
                } else {
                    Wr::Disjoint
                }
            }
        }
    }

    fn within_line(&self, d: &D) -> Wr {
        match self {
            Self::Point(_) => {
                if self.intersects_line(d) {
                    Wr::Candidate
                } else {
                    Wr::Disjoint
                }
            }
            Self::Line(..) => {
                if d.ab && self.intersects_line(d) {
                    Wr::NotWithin
                } else {
                    Wr::Disjoint
                }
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
            return if point_in_triangle(&d.bbox, *p, d.a, d.b, d.c) {
                Wr::Candidate
            } else {
                Wr::Disjoint
            };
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
            if (d.ab && ci.intersects_line(a, b))
                || (d.bc && ci.intersects_line(b, c))
                || (d.ca && ci.intersects_line(c, a))
            {
                return Wr::NotWithin;
            }
            let center = (ci.cx, ci.cy);
            return if point_in_triangle(&d.bbox, center, a, b, c) {
                Wr::Candidate
            } else {
                Wr::Disjoint
            };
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
        if point_in_triangle(&d.bbox, probe, a, b, c) {
            Wr::Candidate
        } else {
            relation
        }
    }
}

// ---------------------------------------------------------------------------
// ComponentTree (port of Apache Lucene 10.6.0 `ComponentTree`)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct CompNode {
    comp: Comp,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    self_min_x: f64,
    self_min_y: f64,
    left: u32,
    right: u32,
}

#[derive(Clone)]
struct ComponentTree {
    nodes: Vec<CompNode>,
    root: u32,
}

impl ComponentTree {
    fn new(comps: Vec<Comp>) -> Self {
        let mut nodes: Vec<CompNode> = comps
            .into_iter()
            .map(|comp| {
                let bb = comp.bbox();
                CompNode {
                    comp,
                    min_x: bb[0],
                    max_x: bb[1],
                    min_y: bb[2],
                    max_y: bb[3],
                    self_min_x: bb[0],
                    self_min_y: bb[2],
                    left: NONE,
                    right: NONE,
                }
            })
            .collect();
        if nodes.is_empty() {
            return Self { nodes, root: NONE };
        }
        let len = nodes.len();
        let root = Self::build(&mut nodes, 0, len, false);
        if root != NONE {
            let (mut min_x, mut min_y) = (nodes[root as usize].min_x, nodes[root as usize].min_y);
            for n in &nodes {
                min_x = min_x.min(n.self_min_x);
                min_y = min_y.min(n.self_min_y);
            }
            nodes[root as usize].min_x = min_x;
            nodes[root as usize].min_y = min_y;
        }
        Self { nodes, root }
    }

    fn build(nodes: &mut [CompNode], low: usize, high_excl: usize, split_x: bool) -> u32 {
        if low >= high_excl {
            return NONE;
        }
        let mid = (low + high_excl - 1) >> 1;
        if low + 1 < high_excl {
            let sub = &mut nodes[low..high_excl];
            let local_mid = mid - low;
            if split_x {
                sub.select_nth_unstable_by(local_mid, |a, b| {
                    a.min_x
                        .total_cmp(&b.min_x)
                        .then_with(|| a.max_x.total_cmp(&b.max_x))
                });
            } else {
                sub.select_nth_unstable_by(local_mid, |a, b| {
                    a.min_y
                        .total_cmp(&b.min_y)
                        .then_with(|| a.max_y.total_cmp(&b.max_y))
                });
            }
        }
        let left = Self::build(nodes, low, mid, !split_x);
        let right = Self::build(nodes, mid + 1, high_excl, !split_x);
        let mut max_x = nodes[mid].max_x;
        let mut max_y = nodes[mid].max_y;
        if left != NONE {
            max_x = max_x.max(nodes[left as usize].max_x);
            max_y = max_y.max(nodes[left as usize].max_y);
        }
        if right != NONE {
            max_x = max_x.max(nodes[right as usize].max_x);
            max_y = max_y.max(nodes[right as usize].max_y);
        }
        nodes[mid].left = left;
        nodes[mid].right = right;
        nodes[mid].max_x = max_x;
        nodes[mid].max_y = max_y;
        mid as u32
    }

    fn relate_cell(&self, cell: &[f64; 4]) -> CellRelation {
        if self.root == NONE {
            return CellRelation::Outside;
        }
        self.relate_cell_node(self.root, cell, false)
    }

    fn relate_cell_node(&self, idx: u32, cell: &[f64; 4], split_x: bool) -> CellRelation {
        let n = &self.nodes[idx as usize];
        if cell[2] <= n.max_y && cell[0] <= n.max_x {
            let mut rel = n.comp.relate_cell(cell);
            if rel == CellRelation::Inside {
                return CellRelation::Inside;
            }
            if n.left != NONE {
                let l = self.relate_cell_node(n.left, cell, !split_x);
                if l == CellRelation::Inside {
                    return CellRelation::Inside;
                }
                if l == CellRelation::Crosses {
                    rel = CellRelation::Crosses;
                }
            }
            if n.right != NONE
                && ((!split_x && cell[3] >= n.self_min_y) || (split_x && cell[1] >= n.self_min_x))
            {
                let r = self.relate_cell_node(n.right, cell, !split_x);
                if r == CellRelation::Inside {
                    return CellRelation::Inside;
                }
                if r == CellRelation::Crosses {
                    rel = CellRelation::Crosses;
                }
            }
            return rel;
        }
        CellRelation::Outside
    }

    fn any_contains(&self, p: P) -> bool {
        self.root != NONE && self.any_contains_node(self.root, p, false)
    }

    fn any_contains_node(&self, idx: u32, p: P, split_x: bool) -> bool {
        let n = &self.nodes[idx as usize];
        if p.1 <= n.max_y && p.0 <= n.max_x {
            if n.comp.contains(p) {
                return true;
            }
            if n.left != NONE && self.any_contains_node(n.left, p, !split_x) {
                return true;
            }
            if n.right != NONE
                && ((!split_x && p.1 >= n.self_min_y) || (split_x && p.0 >= n.self_min_x))
            {
                return self.any_contains_node(n.right, p, !split_x);
            }
        }
        false
    }

    fn any_intersects_line(&self, d: &D) -> bool {
        self.root != NONE && self.any_intersects_line_node(self.root, d, false)
    }

    fn any_intersects_line_node(&self, idx: u32, d: &D, split_x: bool) -> bool {
        let n = &self.nodes[idx as usize];
        if d.bbox[2] <= n.max_y && d.bbox[0] <= n.max_x {
            if n.comp.intersects_line(d) {
                return true;
            }
            if n.left != NONE && self.any_intersects_line_node(n.left, d, !split_x) {
                return true;
            }
            if n.right != NONE
                && ((!split_x && d.bbox[3] >= n.self_min_y)
                    || (split_x && d.bbox[1] >= n.self_min_x))
            {
                return self.any_intersects_line_node(n.right, d, !split_x);
            }
        }
        false
    }

    fn any_intersects_triangle(&self, d: &D) -> bool {
        self.root != NONE && self.any_intersects_triangle_node(self.root, d, false)
    }

    fn any_intersects_triangle_node(&self, idx: u32, d: &D, split_x: bool) -> bool {
        let n = &self.nodes[idx as usize];
        if d.bbox[2] <= n.max_y && d.bbox[0] <= n.max_x {
            if n.comp.intersects_triangle(d) {
                return true;
            }
            if n.left != NONE && self.any_intersects_triangle_node(n.left, d, !split_x) {
                return true;
            }
            if n.right != NONE
                && ((!split_x && d.bbox[3] >= n.self_min_y)
                    || (split_x && d.bbox[1] >= n.self_min_x))
            {
                return self.any_intersects_triangle_node(n.right, d, !split_x);
            }
        }
        false
    }

    fn any_contains_line(&self, d: &D) -> bool {
        self.root != NONE && self.any_contains_line_node(self.root, d, false)
    }

    fn any_contains_line_node(&self, idx: u32, d: &D, split_x: bool) -> bool {
        let n = &self.nodes[idx as usize];
        if d.bbox[2] <= n.max_y && d.bbox[0] <= n.max_x {
            if n.comp.contains_line(d) {
                return true;
            }
            if n.left != NONE && self.any_contains_line_node(n.left, d, !split_x) {
                return true;
            }
            if n.right != NONE
                && ((!split_x && d.bbox[3] >= n.self_min_y)
                    || (split_x && d.bbox[1] >= n.self_min_x))
            {
                return self.any_contains_line_node(n.right, d, !split_x);
            }
        }
        false
    }

    fn any_contains_triangle(&self, d: &D) -> bool {
        self.root != NONE && self.any_contains_triangle_node(self.root, d, false)
    }

    fn any_contains_triangle_node(&self, idx: u32, d: &D, split_x: bool) -> bool {
        let n = &self.nodes[idx as usize];
        if d.bbox[2] <= n.max_y && d.bbox[0] <= n.max_x {
            if n.comp.contains_triangle(d) {
                return true;
            }
            if n.left != NONE && self.any_contains_triangle_node(n.left, d, !split_x) {
                return true;
            }
            if n.right != NONE
                && ((!split_x && d.bbox[3] >= n.self_min_y)
                    || (split_x && d.bbox[1] >= n.self_min_x))
            {
                return self.any_contains_triangle_node(n.right, d, !split_x);
            }
        }
        false
    }
}

/// A query shape ready to be related to documents.
#[derive(Clone)]
pub struct QueryShape {
    tree: ComponentTree,
    coder: Coder,
}

impl QueryShape {
    /// Builds the component tree for the parts of a query shape.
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
                        let (fx, fy) =
                            (coder.dec_x(coder.enc_x(p.0)), coder.dec_y(coder.enc_y(p.1)));
                        (
                            if fx == 180.0 {
                                fx
                            } else {
                                coder.quantize_x_ceil(fx)
                            },
                            if fy == 90.0 {
                                fy
                            } else {
                                coder.quantize_y_ceil(fy)
                            },
                        )
                    }));
                }
                Part::Line(points) => {
                    comps.push(Comp::Line(EdgeTree::new(points), bbox_of(points)))
                }
                Part::Polygon { shell, holes } => comps.push(Comp::Poly(Poly::new(shell, holes))),
                Part::Rect {
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                } => {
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
        Ok(Self {
            tree: ComponentTree::new(comps),
            coder,
        })
    }

    /// Bounding box `[min_x, max_x, min_y, max_y]` of the whole shape.
    #[must_use]
    pub fn bbox(&self) -> [f64; 4] {
        self.tree.nodes.iter().fold(
            [
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ],
            |b, n| {
                let c = n.comp.bbox();
                [
                    b[0].min(c[0]),
                    b[1].max(c[1]),
                    b[2].min(c[2]),
                    b[3].max(c[3]),
                ]
            },
        )
    }

    /// Whether the shape is a single line or point (the only shapes `within` refuses).
    #[must_use]
    pub fn has_only_lines_or_points(&self) -> bool {
        self.tree
            .nodes
            .iter()
            .all(|n| matches!(n.comp, Comp::Line(..) | Comp::Point(_)))
    }

    /// Number of components in this query shape.
    #[must_use]
    pub fn num_components(&self) -> usize {
        self.tree.nodes.len()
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
            bbox: [
                a.0.min(b.0).min(cc.0),
                a.0.max(b.0).max(cc.0),
                a.1.min(b.1).min(cc.1),
                a.1.max(b.1).max(cc.1),
            ],
        }
    }

    /// Relates a bounding-box cell `[min_x, max_x, min_y, max_y]` to the query shape.
    #[must_use]
    pub fn relate_cell(&self, cell: [f64; 4]) -> CellRelation {
        self.tree.relate_cell(&cell)
    }

    /// Relates a decoded point (of a `geo_point` or `xy_point` field) to the shape.
    #[must_use]
    pub fn matches_point(&self, p: P, relation: Relation) -> bool {
        match relation {
            Relation::Intersects | Relation::Within => self.tree.any_contains(p),
            Relation::Disjoint => !self.tree.any_contains(p),
            Relation::Contains => {
                self.tree.nodes.len() == 1
                    && self.tree.nodes[0].comp.within_point(p) == Wr::Candidate
            }
        }
    }

    /// Whether a single triangle intersects the query shape (zero heap allocation).
    #[must_use]
    pub fn intersects_tri(&self, tri: &Tri) -> bool {
        let d = self.decode(tri);
        match d.kind {
            TriKind::Point => self.tree.any_contains(d.a),
            TriKind::Line => self.tree.any_intersects_line(&d),
            TriKind::Triangle => self.tree.any_intersects_triangle(&d),
        }
    }

    /// Whether a single triangle lies within the query shape (zero heap allocation).
    #[must_use]
    pub fn within_tri(&self, tri: &Tri) -> bool {
        let d = self.decode(tri);
        match d.kind {
            TriKind::Point => self.tree.any_contains(d.a),
            TriKind::Line => self.tree.any_contains_line(&d),
            TriKind::Triangle => self.tree.any_contains_triangle(&d),
        }
    }

    /// Whether a document with these triangles relates to the shape by `relation`.
    ///
    /// # Errors
    /// Reserved for callers expecting a fallible relation check.
    pub fn matches(&self, tris: &[Tri], relation: Relation) -> Result<bool, String> {
        if tris.is_empty() {
            return Ok(false);
        }
        Ok(match relation {
            Relation::Intersects => tris.iter().any(|t| self.intersects_tri(t)),
            Relation::Disjoint => !tris.iter().any(|t| self.intersects_tri(t)),
            Relation::Within => tris.iter().all(|t| self.within_tri(t)),
            Relation::Contains => {
                let decoded: Vec<D> = tris.iter().map(|t| self.decode(t)).collect();
                for n in &self.tree.nodes {
                    let comp = &n.comp;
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
