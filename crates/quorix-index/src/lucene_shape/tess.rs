//! Triangles of a shape: points, line segments and the ear-clipped triangles of polygons, each
//! with the flags telling which edges belong to the original shape.

use super::quant::Coder;
use super::{P, Part};

/// Most vertices of one polygon the tessellator takes.
const MAX_POLYGON_VERTICES: usize = 20_000;

/// What a quantized triangle degenerated to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriKind {
    /// All three corners are equal.
    Point,
    /// Two distinct corners, edge `a-b`.
    Line,
    /// A proper triangle.
    Triangle,
}

/// A quantized triangle of a shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tri {
    /// Corners as encoded `(x, y)` pairs.
    pub v: [(i32, i32); 3],
    /// Edge flags `ab`, `bc`, `ca`: the edge belongs to the original shape.
    pub edge: [bool; 3],
    /// Kind after quantization.
    pub kind: TriKind,
}

impl Tri {
    /// Builds a triangle and classifies it the way Lucene decodes it.
    #[must_use]
    pub fn new(a: (i32, i32), b: (i32, i32), c: (i32, i32), edge: [bool; 3]) -> Self {
        let [ab, bc, ca] = edge;
        if a == b {
            if a == c {
                return Self {
                    v: [a, a, a],
                    edge: [true; 3],
                    kind: TriKind::Point,
                };
            }
            return Self {
                v: [a, c, a],
                edge: [bc || ca, bc, ca],
                kind: TriKind::Line,
            };
        }
        if a == c {
            return Self {
                v: [a, b, a],
                edge: [ab || bc, bc, ca],
                kind: TriKind::Line,
            };
        }
        if b == c {
            return Self {
                v: [a, b, a],
                edge: [ab || ca, bc, ca],
                kind: TriKind::Line,
            };
        }
        Self {
            v: [a, b, c],
            edge,
            kind: TriKind::Triangle,
        }
    }
}

fn cross(o: P, a: P, b: P) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

fn signed_area(ring: &[P]) -> f64 {
    let mut s = 0.0;
    for i in 0..ring.len() {
        let (p, q) = (ring[i], ring[(i + 1) % ring.len()]);
        s += p.0 * q.1 - q.0 * p.1;
    }
    s / 2.0
}

fn strip_closing(ring: &[P]) -> Vec<P> {
    let mut v = ring.to_vec();
    if v.len() > 1 && v.first() == v.last() {
        v.pop();
    }
    v.dedup();
    v
}

fn in_triangle(p: P, a: P, b: P, c: P) -> bool {
    let d1 = cross(a, b, p);
    let d2 = cross(b, c, p);
    let d3 = cross(c, a, p);
    let neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(neg && pos)
}

#[derive(Clone, Copy)]
struct Node {
    p: P,
    /// The edge to the next node belongs to the original shape.
    keep: bool,
}

fn bridge_vertex(outer: &[Node], m: P) -> usize {
    let n = outer.len();
    let mut best_x = f64::INFINITY;
    let mut best_edge = 0;
    for i in 0..n {
        let (a, b) = (outer[i].p, outer[(i + 1) % n].p);
        if (a.1 > m.1) == (b.1 > m.1) {
            continue;
        }
        let x = a.0 + (m.1 - a.1) * (b.0 - a.0) / (b.1 - a.1);
        if x >= m.0 && x < best_x {
            best_x = x;
            best_edge = i;
        }
    }
    let (a, b) = (outer[best_edge].p, outer[(best_edge + 1) % n].p);
    let mut idx = if a.0 >= b.0 {
        best_edge
    } else {
        (best_edge + 1) % n
    };
    if best_x.is_finite() {
        let inter = (best_x, m.1);
        let mut best_tan = (outer[idx].p.1 - m.1).abs() / (outer[idx].p.0 - m.0).max(f64::MIN_POSITIVE);
        for (i, v) in outer.iter().enumerate() {
            if i != idx && v.p.0 >= m.0 && in_triangle(v.p, m, inter, outer[idx].p) {
                let tan = (v.p.1 - m.1).abs() / (v.p.0 - m.0).max(f64::MIN_POSITIVE);
                if tan < best_tan {
                    best_tan = tan;
                    idx = i;
                }
            }
        }
    }
    idx
}

type RawTri = ([P; 3], [bool; 3]);

/// Triangles `(corners, edge flags)` of a polygon.
fn tessellate(shell: &[P], holes: &[Vec<P>]) -> Result<Vec<RawTri>, String> {
    let malformed = || "Unable to Tessellate shape. Possible malformed shape detected.".to_owned();
    let mut ring = strip_closing(shell);
    if ring.len() < 3 {
        return Err(malformed());
    }
    if holes.iter().map(Vec::len).sum::<usize>() + ring.len() > MAX_POLYGON_VERTICES {
        return Err("polygon has too many vertices".to_owned());
    }
    if signed_area(&ring) < 0.0 {
        ring.reverse();
    }
    let mut nodes: Vec<Node> = ring.iter().map(|&p| Node { p, keep: true }).collect();
    let mut prepared: Vec<(f64, usize, Vec<P>)> = Vec::new();
    for hole in holes {
        let mut h = strip_closing(hole);
        if h.len() < 3 {
            continue;
        }
        if signed_area(&h) > 0.0 {
            h.reverse();
        }
        let mut mi = 0;
        for (i, p) in h.iter().enumerate() {
            if p.0 > h[mi].0 || (p.0 == h[mi].0 && p.1 < h[mi].1) {
                mi = i;
            }
        }
        prepared.push((h[mi].0, mi, h));
    }
    prepared.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, mi, h) in prepared {
        let b = bridge_vertex(&nodes, h[mi]);
        let mut merged = Vec::with_capacity(nodes.len() + h.len() + 2);
        merged.extend_from_slice(&nodes[..=b]);
        merged[b].keep = false;
        for k in 0..=h.len() {
            merged.push(Node {
                p: h[(mi + k) % h.len()],
                keep: k < h.len(),
            });
        }
        merged.extend_from_slice(&nodes[b..]);
        nodes = merged;
    }
    ear_clip(nodes)
}

fn ear_clip(mut nodes: Vec<Node>) -> Result<Vec<RawTri>, String> {
    let malformed = || "Unable to Tessellate shape. Possible malformed shape detected.".to_owned();
    let mut out = Vec::with_capacity(nodes.len());
    let mut guard = 0usize;
    let budget = nodes.len().saturating_mul(nodes.len()).saturating_add(64);
    while nodes.len() > 3 {
        guard += 1;
        if guard > budget {
            return Err(malformed());
        }
        let n = nodes.len();
        let mut clipped = false;
        for i in 0..n {
            let (ip, inx) = ((i + n - 1) % n, (i + 1) % n);
            let (a, b, c) = (nodes[ip].p, nodes[i].p, nodes[inx].p);
            if cross(a, b, c) <= 0.0 {
                continue;
            }
            let blocked = nodes.iter().enumerate().any(|(k, o)| {
                k != ip
                    && k != i
                    && k != inx
                    && o.p != a
                    && o.p != b
                    && o.p != c
                    && in_triangle(o.p, a, b, c)
            });
            if blocked {
                continue;
            }
            out.push(([a, b, c], [nodes[ip].keep, nodes[i].keep, false]));
            nodes[ip].keep = false;
            nodes.remove(i);
            clipped = true;
            break;
        }
        if clipped {
            continue;
        }
        let mut removed = false;
        for i in 0..n {
            let ip = (i + n - 1) % n;
            let (a, b, c) = (nodes[ip].p, nodes[i].p, nodes[(i + 1) % n].p);
            if cross(a, b, c) == 0.0 {
                nodes[ip].keep = nodes[ip].keep && nodes[i].keep;
                nodes.remove(i);
                removed = true;
                break;
            }
        }
        if !removed {
            return Err(malformed());
        }
    }
    if nodes.len() == 3 && cross(nodes[0].p, nodes[1].p, nodes[2].p) != 0.0 {
        out.push((
            [nodes[0].p, nodes[1].p, nodes[2].p],
            [nodes[0].keep, nodes[1].keep, nodes[2].keep],
        ));
    }
    if out.is_empty() {
        return Err(malformed());
    }
    Ok(out)
}

/// Triangles of the parts of a shape, quantized with `coder`.
///
/// # Errors
/// A circle, or a polygon that cannot be tessellated.
pub fn triangles_of(parts: &[Part], coder: Coder) -> Result<Vec<Tri>, String> {
    let enc = |p: P| (coder.enc_x(p.0), coder.enc_y(p.1));
    let mut out = Vec::new();
    let polygon = |shell: &[P], holes: &[Vec<P>], out: &mut Vec<Tri>| -> Result<(), String> {
        for (c, e) in tessellate(shell, holes)? {
            out.push(Tri::new(enc(c[0]), enc(c[1]), enc(c[2]), e));
        }
        Ok(())
    };
    for part in parts {
        match part {
            Part::Point(p) => {
                let e = enc(*p);
                out.push(Tri::new(e, e, e, [true; 3]));
            }
            Part::Line(points) => {
                for w in points.windows(2) {
                    let (a, b) = (enc(w[0]), enc(w[1]));
                    out.push(Tri::new(a, b, a, [true; 3]));
                }
            }
            Part::Polygon { shell, holes } => polygon(shell, holes, &mut out)?,
            Part::Rect {
                min_x,
                max_x,
                min_y,
                max_y,
            } => {
                let ring = |x0: f64, x1: f64| {
                    vec![(x0, *min_y), (x1, *min_y), (x1, *max_y), (x0, *max_y), (x0, *min_y)]
                };
                if min_x > max_x {
                    polygon(&ring(*min_x, 180.0), &[], &mut out)?;
                    polygon(&ring(-180.0, *max_x), &[], &mut out)?;
                } else {
                    polygon(&ring(*min_x, *max_x), &[], &mut out)?;
                }
            }
            Part::Circle { .. } => {
                return Err("invalid shape type found [Circle] while indexing shape".to_owned());
            }
        }
    }
    Ok(out)
}

/// Whether a ring crosses itself (non-adjacent edges intersecting). Rings beyond a few
/// thousand vertices are not checked.
pub(crate) fn ring_self_intersects(ring: &[P]) -> bool {
    let n = ring.len().saturating_sub(1);
    if !(4..=3000).contains(&n) {
        return false;
    }
    let seg = |i: usize| (ring[i], ring[i + 1]);
    for i in 0..n {
        let (a, b) = seg(i);
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let (c, d) = seg(j);
            let (d1, d2) = (cross(a, b, c), cross(a, b, d));
            let (d3, d4) = (cross(c, d, a), cross(c, d, b));
            if ((d1 > 0.0) != (d2 > 0.0) && d1 != 0.0 && d2 != 0.0)
                && ((d3 > 0.0) != (d4 > 0.0) && d3 != 0.0 && d4 != 0.0)
            {
                return true;
            }
        }
    }
    false
}
