//! Port of Apache Lucene 10.6.0 `org.apache.lucene.geo.Tessellator`.
//!
//! Uses an arena-backed circular doubly-linked list, switches to Morton (Z-order) indexing above
//! 80 vertices with Tatham's iterative O(n log n) mergesort, merges holes using shared vertices or
//! Eberly's bridge algorithm, and applies `filterPoints`, `cureLocalIntersections`, and
//! `splitEarcut` in the same order as Lucene.

use super::quant::Coder;
use super::{P, Part};
use std::collections::HashMap;

/// Vertex count above which Morton (Z-order) indexing is enabled (matches Lucene).
const VERTEX_THRESHOLD: usize = 80;

/// State of the earcut loop (avoids recursion across INIT -> CURE -> SPLIT).
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Init,
    Cure,
    Split,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WindingOrder {
    Cw,
    Ccw,
}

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

/// Morton interleave matching Lucene `BitUtil.interleave(int even, int odd)`.
#[inline]
fn interleave(even: u32, odd: u32) -> u64 {
    let mut x = u64::from(even);
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;

    let mut y = u64::from(odd);
    y = (y | (y << 16)) & 0x0000_FFFF_0000_FFFF;
    y = (y | (y << 8)) & 0x00FF_00FF_00FF_00FF;
    y = (y | (y << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    y = (y | (y << 2)) & 0x3333_3333_3333_3333;
    y = (y | (y << 1)) & 0x5555_5555_5555_5555;

    x | (y << 1)
}

#[inline]
fn orient(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> i32 {
    let v1 = (bx - ax) * (cy - ay);
    let v2 = (cx - ax) * (by - ay);
    if v1 > v2 {
        1
    } else if v1 < v2 {
        -1
    } else {
        0
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn line_crosses_line(
    a1x: f64,
    a1y: f64,
    b1x: f64,
    b1y: f64,
    a2x: f64,
    a2y: f64,
    b2x: f64,
    b2y: f64,
) -> bool {
    orient(a2x, a2y, b2x, b2y, a1x, a1y) * orient(a2x, a2y, b2x, b2y, b1x, b1y) < 0
        && orient(a1x, a1y, b1x, b1y, a2x, a2y) * orient(a1x, a1y, b1x, b1y, b2x, b2y) < 0
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn line_overlap_line(
    a1x: f64,
    a1y: f64,
    b1x: f64,
    b1y: f64,
    a2x: f64,
    a2y: f64,
    b2x: f64,
    b2y: f64,
) -> bool {
    orient(a2x, a2y, b2x, b2y, a1x, a1y) == 0
        && orient(a2x, a2y, b2x, b2y, b1x, b1y) == 0
        && orient(a1x, a1y, b1x, b1y, a2x, a2y) == 0
        && orient(a1x, a1y, b1x, b1y, b2x, b2y) == 0
}

/// Signed area matching Lucene `Tessellator.area`: negative = convex (CW), positive = reflex (CCW).
#[inline]
fn area(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> f64 {
    (by - ay) * (cx - bx) - (bx - ax) * (cy - by)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn point_in_ear(x: f64, y: f64, ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> bool {
    (cx - x) * (ay - y) - (ax - x) * (cy - y) >= 0.0
        && (ax - x) * (by - y) - (bx - x) * (ay - y) >= 0.0
        && (bx - x) * (cy - y) - (cx - x) * (by - y) >= 0.0
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn lines_intersect(
    ax0: f64,
    ay0: f64,
    ax1: f64,
    ay1: f64,
    bx0: f64,
    by0: f64,
    bx1: f64,
    by1: f64,
) -> bool {
    (area(ax0, ay0, ax1, ay1, bx0, by0) > 0.0) != (area(ax0, ay0, ax1, ay1, bx1, by1) > 0.0)
        && (area(bx0, by0, bx1, by1, ax0, ay0) > 0.0) != (area(bx0, by0, bx1, by1, ax1, ay1) > 0.0)
}

/// Winding order of a closed ring matching Lucene `Polygon.getWindingOrder()`.
/// Note: Lucene's historical sign convention labels positively oriented (shoelace > 0) rings `Cw`.
fn ring_winding_order(ring: &[P]) -> WindingOrder {
    if ring.len() < 2 {
        return WindingOrder::Cw;
    }
    let num_pts = ring.len() - 1;
    let (ox, oy) = ring[num_pts];
    let mut winding_sum = 0.0;
    let mut j = 0;
    for i in 1..num_pts {
        winding_sum += (ring[j].0 - ox) * (ring[i].1 - oy) - (ring[j].1 - oy) * (ring[i].0 - ox);
        j = i;
    }
    if winding_sum < 0.0 {
        WindingOrder::Ccw
    } else {
        WindingOrder::Cw
    }
}

fn ring_bbox(ring: &[P]) -> (f64, f64, f64, f64) {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y) in ring {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    (min_x, max_x, min_y, max_y)
}

#[derive(Clone, Copy)]
struct Node {
    idx: usize,
    px: f64,
    py: f64,
    x: i32,
    y: i32,
    morton: u64,
    prev: usize,
    next: usize,
    prev_z: Option<usize>,
    next_z: Option<usize>,
    is_next_edge_from_polygon: bool,
}

struct Arena {
    nodes: Vec<Node>,
    coder: Coder,
}

impl Arena {
    fn new(capacity: usize, coder: Coder) -> Self {
        Self {
            nodes: Vec::with_capacity(capacity),
            coder,
        }
    }

    fn alloc_node(&mut self, index: usize, px: f64, py: f64) -> usize {
        let (px, py) = if self.coder.cartesian {
            (f64::from(px as f32), f64::from(py as f32))
        } else {
            (px, py)
        };
        let x = self.coder.enc_x(px);
        let y = self.coder.enc_y(py);
        let morton = interleave((x as u32) ^ 0x8000_0000, (y as u32) ^ 0x8000_0000);
        let id = self.nodes.len();
        self.nodes.push(Node {
            idx: index,
            px,
            py,
            x,
            y,
            morton,
            prev: id,
            next: id,
            prev_z: None,
            next_z: None,
            is_next_edge_from_polygon: true,
        });
        id
    }

    fn clone_node(&mut self, other: usize) -> usize {
        let n = self.nodes[other];
        let id = self.nodes.len();
        self.nodes.push(n);
        id
    }

    #[inline]
    fn is_vertex_equals(&self, a: usize, b: usize) -> bool {
        self.nodes[a].px == self.nodes[b].px && self.nodes[a].py == self.nodes[b].py
    }

    #[inline]
    fn is_vertex_equals_xy(&self, a: usize, x: f64, y: f64) -> bool {
        self.nodes[a].px == x && self.nodes[a].py == y
    }

    fn insert_node(&mut self, index: usize, px: f64, py: f64, last_node: Option<usize>) -> usize {
        let node = self.alloc_node(index, px, py);
        if let Some(last) = last_node {
            let last_next = self.nodes[last].next;
            self.nodes[node].next = last_next;
            self.nodes[node].next_z = Some(last_next);
            self.nodes[node].prev = last;
            self.nodes[node].prev_z = Some(last);
            self.nodes[last_next].prev = node;
            self.nodes[last_next].prev_z = Some(node);
            self.nodes[last].next = node;
            self.nodes[last].next_z = Some(node);
        } else {
            self.nodes[node].prev = node;
            self.nodes[node].prev_z = Some(node);
            self.nodes[node].next = node;
            self.nodes[node].next_z = Some(node);
        }
        node
    }

    fn remove_node(&mut self, node: usize, edge_from_polygon: bool) {
        let prev = self.nodes[node].prev;
        let next = self.nodes[node].next;
        self.nodes[next].prev = prev;
        self.nodes[prev].next = next;
        self.nodes[prev].is_next_edge_from_polygon = edge_from_polygon;

        let pz = self.nodes[node].prev_z;
        let nz = self.nodes[node].next_z;
        if let Some(p) = pz {
            self.nodes[p].next_z = nz;
        }
        if let Some(n) = nz {
            self.nodes[n].prev_z = pz;
        }
    }

    fn create_doubly_linked_list(
        &mut self,
        ring: &[P],
        poly_winding: WindingOrder,
        mut start_index: usize,
        target_winding: WindingOrder,
    ) -> Option<usize> {
        let mut last_node = None;
        if target_winding == poly_winding {
            for &(x, y) in ring {
                last_node = Some(self.insert_node(start_index, x, y, last_node));
                start_index += 1;
            }
        } else {
            for &(x, y) in ring.iter().rev() {
                last_node = Some(self.insert_node(start_index, x, y, last_node));
                start_index += 1;
            }
        }
        if let Some(last) = last_node {
            let next = self.nodes[last].next;
            if self.is_vertex_equals(last, next) {
                self.remove_node(last, true);
                last_node = Some(next);
            }
        }
        self.filter_points(last_node, None)
    }

    fn is_point_in_line_xy(&self, a: usize, b: usize, lon: f64, lat: f64) -> bool {
        let (ax, ay) = (self.nodes[a].px, self.nodes[a].py);
        let (bx, by) = (self.nodes[b].px, self.nodes[b].py);
        let dxc = lon - ax;
        let dyc = lat - ay;
        let dxl = bx - ax;
        let dyl = by - ay;
        if dxc * dyl - dyc * dxl == 0.0 {
            if dxl.abs() >= dyl.abs() {
                if dxl > 0.0 {
                    ax <= lon && lon <= bx
                } else {
                    bx <= lon && lon <= ax
                }
            } else if dyl > 0.0 {
                ay <= lat && lat <= by
            } else {
                by <= lat && lat <= ay
            }
        } else {
            false
        }
    }

    fn is_point_in_line(&self, a: usize, b: usize, point: usize) -> bool {
        self.is_point_in_line_xy(a, b, self.nodes[point].px, self.nodes[point].py)
    }

    fn filter_points(&mut self, start: Option<usize>, end: Option<usize>) -> Option<usize> {
        let start = start?;
        let mut end = end.unwrap_or(start);
        let mut node = start;
        loop {
            let mut continue_iter = false;
            let next_node = self.nodes[node].next;
            let prev_node = self.nodes[node].prev;
            let prev_from = self.nodes[prev_node].is_next_edge_from_polygon;
            let node_from = self.nodes[node].is_next_edge_from_polygon;
            if self.is_vertex_equals(node, next_node)
                || self.is_vertex_equals(prev_node, next_node)
                || ((prev_from == node_from
                    || self.is_point_in_line_xy(
                        prev_node,
                        node,
                        self.nodes[next_node].px,
                        self.nodes[next_node].py,
                    ))
                    && area(
                        self.nodes[prev_node].px,
                        self.nodes[prev_node].py,
                        self.nodes[node].px,
                        self.nodes[node].py,
                        self.nodes[next_node].px,
                        self.nodes[next_node].py,
                    ) == 0.0)
            {
                self.remove_node(node, prev_from);
                node = prev_node;
                end = prev_node;
                if node == next_node {
                    break;
                }
                continue_iter = true;
            } else {
                node = next_node;
            }
            if !continue_iter && node == end {
                break;
            }
        }
        Some(end)
    }

    fn fetch_leftmost(&self, start: usize) -> usize {
        let mut node = start;
        let mut left_most = start;
        loop {
            let (nx, ny) = (self.nodes[node].px, self.nodes[node].py);
            let (lx, ly) = (self.nodes[left_most].px, self.nodes[left_most].py);
            if nx < lx || (nx == lx && ny < ly) {
                left_most = node;
            }
            node = self.nodes[node].next;
            if node == start {
                break;
            }
        }
        left_most
    }

    fn eliminate_holes(
        &mut self,
        holes: &[Vec<P>],
        mut outer_node: usize,
        mut node_index: usize,
    ) -> Result<usize, String> {
        let mut hole_list: Vec<usize> = Vec::with_capacity(holes.len());
        let mut hole_bboxes: HashMap<usize, (f64, f64, f64, f64)> =
            HashMap::with_capacity(holes.len());
        for hole in holes {
            let winding = ring_winding_order(hole);
            let list = self.create_doubly_linked_list(hole, winding, node_index, WindingOrder::Ccw);
            if let Some(list) = list {
                if list == self.nodes[list].next {
                    if !self.coder.cartesian {
                        return Err(format!("Points are all coplanar in hole: {:?}", hole));
                    }
                    node_index += hole.len();
                    continue;
                }
                let left_most = self.fetch_leftmost(list);
                hole_list.push(left_most);
                hole_bboxes.insert(left_most, ring_bbox(hole));
            }
            node_index += hole.len();
        }

        hole_list.sort_by(|&a, &b| {
            let mut diff = self.nodes[a].px - self.nodes[b].px;
            if diff == 0.0 {
                diff = self.nodes[a].py - self.nodes[b].py;
                if diff == 0.0 {
                    let ay = self.nodes[self.nodes[a].prev]
                        .py
                        .min(self.nodes[self.nodes[a].next].py);
                    let by = self.nodes[self.nodes[b].prev]
                        .py
                        .min(self.nodes[self.nodes[b].next].py);
                    diff = ay - by;
                }
            }
            if diff < 0.0 {
                std::cmp::Ordering::Less
            } else if diff > 0.0 {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });

        for hole_node in hole_list {
            let (min_x, max_x, min_y, max_y) = hole_bboxes[&hole_node];
            if let Some(result) =
                self.eliminate_hole(hole_node, outer_node, min_x, max_x, min_y, max_y)
            {
                let next = self.nodes[result].next;
                outer_node = self
                    .filter_points(Some(result), Some(next))
                    .ok_or_else(|| "Illegal hole detected.".to_owned())?;
            } else {
                return Err("Illegal hole detected.".to_owned());
            }
        }
        self.filter_points(Some(outer_node), None)
            .ok_or_else(|| "Illegal hole detected.".to_owned())
    }

    fn eliminate_hole(
        &mut self,
        hole_node: usize,
        outer_node: usize,
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
    ) -> Option<usize> {
        if let Some(merge_result) = self.maybe_merge_hole_with_shared_vertices(
            hole_node, outer_node, min_x, max_x, min_y, max_y,
        ) {
            return Some(merge_result);
        }
        let bridge = self.fetch_hole_bridge(hole_node, outer_node)?;
        let from_polygon = self.is_point_in_line(bridge, self.nodes[bridge].next, hole_node)
            || self.is_point_in_line(bridge, self.nodes[bridge].prev, hole_node)
            || self.is_point_in_line(hole_node, self.nodes[hole_node].next, bridge)
            || self.is_point_in_line(hole_node, self.nodes[hole_node].prev, bridge);
        self.split_polygon(bridge, hole_node, from_polygon);
        Some(outer_node)
    }

    fn maybe_merge_hole_with_shared_vertices(
        &mut self,
        hole_node: usize,
        outer_node: usize,
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
    ) -> Option<usize> {
        let mut shared_vertex: Option<usize> = None;
        let mut shared_conn: Option<usize> = None;
        let mut leftmost_conn: Option<usize> = None;
        let mut next = outer_node;
        loop {
            let (nx, ny) = (self.nodes[next].px, self.nodes[next].py);
            if ny >= min_y
                && ny <= max_y
                && nx >= min_x
                && nx <= max_x
                && let Some(new_shared) = self.get_shared_vertex(hole_node, next)
            {
                if self.is_vertex_equals(new_shared, hole_node) && leftmost_conn.is_none() {
                    leftmost_conn = Some(next);
                }
                if shared_vertex.is_none() {
                    shared_vertex = Some(new_shared);
                    shared_conn = Some(next);
                } else if shared_vertex == Some(new_shared) {
                    shared_conn =
                        Some(self.get_shared_inside_vertex(new_shared, shared_conn.unwrap(), next));
                }
            }
            next = self.nodes[next].next;
            if next == outer_node {
                break;
            }
        }
        if let (Some(lm), Some(sc)) = (leftmost_conn, shared_conn)
            && self.nodes[lm].idx >= self.nodes[sc].idx
        {
            self.split_polygon(lm, hole_node, true);
            if lm != sc {
                return Some(lm);
            }
            return Some(outer_node);
        }
        if let (Some(sv), Some(sc)) = (shared_vertex, shared_conn) {
            self.split_polygon(sc, sv, true);
            return Some(outer_node);
        }
        None
    }

    fn get_shared_vertex(&self, polygon: usize, vertex: usize) -> Option<usize> {
        let mut next = polygon;
        loop {
            if self.is_vertex_equals(next, vertex) {
                return Some(next);
            }
            next = self.nodes[next].next;
            if next == polygon {
                break;
            }
        }
        None
    }

    fn angle(&self, a: usize, b: usize, c: usize) -> f64 {
        let ax = self.nodes[a].px - self.nodes[b].px;
        let ay = self.nodes[a].py - self.nodes[b].py;
        let cx = self.nodes[c].px - self.nodes[b].px;
        let cy = self.nodes[c].py - self.nodes[b].py;
        let dot = ax * cx + ay * cy;
        let al = (ax * ax + ay * ay).sqrt();
        let bl = (cx * cx + cy * cy).sqrt();
        (dot / (al * bl)).acos()
    }

    fn get_shared_inside_vertex(&self, hole_vertex: usize, cand_a: usize, cand_b: usize) -> usize {
        let a_prev = self.nodes[cand_a].prev;
        let b_prev = self.nodes[cand_b].prev;
        let h_next = self.nodes[hole_vertex].next;
        let a1 = area(
            self.nodes[a_prev].px,
            self.nodes[a_prev].py,
            self.nodes[hole_vertex].px,
            self.nodes[hole_vertex].py,
            self.nodes[h_next].px,
            self.nodes[h_next].py,
        );
        let a2 = area(
            self.nodes[b_prev].px,
            self.nodes[b_prev].py,
            self.nodes[hole_vertex].px,
            self.nodes[hole_vertex].py,
            self.nodes[h_next].px,
            self.nodes[h_next].py,
        );
        if (a1 < 0.0) != (a2 < 0.0) {
            if a1 < a2 { cand_a } else { cand_b }
        } else {
            let ang1 = self.angle(a_prev, cand_a, h_next);
            let ang2 = self.angle(b_prev, cand_b, h_next);
            if ang1 < ang2 { cand_a } else { cand_b }
        }
    }

    fn fetch_hole_bridge(&self, hole_node: usize, outer_node: usize) -> Option<usize> {
        let mut p = outer_node;
        let mut qx = f64::NEG_INFINITY;
        let hx = self.nodes[hole_node].px;
        let hy = self.nodes[hole_node].py;
        let mut connection: Option<usize> = None;

        loop {
            let pn = self.nodes[p].next;
            let (px, py) = (self.nodes[p].px, self.nodes[p].py);
            let (pnx, pny) = (self.nodes[pn].px, self.nodes[pn].py);
            if hy <= py && hy >= pny && pny != py {
                let x = px + (hy - py) * (pnx - px) / (pny - py);
                if x <= hx && x > qx {
                    qx = x;
                    if x == hx {
                        if hy == py {
                            return Some(p);
                        }
                        if hy == pny {
                            return Some(pn);
                        }
                    }
                    connection = Some(if px < pnx { p } else { pn });
                }
            }
            p = pn;
            if p == outer_node {
                break;
            }
        }

        let mut conn = connection?;
        if hx == qx {
            return Some(self.nodes[conn].prev);
        }

        let stop = conn;
        let mx = self.nodes[conn].px;
        let my = self.nodes[conn].py;
        let mut tan_min = f64::INFINITY;
        p = conn;
        loop {
            let (px, py) = (self.nodes[p].px, self.nodes[p].py);
            let (ax, cx) = if hy < my { (hx, qx) } else { (qx, hx) };
            if hx >= px && px >= mx && hx != px && point_in_ear(px, py, ax, hy, mx, my, cx, hy) {
                let tan = (hy - py).abs() / (hx - px);
                if (tan < tan_min || (tan == tan_min && px > self.nodes[conn].px))
                    && self.is_locally_inside(p, hole_node)
                {
                    conn = p;
                    tan_min = tan;
                }
            }
            p = self.nodes[p].next;
            if p == stop {
                break;
            }
        }
        Some(conn)
    }

    fn split_polygon(&mut self, a: usize, b: usize, edge_from_polygon: bool) -> usize {
        let a2 = self.clone_node(a);
        let b2 = self.clone_node(b);
        let an = self.nodes[a].next;
        let bp = self.nodes[b].prev;

        self.nodes[a].next = b;
        self.nodes[a].is_next_edge_from_polygon = edge_from_polygon;
        self.nodes[a].next_z = Some(b);
        self.nodes[b].prev = a;
        self.nodes[b].prev_z = Some(a);

        self.nodes[a2].next = an;
        self.nodes[a2].next_z = Some(an);
        self.nodes[an].prev = a2;
        self.nodes[an].prev_z = Some(a2);

        self.nodes[b2].next = a2;
        self.nodes[b2].is_next_edge_from_polygon = edge_from_polygon;
        self.nodes[b2].next_z = Some(a2);
        self.nodes[a2].prev = b2;
        self.nodes[a2].prev_z = Some(b2);

        self.nodes[bp].next = b2;
        self.nodes[bp].next_z = Some(b2);

        b2
    }

    fn sort_by_morton_with_reset(&mut self, start: usize) {
        let mut next = start;
        loop {
            let p = self.nodes[next].prev;
            let n = self.nodes[next].next;
            self.nodes[next].prev_z = Some(p);
            self.nodes[next].next_z = Some(n);
            next = n;
            if next == start {
                break;
            }
        }
        self.sort_by_morton(start);
    }

    fn sort_by_morton(&mut self, start: usize) {
        if let Some(pz) = self.nodes[start].prev_z {
            self.nodes[pz].next_z = None;
        }
        self.nodes[start].prev_z = None;
        self.tatham_sort(start);
    }

    /// Simon Tatham's iterative O(n log n) doubly-linked list mergesort on `morton`.
    fn tatham_sort(&mut self, mut list: usize) {
        let mut in_size = 1usize;
        loop {
            let mut p = Some(list);
            let mut new_list: Option<usize> = None;
            let mut tail: Option<usize> = None;
            let mut num_merges = 0usize;

            while let Some(p_start) = p {
                num_merges += 1;
                let mut q = Some(p_start);
                let mut p_size = 0usize;
                for _ in 0..in_size {
                    if let Some(qn) = q {
                        p_size += 1;
                        q = self.nodes[qn].next_z;
                    } else {
                        break;
                    }
                }
                let mut q_size = in_size;
                let mut cur_p = Some(p_start);
                let mut cur_q = q;

                while p_size > 0 || (q_size > 0 && cur_q.is_some()) {
                    let take_p = if p_size == 0 {
                        false
                    } else if q_size == 0 || cur_q.is_none() {
                        true
                    } else {
                        self.nodes[cur_p.unwrap()].morton <= self.nodes[cur_q.unwrap()].morton
                    };
                    let e = if take_p {
                        let n = cur_p.unwrap();
                        cur_p = self.nodes[n].next_z;
                        p_size -= 1;
                        n
                    } else {
                        let n = cur_q.unwrap();
                        cur_q = self.nodes[n].next_z;
                        q_size -= 1;
                        n
                    };
                    if let Some(t) = tail {
                        self.nodes[t].next_z = Some(e);
                    } else {
                        new_list = Some(e);
                    }
                    self.nodes[e].prev_z = tail;
                    tail = Some(e);
                }
                p = cur_q;
            }
            if let Some(t) = tail {
                self.nodes[t].next_z = None;
            }
            list = new_list.unwrap();
            in_size *= 2;
            if num_merges <= 1 {
                break;
            }
        }
    }

    fn check_intersection(&self, a: usize, is_morton: bool) -> Result<(), String> {
        let mut next = self.nodes[a].next;
        let stop = self.nodes[a].prev;
        loop {
            let mut inner_next = self.nodes[next].next;
            if is_morton {
                self.morton_check_intersection(next, inner_next)?;
            } else {
                let inner_stop = self.nodes[next].prev;
                loop {
                    self.check_intersection_point(next, inner_next)?;
                    inner_next = self.nodes[inner_next].next;
                    if inner_next == inner_stop {
                        break;
                    }
                }
            }
            next = self.nodes[next].next;
            if next == stop {
                break;
            }
        }
        Ok(())
    }

    fn morton_check_intersection(&self, a: usize, b: usize) -> Result<(), String> {
        let an = self.nodes[a].next;
        let min_tx = (self.nodes[a].x.min(self.nodes[an].x) as u32) ^ 0x8000_0000;
        let min_ty = (self.nodes[a].y.min(self.nodes[an].y) as u32) ^ 0x8000_0000;
        let max_tx = (self.nodes[a].x.max(self.nodes[an].x) as u32) ^ 0x8000_0000;
        let max_ty = (self.nodes[a].y.max(self.nodes[an].y) as u32) ^ 0x8000_0000;
        let min_z = interleave(min_tx, min_ty);
        let max_z = interleave(max_tx, max_ty);

        let mut p = self.nodes[b].prev_z;
        let mut n = self.nodes[b].next_z;
        while let (Some(pn), Some(nn)) = (p, n) {
            if self.nodes[pn].morton < min_z || self.nodes[nn].morton > max_z {
                break;
            }
            self.check_intersection_point(pn, a)?;
            p = self.nodes[pn].prev_z;
            self.check_intersection_point(nn, a)?;
            n = self.nodes[nn].next_z;
        }
        while let Some(pn) = p {
            if self.nodes[pn].morton < min_z {
                break;
            }
            self.check_intersection_point(pn, a)?;
            p = self.nodes[pn].prev_z;
        }
        while let Some(nn) = n {
            if self.nodes[nn].morton > max_z {
                break;
            }
            self.check_intersection_point(nn, a)?;
            n = self.nodes[nn].next_z;
        }
        Ok(())
    }

    fn check_intersection_point(&self, a: usize, b: usize) -> Result<(), String> {
        if a == b {
            return Ok(());
        }
        let an = self.nodes[a].next;
        let bn = self.nodes[b].next;
        let (ax, ay) = (self.nodes[a].px, self.nodes[a].py);
        let (anx, any) = (self.nodes[an].px, self.nodes[an].py);
        let (bx, by) = (self.nodes[b].px, self.nodes[b].py);
        let (bnx, bny) = (self.nodes[bn].px, self.nodes[bn].py);
        if ay.max(any) <= by.min(bny)
            || ay.min(any) >= by.max(bny)
            || ax.max(anx) <= bx.min(bnx)
            || ax.min(anx) >= bx.max(bnx)
        {
            return Ok(());
        }
        if line_crosses_line(ax, ay, anx, any, bx, by, bnx, bny) {
            let a1 = any - ay;
            let b1 = ax - anx;
            let c1 = a1 * ax + b1 * ay;
            let a2 = bny - by;
            let b2 = bx - bnx;
            let c2 = a2 * bx + b2 * by;
            let det = a1 * b2 - a2 * b1;
            let x = (b2 * c1 - b1 * c2) / det;
            let y = (a1 * c2 - a2 * c1) / det;
            return Err(format!("Polygon self-intersection at lat={y} lon={x}"));
        }
        if self.nodes[a].is_next_edge_from_polygon
            && self.nodes[b].is_next_edge_from_polygon
            && line_overlap_line(ax, ay, anx, any, bx, by, bnx, bny)
        {
            return Err(format!(
                "Polygon ring self-intersection at lat={ay} lon={ax}"
            ));
        }
        Ok(())
    }

    fn is_ear(&self, ear: usize, morton_optimized: bool) -> bool {
        if morton_optimized {
            return self.morton_is_ear(ear);
        }
        let prev = self.nodes[ear].prev;
        let next = self.nodes[ear].next;
        let (ax, ay) = (self.nodes[prev].px, self.nodes[prev].py);
        let (bx, by) = (self.nodes[ear].px, self.nodes[ear].py);
        let (cx, cy) = (self.nodes[next].px, self.nodes[next].py);
        let mut node = self.nodes[next].next;
        while node != prev {
            let np = self.nodes[node].prev;
            let nn = self.nodes[node].next;
            if point_in_ear(
                self.nodes[node].px,
                self.nodes[node].py,
                ax,
                ay,
                bx,
                by,
                cx,
                cy,
            ) && area(
                self.nodes[np].px,
                self.nodes[np].py,
                self.nodes[node].px,
                self.nodes[node].py,
                self.nodes[nn].px,
                self.nodes[nn].py,
            ) >= 0.0
            {
                return false;
            }
            node = nn;
        }
        true
    }

    fn morton_is_ear(&self, ear: usize) -> bool {
        let prev = self.nodes[ear].prev;
        let next = self.nodes[ear].next;
        let min_tx = (self.nodes[prev]
            .x
            .min(self.nodes[ear].x)
            .min(self.nodes[next].x) as u32)
            ^ 0x8000_0000;
        let min_ty = (self.nodes[prev]
            .y
            .min(self.nodes[ear].y)
            .min(self.nodes[next].y) as u32)
            ^ 0x8000_0000;
        let max_tx = (self.nodes[prev]
            .x
            .max(self.nodes[ear].x)
            .max(self.nodes[next].x) as u32)
            ^ 0x8000_0000;
        let max_ty = (self.nodes[prev]
            .y
            .max(self.nodes[ear].y)
            .max(self.nodes[next].y) as u32)
            ^ 0x8000_0000;
        let min_z = interleave(min_tx, min_ty);
        let max_z = interleave(max_tx, max_ty);

        let (ax, ay) = (self.nodes[prev].px, self.nodes[prev].py);
        let (bx, by) = (self.nodes[ear].px, self.nodes[ear].py);
        let (cx, cy) = (self.nodes[next].px, self.nodes[next].py);
        let prev_idx = self.nodes[prev].idx;
        let next_idx = self.nodes[next].idx;

        let check_node = |node: usize| -> bool {
            let n = &self.nodes[node];
            if n.idx == prev_idx || n.idx == next_idx {
                return false;
            }
            if !point_in_ear(n.px, n.py, ax, ay, bx, by, cx, cy) {
                return false;
            }
            let np = &self.nodes[n.prev];
            let nn = &self.nodes[n.next];
            area(np.px, np.py, n.px, n.py, nn.px, nn.py) >= 0.0
        };

        let mut p = self.nodes[ear].prev_z;
        let mut n = self.nodes[ear].next_z;
        while let (Some(pn), Some(nn)) = (p, n) {
            if self.nodes[pn].morton < min_z || self.nodes[nn].morton > max_z {
                break;
            }
            if check_node(pn) {
                return false;
            }
            p = self.nodes[pn].prev_z;
            if check_node(nn) {
                return false;
            }
            n = self.nodes[nn].next_z;
        }
        while let Some(pn) = p {
            if self.nodes[pn].morton < min_z {
                break;
            }
            if check_node(pn) {
                return false;
            }
            p = self.nodes[pn].prev_z;
        }
        while let Some(nn) = n {
            if self.nodes[nn].morton > max_z {
                break;
            }
            if check_node(nn) {
                return false;
            }
            n = self.nodes[nn].next_z;
        }
        true
    }

    fn is_edge_from_polygon(&self, a: usize, b: usize, is_morton: bool) -> bool {
        if is_morton {
            return self.is_morton_edge_from_polygon(a, b);
        }
        let mut next = a;
        loop {
            let nn = self.nodes[next].next;
            if self.is_point_in_line(next, nn, a) && self.is_point_in_line(next, nn, b) {
                return self.nodes[next].is_next_edge_from_polygon;
            }
            let np = self.nodes[next].prev;
            if self.is_point_in_line(next, np, a) && self.is_point_in_line(next, np, b) {
                return self.nodes[np].is_next_edge_from_polygon;
            }
            next = nn;
            if next == a {
                break;
            }
        }
        false
    }

    fn is_morton_edge_from_polygon(&self, a: usize, b: usize) -> bool {
        let min_tx = (self.nodes[a].x.min(self.nodes[b].x) as u32) ^ 0x8000_0000;
        let min_ty = (self.nodes[a].y.min(self.nodes[b].y) as u32) ^ 0x8000_0000;
        let max_tx = (self.nodes[a].x.max(self.nodes[b].x) as u32) ^ 0x8000_0000;
        let max_ty = (self.nodes[a].y.max(self.nodes[b].y) as u32) ^ 0x8000_0000;
        let min_z = interleave(min_tx, min_ty);
        let max_z = interleave(max_tx, max_ty);

        let check = |node: usize| -> Option<bool> {
            let nn = self.nodes[node].next;
            if self.is_point_in_line(node, nn, a) && self.is_point_in_line(node, nn, b) {
                return Some(self.nodes[node].is_next_edge_from_polygon);
            }
            let np = self.nodes[node].prev;
            if self.is_point_in_line(node, np, a) && self.is_point_in_line(node, np, b) {
                return Some(self.nodes[np].is_next_edge_from_polygon);
            }
            None
        };

        let mut p = self.nodes[a].prev_z;
        let mut n = self.nodes[a].next_z;
        while let (Some(pn), Some(nn)) = (p, n) {
            if self.nodes[pn].morton < min_z || self.nodes[nn].morton > max_z {
                break;
            }
            if let Some(res) = check(pn) {
                return res;
            }
            p = self.nodes[pn].prev_z;
            if let Some(res) = check(nn) {
                return res;
            }
            n = self.nodes[nn].next_z;
        }
        while let Some(pn) = p {
            if self.nodes[pn].morton < min_z {
                break;
            }
            if let Some(res) = check(pn) {
                return res;
            }
            p = self.nodes[pn].prev_z;
        }
        while let Some(nn) = n {
            if self.nodes[nn].morton > max_z {
                break;
            }
            if let Some(res) = check(nn) {
                return res;
            }
            n = self.nodes[nn].next_z;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_tri(
        &self,
        out: &mut Vec<Tri>,
        a: usize,
        ab: bool,
        b: usize,
        bc: bool,
        c: usize,
        ca: bool,
    ) {
        let na = &self.nodes[a];
        let nb = &self.nodes[b];
        let nc = &self.nodes[c];
        out.push(Tri::new(
            (na.x, na.y),
            (nb.x, nb.y),
            (nc.x, nc.y),
            [ab, bc, ca],
        ));
    }

    fn earcut_linked_list(
        &mut self,
        mut curr_ear: Option<usize>,
        out: &mut Vec<Tri>,
        mut state: State,
        morton_optimized: bool,
    ) -> Result<(), String> {
        loop {
            let Some(mut curr) = curr_ear else {
                return Ok(());
            };
            if self.nodes[curr].prev == self.nodes[curr].next {
                return Ok(());
            }
            let mut stop = curr;
            loop {
                let prev_node = self.nodes[curr].prev;
                let next_node = self.nodes[curr].next;
                let is_reflex = area(
                    self.nodes[prev_node].px,
                    self.nodes[prev_node].py,
                    self.nodes[curr].px,
                    self.nodes[curr].py,
                    self.nodes[next_node].px,
                    self.nodes[next_node].py,
                ) >= 0.0;
                if !is_reflex && self.is_ear(curr, morton_optimized) {
                    let ab_from = self.nodes[prev_node].is_next_edge_from_polygon;
                    let bc_from = self.nodes[curr].is_next_edge_from_polygon;
                    let ca_from = self.is_edge_from_polygon(prev_node, next_node, morton_optimized);
                    self.emit_tri(out, prev_node, ab_from, curr, bc_from, next_node, ca_from);
                    self.remove_node(curr, ca_from);
                    curr = self.nodes[next_node].next;
                    stop = curr;
                    if self.nodes[curr].prev == self.nodes[curr].next {
                        return Ok(());
                    }
                    continue;
                }
                curr = next_node;
                if curr == stop {
                    match state {
                        State::Init => {
                            curr_ear = self.filter_points(Some(curr), None);
                            state = State::Cure;
                            break;
                        }
                        State::Cure => {
                            curr_ear =
                                Some(self.cure_local_intersections(curr, out, morton_optimized));
                            state = State::Split;
                            break;
                        }
                        State::Split => {
                            if !self.split_earcut(curr, out, morton_optimized)? {
                                return Err(
                                    "Unable to Tessellate shape. Possible malformed shape detected."
                                        .to_owned(),
                                );
                            }
                            return Ok(());
                        }
                    }
                }
                if self.nodes[curr].prev == self.nodes[curr].next {
                    return Ok(());
                }
            }
        }
    }

    fn cure_local_intersections(
        &mut self,
        mut start_node: usize,
        out: &mut Vec<Tri>,
        morton_optimized: bool,
    ) -> usize {
        let mut node = start_node;
        loop {
            let next_node = self.nodes[node].next;
            let a = self.nodes[node].prev;
            let b = self.nodes[next_node].next;
            if !self.is_vertex_equals(a, b)
                && lines_intersect(
                    self.nodes[a].px,
                    self.nodes[a].py,
                    self.nodes[node].px,
                    self.nodes[node].py,
                    self.nodes[next_node].px,
                    self.nodes[next_node].py,
                    self.nodes[b].px,
                    self.nodes[b].py,
                )
                && self.is_locally_inside(a, b)
                && self.is_locally_inside(b, a)
                && !self.is_intersecting_polygon(
                    a,
                    self.nodes[a].px,
                    self.nodes[a].py,
                    self.nodes[b].px,
                    self.nodes[b].py,
                )
            {
                let ab_from = if self.nodes[a].next == node {
                    self.nodes[a].is_next_edge_from_polygon
                } else {
                    self.is_edge_from_polygon(a, node, morton_optimized)
                };
                let bc_from = if self.nodes[node].next == b {
                    self.nodes[node].is_next_edge_from_polygon
                } else {
                    self.is_edge_from_polygon(node, b, morton_optimized)
                };
                let ca_from = if self.nodes[b].next == a {
                    self.nodes[b].is_next_edge_from_polygon
                } else {
                    self.is_edge_from_polygon(a, b, morton_optimized)
                };
                self.emit_tri(out, a, ab_from, node, bc_from, b, ca_from);
                self.remove_node(node, ca_from);
                self.remove_node(next_node, ca_from);
                node = b;
                start_node = b;
            }
            node = self.nodes[node].next;
            if node == start_node {
                break;
            }
        }
        node
    }

    fn split_earcut(
        &mut self,
        start: usize,
        out: &mut Vec<Tri>,
        morton_optimized: bool,
    ) -> Result<bool, String> {
        let mut search_node = start;
        loop {
            let next_node = self.nodes[search_node].next;
            let mut diagonal = self.nodes[next_node].next;
            while diagonal != self.nodes[search_node].prev {
                if self.nodes[search_node].idx != self.nodes[diagonal].idx
                    && self.is_valid_diagonal(search_node, diagonal)
                {
                    let from_poly =
                        self.is_edge_from_polygon(search_node, diagonal, morton_optimized);
                    let mut split_node = self.split_polygon(search_node, diagonal, from_poly);
                    let s_next = self.nodes[search_node].next;
                    let search_filtered = self.filter_points(Some(search_node), Some(s_next));
                    let sp_next = self.nodes[split_node].next;
                    let split_filtered = self.filter_points(Some(split_node), Some(sp_next));
                    if let (Some(sn), Some(sp)) = (search_filtered, split_filtered) {
                        if morton_optimized {
                            self.sort_by_morton_with_reset(sn);
                            self.sort_by_morton_with_reset(sp);
                        }
                        self.earcut_linked_list(Some(sn), out, State::Init, morton_optimized)?;
                        split_node = sp;
                        self.earcut_linked_list(
                            Some(split_node),
                            out,
                            State::Init,
                            morton_optimized,
                        )?;
                    } else if let Some(sn) = search_filtered {
                        if morton_optimized {
                            self.sort_by_morton_with_reset(sn);
                        }
                        self.earcut_linked_list(Some(sn), out, State::Init, morton_optimized)?;
                    } else if let Some(sp) = split_filtered {
                        if morton_optimized {
                            self.sort_by_morton_with_reset(sp);
                        }
                        self.earcut_linked_list(Some(sp), out, State::Init, morton_optimized)?;
                    }
                    return Ok(true);
                }
                diagonal = self.nodes[diagonal].next;
            }
            search_node = self.nodes[search_node].next;
            if search_node == start {
                break;
            }
        }
        Ok(self.signed_area(start, start) == 0.0)
    }

    fn is_valid_diagonal(&self, a: usize, b: usize) -> bool {
        let an = self.nodes[a].next;
        let ap = self.nodes[a].prev;
        let bn = self.nodes[b].next;
        let bp = self.nodes[b].prev;
        if self.nodes[an].idx == self.nodes[b].idx
            || self.nodes[ap].idx == self.nodes[b].idx
            || !self.is_locally_inside(ap, b)
            || !self.is_locally_inside(bn, a)
            || self.signed_area(a, b) >= 0.0
            || self.signed_area(b, a) >= 0.0
        {
            return false;
        }
        if self.is_vertex_equals(a, b) {
            return true;
        }
        let (ax, ay) = (self.nodes[a].px, self.nodes[a].py);
        let (bx, by) = (self.nodes[b].px, self.nodes[b].py);
        self.is_locally_inside(a, b)
            && self.is_locally_inside(b, a)
            && self.middle_insert(a, ax, ay, bx, by)
            && area(self.nodes[ap].px, self.nodes[ap].py, ax, ay, bx, by) != 0.0
            && area(ax, ay, bx, by, self.nodes[bn].px, self.nodes[bn].py) != 0.0
            && area(self.nodes[an].px, self.nodes[an].py, ax, ay, bx, by) != 0.0
            && area(ax, ay, bx, by, self.nodes[bp].px, self.nodes[bp].py) != 0.0
            && !self.is_intersecting_polygon(a, ax, ay, bx, by)
    }

    fn signed_area(&self, start: usize, end: usize) -> f64 {
        let mut next = start;
        let mut winding_sum = 0.0;
        let (ex, ey) = (self.nodes[end].px, self.nodes[end].py);
        loop {
            let nn = self.nodes[next].next;
            winding_sum += area(
                self.nodes[next].px,
                self.nodes[next].py,
                self.nodes[nn].px,
                self.nodes[nn].py,
                ex,
                ey,
            );
            next = nn;
            if self.nodes[next].next == end {
                break;
            }
        }
        winding_sum
    }

    fn is_locally_inside(&self, a: usize, b: usize) -> bool {
        let ap = self.nodes[a].prev;
        let an = self.nodes[a].next;
        let (apx, apy) = (self.nodes[ap].px, self.nodes[ap].py);
        let (ax, ay) = (self.nodes[a].px, self.nodes[a].py);
        let (anx, any) = (self.nodes[an].px, self.nodes[an].py);
        let (bx, by) = (self.nodes[b].px, self.nodes[b].py);
        let a_val = area(apx, apy, ax, ay, anx, any);
        if a_val == 0.0 {
            false
        } else if a_val < 0.0 {
            area(ax, ay, bx, by, anx, any) >= 0.0 && area(ax, ay, apx, apy, bx, by) >= 0.0
        } else {
            area(ax, ay, bx, by, apx, apy) <= 0.0 || area(ax, ay, anx, any, bx, by) <= 0.0
        }
    }

    fn middle_insert(&self, start: usize, x0: f64, y0: f64, x1: f64, y1: f64) -> bool {
        let mut node = start;
        let mut inside = false;
        let dx = (x0 + x1) / 2.0;
        let dy = (y0 + y1) / 2.0;
        loop {
            let nn = self.nodes[node].next;
            let (nx, ny) = (self.nodes[node].px, self.nodes[node].py);
            let (nnx, nny) = (self.nodes[nn].px, self.nodes[nn].py);
            if (ny > dy) != (nny > dy) && dx < (nnx - nx) * (dy - ny) / (nny - ny) + nx {
                inside = !inside;
            }
            node = nn;
            if node == start {
                break;
            }
        }
        inside
    }

    fn is_intersecting_polygon(&self, start: usize, x0: f64, y0: f64, x1: f64, y1: f64) -> bool {
        let mut node = start;
        loop {
            let nn = self.nodes[node].next;
            if !self.is_vertex_equals_xy(node, x0, y0)
                && !self.is_vertex_equals_xy(node, x1, y1)
                && lines_intersect(
                    self.nodes[node].px,
                    self.nodes[node].py,
                    self.nodes[nn].px,
                    self.nodes[nn].py,
                    x0,
                    y0,
                    x1,
                    y1,
                )
            {
                return true;
            }
            node = nn;
            if node == start {
                break;
            }
        }
        false
    }
}

/// Tessellates a single polygon with optional self-intersection check, matching Lucene 10.6.0.
///
/// # Errors
/// Returns Lucene's error message when the polygon is malformed or self-intersects.
pub fn tessellate_polygon(
    shell: &[P],
    holes: &[Vec<P>],
    coder: Coder,
    check_self_intersections: bool,
) -> Result<Vec<Tri>, String> {
    let total_pts: usize = shell.len() + holes.iter().map(Vec::len).sum::<usize>();
    let mut arena = Arena::new(total_pts + holes.len() * 2 + 8, coder);
    let winding = ring_winding_order(shell);
    let mut outer_node = arena
        .create_doubly_linked_list(shell, winding, 0, WindingOrder::Cw)
        .ok_or_else(|| "Malformed shape detected in Tessellator!".to_owned())?;
    if outer_node == arena.nodes[outer_node].next
        || outer_node == arena.nodes[arena.nodes[outer_node].next].next
    {
        return Err("at least three non-collinear points required".to_owned());
    }
    if !holes.is_empty() {
        outer_node = arena.eliminate_holes(holes, outer_node, shell.len())?;
    }
    let morton_optimized = total_pts > VERTEX_THRESHOLD;
    if morton_optimized {
        arena.sort_by_morton(outer_node);
    }
    if check_self_intersections {
        arena.check_intersection(outer_node, morton_optimized)?;
    }
    let mut out = Vec::with_capacity(total_pts);
    arena.earcut_linked_list(Some(outer_node), &mut out, State::Init, morton_optimized)?;
    if out.is_empty() {
        return Err("Unable to Tessellate shape. Possible malformed shape detected.".to_owned());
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
        out.extend(tessellate_polygon(shell, holes, coder, false)?);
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
                    vec![
                        (x0, *min_y),
                        (x1, *min_y),
                        (x1, *max_y),
                        (x0, *max_y),
                        (x0, *min_y),
                    ]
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
/// thousand vertices are checked by the tessellator's Morton-indexed pass instead.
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
            let (d1, d2) = (
                orient(a.0, a.1, b.0, b.1, c.0, c.1),
                orient(a.0, a.1, b.0, b.1, d.0, d.1),
            );
            let (d3, d4) = (
                orient(c.0, c.1, d.0, d.1, a.0, a.1),
                orient(c.0, c.1, d.0, d.1, b.0, b.1),
            );
            if d1 * d2 < 0 && d3 * d4 < 0 {
                return true;
            }
        }
    }
    false
}
