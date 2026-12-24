//! Exact port of Lucene 10.6.0 `org.apache.lucene.document.ShapeField` 7D (28-byte) triangle
//! encoding and decoding, plus a compact ASCII framing for passing pre-tessellated triangles from
//! the mapper to the segment sink without tessellating twice.

use super::tess::{Tri, TriKind};

/// Wire width of one encoded triangle: 4 bbox dims + 2 extra corner dims + 1 flag dim, each 4B.
pub const TRI_BYTES: usize = 28;

/// Prefix marking a pre-tessellated triangle payload passed in the internal column buffer.
pub const TRI_PAYLOAD_PREFIX: &str = "T:";

const MINY_MINX_MAXY_MAXX_Y_X: i32 = 0;
const MINY_MINX_Y_X_MAXY_MAXX: i32 = 1;
const MAXY_MINX_Y_X_MINY_MAXX: i32 = 2;
const MAXY_MINX_MINY_MAXX_Y_X: i32 = 3;
const Y_MINX_MINY_X_MAXY_MAXX: i32 = 4;
const Y_MINX_MINY_MAXX_MAXY_X: i32 = 5;
const MAXY_MINX_MINY_X_Y_MAXX: i32 = 6;
const MINY_MINX_Y_MAXX_MAXY_X: i32 = 7;

#[inline]
fn sortable_i32_bytes(v: i32) -> [u8; 4] {
    ((v as u32) ^ 0x8000_0000).to_be_bytes()
}

#[inline]
fn i32_from_sortable_bytes(b: &[u8], offset: usize) -> i32 {
    let raw = u32::from_be_bytes([b[offset], b[offset + 1], b[offset + 2], b[offset + 3]]);
    (raw ^ 0x8000_0000) as i32
}

#[inline]
fn orient_i64(ax: i32, ay: i32, bx: i32, by: i32, cx: i32, cy: i32) -> i32 {
    let v1 = (i64::from(bx) - i64::from(ax)) * (i64::from(cy) - i64::from(ay));
    let v2 = (i64::from(cx) - i64::from(ax)) * (i64::from(by) - i64::from(ay));
    if v1 > v2 {
        1
    } else if v1 < v2 {
        -1
    } else {
        0
    }
}

/// Encodes a [`Tri`] into Lucene's 28-byte `ShapeField` representation:
/// `[minY, minX, maxY, maxX, y, x, bits]` as big-endian sortable `i32`s.
#[must_use]
pub fn encode_triangle(tri: &Tri) -> [u8; TRI_BYTES] {
    let (mut ax, mut ay) = tri.v[0];
    let (mut bx, mut by) = tri.v[1];
    let (mut cx, mut cy) = tri.v[2];
    let [mut ab, mut bc, mut ca] = tri.edge;

    // Rotate edges so minX is at vertex a (tie-break by minY when all X match).
    if bx < ax || cx < ax {
        let (tx, ty, tb) = (ax, ay, ab);
        if bx < cx {
            ax = bx;
            ay = by;
            ab = bc;
            bx = cx;
            by = cy;
            bc = ca;
            cx = tx;
            cy = ty;
            ca = tb;
        } else {
            ax = cx;
            ay = cy;
            ab = ca;
            cx = bx;
            cy = by;
            ca = bc;
            bx = tx;
            by = ty;
            bc = tb;
        }
    } else if ax == bx && ax == cx && (by < ay || cy < ay) {
        let (tx, ty, tb) = (ax, ay, ab);
        if by < cy {
            ax = bx;
            ay = by;
            ab = bc;
            bx = cx;
            by = cy;
            bc = ca;
            cx = tx;
            cy = ty;
            ca = tb;
        } else {
            ax = cx;
            ay = cy;
            ab = ca;
            cx = bx;
            cy = by;
            ca = bc;
            bx = tx;
            by = ty;
            bc = tb;
        }
    }

    // Ensure CCW orientation.
    if orient_i64(ax, ay, bx, by, cx, cy) == -1 {
        let (tx, ty, tb) = (bx, by, ab);
        ab = bc;
        bx = cx;
        by = cy;
        cx = tx;
        cy = ty;
        ca = tb;
    }

    let min_x = ax;
    let min_y = ay.min(by.min(cy));
    let max_x = ax.max(bx.max(cx));
    let max_y = ay.max(by.max(cy));

    let (mut bits, x, y) = if min_y == ay {
        if max_y == by && max_x == bx {
            (MINY_MINX_MAXY_MAXX_Y_X, cx, cy)
        } else if max_y == cy && max_x == cx {
            (MINY_MINX_Y_X_MAXY_MAXX, bx, by)
        } else {
            (MINY_MINX_Y_MAXX_MAXY_X, cx, by)
        }
    } else if max_y == ay {
        if min_y == by && max_x == bx {
            (MAXY_MINX_MINY_MAXX_Y_X, cx, cy)
        } else if min_y == cy && max_x == cx {
            (MAXY_MINX_Y_X_MINY_MAXX, bx, by)
        } else {
            (MAXY_MINX_MINY_X_Y_MAXX, bx, cy)
        }
    } else if max_x == bx && min_y == by {
        (Y_MINX_MINY_MAXX_MAXY_X, cx, ay)
    } else {
        (Y_MINX_MINY_X_MAXY_MAXX, bx, ay)
    };

    if ab {
        bits |= 1 << 3;
    }
    if bc {
        bits |= 1 << 4;
    }
    if ca {
        bits |= 1 << 5;
    }

    let mut out = [0u8; TRI_BYTES];
    out[0..4].copy_from_slice(&sortable_i32_bytes(min_y));
    out[4..8].copy_from_slice(&sortable_i32_bytes(min_x));
    out[8..12].copy_from_slice(&sortable_i32_bytes(max_y));
    out[12..16].copy_from_slice(&sortable_i32_bytes(max_x));
    out[16..20].copy_from_slice(&sortable_i32_bytes(y));
    out[20..24].copy_from_slice(&sortable_i32_bytes(x));
    out[24..28].copy_from_slice(&sortable_i32_bytes(bits));
    out
}

/// Decodes a 28-byte Lucene `ShapeField` triangle back into a [`Tri`].
#[must_use]
pub fn decode_triangle(t: &[u8]) -> Option<Tri> {
    if t.len() < TRI_BYTES {
        return None;
    }
    let bits = i32_from_sortable_bytes(t, 24);
    let t_code = bits & 0b111;
    let d = |idx: usize| i32_from_sortable_bytes(t, idx * 4);
    let (ay, ax, by, bx, cy, cx) = match t_code {
        MINY_MINX_MAXY_MAXX_Y_X => (d(0), d(1), d(2), d(3), d(4), d(5)),
        MINY_MINX_Y_X_MAXY_MAXX => (d(0), d(1), d(4), d(5), d(2), d(3)),
        MAXY_MINX_Y_X_MINY_MAXX => (d(2), d(1), d(4), d(5), d(0), d(3)),
        MAXY_MINX_MINY_MAXX_Y_X => (d(2), d(1), d(0), d(3), d(4), d(5)),
        Y_MINX_MINY_X_MAXY_MAXX => (d(4), d(1), d(0), d(5), d(2), d(3)),
        Y_MINX_MINY_MAXX_MAXY_X => (d(4), d(1), d(0), d(3), d(2), d(5)),
        MAXY_MINX_MINY_X_Y_MAXX => (d(2), d(1), d(0), d(5), d(4), d(3)),
        MINY_MINX_Y_MAXX_MAXY_X => (d(0), d(1), d(4), d(3), d(2), d(5)),
        _ => return None,
    };
    let ab = (bits & (1 << 3)) != 0;
    let bc = (bits & (1 << 4)) != 0;
    let ca = (bits & (1 << 5)) != 0;

    if ax == bx && ay == by {
        if ax == cx && ay == cy {
            Some(Tri {
                v: [(ax, ay), (ax, ay), (ax, ay)],
                edge: [ab, bc, ca],
                kind: TriKind::Point,
            })
        } else {
            Some(Tri {
                v: [(ax, ay), (cx, cy), (ax, ay)],
                edge: [bc || ca, bc, ca],
                kind: TriKind::Line,
            })
        }
    } else if ax == cx && ay == cy {
        Some(Tri {
            v: [(ax, ay), (bx, by), (ax, ay)],
            edge: [ab || bc, bc, ca],
            kind: TriKind::Line,
        })
    } else if bx == cx && by == cy {
        Some(Tri {
            v: [(ax, ay), (bx, by), (ax, ay)],
            edge: [ab || ca, bc, ca],
            kind: TriKind::Line,
        })
    } else {
        Some(Tri {
            v: [(ax, ay), (bx, by), (cx, cy)],
            edge: [ab, bc, ca],
            kind: TriKind::Triangle,
        })
    }
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes a slice of 28-byte triangles as a `T:<base64>` string for the internal buffer column.
#[must_use]
pub fn encode_tris_payload(tris: &[Tri]) -> String {
    let mut raw = Vec::with_capacity(tris.len() * TRI_BYTES);
    for tri in tris {
        raw.extend_from_slice(&encode_triangle(tri));
    }
    let mut out = String::with_capacity(TRI_PAYLOAD_PREFIX.len() + raw.len().div_ceil(3) * 4);
    out.push_str(TRI_PAYLOAD_PREFIX);
    let mut i = 0;
    while i + 3 <= raw.len() {
        let n = (u32::from(raw[i]) << 16) | (u32::from(raw[i + 1]) << 8) | u32::from(raw[i + 2]);
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64_TABLE[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = raw.len() - i;
    if rem == 1 {
        let n = u32::from(raw[i]) << 16;
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = (u32::from(raw[i]) << 16) | (u32::from(raw[i + 1]) << 8);
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

#[inline]
fn b64_val(b: u8) -> Option<u32> {
    match b {
        b'A'..=b'Z' => Some(u32::from(b - b'A')),
        b'a'..=b'z' => Some(u32::from(b - b'a') + 26),
        b'0'..=b'9' => Some(u32::from(b - b'0') + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decodes a `T:<base64>` payload back into raw 28-byte encoded triangles.
#[must_use]
pub fn decode_tris_payload(payload: &str) -> Option<Vec<[u8; TRI_BYTES]>> {
    let b64 = payload.strip_prefix(TRI_PAYLOAD_PREFIX)?.as_bytes();
    if b64.is_empty() || !b64.len().is_multiple_of(4) {
        return None;
    }
    let mut raw = Vec::with_capacity(b64.len() / 4 * 3);
    let mut i = 0;
    while i < b64.len() {
        let a = b64_val(b64[i])?;
        let b = b64_val(b64[i + 1])?;
        let c = if b64[i + 2] == b'=' {
            None
        } else {
            Some(b64_val(b64[i + 2])?)
        };
        let d = if b64[i + 3] == b'=' {
            None
        } else {
            Some(b64_val(b64[i + 3])?)
        };
        let n = (a << 18) | (b << 12) | (c.unwrap_or(0) << 6) | d.unwrap_or(0);
        raw.push(((n >> 16) & 0xff) as u8);
        if c.is_some() {
            raw.push(((n >> 8) & 0xff) as u8);
        }
        if d.is_some() {
            raw.push((n & 0xff) as u8);
        }
        i += 4;
    }
    if !raw.len().is_multiple_of(TRI_BYTES) {
        return None;
    }
    let (chunks, _) = raw.as_chunks::<TRI_BYTES>();
    Some(chunks.to_vec())
}
