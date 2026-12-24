//! Shapes the way Lucene indexes and queries them: parts parsed from GeoJSON or WKT with the
//! rules of the `geo_shape` and `xy_shape` mappers, quantized triangles with edge flags, and the
//! relations of `Component2D` evaluated on the decoded triangles of a document.

mod codec;
mod component;
mod parse;
mod quant;
mod tess;

pub use codec::{
    TRI_BYTES, TRI_PAYLOAD_PREFIX, decode_triangle, decode_tris_payload, encode_triangle,
    encode_tris_payload,
};
pub use component::{CellRelation, QueryShape, Relation};
pub use parse::{
    ShapeOptions, canonical_text, parse_for_index, parse_lookup, parse_query_shape, parse_shape,
    parts_of_stored,
};
pub use quant::Coder;
pub use tess::{Tri, TriKind, tessellate_polygon, triangles_of};

/// One coordinate pair: `(x, y)`, longitude and latitude for geographic shapes.
pub type P = (f64, f64);

/// A simple part of a shape. Collections and multi shapes are flattened into parts.
#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    /// A point.
    Point(P),
    /// A line of at least two points.
    Line(Vec<P>),
    /// A polygon: closed shell and closed holes.
    Polygon {
        /// Closed exterior ring.
        shell: Vec<P>,
        /// Closed interior rings.
        holes: Vec<Vec<P>>,
    },
    /// An envelope; `min_x > max_x` crosses the date line.
    Rect {
        /// West edge.
        min_x: f64,
        /// East edge.
        max_x: f64,
        /// South edge.
        min_y: f64,
        /// North edge.
        max_y: f64,
    },
    /// A circle (query side only); the radius is in meters for geographic shapes.
    Circle {
        /// Center.
        center: P,
        /// Radius.
        radius: f64,
    },
}

/// The component of a query shape, built once and shared by the clones of the query.
#[derive(Clone)]
pub struct Prepared {
    id: u64,
    cell: std::sync::Arc<std::sync::OnceLock<Result<QueryShape, String>>>,
}

impl Default for Prepared {
    fn default() -> Self {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            cell: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }
}

impl std::fmt::Debug for Prepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Prepared")
    }
}

impl PartialEq for Prepared {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// A shape of a query: parts, or a reference to a pre-indexed shape that the engine resolves.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeSpec {
    /// Parts of the shape; empty while `lookup` is unresolved.
    pub parts: Vec<Part>,
    /// Pre-indexed shape to fetch.
    pub lookup: Option<ShapeLookup>,
    /// The query component of the parts.
    pub prepared: Prepared,
    /// Why the shape is invalid; the shards fail with it when they build the query.
    pub invalid: Option<String>,
}

/// Where a pre-indexed shape lives.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeLookup {
    /// Index of the document.
    pub index: String,
    /// Id of the document.
    pub id: String,
    /// Path of the shape in the document; `shape` when absent.
    pub path: Option<String>,
    /// Routing of the document.
    pub routing: Option<String>,
}

impl ShapeSpec {
    /// A spec of parts.
    #[must_use]
    pub fn of(parts: Vec<Part>) -> Self {
        Self {
            parts,
            lookup: None,
            prepared: Prepared::default(),
            invalid: None,
        }
    }

    /// A spec of a shape that the shards refuse.
    #[must_use]
    pub fn invalid(reason: String) -> Self {
        Self {
            invalid: Some(reason),
            ..Self::of(Vec::new())
        }
    }

    /// A spec that names a pre-indexed shape.
    #[must_use]
    pub fn lookup(lookup: ShapeLookup) -> Self {
        Self {
            parts: Vec::new(),
            lookup: Some(lookup),
            prepared: Prepared::default(),
            invalid: None,
        }
    }

    /// The query component of the parts, built on first use.
    #[must_use]
    pub fn component(&self, coder: Coder) -> &Result<QueryShape, String> {
        self.prepared
            .cell
            .get_or_init(|| QueryShape::new(&self.parts, coder))
    }

    /// Monotonic identifier unique to this shape instance for per-segment query caching.
    #[must_use]
    pub fn cache_id(&self) -> u64 {
        self.prepared.id
    }
}
