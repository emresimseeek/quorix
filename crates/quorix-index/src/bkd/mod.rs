//! 1D & multi-dimensional order-preserving BKD-Tree (`i64`, `u64`, `f64`, `date_millis`, 16B
//! `ip`, 2D `geo_point`/`xy_point`, 4D tessellated `geo_shape`/`xy_shape`) with
//! `CELL_INSIDE_QUERY` short-circuiting and 64B-aligned `SIMD-BP128` leaves.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

pub mod format;
pub mod geo;
pub mod geometry;
pub mod ip;
pub mod keys;
pub mod nd;
pub mod reader;
pub mod writer;

pub use format::{
    BKD_1D_BYTES_PER_DIM, BKD_1D_NUM_DIMS, BKD_FIELD_DIR_ENTRY_LEN, BKD_FORMAT_VERSION,
    BKD_INNER_HEADER_LEN, BKD_INNER_NODE_LEN, BKD_LEAF_ALIGN, BKD_LEAF_HEADER_LEN,
    BKD_SECTION_HEADER_LEN, BKD_SECTION_MAGIC, BkdError, BkdFieldDirEntry, BkdLeafHeader,
    BkdSectionHeader, DEFAULT_MAX_POINTS_IN_LEAF,
};
pub use geo::{
    GeoBoundingBox, MAX_LATITUDE, MAX_LONGITUDE, MIN_LATITUDE, MIN_LONGITUDE, XyBoundingBox,
    decode_f32_ordered, decode_geo_point, decode_xy_point, dequantize_lat, dequantize_lon,
    encode_f32_ordered, encode_geo_point, encode_geo_point_order, encode_xy_point, quantize_lat,
    quantize_lon, split_dateline_bbox,
};
pub use geometry::{
    Coord2D, Envelope2D, Geometry, Polygon, Triangle2D, encode_geo_bbox_4d, encode_geometry_4d,
    encode_xy_bbox_4d, pack_4d_u32, parse_geojson, parse_wkt, point_in_polygon, point_in_ring,
    point_in_triangle, point_in_triangle_or_edge, point_on_segment, segments_intersect,
    shape_intersects_bbox, split_polygon_dateline, split_segment_dateline, tessellate_polygon,
    triangle_bbox_4d_geo, triangle_bbox_4d_xy, triangle_inside_bbox, triangle_intersects_bbox,
    unpack_4d_u32,
};
pub use ip::{IpRange, decode_ip_key, encode_cidr_range, encode_ip_key};
pub use keys::{
    BKD_KEY_BYTES_1D, BKD_KEY_BYTES_16, BkdKeyKind, BkdNdKeyKind, BkdRangeQuery, BkdRelation,
    decode_date_millis_key, decode_f64_key, decode_i64_key, decode_u64_key, encode_date_millis_key,
    encode_f64_key, encode_i64_key, encode_u64_key,
};
pub use nd::{BkdNdFieldBuilder, BkdNdFieldReader, PointRelation};
pub use reader::{BkdFieldReader, BkdQueryStats, BkdSectionReader};
pub(crate) use writer::encode_sorted_points_file;
pub use writer::{BkdFieldBuilder, BkdSectionWriter};
