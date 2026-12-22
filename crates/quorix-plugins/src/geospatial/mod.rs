//! OpenSearch 3.10.1 Geospatial plugin: IP2Geo CIDR lookup table and GeoJSON upload API.

#![deny(unsafe_code)]

pub mod ip2geo;
pub mod json;
pub mod router;

pub use ip2geo::{
    DatasourceState, GeoIpRecord, GeoJsonUploadRecord, GeoUploadStats, GeospatialEngine,
    Ip2GeoDatasource, Ip2GeoTable,
};
pub use json::{GeoJson, parse_json};
pub use router::{GEOSPATIAL_API_OPERATIONS, GeospatialPluginRouter};
