//! Section 11 (`STAR_TREE`) pre-aggregation index.

pub mod builder;
pub mod format;
pub mod reader;

pub use builder::{
    StarTreeBuildOutput, StarTreeBuilder, StarTreeDimValue, StarTreeDimValueRef, StarTreeMetricAgg,
    StarTreeMetrics,
};
pub use format::{
    DEFAULT_STAR_TREE_MAX_LEAF_DOCS, DEFAULT_STAR_TREE_NAME, DateCalendarGranularity,
    STAR_NODE_ORD, STAR_TREE_ALIGN, STAR_TREE_FORMAT_VERSION, STAR_TREE_MAGIC,
    STAR_TREE_NODE_DEFAULT, STAR_TREE_NODE_LEAF, STAR_TREE_NODE_LEN, STAR_TREE_NODE_STAR,
    STAR_TREE_NONE_IDX, STAR_TREE_SECTION_HEADER_LEN, STAR_TREE_TRAILER_LEN, StarTreeConfig,
    StarTreeDimensionKind, StarTreeDimensionSpec, StarTreeError, StarTreeHeader,
    StarTreeMetricKind, StarTreeMetricSpec, StarTreeNode, StarTreeSectionHeader, civil_from_days,
};
pub use reader::{
    StarTreeDateBucket, StarTreeDimFilter, StarTreeEvalStats, StarTreeReader, StarTreeTermBucket,
};
