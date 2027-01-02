//! Canonical, doc-group-atomic `PutMappingDelta` types, Protobuf wire encoding, and partial-apply
//! execution against [`ClusterState`].
//!
//! Every [`CanonicalPutMappingDelta`] sorts fields alphabetically by `field_name` within each
//! [`DocMappingGroup`], sorts attributes via [`BTreeMap`], deduplicates identical field
//! definitions, rejects intra-group field conflicts cleanly, and orders groups deterministically by
//! `(group_index, doc_id)`. As a result, Raft log serialization and replay are 100% bit-identical
//! across all replicas with zero `HashMap` iteration dependence.

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;

use prost::Message;
use quorix_common::{
    ClusterState, FieldMapping, FieldType, IndexMapping, IndexMetadata, QuorixError, QuorixResult,
    stage_mapping_group,
};
use serde::{Deserialize, Serialize};

/// Key-value attribute entry inside [`FieldMappingEntryProto`].
#[derive(Clone, PartialEq, Eq, Message)]
pub struct FieldAttributeProto {
    /// Attribute name.
    #[prost(string, tag = "1")]
    pub key: String,
    /// Attribute value.
    #[prost(string, tag = "2")]
    pub value: String,
}

/// Wire Protobuf representation of [`FieldMappingEntry`].
#[derive(Clone, PartialEq, Eq, Message)]
pub struct FieldMappingEntryProto {
    /// Dotted field name.
    #[prost(string, tag = "1")]
    pub field_name: String,
    /// Canonical OpenSearch field type string (e.g., `"keyword"`, `"long"`, `"text"`).
    #[prost(string, tag = "2")]
    pub field_type: String,
    /// Optional mapping attributes ordered alphabetically by `key`.
    #[prost(message, repeated, tag = "3")]
    pub attributes: Vec<FieldAttributeProto>,
}

/// Wire Protobuf representation of [`DocMappingGroup`].
#[derive(Clone, PartialEq, Eq, Message)]
pub struct DocMappingGroupProto {
    /// Document identifier correlating apply outcomes back to the source document.
    #[prost(string, tag = "1")]
    pub doc_id: String,
    /// Deterministic group index inside the batch.
    #[prost(uint32, tag = "2")]
    pub group_index: u32,
    /// Fields sorted alphabetically by `field_name`.
    #[prost(message, repeated, tag = "3")]
    pub fields: Vec<FieldMappingEntryProto>,
}

/// Wire Protobuf representation of [`CanonicalPutMappingDelta`].
#[derive(Clone, PartialEq, Eq, Message)]
pub struct CanonicalPutMappingDeltaProto {
    /// Target index name.
    #[prost(string, tag = "1")]
    pub index_name: String,
    /// Document mapping groups ordered deterministically by `(group_index, doc_id)`.
    #[prost(message, repeated, tag = "2")]
    pub groups: Vec<DocMappingGroupProto>,
}

/// Single field mapping declaration inside a [`DocMappingGroup`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FieldMappingEntry {
    /// Field name (or dotted path).
    pub field_name: String,
    /// OpenSearch field type name (e.g., `"text"`, `"keyword"`, `"long"`).
    pub field_type: String,
    /// Optional mapping attributes stored in deterministic alphabetical order.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, String>,
}

impl FieldMappingEntry {
    /// Creates a new [`FieldMappingEntry`] with no optional attributes.
    #[must_use]
    pub fn new(field_name: impl Into<String>, field_type: impl Into<String>) -> Self {
        Self {
            field_name: field_name.into(),
            field_type: field_type.into(),
            attributes: BTreeMap::new(),
        }
    }

    /// Inserts an optional mapping attribute and returns `self` for chaining.
    #[must_use]
    pub fn with_attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// Replaces optional mapping attributes from any key-value iterator in canonical order.
    #[must_use]
    pub fn with_attributes<I, K, V>(mut self, attrs: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.attributes = attrs
            .into_iter()
            .map(|(k, v)| (k.into(), v.into()))
            .collect();
        self
    }

    /// Parses `field_type` into a canonical [`FieldType`].
    pub fn parse_field_type(&self) -> QuorixResult<FieldType> {
        parse_field_type_str(&self.field_type)
    }

    /// Converts this wire entry into a [`FieldMapping`] validated by the shared mapping merge.
    pub fn to_field_mapping(&self) -> QuorixResult<FieldMapping> {
        let field_type = self.parse_field_type()?;
        let mut mapping = FieldMapping::new(self.field_name.clone(), field_type);
        let mut extra_meta = BTreeMap::new();

        for (k, v) in &self.attributes {
            match k.as_str() {
                "indexed" | "index" => {
                    mapping.indexed = parse_bool_attr(k, v)?;
                }
                "doc_values" => {
                    mapping.doc_values = parse_bool_attr(k, v)?;
                }
                "stored" | "store" => {
                    let b = parse_bool_attr(k, v)?;
                    mapping.stored = b;
                    mapping.store = Some(b);
                }
                "analyzer" => {
                    mapping.analyzer = Some(v.clone());
                }
                "ignore_above" => {
                    let parsed = v
                        .parse::<u32>()
                        .map_err(|err| QuorixError::IllegalArgument {
                            reason: format!(
                                "invalid ignore_above attribute '{v}' on field '{}': {err}",
                                self.field_name
                            ),
                        })?;
                    mapping.ignore_above = Some(parsed);
                }
                "coerce" => {
                    mapping.coerce = Some(parse_bool_attr(k, v)?);
                }
                "ignore_malformed" => {
                    mapping.ignore_malformed = Some(parse_bool_attr(k, v)?);
                }
                "enabled" => {
                    mapping.enabled = Some(parse_bool_attr(k, v)?);
                }
                "null_value" => {
                    mapping.null_value = Some(v.clone());
                }
                "alias_path" | "path" => {
                    mapping.alias_path = Some(v.clone());
                }
                "value" | "constant_value" => {
                    mapping.constant_value = Some(v.clone());
                }
                other => {
                    extra_meta.insert(other.to_owned(), v.clone());
                }
            }
        }

        if !extra_meta.is_empty() {
            mapping.meta = Some(extra_meta);
        }

        Ok(mapping)
    }

    fn to_proto(&self) -> FieldMappingEntryProto {
        let attributes = self
            .attributes
            .iter()
            .map(|(key, value)| FieldAttributeProto {
                key: key.clone(),
                value: value.clone(),
            })
            .collect();
        FieldMappingEntryProto {
            field_name: self.field_name.clone(),
            field_type: self.field_type.clone(),
            attributes,
        }
    }

    fn from_proto(proto: FieldMappingEntryProto) -> Self {
        let attributes = proto
            .attributes
            .into_iter()
            .map(|a| (a.key, a.value))
            .collect();
        Self {
            field_name: proto.field_name,
            field_type: proto.field_type,
            attributes,
        }
    }
}

/// Parses an OpenSearch field type name into [`FieldType`].
pub(crate) fn parse_field_type_str(value: &str) -> QuorixResult<FieldType> {
    let quoted = serde_json::Value::String(value.to_owned());
    serde_json::from_value::<FieldType>(quoted).map_err(|_| QuorixError::IllegalArgument {
        reason: format!("unknown field type '{value}'"),
    })
}

fn parse_bool_attr(key: &str, value: &str) -> QuorixResult<bool> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(QuorixError::IllegalArgument {
            reason: format!(
                "invalid boolean attribute '{key}': expected true/false, got '{other}'"
            ),
        }),
    }
}

/// Atomic per-document mapping group inside a [`CanonicalPutMappingDelta`].
///
/// Fields are always sorted alphabetically by `field_name` and deduplicated if identical.
/// Intra-group conflicts (same `field_name` with differing `field_type` or attributes) are
/// rejected at construction time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocMappingGroup {
    /// Originating document identifier for correlating apply outcomes.
    pub doc_id: String,
    /// Deterministic group index within the batch.
    pub group_index: u32,
    /// Canonically sorted, deduplicated field declarations.
    pub fields: Vec<FieldMappingEntry>,
}

impl DocMappingGroup {
    /// Builds a canonically ordered, deduplicated [`DocMappingGroup`].
    ///
    /// Returns [`QuorixError::IllegalArgument`] if the same `field_name` appears more than once
    /// inside this group with a different `field_type` or differing attributes.
    pub fn new(
        doc_id: impl Into<String>,
        group_index: u32,
        fields: Vec<FieldMappingEntry>,
    ) -> QuorixResult<Self> {
        let doc_id = doc_id.into();
        let mut canonical: BTreeMap<String, FieldMappingEntry> = BTreeMap::new();

        for entry in fields {
            if entry.field_name.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("empty field_name in doc mapping group '{doc_id}'"),
                });
            }
            if let Some(existing) = canonical.get(&entry.field_name) {
                if existing.field_type != entry.field_type {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "intra-group field type conflict in doc '{doc_id}' for field '{}': '{}' vs '{}'",
                            entry.field_name, existing.field_type, entry.field_type
                        ),
                    });
                }
                if existing.attributes != entry.attributes {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "intra-group field attribute conflict in doc '{doc_id}' for field '{}'",
                            entry.field_name
                        ),
                    });
                }
                // Identical duplicate: deduplicate silently.
                continue;
            }
            canonical.insert(entry.field_name.clone(), entry);
        }

        Ok(Self {
            doc_id,
            group_index,
            fields: canonical.into_values().collect(),
        })
    }

    /// Convenience constructor building a canonical [`DocMappingGroup`] from any `(field, type)`
    /// iterator (such as a `HashMap<String, String>`).
    pub fn from_field_map<I, K, V>(
        doc_id: impl Into<String>,
        group_index: u32,
        fields: I,
    ) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let entries = fields
            .into_iter()
            .map(|(k, v)| FieldMappingEntry::new(k, v))
            .collect();
        Self::new(doc_id, group_index, entries)
    }

    fn to_proto(&self) -> DocMappingGroupProto {
        DocMappingGroupProto {
            doc_id: self.doc_id.clone(),
            group_index: self.group_index,
            fields: self
                .fields
                .iter()
                .map(FieldMappingEntry::to_proto)
                .collect(),
        }
    }

    fn from_proto(proto: DocMappingGroupProto) -> QuorixResult<Self> {
        let fields = proto
            .fields
            .into_iter()
            .map(FieldMappingEntry::from_proto)
            .collect();
        Self::new(proto.doc_id, proto.group_index, fields)
    }
}

/// Deterministic, canonically ordered batch of per-document mapping groups replicated over Raft.
///
/// Serialization via [`Self::encode_proto`] is guaranteed to produce bit-identical bytes across
/// all replicas regardless of caller input ordering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalPutMappingDelta {
    /// Target index name.
    pub index_name: String,
    /// Canonically ordered document mapping groups sorted by `(group_index, doc_id)`.
    pub groups: Vec<DocMappingGroup>,
}

impl CanonicalPutMappingDelta {
    /// Constructs a canonical [`CanonicalPutMappingDelta`], sorting fields alphabetically inside
    /// every group, deduplicating identical entries, rejecting intra-group conflicts, and sorting
    /// groups deterministically by `(group_index, doc_id)`.
    pub fn new(index_name: impl Into<String>, groups: Vec<DocMappingGroup>) -> QuorixResult<Self> {
        let index_name = index_name.into();
        if index_name.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "index_name must not be empty in CanonicalPutMappingDelta".to_owned(),
            });
        }

        let mut canonical_groups = Vec::with_capacity(groups.len());
        for group in groups {
            canonical_groups.push(DocMappingGroup::new(
                group.doc_id,
                group.group_index,
                group.fields,
            )?);
        }
        canonical_groups
            .sort_by(|a, b| (a.group_index, &a.doc_id).cmp(&(b.group_index, &b.doc_id)));

        Ok(Self {
            index_name,
            groups: canonical_groups,
        })
    }

    /// Encodes this delta into deterministic canonical Protobuf bytes.
    #[must_use]
    pub fn encode_proto(&self) -> Vec<u8> {
        let proto = CanonicalPutMappingDeltaProto {
            index_name: self.index_name.clone(),
            groups: self.groups.iter().map(DocMappingGroup::to_proto).collect(),
        };
        proto.encode_to_vec()
    }

    /// Decodes and re-canonicalizes a [`CanonicalPutMappingDelta`] from Protobuf bytes.
    pub fn decode_proto(bytes: &[u8]) -> io::Result<Self> {
        let proto = CanonicalPutMappingDeltaProto::decode(bytes).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid CanonicalPutMappingDelta protobuf: {err}"),
            )
        })?;
        let mut groups = Vec::with_capacity(proto.groups.len());
        for g in proto.groups {
            let group = DocMappingGroup::from_proto(g)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))?;
            groups.push(group);
        }
        Self::new(proto.index_name, groups)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))
    }
}

/// Outcome for a single [`DocMappingGroup`] evaluated during partial-apply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GroupApplyOutcome {
    /// Every field in the group passed validation and `total_fields.limit` and was committed
    /// atomically.
    Committed {
        /// Originating document identifier.
        doc_id: String,
        /// Deterministic group index.
        group_index: u32,
        /// Number of new fields added to the index mapping.
        fields_added: usize,
    },
    /// At least one field conflicted or exceeded `total_fields.limit`; the entire group was
    /// rejected with zero phantom fields leaked.
    Rejected {
        /// Originating document identifier.
        doc_id: String,
        /// Deterministic group index.
        group_index: u32,
        /// Human-readable rejection reason.
        reason: String,
    },
}

/// Result returned by [`crate::OpenRaftMetadataStore::apply_mapping_groups`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PutMappingBatchResult {
    /// Committed `mapping_version` of the target index after evaluating all groups.
    pub new_mapping_version: u64,
    /// Per-group outcomes in canonical `(group_index, doc_id)` order.
    pub outcomes: Vec<GroupApplyOutcome>,
}

/// Applies a [`CanonicalPutMappingDelta`] with per-group atomic partial-apply semantics onto a
/// [`ClusterState`].
///
/// Returns the result and the next state when anything changed. Each valid mutating group atomically commits all of its fields
/// and increments `mapping_version` by 1. Any group containing a field error, conflict, or
/// `total_fields.limit` overflow is rejected in full with zero phantom fields leaked while
/// sibling groups continue to apply cleanly.
pub(crate) fn apply_mapping_groups(
    state: &ClusterState,
    delta: &CanonicalPutMappingDelta,
) -> QuorixResult<(PutMappingBatchResult, Option<ClusterState>)> {
    let Some(index_uuid) = state.indices_by_name.get(&delta.index_name).copied() else {
        return Err(QuorixError::IndexNotFound {
            index: delta.index_name.clone(),
            index_uuid: None,
        });
    };
    let Some(existing_meta) = state.indices.get(&index_uuid).cloned() else {
        return Err(QuorixError::IndexNotFound {
            index: delta.index_name.clone(),
            index_uuid: Some(index_uuid.to_string()),
        });
    };

    let mut accepted_fields = existing_meta.mapping.fields.clone();
    let mut current_total = existing_meta.mapping.total_field_count();
    let limit = existing_meta.settings.total_fields_limit;
    let mut next_mapping_version = existing_meta.mapping.version;
    let mut any_mutated = false;
    let mut outcomes = Vec::with_capacity(delta.groups.len());

    for group in &delta.groups {
        let mut common_fields = Vec::with_capacity(group.fields.len());
        let mut convert_err = None;
        for entry in &group.fields {
            match entry.to_field_mapping() {
                Ok(fm) => common_fields.push(fm),
                Err(err) => {
                    convert_err = Some(err.to_string());
                    break;
                }
            }
        }
        if let Some(reason) = convert_err {
            outcomes.push(GroupApplyOutcome::Rejected {
                doc_id: group.doc_id.clone(),
                group_index: group.group_index,
                reason,
            });
            continue;
        }

        let common_group = quorix_common::DocMappingGroup::new(group.group_index, common_fields);
        match stage_mapping_group(&common_group, &accepted_fields, current_total, limit) {
            Ok((staged, added_count, group_mutated)) => {
                for (name, field) in staged {
                    accepted_fields.insert(name, field);
                }
                current_total = current_total.saturating_add(added_count);
                if group_mutated {
                    next_mapping_version =
                        next_mapping_version.checked_add(1).ok_or_else(|| {
                            QuorixError::IllegalArgument {
                                reason: format!(
                                    "mapping_version overflow for index [{}]",
                                    existing_meta.name
                                ),
                            }
                        })?;
                    any_mutated = true;
                }
                outcomes.push(GroupApplyOutcome::Committed {
                    doc_id: group.doc_id.clone(),
                    group_index: group.group_index,
                    fields_added: added_count,
                });
            }
            Err(reason) => {
                outcomes.push(GroupApplyOutcome::Rejected {
                    doc_id: group.doc_id.clone(),
                    group_index: group.group_index,
                    reason: reason.to_string(),
                });
            }
        }
    }

    let next_state = if any_mutated {
        let updated_meta = Arc::new(IndexMetadata {
            uuid: existing_meta.uuid,
            name: existing_meta.name.clone(),
            settings: existing_meta.settings.clone(),
            mapping: IndexMapping {
                version: next_mapping_version,
                dynamic: existing_meta.mapping.dynamic,
                date_detection: existing_meta.mapping.date_detection,
                dynamic_date_formats: existing_meta.mapping.dynamic_date_formats.clone(),
                numeric_detection: existing_meta.mapping.numeric_detection,
                dynamic_templates: existing_meta.mapping.dynamic_templates.clone(),
                dynamic_templates_explicit: existing_meta.mapping.dynamic_templates_explicit,
                dynamic_explicit: existing_meta.mapping.dynamic_explicit,
                source_enabled: existing_meta.mapping.source_enabled,
                source_includes: existing_meta.mapping.source_includes.clone(),
                source_excludes: existing_meta.mapping.source_excludes.clone(),
                field_names_enabled: existing_meta.mapping.field_names_enabled,
                meta_json: existing_meta.mapping.meta_json.clone(),
                routing_required: existing_meta.mapping.routing_required,
                disable_objects: existing_meta.mapping.disable_objects,
                fields: accepted_fields,
            },
            shards: Arc::clone(&existing_meta.shards),
            allocation: existing_meta.allocation.clone(),
            shard_allocations: existing_meta.shard_allocations.clone(),
        });
        let next_state_version =
            state
                .state_version
                .checked_add(1)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "cluster state_version overflow".to_owned(),
                })?;
        let mut next = state.clone();
        Arc::make_mut(&mut next.indices).insert(index_uuid, updated_meta);
        next.state_version = next_state_version;
        Some(next)
    } else {
        None
    };

    Ok((
        PutMappingBatchResult {
            new_mapping_version: next_mapping_version,
            outcomes,
        },
        next_state,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{ClusterStateDelta, IndexAllocation, IndexSettings, IndexUuid};

    fn split_state() -> ClusterState {
        let uuid = IndexUuid::from_bytes([9; 16]);
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test")
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                name: "split_logs".to_owned(),
                uuid,
                settings: IndexSettings::new(2, 0),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .unwrap()
            .next_state;
        let mut meta = (**state.index_by_uuid(&uuid).unwrap()).clone();
        meta.shard_allocations = vec![IndexAllocation {
            primary_term: 1,
            ..IndexAllocation::default()
        }];
        Arc::make_mut(&mut state.indices).insert(uuid, Arc::new(meta));
        state
    }

    fn delta_for(doc_id: &str, field_type: &str) -> CanonicalPutMappingDelta {
        let group =
            DocMappingGroup::new(doc_id, 0, vec![FieldMappingEntry::new("x", field_type)]).unwrap();
        CanonicalPutMappingDelta::new("split_logs", vec![group]).unwrap()
    }

    #[test]
    fn concurrent_units_with_conflicting_field_types_commit_one_mapping_in_either_order() {
        for (first, second, winner) in [
            ("long", "keyword", FieldType::Long),
            ("keyword", "long", FieldType::Keyword),
        ] {
            let state0 = split_state();
            let (r1, next1) = apply_mapping_groups(&state0, &delta_for("u0", first)).unwrap();
            let state1 = next1.expect("first unit commits mapping");
            assert!(matches!(
                r1.outcomes.as_slice(),
                [GroupApplyOutcome::Committed { .. }]
            ));
            let (r2, next2) = apply_mapping_groups(&state1, &delta_for("u1", second)).unwrap();
            assert!(next2.is_none());
            assert!(matches!(
                r2.outcomes.as_slice(),
                [GroupApplyOutcome::Rejected { .. }]
            ));
            let meta = state1.index_by_name("split_logs").unwrap();
            assert_eq!(meta.mapping.fields.get("x").unwrap().field_type, winner);
            assert!(meta.is_split());
            assert_eq!(meta.shard_allocations.len(), 1);
        }
    }

    #[test]
    fn concurrent_units_keep_disjoint_fields_and_enforce_total_fields_limit() {
        let state0 = split_state();
        let d_a = CanonicalPutMappingDelta::new(
            "split_logs",
            vec![DocMappingGroup::new("u0", 0, vec![FieldMappingEntry::new("a", "long")]).unwrap()],
        )
        .unwrap();
        let d_b = CanonicalPutMappingDelta::new(
            "split_logs",
            vec![
                DocMappingGroup::new("u1", 0, vec![FieldMappingEntry::new("b", "keyword")])
                    .unwrap(),
            ],
        )
        .unwrap();
        let (_, next1) = apply_mapping_groups(&state0, &d_a).unwrap();
        let state1 = next1.expect("first field commits");
        let (_, next2) = apply_mapping_groups(&state1, &d_b).unwrap();
        let state2 = next2.expect("second disjoint field commits");
        let meta = state2.index_by_name("split_logs").unwrap();
        assert_eq!(
            meta.mapping.fields.get("a").unwrap().field_type,
            FieldType::Long
        );
        assert_eq!(
            meta.mapping.fields.get("b").unwrap().field_type,
            FieldType::Keyword
        );
        assert_eq!(meta.mapping.version, 3);
        assert_eq!(meta.shard_allocations.len(), 1);

        let mut limited = split_state();
        let uuid = limited.index_by_name("split_logs").unwrap().uuid;
        let mut limited_meta = (**limited.index_by_uuid(&uuid).unwrap()).clone();
        limited_meta.settings.total_fields_limit = 1;
        Arc::make_mut(&mut limited.indices).insert(uuid, Arc::new(limited_meta));
        let (_, l1) = apply_mapping_groups(&limited, &d_a).unwrap();
        let l1 = l1.expect("first field fits limit");
        let (r2, l2) = apply_mapping_groups(&l1, &d_b).unwrap();
        assert!(l2.is_none());
        assert!(matches!(
            r2.outcomes.as_slice(),
            [GroupApplyOutcome::Rejected { .. }]
        ));
        let final_meta = l1.index_by_name("split_logs").unwrap();
        assert!(final_meta.mapping.fields.contains_key("a"));
        assert!(!final_meta.mapping.fields.contains_key("b"));
        assert_eq!(final_meta.mapping.version, 2);
    }
}
