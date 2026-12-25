//! Field collapsing: only the best hit of every distinct field value is kept.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use hashbrown::{HashMap, HashSet};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, SegmentReader};

use crate::coordinator::WorstFirst;
use crate::request::SortSpec;
use crate::sort::{SortCandidate, compare_candidates};

/// Value of the collapse field. Documents without a value form one group.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum GroupKey {
    Missing,
    Long(i64),
    Unsigned(u64),
    Double(u64),
    Term(Vec<u8>),
}

impl GroupKey {
    /// One byte for the kind, then the value.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let (kind, value): (u8, Vec<u8>) = match self {
            Self::Missing => (0, Vec::new()),
            Self::Long(v) => (1, v.to_le_bytes().to_vec()),
            Self::Unsigned(v) => (2, v.to_le_bytes().to_vec()),
            Self::Double(v) => (3, v.to_le_bytes().to_vec()),
            Self::Term(v) => (4, v.clone()),
        };
        let mut out = Vec::with_capacity(value.len() + 1);
        out.push(kind);
        out.extend_from_slice(&value);
        out
    }
}

/// Reads the group of a document.
pub(crate) fn group_key(
    segment: &dyn SegmentReader,
    field: &str,
    doc_id: u32,
    sec: &SecurityContext,
) -> QuorixResult<GroupKey> {
    fn single<T>(
        doc_id: u32,
        mut values: impl Iterator<Item = T>,
        key: impl Fn(T) -> GroupKey,
    ) -> QuorixResult<GroupKey> {
        let Some(value) = values.next() else {
            return Ok(GroupKey::Missing);
        };
        if values.next().is_some() {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "failed to collapse {doc_id}, the collapse field must be single valued"
                ),
            });
        }
        Ok(key(value))
    }

    let Some(dv) = segment
        .field_id_by_name(field, sec)
        .and_then(|fid| segment.doc_values(fid, sec))
    else {
        return Ok(GroupKey::Missing);
    };
    match dv.raw_column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            single(doc_id, dv.iter_doc_values_i64(doc_id)?, GroupKey::Long)
        }
        ColumnKind::NumericU64 => {
            single(doc_id, dv.iter_doc_values_u64(doc_id)?, GroupKey::Unsigned)
        }
        ColumnKind::NumericF64 => single(doc_id, dv.iter_doc_values_f64(doc_id)?, |v| {
            GroupKey::Double(v.to_bits())
        }),
        ColumnKind::Boolean => single(doc_id, dv.iter_doc_values_bool(doc_id)?, |v| {
            GroupKey::Long(i64::from(v))
        }),
        ColumnKind::SortedKeyword => {
            single(doc_id, dv.doc_terms(doc_id)?.into_iter(), GroupKey::Term)
        }
    }
}

/// Best hit of each of the best `k` groups of one segment.
///
/// A group that was pushed out can come back: its best hit was worse than those of `k` other
/// groups, and these only get better.
pub(crate) struct GroupedHits<'a> {
    segment: &'a dyn SegmentReader,
    field: &'a str,
    sec: &'a SecurityContext,
    ranked: BTreeMap<WorstFirst<'a>, GroupKey>,
    best: HashMap<GroupKey, SortCandidate>,
    error: Option<QuorixError>,
}

impl<'a> GroupedHits<'a> {
    pub(crate) fn new(
        segment: &'a dyn SegmentReader,
        field: &'a str,
        sec: &'a SecurityContext,
    ) -> Self {
        Self {
            segment,
            field,
            sec,
            ranked: BTreeMap::new(),
            best: HashMap::new(),
            error: None,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.ranked.len()
    }

    pub(crate) fn worst(&self) -> Option<&SortCandidate> {
        self.ranked.last_key_value().map(|(w, _)| &w.cand)
    }

    pub(crate) fn push(&mut self, cand: SortCandidate, sort_specs: &'a [SortSpec], k: usize) {
        if self.error.is_some()
            || (self.len() >= k
                && self.worst().is_some_and(|worst| {
                    compare_candidates(&cand, worst, sort_specs) != Ordering::Less
                }))
        {
            return;
        }
        let key = match group_key(self.segment, self.field, cand.doc_id, self.sec) {
            Ok(key) => key,
            Err(err) => {
                self.error = Some(err);
                return;
            }
        };
        if let Some(old) = self.best.get(&key) {
            if compare_candidates(&cand, old, sort_specs) != Ordering::Less {
                return;
            }
            self.ranked.remove(&WorstFirst {
                cand: old.clone(),
                sort_specs,
            });
        }
        self.best.insert(key.clone(), cand.clone());
        self.ranked.insert(WorstFirst { cand, sort_specs }, key);
        if self.ranked.len() > k
            && let Some((_, key)) = self.ranked.pop_last()
        {
            self.best.remove(&key);
        }
    }

    pub(crate) fn into_hits(self) -> QuorixResult<Vec<SortCandidate>> {
        match self.error {
            Some(err) => Err(err),
            None => Ok(self.best.into_values().collect()),
        }
    }
}

/// Keeps the first of the sorted `hits` for every value of `field`.
pub fn keep_first_per_value(
    hits: Vec<SortCandidate>,
    segments: &[std::sync::Arc<dyn SegmentReader>],
    field: &str,
    sec: &SecurityContext,
) -> QuorixResult<Vec<SortCandidate>> {
    keep_first_of_group(hits, segments, |_| Some(field), sec)
}

/// Keeps the first hit of every group. `hits` are sorted; `field_of` names the collapse field of
/// the index a segment belongs to.
pub(crate) fn keep_first_of_group<'a>(
    hits: Vec<SortCandidate>,
    segments: &[std::sync::Arc<dyn SegmentReader>],
    field_of: impl Fn(usize) -> Option<&'a str>,
    sec: &SecurityContext,
) -> QuorixResult<Vec<SortCandidate>> {
    let mut seen = HashSet::with_capacity(hits.len());
    let mut out = Vec::with_capacity(hits.len());
    for hit in hits {
        let key = match (segments.get(hit.segment_index), field_of(hit.segment_index)) {
            (Some(segment), Some(field)) => group_key(segment.as_ref(), field, hit.doc_id, sec)?,
            _ => GroupKey::Missing,
        };
        if seen.insert(key) {
            out.push(hit);
        }
    }
    Ok(out)
}
