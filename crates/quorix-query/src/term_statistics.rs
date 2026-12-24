//! Statistics of the terms of a segment, for scripts and term vectors.
//!
//! They are read through the scoped readers, so a user with document rules only gets counts of
//! terms that a visible document holds.

use quorix_common::{FieldId, QuorixResult, SecurityContext};
use quorix_index::{NO_MORE_DOCS, SegmentReader, TermMeta};

/// Totals of one field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FieldTotals {
    /// Sum of the document frequencies of its terms.
    pub sum_doc_freq: u64,
    /// Sum of the total frequencies of its terms.
    pub sum_total_term_freq: u64,
}

/// Whether `field` counts how often a document repeats a term. Segments keep the repeated values
/// of a keyword field too, but there a value counts once per document.
fn counts_repeats(segment: &dyn SegmentReader, field: FieldId, sec: &SecurityContext) -> bool {
    segment
        .field_info(field, sec)
        .is_none_or(|info| info.field_type == "text")
}

/// Total frequency of a term of `field`. A field without frequencies counts every document once.
#[must_use]
pub fn total_term_freq(
    segment: &dyn SegmentReader,
    field: FieldId,
    meta: &TermMeta,
    sec: &SecurityContext,
) -> u64 {
    if meta.has_freqs() && counts_repeats(segment, field, sec) {
        meta.total_term_freq
    } else {
        u64::from(meta.doc_freq)
    }
}

/// Totals of `field` in `segment`.
pub fn field_totals(
    segment: &dyn SegmentReader,
    field: FieldId,
    sec: &SecurityContext,
) -> QuorixResult<FieldTotals> {
    let repeats = counts_repeats(segment, field, sec);
    if let Some(stats) = segment.field_bm25_stats(field, sec)
        && stats.sum_total_term_freq > 0
    {
        return Ok(FieldTotals {
            sum_doc_freq: stats.sum_doc_freq,
            sum_total_term_freq: if repeats {
                stats.sum_total_term_freq
            } else {
                stats.sum_doc_freq
            },
        });
    }
    // Fields without recorded statistics (keyword): add up the terms.
    let mut totals = FieldTotals::default();
    let Some(dict) = segment.term_dict(field, sec) else {
        return Ok(totals);
    };
    let mut terms = dict.iter_all();
    let Some((_, first)) = terms.next_ref()? else {
        return Ok(totals);
    };
    if let Some(stats) = dict.stats() {
        totals.sum_doc_freq = stats.sum_doc_freq;
        totals.sum_total_term_freq = if repeats && first.has_freqs() {
            stats.sum_total_term_freq
        } else {
            stats.sum_doc_freq
        };
        return Ok(totals);
    }
    let mut next = Some(first);
    while let Some(meta) = next {
        totals.sum_doc_freq = totals.sum_doc_freq.saturating_add(meta.doc_freq.into());
        totals.sum_total_term_freq = totals
            .sum_total_term_freq
            .saturating_add(total_term_freq(segment, field, &meta, sec));
        next = terms.next_ref()?.map(|(_, meta)| meta);
    }
    Ok(totals)
}

/// Number of documents of `segment` with a term in `field`.
pub fn field_doc_count(
    segment: &dyn SegmentReader,
    field: FieldId,
    sec: &SecurityContext,
) -> QuorixResult<u64> {
    if let Some(stats) = segment.field_bm25_stats(field, sec)
        && stats.doc_count > 0
    {
        return Ok(stats.doc_count);
    }
    let Some(dict) = segment.term_dict(field, sec) else {
        return Ok(0);
    };
    // Older versions recorded all documents of the segment for a keyword field.
    let max_doc = segment.effective_live_docs(sec).max_doc();
    if let Some(stats) = dict.stats() {
        if stats.doc_count < u64::from(max_doc) {
            return Ok(stats.doc_count);
        }
        if segment
            .field_info(field, sec)
            .is_some_and(|info| !info.multi_valued)
        {
            return Ok(stats.sum_doc_freq);
        }
    }
    let Some(postings) = segment.postings(field, sec) else {
        return Ok(0);
    };
    let mut seen = vec![false; max_doc as usize];
    let mut count = 0;
    let mut terms = dict.iter_all();
    while let Some((_, meta)) = terms.next_ref()? {
        let mut cursor = postings.open_cursor_from_term_meta(&meta)?;
        loop {
            let doc = cursor.next_doc();
            if doc == NO_MORE_DOCS {
                break;
            }
            if let Some(slot) = seen.get_mut(doc as usize)
                && !std::mem::replace(slot, true)
            {
                count += 1;
            }
        }
        if let Some(error) = cursor.error() {
            return Err(error.clone().into());
        }
    }
    Ok(count)
}

/// The dictionary entry of `term` in `field`, looked up as written.
pub fn term_meta(
    segment: &dyn SegmentReader,
    field: FieldId,
    term: &[u8],
    sec: &SecurityContext,
) -> QuorixResult<Option<TermMeta>> {
    match segment.term_dict(field, sec) {
        Some(dict) => dict.seek_exact(term),
        None => Ok(None),
    }
}
