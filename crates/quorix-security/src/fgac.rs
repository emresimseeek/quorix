//! Fine-Grained Access Control (FGAC) policy gate and 7-channel side-channel audit.
//!
//! Centralizes the fail-closed controls required when DLS, FLS, or field masking rules are active:
//!
//! 1. Segment-header `doc_count`, BKD min/max & `terms_enum` shortcuts.
//! 2. `STAR_TREE` pre-aggregations.
//! 3. `terms(min_doc_count: 0)` dictionary scan.
//! 4. `dfs_query_then_fetch` global statistics pre-pass.
//! 5. `completion` (and term/phrase) FST suggester shortcuts.
//! 6. `knn_vector` mandatory `EffectiveLiveDocs` pre-filter & FLS check.
//! 7. `explain` unauthorized-term masking & DataFusion metadata pushdown disable.

use quorix_common::{InternalSystemPrivilege, QuorixResult, SecurityContext};
use quorix_index::{ScopedTermDict, SegmentReader, TermMeta};
use serde::{Deserialize, Serialize};

/// Controls how BM25 IDF and term `doc_freq` are computed under active DLS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum IdfSecurityMode {
    /// OpenSearch-compatible default: segment stats may be used once a term is proven to have at
    /// least one live DLS-permitted posting; forbidden-only terms and `_count`/BKD shortcuts remain
    /// blocked.
    #[default]
    OpenSearchDefault,
    /// Strict DLS mode: `doc_freq`, `doc_count`, and IDF are computed strictly over
    /// `EffectiveLiveDocs` (`live_docs & dls_bitset`).
    StrictDls,
}

/// Snapshot auditing all 7 mandatory FGAC side-channel controls for a [`SecurityContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FgacChannelAudit {
    /// Channel 1a: segment-header `doc_count` shortcut is permitted.
    pub allow_doc_count_shortcut: bool,
    /// Channel 1b: BKD min/max & raw point-count shortcuts are permitted.
    pub allow_bkd_minmax_shortcut: bool,
    /// Channel 1c: exact DLS-filtered `doc_freq` / IDF is enforced (`StrictDls`).
    pub enforce_strict_dls_idf: bool,
    /// Channel 2: `STAR_TREE` pre-aggregations are permitted globally.
    pub allow_star_tree: bool,
    /// Channel 3: `terms(min_doc_count: 0)` dictionary scan is permitted.
    pub allow_min_doc_count_zero: bool,
    /// Channel 4: `dfs_query_then_fetch` global-IDF pre-pass is permitted.
    pub allow_dfs_query_then_fetch: bool,
    /// Channel 5: raw `completion` FST shortcut (without live-doc post-verification) is permitted.
    pub allow_completion_fst_shortcut: bool,
    /// Channel 6: `knn_vector` mandatory `EffectiveLiveDocs` pre-filter is enforced.
    pub require_knn_effective_live_docs: bool,
    /// Channel 7a: `explain` must mask/suppress unauthorized fields and forbidden docs.
    pub mask_explain_unauthorized: bool,
    /// Channel 7b: DataFusion metadata pushdown (min/max/count shortcuts) is permitted.
    pub allow_datafusion_metadata_pushdown: bool,
}

impl FgacChannelAudit {
    /// Returns `true` when all 7 side-channel defenses are engaged for an active DLS context.
    #[must_use]
    pub const fn all_dls_channels_hardened(&self) -> bool {
        !self.allow_doc_count_shortcut
            && !self.allow_bkd_minmax_shortcut
            && !self.allow_star_tree
            && !self.allow_min_doc_count_zero
            && !self.allow_dfs_query_then_fetch
            && !self.allow_completion_fst_shortcut
            && self.require_knn_effective_live_docs
            && self.mask_explain_unauthorized
            && !self.allow_datafusion_metadata_pushdown
    }
}

/// Fail-closed policy gate enforcing all 7 FGAC side-channel controls for a [`SecurityContext`].
#[derive(Debug, Clone, Copy)]
pub struct FgacPolicyGate<'a> {
    sec: &'a SecurityContext,
}

impl<'a> FgacPolicyGate<'a> {
    /// Wraps a [`SecurityContext`] in a zero-cost [`FgacPolicyGate`].
    #[inline]
    #[must_use]
    pub const fn new(sec: &'a SecurityContext) -> Self {
        Self { sec }
    }

    /// Returns the underlying [`SecurityContext`].
    #[inline]
    #[must_use]
    pub const fn security(&self) -> &'a SecurityContext {
        self.sec
    }

    /// Returns the active [`IdfSecurityMode`].
    #[inline]
    #[must_use]
    pub const fn idf_mode(&self) -> IdfSecurityMode {
        if self.sec.has_dls() && self.sec.strict_dls_idf {
            IdfSecurityMode::StrictDls
        } else {
            IdfSecurityMode::OpenSearchDefault
        }
    }

    /// Produces a complete 7-channel audit snapshot for the current [`SecurityContext`].
    #[must_use]
    pub fn audit_channels(&self) -> FgacChannelAudit {
        FgacChannelAudit {
            allow_doc_count_shortcut: self.can_use_doc_count_shortcut(),
            allow_bkd_minmax_shortcut: self.can_use_bkd_minmax_shortcut(),
            enforce_strict_dls_idf: self.idf_mode() == IdfSecurityMode::StrictDls,
            allow_star_tree: self.can_use_star_tree(),
            allow_min_doc_count_zero: self.can_use_min_doc_count_zero(),
            allow_dfs_query_then_fetch: self.can_use_dfs_query_then_fetch(),
            allow_completion_fst_shortcut: self.can_use_completion_fst_shortcut(),
            require_knn_effective_live_docs: self.requires_knn_mandatory_live_filter(),
            mask_explain_unauthorized: self.sec.has_dls()
                || self.sec.has_fls()
                || self.sec.has_masking(),
            allow_datafusion_metadata_pushdown: self.can_use_datafusion_metadata_pushdown(),
        }
    }

    /// Channel 1a: returns `true` only when segment-header `doc_count` shortcuts cannot leak DLS.
    #[inline]
    #[must_use]
    pub const fn can_use_doc_count_shortcut(&self) -> bool {
        self.sec.can_use_doc_count_shortcut()
    }

    /// Channel 1b: returns `true` only when BKD min/max & point-count shortcuts cannot leak DLS.
    #[inline]
    #[must_use]
    pub const fn can_use_bkd_minmax_shortcut(&self) -> bool {
        self.sec.can_use_bkd_minmax_shortcut()
    }

    /// Channel 1a safe helper: returns exact authorized document count for `segment`.
    ///
    /// Uses `effective_live_docs(sec)` whenever DLS is active (or deletions exist); never exposes
    /// forbidden document counts.
    #[must_use]
    pub fn scoped_doc_count(&self, segment: &dyn SegmentReader) -> u32 {
        let live = segment.effective_live_docs(self.sec);
        if matches!(live, quorix_common::EffectiveLiveDocs::AllLive { .. })
            && self.can_use_doc_count_shortcut()
        {
            let token =
                InternalSystemPrivilege::acquire_audited_internal("fgac_unrestricted_doc_count");
            return segment.doc_count_internal(&token);
        }
        let mut count = 0_u32;
        let mut cursor = 0_u32;
        while let Some(doc_id) = live.next_live(cursor) {
            count = count.saturating_add(1);
            match doc_id.checked_add(1) {
                Some(next) => cursor = next,
                None => break,
            }
        }
        count
    }

    /// Channel 1c safe helper: returns `doc_freq` for a term already verified visible via
    /// [`ScopedTermDict`]. In [`IdfSecurityMode::StrictDls`], computes exact DLS-filtered
    /// `live_doc_freq`.
    pub fn scoped_term_doc_freq(
        &self,
        dict: &ScopedTermDict<'_>,
        meta: &TermMeta,
    ) -> QuorixResult<u32> {
        match self.idf_mode() {
            IdfSecurityMode::StrictDls => dict.live_doc_freq(meta),
            IdfSecurityMode::OpenSearchDefault => Ok(meta.doc_freq),
        }
    }

    /// Channel 2: returns `true` only when `STAR_TREE` pre-aggregations are safe globally.
    #[inline]
    #[must_use]
    pub fn can_use_star_tree(&self) -> bool {
        self.sec.can_use_star_tree()
    }

    /// Channel 2 (per-field): returns `true` when `STAR_TREE` is safe for the queried fields.
    #[inline]
    #[must_use]
    pub fn can_use_star_tree_for_fields<'b>(
        &self,
        fields: impl IntoIterator<Item = &'b str>,
    ) -> bool {
        self.sec.can_use_star_tree_for_fields(fields)
    }

    /// Channel 3: returns `true` only when `terms(min_doc_count: 0)` dictionary scans are safe.
    #[inline]
    #[must_use]
    pub const fn can_use_min_doc_count_zero(&self) -> bool {
        self.sec.can_use_min_doc_count_zero()
    }

    /// Channel 4: returns `true` only when `dfs_query_then_fetch` pre-pass is safe.
    #[inline]
    #[must_use]
    pub const fn can_use_dfs_query_then_fetch(&self) -> bool {
        self.sec.can_use_dfs_query_then_fetch()
    }

    /// Channel 5: returns `true` only when raw `completion` FST lookup can bypass live-doc
    /// post-verification (only when no DLS, FLS, or masking is active).
    #[inline]
    #[must_use]
    pub const fn can_use_completion_fst_shortcut(&self) -> bool {
        !self.sec.has_dls() && !self.sec.has_fls() && !self.sec.has_masking()
    }

    /// Channel 6: `knn_vector` ALWAYS enforces `EffectiveLiveDocs` pre-filter (fail-closed).
    #[inline]
    #[must_use]
    pub const fn requires_knn_mandatory_live_filter(&self) -> bool {
        true
    }

    /// Channel 6 FLS check: returns `true` only when `vector_field` is allowed by FLS.
    #[inline]
    #[must_use]
    pub fn can_access_vector_field(&self, vector_field: &str) -> bool {
        self.sec.is_field_allowed(vector_field)
    }

    /// Channel 7a: returns `true` when `explain` must suppress details for `field`.
    #[inline]
    #[must_use]
    pub fn should_mask_explain_field(&self, field: &str) -> bool {
        !self.sec.can_access_field_unmasked(field)
    }

    /// Channel 7b: returns `true` only when DataFusion metadata pushdown is safe.
    #[inline]
    #[must_use]
    pub const fn can_use_datafusion_metadata_pushdown(&self) -> bool {
        self.sec.can_use_metadata_pushdown() && !self.sec.has_fls() && !self.sec.has_masking()
    }

    /// Convenience FLS check.
    #[inline]
    #[must_use]
    pub fn is_field_allowed(&self, field: &str) -> bool {
        self.sec.is_field_allowed(field)
    }

    /// Convenience FLS + masking check.
    #[inline]
    #[must_use]
    pub fn can_access_field_unmasked(&self, field: &str) -> bool {
        self.sec.can_access_field_unmasked(field)
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::{DlsFilter, FieldMaskingRule, FlsPolicy, MaskingAlgorithm};

    use super::*;

    #[test]
    fn unrestricted_gate_allows_shortcuts_except_mandatory_knn_filter() {
        let sec = SecurityContext::unrestricted();
        let gate = FgacPolicyGate::new(&sec);
        assert_eq!(gate.idf_mode(), IdfSecurityMode::OpenSearchDefault);

        let audit = gate.audit_channels();
        assert!(audit.allow_doc_count_shortcut);
        assert!(audit.allow_bkd_minmax_shortcut);
        assert!(!audit.enforce_strict_dls_idf);
        assert!(audit.allow_star_tree);
        assert!(audit.allow_min_doc_count_zero);
        assert!(audit.allow_dfs_query_then_fetch);
        assert!(audit.allow_completion_fst_shortcut);
        assert!(audit.require_knn_effective_live_docs);
        assert!(!audit.mask_explain_unauthorized);
        assert!(audit.allow_datafusion_metadata_pushdown);
    }

    #[test]
    fn dls_gate_closes_all_seven_side_channels() {
        let sec = SecurityContext::unrestricted()
            .with_dls(DlsFilter::Predicate {
                expr_hash: 123,
                raw_query_json: r#"{"term":{"tenant":"public"}}"#.to_owned(),
                has_user_substitution: false,
            })
            .with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]))
            .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact))
            .with_strict_dls_idf(true);

        let gate = FgacPolicyGate::new(&sec);
        assert_eq!(gate.idf_mode(), IdfSecurityMode::StrictDls);

        let audit = gate.audit_channels();
        assert!(audit.all_dls_channels_hardened());
        assert!(audit.enforce_strict_dls_idf);
        assert!(!gate.can_use_datafusion_metadata_pushdown());
        assert!(!gate.can_access_vector_field("secret"));
        assert!(gate.can_access_vector_field("public_vec"));
        assert!(gate.should_mask_explain_field("secret"));
        assert!(gate.should_mask_explain_field("email"));
        assert!(!gate.should_mask_explain_field("title"));
    }

    #[test]
    fn fls_only_disables_metadata_pushdown_and_completion_shortcut() {
        let sec =
            SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]));
        let gate = FgacPolicyGate::new(&sec);
        assert!(!gate.can_use_datafusion_metadata_pushdown());
        assert!(!gate.can_use_completion_fst_shortcut());
        assert!(gate.should_mask_explain_field("secret"));
        assert!(!gate.should_mask_explain_field("public"));
    }
}
