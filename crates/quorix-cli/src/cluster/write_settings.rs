//! The index setting `index.write.wait_for_active_shards`, which applies to a write that does
//! not name its own value.

use std::collections::BTreeMap;

use quorix_common::QuorixResult;

use super::write_gate::ActiveShards;

/// Key of the setting.
pub const KEY_WAIT_FOR_ACTIVE_SHARDS: &str = "index.write.wait_for_active_shards";

/// The value of the setting in the extra settings of an index (stored with or without the
/// `index.` prefix).
#[must_use]
pub fn stored_value(extra: &BTreeMap<String, String>) -> Option<&str> {
    extra
        .get(KEY_WAIT_FOR_ACTIVE_SHARDS)
        .or_else(|| extra.get("write.wait_for_active_shards"))
        .map(String::as_str)
}

/// What a write has to wait for: its own value when the request has one (a bad one is an
/// error), else the setting of the index. `None` when only the primary is needed, which is
/// the default and needs no wait.
pub fn effective_active_shards(
    request: Option<&str>,
    setting: Option<&str>,
) -> QuorixResult<Option<ActiveShards>> {
    let wanted = match (request, setting) {
        (Some(raw), _) => Some(ActiveShards::parse(raw)?),
        // The setting was validated when it was put; one that cannot be read counts as unset.
        (None, Some(raw)) => ActiveShards::parse(raw).ok(),
        (None, None) => None,
    };
    Ok(wanted.filter(|wanted| !matches!(wanted, ActiveShards::Count(n) if *n <= 1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_request_wins_over_the_setting() {
        let got = effective_active_shards(Some("all"), Some("2")).unwrap();
        assert_eq!(got, Some(ActiveShards::All));
        let got = effective_active_shards(Some("1"), Some("all")).unwrap();
        assert_eq!(got, None);
    }

    #[test]
    fn the_setting_applies_when_the_request_names_nothing() {
        assert_eq!(
            effective_active_shards(None, Some("2")).unwrap(),
            Some(ActiveShards::Count(2))
        );
        assert_eq!(
            effective_active_shards(None, Some("all")).unwrap(),
            Some(ActiveShards::All)
        );
    }

    #[test]
    fn only_the_primary_needs_no_wait_and_a_bad_request_value_is_refused() {
        assert_eq!(effective_active_shards(None, None).unwrap(), None);
        assert_eq!(effective_active_shards(None, Some("1")).unwrap(), None);
        assert_eq!(effective_active_shards(None, Some("junk")).unwrap(), None);
        assert!(effective_active_shards(Some("junk"), None).is_err());
    }

    #[test]
    fn the_stored_value_is_found_with_and_without_the_prefix() {
        let mut extra = BTreeMap::new();
        assert_eq!(stored_value(&extra), None);
        extra.insert("write.wait_for_active_shards".to_owned(), "2".to_owned());
        assert_eq!(stored_value(&extra), Some("2"));
        extra.insert(KEY_WAIT_FOR_ACTIVE_SHARDS.to_owned(), "all".to_owned());
        assert_eq!(stored_value(&extra), Some("all"));
    }
}
