use super::*;

/// Refuses analysis components that only an index or template of an earlier version may have.
pub(crate) fn check_analysis(settings: &IndexSettings) -> QuorixResult<()> {
    match settings
        .extra
        .get("__quorix_analysis")
        .map(|raw| serde_json::from_str(raw))
    {
        Some(Ok(analysis)) => quorix_analysis::check_new_analysis(&analysis),
        _ => Ok(()),
    }
}
