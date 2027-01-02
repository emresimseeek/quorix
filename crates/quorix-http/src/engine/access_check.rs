use super::*;

/// Action of a search, needed for every index a search reads.
pub(crate) const ACCESS_SEARCH: &str = "indices:data/read/search";

/// Action of a document read, needed for lookups into another index.
pub(crate) const ACCESS_GET: &str = "indices:data/read/get";

/// Fails with `403` unless the user has all `actions` on every index of `expression`.
pub(crate) fn check_access_expression(
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    expression: &str,
    actions: &[&str],
) -> QuorixResult<()> {
    if sec.access.is_none() {
        return Ok(());
    }
    for names in engine.access_targets(Some(expression))? {
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        for action in actions {
            sec.check_index(action, &names)?;
        }
    }
    Ok(())
}
