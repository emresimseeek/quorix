//! The clocks of `System` that scripts may read.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::runtime_error::ScriptError;

/// `System.currentTimeMillis()` and `System.nanoTime()`.
pub(crate) fn read(method: &str) -> Result<i64, ScriptError> {
    match method {
        "currentTimeMillis" => {
            let since_epoch = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|_| ScriptError::IllegalState)?;
            Ok(i64::try_from(since_epoch.as_millis()).unwrap_or(i64::MAX))
        }
        "nanoTime" => {
            static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
            let start = START.get_or_init(Instant::now);
            Ok(i64::try_from(start.elapsed().as_nanos()).unwrap_or(i64::MAX))
        }
        other => Err(ScriptError::IllegalArgumentMessage(format!(
            "unsupported static method System.{other}"
        ))),
    }
}
