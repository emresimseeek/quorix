//! `_nodes/hot_threads`: the threads of the process that used the most CPU while the request
//! waited for `interval`, measured from the operating system.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Duration;

use quorix_common::{ClusterNode, QuorixError, QuorixResult};

use crate::cluster_view::{host_of, role_letters};
use crate::node_measure::{ThreadCpu, busiest_threads, thread_cpu};

const DEFAULT_INTERVAL: Duration = Duration::from_millis(500);

/// What a request asks for.
#[derive(Debug, Clone)]
pub(crate) struct Options {
    pub interval: Duration,
    pub threads: usize,
    pub ignore_idle: bool,
    /// Only `cpu` is measured; the other kinds of the OpenSearch request list no thread.
    pub measured: bool,
    /// An unknown `type` answers with an empty body.
    pub known_type: bool,
}

fn illegal(reason: String) -> QuorixError {
    QuorixError::IllegalArgument { reason }
}

/// A time value as the request parameters of OpenSearch write it.
fn parse_time(raw: &str) -> QuorixResult<Duration> {
    crate::search_dsl::parse_timeout(raw)
        .ok()
        .flatten()
        .ok_or_else(|| illegal(format!("failed to parse [{raw}]")))
}

impl Options {
    pub(crate) fn parse(params: &BTreeMap<String, String>) -> QuorixResult<Self> {
        let threads = match params.get("threads") {
            None => 3,
            Some(raw) => raw.trim().parse::<i64>().map_err(|_| {
                illegal(format!(
                    "Failed to parse int parameter [threads] with value [{raw}]"
                ))
            })?,
        };
        if !(1..=1_000).contains(&threads) {
            return Err(illegal(format!(
                "[threads] must be between 1 and 1000, got [{threads}]"
            )));
        }
        if let Some(raw) = params.get("snapshots") {
            match raw.trim().parse::<i64>() {
                Ok(n) if (1..=1_000).contains(&n) => {}
                Ok(n) => {
                    return Err(illegal(format!(
                        "[snapshots] must be between 1 and 1000, got [{n}]"
                    )));
                }
                Err(_) => {
                    return Err(illegal(format!(
                        "Failed to parse int parameter [snapshots] with value [{raw}]"
                    )));
                }
            }
        }
        let interval = match params.get("interval") {
            None => DEFAULT_INTERVAL,
            Some(raw) => parse_time(raw)?,
        };
        if let Some(raw) = params.get("timeout") {
            parse_time(raw)?;
        }
        let ignore_idle = match params.get("ignore_idle_threads").map(String::as_str) {
            None | Some("true") => true,
            Some("false") => false,
            Some(other) => {
                return Err(illegal(format!(
                    "Failed to parse value [{other}] as only [true] or [false] are allowed."
                )));
            }
        };
        let kind = params.get("type").map_or("cpu", String::as_str);
        let known_type = matches!(kind, "cpu" | "wait" | "block" | "mem");
        Ok(Self {
            interval,
            threads: threads as usize,
            ignore_idle,
            measured: kind == "cpu",
            known_type,
        })
    }
}

/// CPU of the threads at the start and the end of the interval.
pub(crate) struct Sample {
    before: Vec<(String, ThreadCpu)>,
    after: Vec<(String, ThreadCpu)>,
}

/// Waits for the interval and measures the threads around it.
pub(crate) async fn sample(options: &Options) -> Sample {
    if !options.measured || !options.known_type {
        return Sample {
            before: Vec::new(),
            after: Vec::new(),
        };
    }
    let before = tokio::task::spawn_blocking(thread_cpu)
        .await
        .unwrap_or_default();
    tokio::time::sleep(options.interval).await;
    let after = tokio::task::spawn_blocking(thread_cpu)
        .await
        .unwrap_or_default();
    Sample { before, after }
}

/// A duration the way `TimeValue` prints it: the largest unit with at most one decimal.
fn time_text(nanos: f64) -> String {
    if nanos <= 0.0 {
        return "0s".to_owned();
    }
    let (value, unit) = if nanos >= 1e9 {
        (nanos / 1e9, "s")
    } else if nanos >= 1e6 {
        (nanos / 1e6, "ms")
    } else if nanos >= 1e3 {
        (nanos / 1e3, "micros")
    } else {
        (nanos, "nanos")
    };
    let text = format!("{value:.1}");
    format!("{}{unit}", text.strip_suffix(".0").unwrap_or(&text))
}

/// The text block of one node.
pub(crate) fn render(
    node: &ClusterNode,
    options: &Options,
    sample: &Sample,
    now_ms: u64,
) -> String {
    if !options.known_type {
        return String::new();
    }
    let mut text = String::new();
    let attributes: Vec<String> = node
        .attributes
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    let _ = writeln!(
        text,
        "::: {{{}}}{{{}}}{{{}}}{{{}}}{{{}}}{{{}}}{{{}}}",
        node.name,
        node.id,
        node.id,
        host_of(&node.data_addr),
        node.data_addr,
        role_letters(node),
        attributes.join(", ")
    );
    let interval_ns = options.interval.as_nanos() as f64;
    let _ = writeln!(
        text,
        "   Hot threads at {}, interval={}, busiestThreads={}, ignoreIdleThreads={}:",
        crate::cluster_alloc_handler::iso_utc(now_ms),
        time_text(interval_ns),
        options.threads,
        options.ignore_idle
    );
    let _ = writeln!(text, "   ");
    for (name, millis) in busiest_threads(&sample.before, &sample.after)
        .into_iter()
        .filter(|(_, millis)| !options.ignore_idle || *millis > 0.0)
        .take(options.threads)
    {
        let used_ns = millis * 1e6;
        let percent = if interval_ns > 0.0 {
            used_ns / interval_ns * 100.0
        } else {
            0.0
        };
        let _ = writeln!(
            text,
            "    {percent:.1}% ({} out of {}) cpu usage by thread '{name}'",
            time_text(used_ns),
            time_text(interval_ns)
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    #[test]
    fn parameters_are_checked_like_the_request_of_opensearch() {
        let ok = Options::parse(&params(&[("interval", "2s"), ("threads", "1")])).unwrap();
        assert_eq!(ok.interval, Duration::from_secs(2));
        assert_eq!(ok.threads, 1);
        assert!(Options::parse(&params(&[("threads", "abc")])).is_err());
        assert!(Options::parse(&params(&[("interval", "bogus")])).is_err());
        assert!(Options::parse(&params(&[("timeout", "bogus")])).is_err());
        assert!(Options::parse(&params(&[("ignore_idle_threads", "maybe")])).is_err());
        assert!(
            !Options::parse(&params(&[("type", "bogus")]))
                .unwrap()
                .known_type
        );
    }

    #[test]
    fn times_are_written_in_the_largest_unit() {
        assert_eq!(time_text(0.0), "0s");
        assert_eq!(time_text(132_300.0), "132.3micros");
        assert_eq!(time_text(500_000_000.0), "500ms");
        assert_eq!(time_text(2_000_000_000.0), "2s");
        assert_eq!(time_text(61_500_000.0), "61.5ms");
    }
}
