//! Measured numbers of the node that the statistics endpoints report: connections of the HTTP
//! server, CPU of the process and the machine, memory, threads, and the busiest threads for
//! `_nodes/hot_threads`. What the operating system cannot tell stays zero.

use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static OPEN: AtomicU64 = AtomicU64::new(0);
static OPENED: AtomicU64 = AtomicU64::new(0);

/// One accepted HTTP connection; counted as open until it is dropped.
pub(crate) struct OpenConnection;

impl OpenConnection {
    pub(crate) fn open() -> Self {
        OPEN.fetch_add(1, Ordering::Relaxed);
        OPENED.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

impl Drop for OpenConnection {
    fn drop(&mut self) {
        OPEN.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Connections that are open now and connections opened since the node started.
pub(crate) fn http_connections() -> (u64, u64) {
    (OPEN.load(Ordering::Relaxed), OPENED.load(Ordering::Relaxed))
}

fn run(program: &str, args: &[&str]) -> String {
    #[cfg(miri)]
    {
        let _ = (program, args);
        String::new()
    }
    #[cfg(not(miri))]
    {
        Command::new(program)
            .args(args)
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default()
    }
}

fn cores() -> u64 {
    std::thread::available_parallelism().map_or(1, |n| n.get() as u64)
}

/// Seconds of `[[dd-]hh:]mm:ss[.cc]` as milliseconds.
fn parse_cpu_time(text: &str) -> u64 {
    let text = text.trim();
    let (days, rest) = text
        .split_once('-')
        .map_or((0.0, text), |(d, r)| (d.parse::<f64>().unwrap_or(0.0), r));
    let mut seconds = 0.0;
    for part in rest.split(':') {
        seconds = seconds * 60.0 + part.parse::<f64>().unwrap_or(0.0);
    }
    ((days * 86_400.0 + seconds) * 1000.0).round() as u64
}

/// CPU time the process used so far, in milliseconds.
pub(crate) fn process_cpu_millis() -> u64 {
    if let Ok(text) = std::fs::read_to_string("/proc/self/stat")
        && let Some(after) = text.rsplit_once(')').map(|(_, rest)| rest)
    {
        let fields: Vec<&str> = after.split_whitespace().collect();
        // utime and stime are the 14th and 15th fields; the state is the first one after ')'.
        if let (Some(user), Some(system)) = (
            fields.get(11).and_then(|f| f.parse::<u64>().ok()),
            fields.get(12).and_then(|f| f.parse::<u64>().ok()),
        ) {
            return (user + system) * 10;
        }
    }
    parse_cpu_time(&run(
        "ps",
        &["-o", "cputime=", "-p", &std::process::id().to_string()],
    ))
}

/// CPU of the machine so far: busy and total ticks.
fn machine_cpu_ticks() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    let line = text.lines().next()?.strip_prefix("cpu")?;
    let values: Vec<u64> = line
        .split_whitespace()
        .filter_map(|v| v.parse().ok())
        .collect();
    let total: u64 = values.iter().take(8).sum();
    let idle = values.get(3).copied().unwrap_or(0) + values.get(4).copied().unwrap_or(0);
    Some((total.saturating_sub(idle), total))
}

/// Share of the machine that other work uses, in percent, from the busy share of all processes.
fn machine_cpu_from_processes() -> u64 {
    let sum: f64 = run("ps", &["-A", "-o", "pcpu="])
        .lines()
        .filter_map(|l| l.trim().parse::<f64>().ok())
        .sum();
    ((sum / cores() as f64).round() as u64).min(100)
}

struct Sample {
    at: Instant,
    process_ms: u64,
    busy: u64,
    total: u64,
}

static LAST: Mutex<Option<Sample>> = Mutex::new(None);

/// CPU use in percent of all cores and the CPU time of the process.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CpuUsage {
    pub process_percent: u64,
    pub process_total_ms: u64,
    pub os_percent: u64,
}

/// Measures the CPU between this call and the one before; the first call covers the whole
/// life of the process (`uptime_ms`).
pub(crate) fn cpu_usage(uptime_ms: u64) -> CpuUsage {
    let process_ms = process_cpu_millis();
    let ticks = machine_cpu_ticks();
    let now = Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|p| p.into_inner());
    let percent_of = |delta_ms: u64, wall_ms: u64| -> u64 {
        if wall_ms == 0 {
            return 0;
        }
        (delta_ms.saturating_mul(100) / wall_ms.saturating_mul(cores())).min(100)
    };
    let (process_percent, os_percent) = match last.as_ref() {
        Some(prev) if now.duration_since(prev.at).as_millis() >= 250 => {
            let wall = now.duration_since(prev.at).as_millis() as u64;
            let process = percent_of(process_ms.saturating_sub(prev.process_ms), wall);
            let os = match ticks {
                Some((busy, total)) if total > prev.total => {
                    (busy.saturating_sub(prev.busy) * 100 / (total - prev.total)).min(100)
                }
                Some(_) => 0,
                None => machine_cpu_from_processes(),
            };
            (process, os)
        }
        _ => {
            let os = match ticks {
                Some((busy, total)) if total > 0 => busy * 100 / total,
                _ => machine_cpu_from_processes(),
            };
            (percent_of(process_ms, uptime_ms), os)
        }
    };
    // A close second call keeps the earlier sample so that the next one spans a longer time.
    if last
        .as_ref()
        .is_none_or(|prev| now.duration_since(prev.at).as_millis() >= 250)
    {
        *last = Some(Sample {
            at: now,
            process_ms,
            busy: ticks.map_or(0, |t| t.0),
            total: ticks.map_or(0, |t| t.1),
        });
    }
    CpuUsage {
        process_percent,
        process_total_ms: process_ms,
        os_percent,
    }
}

/// Memory of the machine: total and free bytes, free as the system counts it.
pub(crate) fn machine_memory() -> (u64, u64) {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        let field = |name: &str| -> u64 {
            text.lines()
                .find_map(|l| l.strip_prefix(name))
                .and_then(|r| r.split_whitespace().next())
                .and_then(|n| n.parse::<u64>().ok())
                .unwrap_or(0)
                .saturating_mul(1024)
        };
        let total = field("MemTotal:");
        if total > 0 {
            return (total, field("MemFree:").min(total));
        }
    }
    let total = crate::host_stats::total_memory();
    let vm = run("vm_stat", &[]);
    let page = vm
        .lines()
        .next()
        .and_then(|l| l.split("page size of ").nth(1))
        .and_then(|r| r.split_whitespace().next())
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(4096);
    let pages = |name: &str| -> u64 {
        vm.lines()
            .find_map(|l| l.strip_prefix(name))
            .and_then(|r| r.trim().trim_end_matches('.').parse::<u64>().ok())
            .unwrap_or(0)
    };
    let free = (pages("Pages free:") + pages("Pages speculative:")).saturating_mul(page);
    (total, free.min(total))
}

/// Virtual memory of the process in bytes.
pub(crate) fn process_virtual() -> u64 {
    run("ps", &["-o", "vsz=", "-p", &std::process::id().to_string()])
        .trim()
        .parse::<u64>()
        .unwrap_or(0)
        .saturating_mul(1024)
}

/// Threads of the process now.
pub(crate) fn thread_count() -> u64 {
    if let Ok(text) = std::fs::read_to_string("/proc/self/status")
        && let Some(n) = text
            .lines()
            .find_map(|l| l.strip_prefix("Threads:"))
            .and_then(|r| r.trim().parse::<u64>().ok())
    {
        return n;
    }
    let rows = run("ps", &["-M", "-p", &std::process::id().to_string()])
        .lines()
        .count() as u64;
    rows.saturating_sub(1)
}

static PEAK_THREADS: AtomicU64 = AtomicU64::new(0);

/// Most threads seen at any call so far.
pub(crate) fn peak_threads(now: u64) -> u64 {
    PEAK_THREADS.fetch_max(now, Ordering::Relaxed).max(now)
}

/// CPU time of one thread, in milliseconds.
#[derive(Debug, Clone)]
pub(crate) struct ThreadCpu {
    pub name: String,
    pub millis: f64,
}

/// CPU time of every thread of the process, keyed by a name that is the same in two samples.
pub(crate) fn thread_cpu() -> Vec<(String, ThreadCpu)> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/proc/self/task") {
        for entry in entries.flatten() {
            let path = entry.path();
            let id = entry.file_name().to_string_lossy().into_owned();
            let name = std::fs::read_to_string(path.join("comm"))
                .map(|n| n.trim().to_owned())
                .unwrap_or_else(|_| id.clone());
            let Ok(stat) = std::fs::read_to_string(path.join("stat")) else {
                continue;
            };
            let Some(after) = stat.rsplit_once(')').map(|(_, rest)| rest) else {
                continue;
            };
            let fields: Vec<&str> = after.split_whitespace().collect();
            let ticks = fields
                .get(11)
                .and_then(|f| f.parse::<u64>().ok())
                .unwrap_or(0)
                + fields
                    .get(12)
                    .and_then(|f| f.parse::<u64>().ok())
                    .unwrap_or(0);
            out.push((
                id,
                ThreadCpu {
                    name,
                    millis: ticks as f64 * 10.0,
                },
            ));
        }
        if !out.is_empty() {
            return out;
        }
    }
    let text = run("ps", &["-M", "-p", &std::process::id().to_string()]);
    for (index, line) in text.lines().skip(1).enumerate() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        // The columns before the times: `%CPU STAT PRI`, then system and user time.
        let times: Vec<f64> = fields
            .iter()
            .filter(|f| f.contains(':') && f.contains('.'))
            .take(2)
            .map(|f| parse_cpu_time(f) as f64)
            .collect();
        out.push((
            index.to_string(),
            ThreadCpu {
                name: format!("thread-{index}"),
                millis: times.iter().sum(),
            },
        ));
    }
    out
}

/// Threads that used CPU between two samples, busiest first, with the milliseconds used.
pub(crate) fn busiest_threads(
    before: &[(String, ThreadCpu)],
    after: &[(String, ThreadCpu)],
) -> Vec<(String, f64)> {
    let mut used: Vec<(String, f64)> = after
        .iter()
        .map(|(id, now)| {
            let was = before
                .iter()
                .find(|(other, _)| other == id)
                .map_or(0.0, |(_, t)| t.millis);
            (now.name.clone(), (now.millis - was).max(0.0))
        })
        .collect();
    used.sort_by(|a, b| b.1.total_cmp(&a.1));
    used
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_time_text_is_read_in_milliseconds() {
        assert_eq!(parse_cpu_time("0:00.71"), 710);
        assert_eq!(parse_cpu_time("1:02:03.5"), 3_723_500);
        assert_eq!(parse_cpu_time("2-00:00:01"), 172_801_000);
        assert_eq!(parse_cpu_time(""), 0);
    }

    #[test]
    fn an_open_connection_is_counted() {
        let (_, opened_before) = http_connections();
        let guard = OpenConnection::open();
        let (open, opened) = http_connections();
        assert!(open >= 1);
        assert!(opened > opened_before);
        drop(guard);
    }

    #[test]
    fn busiest_threads_are_the_ones_with_the_largest_difference() {
        let sample = |a: f64, b: f64| {
            vec![
                (
                    "1".to_owned(),
                    ThreadCpu {
                        name: "idle".to_owned(),
                        millis: a,
                    },
                ),
                (
                    "2".to_owned(),
                    ThreadCpu {
                        name: "busy".to_owned(),
                        millis: b,
                    },
                ),
            ]
        };
        let top = busiest_threads(&sample(10.0, 10.0), &sample(10.0, 60.0));
        assert_eq!(top[0].0, "busy");
        assert!((top[0].1 - 50.0).abs() < f64::EPSILON);
        assert!(top[1].1.abs() < f64::EPSILON);
    }
}
