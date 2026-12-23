//! Numbers about the machine and the process that the statistics endpoints report. They come
//! from the operating system tools and files; a value that cannot be read is zero.

use std::process::Command;

/// Output of `program args`, empty when it cannot run.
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

/// Disk of the file system the node runs on, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DiskUsage {
    pub total: u64,
    pub available: u64,
}

impl DiskUsage {
    pub(crate) fn used(self) -> u64 {
        self.total.saturating_sub(self.available)
    }

    /// Used share in percent with two decimals, as `_cat/nodes` prints it.
    pub(crate) fn used_percent(self) -> String {
        let hundredths = self
            .used()
            .saturating_mul(10_000)
            .checked_div(self.total)
            .unwrap_or(0);
        format!("{}.{:02}", hundredths / 100, hundredths % 100)
    }
}

/// Reads the disk the working directory lives on from `df`.
pub(crate) fn disk_usage() -> DiskUsage {
    parse_df(&run("df", &["-Pk", "."]))
}

pub(crate) fn parse_df(text: &str) -> DiskUsage {
    let Some(line) = text.lines().nth(1) else {
        return DiskUsage::default();
    };
    let fields: Vec<&str> = line.split_whitespace().collect();
    let bytes = |at: usize| {
        fields
            .get(at)
            .and_then(|f| f.parse::<u64>().ok())
            .unwrap_or(0)
            .saturating_mul(1024)
    };
    DiskUsage {
        total: bytes(1),
        available: bytes(3),
    }
}

/// Resident memory of this process in bytes.
pub(crate) fn process_rss() -> u64 {
    run("ps", &["-o", "rss=", "-p", &std::process::id().to_string()])
        .trim()
        .parse::<u64>()
        .unwrap_or(0)
        .saturating_mul(1024)
}

/// Physical memory of the machine in bytes.
pub(crate) fn total_memory() -> u64 {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        let kib = text
            .lines()
            .find_map(|l| l.strip_prefix("MemTotal:"))
            .and_then(|r| r.split_whitespace().next())
            .and_then(|n| n.parse::<u64>().ok());
        if let Some(kib) = kib {
            return kib.saturating_mul(1024);
        }
    }
    run("sysctl", &["-n", "hw.memsize"])
        .trim()
        .parse()
        .unwrap_or(0)
}

/// Open file descriptors of this process and the limit.
pub(crate) fn file_descriptors() -> (u64, u64) {
    let open = ["/proc/self/fd", "/dev/fd"]
        .iter()
        .find_map(|dir| std::fs::read_dir(dir).ok())
        .map_or(0, |entries| entries.count() as u64);
    let limit = run("sh", &["-c", "ulimit -n"])
        .trim()
        .parse::<u64>()
        .unwrap_or(0);
    (open, limit)
}

/// Load averages over one, five and fifteen minutes.
pub(crate) fn load_average() -> (f64, f64, f64) {
    let text = std::fs::read_to_string("/proc/loadavg").unwrap_or_else(|_| {
        let raw = run("sysctl", &["-n", "vm.loadavg"]);
        raw.replace(['{', '}'], "")
    });
    let mut it = text
        .split_whitespace()
        .filter_map(|v| v.parse::<f64>().ok());
    (
        it.next().unwrap_or(0.0),
        it.next().unwrap_or(0.0),
        it.next().unwrap_or(0.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn df_output_is_read_in_bytes() {
        let text = "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/x 1000 400 600 40% /\n";
        let disk = parse_df(text);
        assert_eq!(disk.total, 1_024_000);
        assert_eq!(disk.available, 614_400);
        assert_eq!(disk.used(), 409_600);
        assert_eq!(disk.used_percent(), "40.00");
    }

    #[test]
    fn unreadable_df_gives_zeros() {
        assert_eq!(parse_df(""), DiskUsage::default());
        assert_eq!(DiskUsage::default().used_percent(), "0.00");
    }
}
