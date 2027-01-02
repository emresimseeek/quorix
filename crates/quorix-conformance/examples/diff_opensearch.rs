//! CLI runner for OpenSearch 3.10.1 vs Quorix differential golden diff.
//!
//! Usage:
//!   cargo run -p quorix-conformance --example diff_opensearch -- \
//!     --opensearch-url http://127.0.0.1:19200 [--quorix-url http://127.0.0.1:9200] [--index <name>]

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::{CoreGoldenSuite, DEFAULT_GOLDEN_INDEX, DifferentialRunner};

struct Args {
    opensearch_url: String,
    quorix_url: Option<String>,
    index: String,
}

fn parse_args() -> Result<Args, String> {
    let mut opensearch_url = std::env::var("QUORIX_DIFF_OPENSEARCH_URL").ok();
    let mut quorix_url = None;
    let mut index = DEFAULT_GOLDEN_INDEX.to_owned();

    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--opensearch-url" => {
                opensearch_url = Some(
                    iter.next()
                        .ok_or_else(|| "missing value for --opensearch-url".to_owned())?,
                );
            }
            "--quorix-url" => {
                quorix_url = Some(
                    iter.next()
                        .ok_or_else(|| "missing value for --quorix-url".to_owned())?,
                );
            }
            "--index" => {
                index = iter
                    .next()
                    .ok_or_else(|| "missing value for --index".to_owned())?;
            }
            "-h" | "--help" => {
                return Err(
                    "usage: diff_opensearch --opensearch-url <url> [--quorix-url <url>] [--index <name>]"
                        .to_owned(),
                );
            }
            other => {
                return Err(format!("unknown argument `{other}`"));
            }
        }
    }

    let opensearch_url = opensearch_url.ok_or_else(|| {
        "missing required --opensearch-url (or QUORIX_DIFF_OPENSEARCH_URL)".to_owned()
    })?;

    Ok(Args {
        opensearch_url,
        quorix_url,
        index,
    })
}

fn temp_data_dir() -> PathBuf {
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("quorix_diff_cli_{pid}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };

    let (ephemeral_node, temp_dir, qx_url) = if let Some(url) = args.quorix_url {
        (None, None, url)
    } else {
        let dir = temp_data_dir();
        let cfg = NodeConfig {
            node_name: "quorix-diff-cli".to_owned(),
            network_host: "127.0.0.1".to_owned(),
            http_port: 0,
            path_data: vec![dir.clone()],
            disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
            ..NodeConfig::default()
        };
        let node = match QuorixNode::start(cfg).await {
            Ok(n) => n,
            Err(err) => {
                eprintln!("failed to start ephemeral QuorixNode: {err}");
                let _ = std::fs::remove_dir_all(&dir);
                return ExitCode::FAILURE;
            }
        };
        let url = format!("http://{}", node.local_addr());
        (Some(node), Some(dir), url)
    };

    let scenario = CoreGoldenSuite::build(&args.index);
    let runner = DifferentialRunner::new(&args.opensearch_url, &qx_url);
    let report = runner.run(&scenario).await;

    if let Some(node) = ephemeral_node {
        let _ = node.shutdown_gracefully(Duration::from_secs(5)).await;
    }
    if let Some(dir) = temp_dir {
        let _ = std::fs::remove_dir_all(&dir);
    }

    print!("{}", report.to_summary_text());

    if report.is_green() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
