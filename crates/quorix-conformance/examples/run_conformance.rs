//! CLI example to run bundled YAML conformance suites against an ephemeral
//! local [`QuorixNode`] or an explicit `--url http://host:port`.
//!
//! Usage:
//!   cargo run -p quorix-conformance --example run_conformance
//!   cargo run -p quorix-conformance --example run_conformance -- --json
//!   cargo run -p quorix-conformance --example run_conformance -- --url http://127.0.0.1:9200

use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::ConformanceRunner;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut url: Option<String> = None;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--url" => {
                if let Some(u) = args.get(i + 1) {
                    url = Some(u.clone());
                    i += 2;
                    continue;
                }
            }
            "--json" => {
                json_output = true;
            }
            _ => {}
        }
        i += 1;
    }

    let suites_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("suites/core");

    let (node_opt, target_url, temp_dir_opt) = if let Some(explicit_url) = url {
        (None, explicit_url, None)
    } else {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "quorix_conformance_cli_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir)?;

        let cfg = NodeConfig {
            network_host: "127.0.0.1".to_owned(),
            http_port: 0,
            path_data: vec![dir.clone()],
            disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
            ..NodeConfig::default()
        };
        let node = QuorixNode::start(cfg).await?;
        let base_url = format!("http://{}", node.local_addr());
        (Some(node), base_url, Some(dir))
    };

    let runner = ConformanceRunner::new(&target_url);
    let report = runner.run_directory(&suites_dir).await?;

    if json_output {
        println!("{}", report.to_json_pretty()?);
    } else {
        print!("{}", report.to_markdown());
    }

    if let Some(node) = node_opt {
        node.shutdown_gracefully(Duration::from_secs(5)).await?;
    }
    if let Some(dir) = temp_dir_opt {
        let _ = std::fs::remove_dir_all(dir);
    }

    if !report.is_green() {
        std::process::exit(1);
    }
    Ok(())
}
