//! Entry point for the `quorix` binary with platform-aware global allocator wiring
//! and graceful `SIGTERM` / `SIGINT` drain.

#![deny(unsafe_code)]

use std::process::ExitCode;

use quorix_cli::{
    CliAction, NodeConfig, QuorixNode, diagnose_config_file, diagnose_opensearch_config,
    execute_health_command, execute_keystore_command, execute_migrate_command,
    format_config_diagnostics, help_text, parse_cli_args, version_banner,
};

#[cfg(all(feature = "allocator-jemalloc", not(target_env = "msvc")))]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[cfg(all(
    feature = "allocator-mimalloc",
    not(feature = "allocator-jemalloc"),
    not(all(target_arch = "aarch64", target_env = "musl"))
))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Idle time of a tokio blocking-pool thread before it exits. An exiting thread hands its heap
/// pages back to the allocator, so this bounds how long a finished `_bulk` request keeps pages
/// parked in a thread nobody collects.
const BLOCKING_THREAD_KEEP_ALIVE: std::time::Duration = std::time::Duration::from_secs(2);

fn main() -> ExitCode {
    quorix_cli::alloc_trim::configure();
    quorix_cli::alloc_trim::install();
    let action = match parse_cli_args(std::env::args().skip(1)) {
        Ok(action) => action,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };

    match action {
        CliAction::Version => {
            println!("{}", version_banner());
            ExitCode::SUCCESS
        }
        CliAction::Help => {
            print!("{}", help_text());
            ExitCode::SUCCESS
        }
        CliAction::Keystore(cmd) => match execute_keystore_command(cmd) {
            Ok(out) => {
                print!("{out}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::from(2)
            }
        },
        CliAction::CheckConfig(args) => {
            let report = match &args.config_path {
                Some(path) => diagnose_config_file(path),
                None => diagnose_opensearch_config(""),
            };
            match report {
                Ok(report) => {
                    if args.json {
                        match serde_json::to_string_pretty(&report) {
                            Ok(json) => println!("{json}"),
                            Err(err) => {
                                eprintln!("error: failed to serialize config diagnostics: {err}");
                                return ExitCode::from(2);
                            }
                        }
                    } else {
                        print!("{}", format_config_diagnostics(&report));
                    }
                    ExitCode::from(report.exit_code())
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::from(2)
                }
            }
        }
        CliAction::Health(args) => {
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    eprintln!("error: failed to build tokio runtime: {err}");
                    return ExitCode::FAILURE;
                }
            };
            ExitCode::from(runtime.block_on(execute_health_command(args)))
        }
        CliAction::Migrate(cmd) => {
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    eprintln!("error: failed to build tokio runtime: {err}");
                    return ExitCode::FAILURE;
                }
            };
            match runtime.block_on(execute_migrate_command(cmd)) {
                Ok(out) => {
                    print!("{}", out.stdout);
                    ExitCode::from(out.exit_code)
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::from(2)
                }
            }
        }
        CliAction::Run(args) => {
            let config = match NodeConfig::load(&args) {
                Ok(cfg) => cfg,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::from(2);
                }
            };
            let config_dir = args
                .config_path
                .as_deref()
                .and_then(std::path::Path::parent)
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(
                    || std::path::PathBuf::from("config"),
                    std::path::Path::to_path_buf,
                );
            quorix_http::ingest::geoip::set_database_dir(config_dir.join("ingest-geoip"));
            quorix_http::ingest::user_agent::set_config_dir(config_dir.join("ingest-user-agent"));
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
                .thread_keep_alive(BLOCKING_THREAD_KEEP_ALIVE)
                .on_thread_park(|| {
                    quorix_common::memory_trim::run_requested_collect();
                })
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    eprintln!("error: failed to build tokio runtime: {err}");
                    return ExitCode::FAILURE;
                }
            };
            match runtime.block_on(run_node(config)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

/// Longest time a failed node waits for its open requests.
const FAILED_DRAIN: std::time::Duration = std::time::Duration::from_secs(2);

async fn run_node(config: NodeConfig) -> quorix_common::QuorixResult<()> {
    let drain_timeout = config.shutdown_drain_timeout;
    // Before the start: a signal that comes while the node starts, or right after it began to
    // listen, stops it in the orderly way too.
    let stop = shutdown_signal();
    let node = QuorixNode::start(config).await?;
    let failure = tokio::select! {
        () = stop => None,
        reason = node.failed() => Some(reason),
    };
    let Some(reason) = failure else {
        return node.shutdown_gracefully(drain_timeout).await;
    };
    node.halt(&reason, drain_timeout.min(FAILED_DRAIN)).await;
    // Not a return: the runtime would wait for its blocking threads, and one of them may hang on
    // the disk that failed. The supervisor starts the node again.
    std::process::exit(1)
}

/// Takes over the stop signals now; the future ends when one arrived.
#[cfg(unix)]
fn shutdown_signal() -> impl Future<Output = ()> {
    use tokio::signal::unix::{SignalKind, signal};

    let signals = [SignalKind::terminate(), SignalKind::interrupt()].map(signal);
    async move {
        let [terminate, interrupt] = signals;
        let arrived = async |signal: std::io::Result<tokio::signal::unix::Signal>| match signal {
            Ok(mut signal) => {
                signal.recv().await;
            }
            // Without a handler the signal ends the process itself.
            Err(_) => std::future::pending().await,
        };
        tokio::select! {
            () = arrived(terminate) => {}
            () = arrived(interrupt) => {}
        }
    }
}

#[cfg(not(unix))]
async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
