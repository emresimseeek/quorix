//! Zero-downtime migration toolkit (`quorix migrate preflight | clone-meta | reindex | snapshot-import | shadow-diff | verify`).
//!
//! ## Zero-downtime cutover runbook
//!
//! 1. **Dual-write** — mirror live writes into Quorix while OpenSearch remains the source of truth.
//! 2. **Backfill** — `quorix migrate reindex --source <os-url> --target <quorix-url>` copies the
//!    documents that were there before, and leaves those that the target already has. A document
//!    deleted by the application during the copy can come back. Without a running OpenSearch, `snapshot-import` reads them
//!    from a snapshot repository of OpenSearch 2.19 or 3.10.1.
//! 3. **Shadow-diff** — `quorix migrate shadow-diff --source <os-url> --target <quorix-url> --queries <ndjson-path> --sample-rate 0.1`
//!    replays 1%–100% of production traffic concurrently; gate on hit parity, Top-10 match, and Kendall tau ≈ 1.0.
//! 4. **Cutover** — `quorix migrate verify --source <os-url> --target <quorix-url> --json`, then switch clients and retire dual-write.

pub mod clone_meta;
mod deferred;
pub mod http_client;
pub mod opensearch;
pub mod preflight;
pub mod reindex;
mod scroll;
pub mod shadow_diff;
pub mod snapshot_import;
pub mod verify;

use std::path::PathBuf;

use quorix_common::{QuorixError, QuorixResult};

pub use clone_meta::{
    CloneMetaArgs, CloneMetaReport, CloneOperation, format_clone_meta_report, is_dashboard_index,
    run_clone_meta, run_clone_meta_with_clients, strip_readonly_settings,
};
pub use http_client::{
    DEFAULT_HTTP_TIMEOUT, HttpClientConfig, MigrateHttpClient, MigrateHttpError, MigrateHttpResult,
    StatusCode, base64_encode,
};
pub use preflight::{
    CompatibilityLevel, PreflightArgs, PreflightFinding, PreflightReport, PreflightSummary,
    format_preflight_report, run_preflight, run_preflight_with_client,
};
pub use reindex::{
    DEFAULT_REINDEX_BATCH_SIZE, DEFAULT_REINDEX_SLICES, MAX_REINDEX_RETRIES, ReindexArgs,
    ReindexIndexResult, ReindexReport, format_reindex_report, run_reindex,
    run_reindex_with_clients,
};
pub use shadow_diff::{
    DEFAULT_SHADOW_CONCURRENCY, ErrorCounts, HitCountSummary, MAX_SHADOW_SAMPLE_RATE,
    MIN_SHADOW_SAMPLE_RATE, RankingSummary, ShadowDiffArgs, ShadowDiffReport, ShadowLatency,
    ShadowLatencyPair, ShadowMismatch, ShadowQuery, format_shadow_diff_report, kendall_tau,
    load_shadow_queries_ndjson, run_shadow_diff, run_shadow_diff_with_clients,
};
pub use snapshot_import::{
    DEFAULT_SNAPSHOT_IMPORT_BATCH_SIZE, SnapshotImportArgs, SnapshotImportReport,
    SnapshotIndexResult, format_snapshot_import_report, run_snapshot_import,
    run_snapshot_import_with_store,
};
pub use verify::{
    DocIdParity, IndexCountParity, IndexListParity, LatencySummary, MappingFieldDiff,
    MappingParity, QueryParityResult, RankingParity, SourceHashMismatch, SourceHashParity,
    VerifyArgs, VerifyOptions, VerifyQuery, VerifyReport, format_verify_report, load_queries_file,
    run_verify, run_verify_with_clients, run_verify_with_clients_and_options,
};

/// Parsed `quorix migrate` subcommand.
#[derive(Debug, Clone, PartialEq)]
pub enum MigrateCommand {
    Preflight(PreflightArgs),
    CloneMeta(CloneMetaArgs),
    Reindex(ReindexArgs),
    SnapshotImport(SnapshotImportArgs),
    ShadowDiff(ShadowDiffArgs),
    Verify(VerifyArgs),
    Help,
}

/// Output produced by executing a [`MigrateCommand`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrateOutput {
    /// Text or JSON report written to stdout.
    pub stdout: String,
    /// Process exit code (`0` = ok, `2` = blockers/mismatches).
    pub exit_code: u8,
}

/// Returns usage help for `quorix migrate`.
#[must_use]
pub fn migrate_help_text() -> &'static str {
    "Quorix Migrate — Zero-downtime OpenSearch 3.x cutover toolkit\n\
     \n\
     USAGE:\n\
       quorix migrate preflight       --from <URL> [--user <u:p>] [--ca-cert <PEM>] [--insecure] [--json]\n\
       quorix migrate clone-meta      --from <URL> --to <URL> [--user <u:p>] [--from-user <u:p>] [--to-user <u:p>] [--ca-cert <PEM>] [--insecure] [--dry-run] [--include-security] [--include-ism] [--include-dashboards] [--skip-data-streams] [--indices <csv>] [--json]\n\
       quorix migrate reindex         --source <URL> --target <URL> [--user <u:p>] [--source-user <u:p>] [--target-user <u:p>] [--ca-cert <PEM>] [--insecure] [--slices <N>] [--batch-size <N>] [--include-dashboards] [--skip-data-streams] [--dry-run] [--overwrite] [--indices <csv>] [--json]\n\
       quorix migrate snapshot-import --repo <FS_PATH|FS_URL|S3_URL> --snapshot <NAME> --target <URL> [--indices <csv>] [--user <u:p>] [--ca-cert <PEM>] [--insecure] [--batch-size <N>] [--work-dir <DIR>] [--state <FILE>] [--dry-run] [--json]\n\
       quorix migrate shadow-diff     --source <URL> --target <URL> [--queries <NDJSON>] [--sample-rate <0.01..1.0>] [--concurrency <N>] [--limit <N>] [--seed <N>] [--user <u:p>] [--target-user <u:p>] [--ca-cert <PEM>] [--insecure] [--json]\n\
       quorix migrate verify          --source <URL> --target <URL> [--blue <URL> --green <URL>] [--user <u:p>] [--source-user <u:p>] [--target-user <u:p>] [--ca-cert <PEM>] [--insecure] [--include-dashboards] [--skip-data-streams] [--indices <csv>] [--seed <N>] [--sample-size <N>] [--queries <FILE>] [--json]\n\
     \n\
     ZERO-DOWNTIME CUTOVER RUNBOOK (4 steps):\n\
       1. Dual-write: mirror live writes to Quorix while OpenSearch stays the source of truth.\n\
       2. Backfill: quorix migrate reindex --source <os-url> --target <quorix-url>\n\
          Copies the documents that were there before, with their routing. Data streams and closed indices are not copied\n\
          and named, with exit code 2; --skip-data-streams says that the streams are left on purpose (verify takes it too). The security audit log\n\
          (`security-auditlog-*`) is an index like any other: `--indices` keeps it out. A document that the target has is left as it is\n\
          (a dual write may have made it newer); --overwrite replaces it, which a second run without dual writes needs to\n\
          bring changes over. A document that the application deletes during the copy can come back: migrate verify shows\n\
          it. The final pipeline and the blocks of an index are set after its documents, so what others write during the copy\n\
          goes without the final pipeline; an index that has a final pipeline or a write block is not written to. Without a running OpenSearch, snapshot-import reads them from a snapshot\n\
          repository of OpenSearch 2.19 or 3.10.1 (--dry-run lists what would be imported). Documents that the target has are\n\
          kept as they are too; with --state a stopped import goes on behind its last finished segment. One state file is for one\n\
          target and snapshot. `_version` and `_seq_no` are not carried over: a writer with external versions starts from 1.\n\
          The final pipeline and the blocks of an index are set after its documents; an index that has a final pipeline\n\
          is not written to.\n\
       3. Shadow-diff: quorix migrate shadow-diff --source <os-url> --target <quorix-url> --queries <ndjson> --sample-rate 0.1\n\
          Replays 1%-100% of production searches concurrently; gate cutover on exact hit-count parity, Top-10 match, Kendall tau ~= 1.0, and zero errors.\n\
       4. Cutover (verify compares every document, by `_id` and routing; `--sample-size` and `--seed` no longer choose\n\
          among them): quorix migrate verify --source <os-url> --target <quorix-url> --json, switch clients to Quorix, and retire dual-write.\n"
}

/// Parses arguments after `quorix migrate`.
pub fn parse_migrate_args<I, S>(args: I) -> QuorixResult<MigrateCommand>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut iter = args.into_iter().map(|s| s.as_ref().to_owned());
    let Some(sub) = iter.next() else {
        return Ok(MigrateCommand::Help);
    };
    match sub.as_str() {
        "-h" | "--help" | "help" => Ok(MigrateCommand::Help),
        "preflight" | "clone-meta" | "reindex" | "snapshot-import" | "shadow-diff" | "verify" => {
            let rest: Vec<String> = iter.collect();
            if rest.iter().any(|arg| arg == "-h" || arg == "--help") {
                return Ok(MigrateCommand::Help);
            }
            match sub.as_str() {
                "preflight" => {
                    parse_preflight_args(rest.into_iter()).map(MigrateCommand::Preflight)
                }
                "clone-meta" => {
                    parse_clone_meta_args(rest.into_iter()).map(MigrateCommand::CloneMeta)
                }
                "reindex" => parse_reindex_args(rest.into_iter()).map(MigrateCommand::Reindex),
                "snapshot-import" => {
                    parse_snapshot_import_args(rest.into_iter()).map(MigrateCommand::SnapshotImport)
                }
                "shadow-diff" => {
                    parse_shadow_diff_args(rest.into_iter()).map(MigrateCommand::ShadowDiff)
                }
                _ => parse_verify_args(rest.into_iter()).map(MigrateCommand::Verify),
            }
        }
        other => Err(QuorixError::IllegalArgument {
            reason: format!(
                "unknown migrate subcommand [{other}]; expected preflight, clone-meta, reindex, snapshot-import, shadow-diff, or verify"
            ),
        }),
    }
}

fn next_flag_val(iter: &mut impl Iterator<Item = String>, flag: &str) -> QuorixResult<String> {
    let val = iter.next().ok_or_else(|| QuorixError::IllegalArgument {
        reason: format!("flag [{flag}] requires a value"),
    })?;
    if val.trim().is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("flag [{flag}] requires a non-empty value"),
        });
    }
    Ok(val)
}

fn parse_preflight_args(mut iter: impl Iterator<Item = String>) -> QuorixResult<PreflightArgs> {
    let mut from = None;
    let mut user = None;
    let mut ca_cert = None;
    let mut insecure = false;
    let mut json = false;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--from" | "--source" => {
                let flag = if arg == "--from" {
                    "--from"
                } else {
                    "--source"
                };
                from = Some(next_flag_val(&mut iter, flag)?);
            }
            "--user" => user = Some(next_flag_val(&mut iter, "--user")?),
            "--ca-cert" => ca_cert = Some(PathBuf::from(next_flag_val(&mut iter, "--ca-cert")?)),
            "--insecure" => insecure = true,
            "--json" => json = true,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unknown flag [{other}] for `quorix migrate preflight`"),
                });
            }
        }
    }

    let from = from.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate preflight` requires --from <url>".to_owned(),
    })?;
    Ok(PreflightArgs {
        from,
        user,
        ca_cert,
        insecure,
        json,
    })
}

fn parse_clone_meta_args(mut iter: impl Iterator<Item = String>) -> QuorixResult<CloneMetaArgs> {
    let mut from = None;
    let mut to = None;
    let mut shared_user = None;
    let mut from_user = None;
    let mut to_user = None;
    let mut ca_cert = None;
    let mut insecure = false;
    let mut dry_run = false;
    let mut include_security = false;
    let mut include_ism = false;
    let mut include_dashboards = false;
    let mut skip_data_streams = false;
    let mut indices = None;
    let mut json = false;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--from" => from = Some(next_flag_val(&mut iter, "--from")?),
            "--to" => to = Some(next_flag_val(&mut iter, "--to")?),
            "--user" => shared_user = Some(next_flag_val(&mut iter, "--user")?),
            "--from-user" => from_user = Some(next_flag_val(&mut iter, "--from-user")?),
            "--to-user" => to_user = Some(next_flag_val(&mut iter, "--to-user")?),
            "--ca-cert" => ca_cert = Some(PathBuf::from(next_flag_val(&mut iter, "--ca-cert")?)),
            "--insecure" => insecure = true,
            "--dry-run" => dry_run = true,
            "--include-security" => include_security = true,
            "--include-ism" => include_ism = true,
            "--include-dashboards" => include_dashboards = true,
            "--skip-data-streams" => skip_data_streams = true,
            "--indices" => indices = Some(parse_csv(&next_flag_val(&mut iter, "--indices")?)),
            "--json" => json = true,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unknown flag [{other}] for `quorix migrate clone-meta`"),
                });
            }
        }
    }

    let from = from.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate clone-meta` requires --from <url>".to_owned(),
    })?;
    let to = to.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate clone-meta` requires --to <url>".to_owned(),
    })?;
    Ok(CloneMetaArgs {
        from,
        to,
        from_user: from_user.or_else(|| shared_user.clone()),
        to_user: to_user.or(shared_user),
        ca_cert,
        insecure,
        dry_run,
        include_security,
        include_ism,
        json,
        include_dashboards,
        skip_data_streams,
        indices,
    })
}

fn parse_csv(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn parse_reindex_args(mut iter: impl Iterator<Item = String>) -> QuorixResult<ReindexArgs> {
    let mut source = None;
    let mut target = None;
    let mut shared_user = None;
    let mut source_user = None;
    let mut target_user = None;
    let mut ca_cert = None;
    let mut insecure = false;
    let mut slices = reindex::DEFAULT_REINDEX_SLICES;
    let mut batch_size = reindex::DEFAULT_REINDEX_BATCH_SIZE;
    let mut include_dashboards = false;
    let mut skip_data_streams = false;
    let mut dry_run = false;
    let mut overwrite = false;
    let mut indices = None;
    let mut json = false;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--source" => source = Some(next_flag_val(&mut iter, "--source")?),
            "--target" => target = Some(next_flag_val(&mut iter, "--target")?),
            "--user" => shared_user = Some(next_flag_val(&mut iter, "--user")?),
            "--source-user" => source_user = Some(next_flag_val(&mut iter, "--source-user")?),
            "--target-user" => target_user = Some(next_flag_val(&mut iter, "--target-user")?),
            "--ca-cert" => ca_cert = Some(PathBuf::from(next_flag_val(&mut iter, "--ca-cert")?)),
            "--insecure" => insecure = true,
            "--slices" => {
                let raw = next_flag_val(&mut iter, "--slices")?;
                slices = raw
                    .parse::<usize>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "invalid --slices value [{raw}]; expected positive integer"
                        ),
                    })?;
                if slices == 0 {
                    return Err(QuorixError::IllegalArgument {
                        reason: "--slices must be >= 1".to_owned(),
                    });
                }
            }
            "--batch-size" => {
                let raw = next_flag_val(&mut iter, "--batch-size")?;
                batch_size = raw
                    .parse::<usize>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "invalid --batch-size value [{raw}]; expected positive integer"
                        ),
                    })?;
                if batch_size == 0 {
                    return Err(QuorixError::IllegalArgument {
                        reason: "--batch-size must be >= 1".to_owned(),
                    });
                }
            }
            "--include-dashboards" => include_dashboards = true,
            "--skip-data-streams" => skip_data_streams = true,
            "--dry-run" => dry_run = true,
            "--overwrite" => overwrite = true,
            "--indices" => indices = Some(parse_csv(&next_flag_val(&mut iter, "--indices")?)),
            "--json" => json = true,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unknown flag [{other}] for `quorix migrate reindex`"),
                });
            }
        }
    }

    let source = source.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate reindex` requires --source <url>".to_owned(),
    })?;
    let target = target.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate reindex` requires --target <url>".to_owned(),
    })?;
    Ok(ReindexArgs {
        source,
        target,
        source_user: source_user.or_else(|| shared_user.clone()),
        target_user: target_user.or(shared_user),
        ca_cert,
        insecure,
        slices,
        batch_size,
        include_dashboards,
        skip_data_streams,
        dry_run,
        overwrite,
        indices,
        json,
    })
}

fn parse_snapshot_import_args(
    mut iter: impl Iterator<Item = String>,
) -> QuorixResult<SnapshotImportArgs> {
    let mut repo = None;
    let mut snapshot = None;
    let mut target = None;
    let mut shared_user = None;
    let mut target_user = None;
    let mut ca_cert = None;
    let mut insecure = false;
    let mut indices = None;
    let mut work_dir = None;
    let mut state = None;
    let mut batch_size = snapshot_import::DEFAULT_SNAPSHOT_IMPORT_BATCH_SIZE;
    let mut dry_run = false;
    let mut json = false;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--repo" => repo = Some(next_flag_val(&mut iter, "--repo")?),
            "--snapshot" => snapshot = Some(next_flag_val(&mut iter, "--snapshot")?),
            "--target" => target = Some(next_flag_val(&mut iter, "--target")?),
            "--user" => shared_user = Some(next_flag_val(&mut iter, "--user")?),
            "--target-user" => target_user = Some(next_flag_val(&mut iter, "--target-user")?),
            "--ca-cert" => ca_cert = Some(PathBuf::from(next_flag_val(&mut iter, "--ca-cert")?)),
            "--insecure" => insecure = true,
            "--indices" => indices = Some(parse_csv(&next_flag_val(&mut iter, "--indices")?)),
            "--work-dir" => work_dir = Some(next_flag_val(&mut iter, "--work-dir")?.into()),
            "--state" => state = Some(next_flag_val(&mut iter, "--state")?.into()),
            "--batch-size" => {
                let raw = next_flag_val(&mut iter, "--batch-size")?;
                batch_size = raw
                    .parse::<usize>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "invalid --batch-size value [{raw}]; expected positive integer"
                        ),
                    })?;
                if batch_size == 0 {
                    return Err(QuorixError::IllegalArgument {
                        reason: "--batch-size must be >= 1".to_owned(),
                    });
                }
            }
            "--dry-run" => dry_run = true,
            "--json" => json = true,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unknown flag [{other}] for `quorix migrate snapshot-import`"),
                });
            }
        }
    }

    let repo = repo.ok_or_else(|| QuorixError::IllegalArgument {
        reason:
            "`quorix migrate snapshot-import` requires --repo <fs-path|fs://|s3://bucket/prefix>"
                .to_owned(),
    })?;
    let snapshot = snapshot.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate snapshot-import` requires --snapshot <name>".to_owned(),
    })?;
    let target = target.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate snapshot-import` requires --target <url>".to_owned(),
    })?;
    Ok(SnapshotImportArgs {
        work_dir,
        state,
        repo,
        snapshot,
        target,
        user: target_user.or(shared_user),
        ca_cert,
        insecure,
        indices,
        batch_size,
        dry_run,
        json,
    })
}

fn parse_shadow_diff_args(mut iter: impl Iterator<Item = String>) -> QuorixResult<ShadowDiffArgs> {
    let mut source = None;
    let mut target = None;
    let mut shared_user = None;
    let mut source_user = None;
    let mut target_user = None;
    let mut ca_cert = None;
    let mut insecure = false;
    let mut queries_path = None;
    let mut sample_rate = shadow_diff::MAX_SHADOW_SAMPLE_RATE;
    let mut concurrency = shadow_diff::DEFAULT_SHADOW_CONCURRENCY;
    let mut limit = None;
    let mut seed = 42u64;
    let mut json = false;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--source" => source = Some(next_flag_val(&mut iter, "--source")?),
            "--target" => target = Some(next_flag_val(&mut iter, "--target")?),
            "--queries" => {
                queries_path = Some(PathBuf::from(next_flag_val(&mut iter, "--queries")?));
            }
            "--sample-rate" => {
                let raw = next_flag_val(&mut iter, "--sample-rate")?;
                sample_rate = raw
                    .parse::<f64>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "invalid --sample-rate value [{raw}]; expected number in 0.01..=1.0"
                        ),
                    })?;
                if !(shadow_diff::MIN_SHADOW_SAMPLE_RATE..=shadow_diff::MAX_SHADOW_SAMPLE_RATE)
                    .contains(&sample_rate)
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "--sample-rate must be within {}..={}, got {raw}",
                            shadow_diff::MIN_SHADOW_SAMPLE_RATE,
                            shadow_diff::MAX_SHADOW_SAMPLE_RATE
                        ),
                    });
                }
            }
            "--concurrency" => {
                let raw = next_flag_val(&mut iter, "--concurrency")?;
                concurrency = raw
                    .parse::<usize>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "invalid --concurrency value [{raw}]; expected positive integer"
                        ),
                    })?;
                if concurrency == 0 {
                    return Err(QuorixError::IllegalArgument {
                        reason: "--concurrency must be >= 1".to_owned(),
                    });
                }
            }
            "--limit" => {
                let raw = next_flag_val(&mut iter, "--limit")?;
                limit = Some(
                    raw.parse::<usize>()
                        .map_err(|_| QuorixError::IllegalArgument {
                            reason: format!(
                                "invalid --limit value [{raw}]; expected non-negative integer"
                            ),
                        })?,
                );
            }
            "--seed" => {
                let raw = next_flag_val(&mut iter, "--seed")?;
                seed = raw
                    .parse::<u64>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("invalid --seed value [{raw}]; expected unsigned integer"),
                    })?;
            }
            "--user" => shared_user = Some(next_flag_val(&mut iter, "--user")?),
            "--source-user" => source_user = Some(next_flag_val(&mut iter, "--source-user")?),
            "--target-user" => target_user = Some(next_flag_val(&mut iter, "--target-user")?),
            "--ca-cert" => ca_cert = Some(PathBuf::from(next_flag_val(&mut iter, "--ca-cert")?)),
            "--insecure" => insecure = true,
            "--json" => json = true,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unknown flag [{other}] for `quorix migrate shadow-diff`"),
                });
            }
        }
    }

    let source = source.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate shadow-diff` requires --source <url>".to_owned(),
    })?;
    let target = target.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate shadow-diff` requires --target <url>".to_owned(),
    })?;
    Ok(ShadowDiffArgs {
        source,
        target,
        queries_path,
        sample_rate,
        concurrency,
        limit,
        seed,
        source_user: source_user.or_else(|| shared_user.clone()),
        target_user: target_user.or(shared_user),
        ca_cert,
        insecure,
        json,
    })
}

fn parse_verify_args(mut iter: impl Iterator<Item = String>) -> QuorixResult<VerifyArgs> {
    let mut blue = None;
    let mut green = None;
    let mut shared_user = None;
    let mut blue_user = None;
    let mut green_user = None;
    let mut ca_cert = None;
    let mut insecure = false;
    let mut queries_path = None;
    let mut json = false;
    let mut include_dashboards = false;
    let mut skip_data_streams = false;
    let mut indices = None;
    let mut seed = 42u64;
    let mut sample_size = 10usize;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--blue" | "--source" => {
                let flag = if arg == "--blue" {
                    "--blue"
                } else {
                    "--source"
                };
                blue = Some(next_flag_val(&mut iter, flag)?);
            }
            "--green" | "--target" => {
                let flag = if arg == "--green" {
                    "--green"
                } else {
                    "--target"
                };
                green = Some(next_flag_val(&mut iter, flag)?);
            }
            "--user" => shared_user = Some(next_flag_val(&mut iter, "--user")?),
            "--blue-user" | "--source-user" => {
                let flag = if arg == "--blue-user" {
                    "--blue-user"
                } else {
                    "--source-user"
                };
                blue_user = Some(next_flag_val(&mut iter, flag)?);
            }
            "--green-user" | "--target-user" => {
                let flag = if arg == "--green-user" {
                    "--green-user"
                } else {
                    "--target-user"
                };
                green_user = Some(next_flag_val(&mut iter, flag)?);
            }
            "--ca-cert" => ca_cert = Some(PathBuf::from(next_flag_val(&mut iter, "--ca-cert")?)),
            "--insecure" => insecure = true,
            "--queries" => {
                queries_path = Some(PathBuf::from(next_flag_val(&mut iter, "--queries")?))
            }
            "--include-dashboards" => include_dashboards = true,
            "--skip-data-streams" => skip_data_streams = true,
            "--indices" => indices = Some(parse_csv(&next_flag_val(&mut iter, "--indices")?)),
            "--seed" => {
                let raw = next_flag_val(&mut iter, "--seed")?;
                seed = raw
                    .parse::<u64>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("invalid --seed value [{raw}]; expected unsigned integer"),
                    })?;
            }
            "--sample-size" => {
                let raw = next_flag_val(&mut iter, "--sample-size")?;
                sample_size = raw
                    .parse::<usize>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "invalid --sample-size value [{raw}]; expected non-negative integer"
                        ),
                    })?;
            }
            "--json" => json = true,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unknown flag [{other}] for `quorix migrate verify`"),
                });
            }
        }
    }

    let blue = blue.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate verify` requires --source <url> (or --blue <url>)".to_owned(),
    })?;
    let green = green.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "`quorix migrate verify` requires --target <url> (or --green <url>)".to_owned(),
    })?;
    Ok(VerifyArgs {
        blue,
        green,
        blue_user: blue_user.or_else(|| shared_user.clone()),
        green_user: green_user.or(shared_user),
        ca_cert,
        insecure,
        queries_path,
        json,
        include_dashboards,
        skip_data_streams,
        indices,
        seed,
        sample_size,
    })
}

/// Executes a parsed [`MigrateCommand`] inside an async Tokio context.
pub async fn execute_migrate_command(
    cmd: MigrateCommand,
) -> Result<MigrateOutput, MigrateHttpError> {
    match cmd {
        MigrateCommand::Help => Ok(MigrateOutput {
            stdout: migrate_help_text().to_owned(),
            exit_code: 0,
        }),
        MigrateCommand::Preflight(args) => {
            let report = run_preflight(&args).await?;
            let exit_code = report.exit_code();
            let stdout = if args.json {
                serde_json::to_string_pretty(&report).map_err(|e| {
                    MigrateHttpError::Json(format!("serialize preflight report: {e}"))
                })? + "\n"
            } else {
                format_preflight_report(&report)
            };
            Ok(MigrateOutput { stdout, exit_code })
        }
        MigrateCommand::CloneMeta(args) => {
            let report = run_clone_meta(&args).await?;
            let exit_code = report.exit_code();
            let stdout = if args.json {
                serde_json::to_string_pretty(&report).map_err(|e| {
                    MigrateHttpError::Json(format!("serialize clone-meta report: {e}"))
                })? + "\n"
            } else {
                format_clone_meta_report(&report)
            };
            Ok(MigrateOutput { stdout, exit_code })
        }
        MigrateCommand::Reindex(args) => {
            let report = run_reindex(&args).await?;
            let exit_code = report.exit_code();
            let stdout = if args.json {
                serde_json::to_string_pretty(&report)
                    .map_err(|e| MigrateHttpError::Json(format!("serialize reindex report: {e}")))?
                    + "\n"
            } else {
                format_reindex_report(&report)
            };
            Ok(MigrateOutput { stdout, exit_code })
        }
        MigrateCommand::SnapshotImport(args) => {
            let report = run_snapshot_import(&args).await?;
            let exit_code = report.exit_code();
            let stdout = if args.json {
                serde_json::to_string_pretty(&report).map_err(|e| {
                    MigrateHttpError::Json(format!("serialize snapshot-import report: {e}"))
                })? + "\n"
            } else {
                format_snapshot_import_report(&report)
            };
            Ok(MigrateOutput { stdout, exit_code })
        }
        MigrateCommand::ShadowDiff(args) => {
            let report = run_shadow_diff(&args).await?;
            let exit_code = report.exit_code();
            let stdout = if args.json {
                serde_json::to_string_pretty(&report).map_err(|e| {
                    MigrateHttpError::Json(format!("serialize shadow-diff report: {e}"))
                })? + "\n"
            } else {
                format_shadow_diff_report(&report)
            };
            Ok(MigrateOutput { stdout, exit_code })
        }
        MigrateCommand::Verify(args) => {
            let report = run_verify(&args).await?;
            let exit_code = report.exit_code();
            let stdout = if args.json {
                serde_json::to_string_pretty(&report)
                    .map_err(|e| MigrateHttpError::Json(format!("serialize verify report: {e}")))?
                    + "\n"
            } else {
                format_verify_report(&report)
            };
            Ok(MigrateOutput { stdout, exit_code })
        }
    }
}
