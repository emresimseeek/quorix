//! `quorix migrate snapshot-import` on repositories that real nodes of OpenSearch 2.19 and 3.10.1
//! wrote (`testdata/opensearch/make.sh`).

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::path::{Path, PathBuf};

use quorix_cli::{
    HttpClientConfig, MigrateHttpClient, NodeConfig, QuorixNode, SnapshotImportArgs,
    SnapshotImportReport, run_snapshot_import,
};
use serde_json::{Value, json};

const VERSIONS: [&str; 2] = ["v2", "v3"];

fn repository(version: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata/opensearch")
        .join(version)
        .join("repo")
}

/// A report of a dry run; no target is needed to read a repository.
async fn plan(
    repo: &Path,
    snapshot: &str,
    indices: Option<&str>,
) -> Result<SnapshotImportReport, String> {
    let args = SnapshotImportArgs {
        repo: repo.display().to_string(),
        snapshot: snapshot.to_owned(),
        target: "http://127.0.0.1:9".to_owned(),
        user: None,
        ca_cert: None,
        insecure: false,
        indices: indices.map(|list| list.split(',').map(str::to_owned).collect()),
        batch_size: 500,
        dry_run: true,
        json: true,
        work_dir: None,
        state: None,
    };
    run_snapshot_import(&args)
        .await
        .map_err(|err| err.to_string())
}

#[tokio::test(flavor = "multi_thread")]
async fn the_indices_of_a_snapshot_are_listed_and_a_missing_source_is_refused() {
    for version in VERSIONS {
        let report = plan(&repository(version), "s1", None).await.expect("plan");
        let seen: Vec<(&str, usize, bool)> = report
            .indices
            .iter()
            .map(|i| (i.index.as_str(), i.shards, i.refused.is_some()))
            .collect();
        assert_eq!(
            seen,
            [
                ("best", 1, false),
                ("merged", 1, false),
                ("nodict", 1, false),
                ("nosource", 1, true),
                ("piped", 1, false),
                ("plain", 1, false),
                ("routed", 2, false),
                ("zstd", 1, false),
            ],
            "{version}"
        );
        assert_eq!(report.exit_code(), 2, "{version}");
        assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
        assert!(
            report.errors.iter().any(|e| e.contains("`_source` off")),
            "{:?}",
            report.errors
        );

        // The first snapshot has one index, and what is left out refuses nothing.
        let first = plan(&repository(version), "first", None)
            .await
            .expect("first");
        assert_eq!(first.indices.len(), 1);
        assert_eq!(first.indices[0].aliases, ["plain-alias"]);
        assert_eq!(first.exit_code(), 0, "{:?}", first.errors);
        let picked = plan(&repository(version), "s1", Some("p*,routed"))
            .await
            .expect("picked");
        assert_eq!(picked.indices.len(), 3);
        assert_eq!(picked.exit_code(), 0, "{:?}", picked.errors);
    }
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("create");
    for entry in std::fs::read_dir(from).expect("read") {
        let entry = entry.expect("entry");
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).expect("copy");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_cut_or_missing_metadata_blob_is_named() {
    let missing = plan(&repository("v3"), "nothing", None)
        .await
        .expect_err("no such snapshot");
    assert!(
        missing.contains("first") && missing.contains("s1"),
        "{missing}"
    );

    let scratch = std::env::temp_dir().join(format!("quorix-os-damage-{}", std::process::id()));
    let global = std::fs::read_dir(repository("v3"))
        .expect("read")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .into_string()
                .expect("name")
        })
        .filter(|name| name.starts_with("snap-"))
        .collect::<Vec<_>>();
    for harm in ["damaged", "cut", "missing"] {
        let _ = std::fs::remove_dir_all(&scratch);
        copy(&repository("v3"), &scratch);
        for name in &global {
            let path = scratch.join(name);
            let mut bytes = std::fs::read(&path).expect("blob");
            match harm {
                "damaged" => bytes[40] ^= 1,
                "cut" => bytes.truncate(bytes.len() / 2),
                _ => {}
            }
            if harm == "missing" {
                std::fs::remove_file(&path).expect("remove");
            } else {
                std::fs::write(&path, bytes).expect("write");
            }
        }
        let err = plan(&scratch, "s1", None).await.expect_err(harm);
        assert!(err.contains("snap-"), "{harm}: {err}");
    }
    let _ = std::fs::remove_dir_all(&scratch);
}

/// The documents of `index` as a search returns them, by `_id`.
async fn documents(client: &MigrateHttpClient, index: &str) -> Vec<Value> {
    let (status, reply) = client
        .post_json(&format!("/{index}/_search"), &json!({"size": 1000}))
        .await
        .expect("search");
    assert!(status.is_success(), "{index}: {status}: {reply}");
    let mut found: Vec<Value> = reply["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|hit| {
            let mut doc = hit.as_object().expect("hit").clone();
            doc.retain(|key, _| ["_id", "_routing", "_source"].contains(&key.as_str()));
            Value::Object(doc)
        })
        .collect();
    found.sort_by(|a, b| a["_id"].as_str().cmp(&b["_id"].as_str()));
    found
}

fn expected(version: &str, index: &str) -> Vec<Value> {
    let path = repository(version)
        .with_file_name("expected")
        .join(format!("{index}.ndjson"));
    std::fs::read_to_string(path)
        .expect("expected documents")
        .lines()
        .map(|line| serde_json::from_str(line).expect("json"))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn an_import_gives_the_documents_that_the_node_of_the_snapshot_gave() {
    let mut wrong = Vec::new();
    for version in VERSIONS {
        let scratch =
            std::env::temp_dir().join(format!("quorix-os-import-{version}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&scratch);
        let node = QuorixNode::start(NodeConfig {
            network_host: "127.0.0.1".to_owned(),
            http_port: 0,
            path_data: vec![scratch.join("data")],
            disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
            ..NodeConfig::default()
        })
        .await
        .expect("node");
        let url = format!("http://{}", node.local_addr());
        let client = MigrateHttpClient::new(HttpClientConfig::new(&url)).expect("client");
        let indices = ["plain", "routed", "best", "zstd", "nodict", "merged"];
        let mut args = SnapshotImportArgs {
            repo: repository(version).display().to_string(),
            snapshot: "s1".to_owned(),
            target: url.clone(),
            user: None,
            ca_cert: None,
            insecure: false,
            indices: None,
            batch_size: 50,
            dry_run: false,
            json: true,
            work_dir: Some(scratch.join("work")),
            state: Some(scratch.join("state")),
        };
        // A second run finds every segment done and changes nothing.
        for run in ["first", "again"] {
            for index in indices {
                args.indices = Some(vec![index.to_owned()]);
                match run_snapshot_import(&args).await {
                    Ok(report) if report.errors.is_empty() => {}
                    Ok(report) => {
                        wrong.push(format!("{version} {index} {run}: {:?}", report.errors))
                    }
                    Err(err) => wrong.push(format!("{version} {index} {run}: {err}")),
                }
            }
        }
        let (status, reply) = client
            .post_json("/_refresh", &json!({}))
            .await
            .expect("refresh");
        assert!(status.is_success(), "{reply}");
        for index in indices {
            if wrong
                .iter()
                .any(|w| w.starts_with(&format!("{version} {index} ")))
            {
                continue;
            }
            let (want, got) = (expected(version, index), documents(&client, index).await);
            if want != got {
                let first = want.iter().zip(&got).find(|(a, b)| a != b);
                wrong.push(format!(
                    "{version} {index}: {} documents, expected {}; first difference {first:?}",
                    got.len(),
                    want.len()
                ));
            }
        }
        node.shutdown_gracefully(std::time::Duration::from_secs(5))
            .await
            .expect("shutdown");
        let _ = std::fs::remove_dir_all(&scratch);
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A node and the arguments of an import of snapshot `s1` of `version` into it.
async fn target(version: &str, label: &str) -> (QuorixNode, SnapshotImportArgs, PathBuf) {
    let scratch = std::env::temp_dir().join(format!(
        "quorix-os-{label}-{version}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&scratch);
    let node = QuorixNode::start(NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![scratch.join("data")],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    })
    .await
    .expect("node");
    let args = SnapshotImportArgs {
        repo: repository(version).display().to_string(),
        snapshot: "s1".to_owned(),
        target: format!("http://{}", node.local_addr()),
        user: None,
        ca_cert: None,
        insecure: false,
        indices: None,
        batch_size: 50,
        dry_run: false,
        json: true,
        work_dir: Some(scratch.join("work")),
        state: Some(scratch.join("state")),
    };
    (node, args, scratch)
}

async fn close(node: QuorixNode, scratch: &Path) {
    node.shutdown_gracefully(std::time::Duration::from_secs(5))
        .await
        .expect("shutdown");
    let _ = std::fs::remove_dir_all(scratch);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stopped_import_goes_on_behind_its_last_finished_segment() {
    let (node, mut args, scratch) = target("v3", "resume").await;
    args.indices = Some(vec!["plain".to_owned()]);
    let client = MigrateHttpClient::new(HttpClientConfig::new(&args.target)).expect("client");
    let refresh = async || {
        client
            .post_json("/plain/_refresh", &json!({}))
            .await
            .expect("refresh");
    };
    run_snapshot_import(&args).await.expect("import");
    let state = args.state.clone().expect("state");
    let done = std::fs::read_to_string(&state).expect("state");
    let segments = done
        .lines()
        .skip(1)
        .filter(|l| !l.starts_with("begun "))
        .count();
    assert!(segments > 1, "one segment shows nothing: {done}");

    // As if the import had stopped behind its first segment, into an index without documents.
    // The line of the target, then of each segment that it is begun and that it is done.
    let first: String = done.lines().take(3).map(|l| format!("{l}\n")).collect();
    std::fs::write(&state, first).expect("state");
    // A delete by query only sees what a refresh has made visible.
    refresh().await;
    let (status, reply) = client
        .post_json(
            "/plain/_delete_by_query?refresh=true",
            &json!({"query": {"match_all": {}}}),
        )
        .await
        .expect("delete");
    assert!(status.is_success(), "{reply}");
    let report = run_snapshot_import(&args).await.expect("import again");
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    refresh().await;

    let all = expected("v3", "plain");
    let back = documents(&client, "plain").await;
    assert!(!back.is_empty() && back.len() < all.len(), "{}", back.len());
    assert!(back.iter().all(|doc| all.contains(doc)));
    assert_eq!(std::fs::read_to_string(&state).expect("state"), done);
    close(node, &scratch).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_data_file_gives_an_error_and_no_other_document() {
    let (node, mut args, scratch) = target("v3", "harm").await;
    let client = MigrateHttpClient::new(HttpClientConfig::new(&args.target)).expect("client");
    let repo = scratch.join("repo");
    copy(&repository("v3"), &repo);
    args.repo = repo.display().to_string();
    args.indices = Some(vec!["merged".to_owned()]);

    let mut blobs = Vec::new();
    let mut folders = vec![repo.join("indices")];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).expect("read") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                folders.push(path);
            } else if path
                .file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("__"))
            {
                blobs.push(path);
            }
        }
    }
    let all = expected("v3", "merged");
    let mut refused = 0;
    for blob in &blobs {
        let sound = std::fs::read(blob).expect("blob");
        for harm in ["flipped", "cut"] {
            let mut bytes = sound.clone();
            match harm {
                "flipped" => bytes[sound.len() / 2] ^= 1,
                _ => bytes.truncate(sound.len() / 2),
            }
            std::fs::write(blob, bytes).expect("write");
            let _ = client.delete_json("/merged", None).await;
            let state = args.state.clone().expect("state");
            let _ = std::fs::remove_file(&state);
            let errors = match run_snapshot_import(&args).await {
                Ok(report) => report.errors,
                Err(err) => vec![err.to_string()],
            };
            if errors.is_empty() {
                // The import does not read this file: it is of another index.
                client
                    .post_json("/merged/_refresh", &json!({}))
                    .await
                    .expect("refresh");
                assert_eq!(documents(&client, "merged").await, all, "{harm} {blob:?}");
            } else {
                refused += 1;
                let name = blob.file_name().expect("name").to_string_lossy();
                assert!(errors[0].contains(&*name), "{harm} {name}: {errors:?}");
                // What was written of a segment, the state file says.
                client.post_json("/merged/_refresh", &json!({})).await.ok();
                let written = client
                    .post_json("/merged/_count", &json!({}))
                    .await
                    .ok()
                    .and_then(|(_, reply)| reply["count"].as_u64())
                    .unwrap_or(0);
                let begun = std::fs::read_to_string(&state).unwrap_or_default();
                assert!(
                    written == 0 || begun.contains("begun "),
                    "{written}: {errors:?}"
                );
            }
        }
        std::fs::write(blob, sound).expect("restore");
    }
    assert!(refused > 0, "no damaged file of the index was read");
    close(node, &scratch).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_state_file_is_only_taken_for_the_target_that_has_its_segments() {
    let (node, mut args, scratch) = target("v3", "state").await;
    args.indices = Some(vec!["best".to_owned()]);
    run_snapshot_import(&args).await.expect("import");

    let (other, mut there, other_scratch) = target("v3", "state-other").await;
    there.indices = args.indices.clone();
    there.state = args.state.clone();
    let err = run_snapshot_import(&there)
        .await
        .expect_err("the state of another target");
    assert!(err.to_string().contains("another import"), "{err}");

    let client = MigrateHttpClient::new(HttpClientConfig::new(&args.target)).expect("client");
    client.delete_json("/best", None).await.expect("delete");
    let report = run_snapshot_import(&args).await.expect("report");
    assert!(
        report.errors.iter().any(|e| e.contains("does not have it")),
        "{:?}",
        report.errors
    );
    assert!(!client.head_exists("/best").await.expect("head"));
    close(other, &other_scratch).await;
    close(node, &scratch).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn pipelines_and_blocks_come_after_the_documents_which_arrive_as_stored() {
    for version in VERSIONS {
        // The target has the pipelines of the source: running one would change the documents.
        let (node, mut args, scratch) = target(version, "piped").await;
        args.indices = Some(vec!["piped".to_owned()]);
        let client = MigrateHttpClient::new(HttpClientConfig::new(&args.target)).expect("client");
        for (id, processor) in [
            (
                "stamp",
                json!({"set": {"field": "stamped", "value": "twice"}}),
            ),
            ("tally", json!({"append": {"field": "tally", "value": "y"}})),
        ] {
            let (status, reply) = client
                .put_json(
                    &format!("/_ingest/pipeline/{id}"),
                    &json!({"processors": [processor]}),
                )
                .await
                .expect("pipeline");
            assert!(status.is_success(), "{reply}");
        }
        for run in ["first", "again"] {
            let report = run_snapshot_import(&args).await.expect(run);
            assert!(report.errors.is_empty(), "{run}: {:?}", report.errors);
            // The one thing to know: others wrote without the final pipeline meanwhile.
            assert!(
                report
                    .warnings
                    .iter()
                    .all(|w| run == "first" && w.contains("went without")),
                "{run}: {:?}",
                report.warnings
            );
        }
        client
            .post_json("/piped/_refresh", &json!({}))
            .await
            .expect("refresh");
        assert_eq!(
            documents(&client, "piped").await,
            expected(version, "piped")
        );
        let (_, settings) = client
            .get_json("/piped/_settings?flat_settings=true")
            .await
            .expect("settings");
        let settings = &settings["piped"]["settings"];
        assert_eq!(settings["index.default_pipeline"], "stamp", "{settings}");
        assert_eq!(settings["index.final_pipeline"], "tally", "{settings}");
        assert_eq!(settings["index.blocks.write"], "true", "{settings}");
        assert!(client.head_exists("/piped-alias").await.expect("alias"));

        // Without the state file everything would be written again, through the final pipeline.
        args.state = None;
        let report = run_snapshot_import(&args).await.expect("report");
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("final pipeline [tally]")),
            "{:?}",
            report.errors
        );
        close(node, &scratch).await;

        let (bare, mut args, scratch) = target(version, "piped-bare").await;
        args.indices = Some(vec!["piped".to_owned()]);
        let report = run_snapshot_import(&args).await.expect("import");
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        for pipeline in ["[stamp]", "[tally]"] {
            assert!(
                report.warnings.iter().any(|w| w.contains(pipeline)),
                "{pipeline}: {:?}",
                report.warnings
            );
        }
        close(bare, &scratch).await;
    }
}
