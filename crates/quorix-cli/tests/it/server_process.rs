//! Starts the server binary on a port of its own choice.

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};

/// Starts the binary and returns it with the port it listens on, as its log names it.
pub fn start(config_path: &Path) -> (Child, u16) {
    start_with_env(config_path, &[])
}

/// Like [`start`], with more variables in the environment of the server.
pub fn start_with_env(config_path: &Path, env: &[(&str, &str)]) -> (Child, u16) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_quorix"))
        .envs(env.iter().copied())
        .args([
            "--config",
            config_path.to_str().expect("utf-8 config path"),
            "-E",
            "http.port=0",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn quorix binary");
    let mut log = BufReader::new(child.stderr.take().expect("stderr")).lines();
    let mut seen = String::new();
    let port = loop {
        let Some(Ok(line)) = log.next() else {
            panic!("the server ended before it listened:\n{seen}");
        };
        if line.contains("event=http_listening") {
            break line
                .split(' ')
                .find_map(|field| field.strip_prefix("addr="))
                .and_then(|addr| addr.rsplit(':').next())
                .and_then(|port| port.parse().ok())
                .unwrap_or_else(|| panic!("no address in: {line}"));
        }
        seen.push_str(&line);
        seen.push('\n');
    };
    // The process blocks when nobody reads its log.
    std::thread::spawn(move || log.for_each(drop));
    (child, port)
}
