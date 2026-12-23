//! The node processes: start, stop, freeze and watch for a death nobody asked for.

use std::fs;
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const DOWN: u8 = 0;
pub const RUNNING: u8 = 1;
pub const FROZEN: u8 = 2;

/// What the load threads may see of a node.
pub struct NodeView {
    pub name: String,
    pub http: SocketAddr,
    life: AtomicU8,
    /// Milliseconds since the start of the run at the last stop, start, freeze or thaw.
    last_event_ms: AtomicU64,
    clock: Instant,
}

impl NodeView {
    pub fn life(&self) -> u8 {
        self.life.load(Ordering::SeqCst)
    }

    pub fn now_ms(&self) -> u64 {
        u64::try_from(self.clock.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// `true` when the node was stopped, frozen or started at some time since `since_ms`, or
    /// is not running now: a request to it may hang or fail for a good reason.
    pub fn disturbed_since(&self, since_ms: u64) -> bool {
        self.life() != RUNNING || self.last_event_ms.load(Ordering::SeqCst) >= since_ms
    }

    fn set(&self, life: u8) {
        self.life.store(life, Ordering::SeqCst);
        self.last_event_ms.store(self.now_ms(), Ordering::SeqCst);
    }
}

struct Proc {
    view: Arc<NodeView>,
    control: u16,
    data: u16,
    dir: PathBuf,
    log: PathBuf,
    child: Option<Child>,
}

pub struct Cluster {
    procs: Vec<Proc>,
    binary: PathBuf,
    /// Failures found by the process watch.
    pub deaths: Vec<String>,
}

fn kill_cmd(signal: &str, pid: u32) {
    let _ = Command::new("kill")
        .arg(format!("-{signal}"))
        .arg(pid.to_string())
        .stderr(Stdio::null())
        .status();
}

impl Cluster {
    pub fn new(
        count: usize,
        base_port: u16,
        binary: &Path,
        data: &Path,
        logs: &Path,
        clock: Instant,
    ) -> Result<Self, String> {
        let mut procs = Vec::new();
        for i in 0..count {
            let first = base_port + u16::try_from(i * 3).map_err(|_| "too many nodes")?;
            for port in first..first + 3 {
                TcpListener::bind(("127.0.0.1", port))
                    .map_err(|e| format!("port {port} is not free: {e}"))?;
            }
            let name = format!("n{i}");
            procs.push(Proc {
                view: Arc::new(NodeView {
                    http: SocketAddr::from(([127, 0, 0, 1], first)),
                    name: name.clone(),
                    life: AtomicU8::new(DOWN),
                    last_event_ms: AtomicU64::new(0),
                    clock,
                }),
                data: first + 1,
                control: first + 2,
                dir: data.join(&name),
                log: logs.join(format!("{name}.log")),
                child: None,
            });
        }
        Ok(Self {
            procs,
            binary: binary.to_owned(),
            deaths: Vec::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.procs.len()
    }

    pub fn views(&self) -> Vec<Arc<NodeView>> {
        self.procs.iter().map(|p| Arc::clone(&p.view)).collect()
    }

    pub fn name(&self, i: usize) -> &str {
        &self.procs[i].view.name
    }

    pub fn life(&self, i: usize) -> u8 {
        self.procs[i].view.life()
    }

    pub fn addr(&self, i: usize) -> SocketAddr {
        self.procs[i].view.http
    }

    pub fn log_path(&self, i: usize) -> &Path {
        &self.procs[i].log
    }

    pub fn start(&mut self, i: usize) -> Result<(), String> {
        if self.procs[i].child.is_some() {
            return Ok(());
        }
        let seeds: Vec<String> = self
            .procs
            .iter()
            .map(|p| format!("127.0.0.1:{}", p.control))
            .collect();
        let names: Vec<&str> = self.procs.iter().map(|p| p.view.name.as_str()).collect();
        let p = &self.procs[i];
        fs::create_dir_all(&p.dir).map_err(|e| e.to_string())?;
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&p.log)
            .map_err(|e| e.to_string())?;
        let settings = [
            "cluster.name=chaos".to_owned(),
            format!("node.name={}", p.view.name),
            "network.host=127.0.0.1".to_owned(),
            format!("http.port={}", p.view.http.port()),
            format!("transport.port={}", p.data),
            format!("transport.control_port={}", p.control),
            format!("path.data={}", p.dir.display()),
            format!("discovery.seed_hosts={}", seeds.join(",")),
            format!("cluster.initial_cluster_manager_nodes={}", names.join(",")),
            "cluster.fault_detection.follower_check.interval=500ms".to_owned(),
            "cluster.fault_detection.follower_check.timeout=3s".to_owned(),
            "cluster.fault_detection.follower_check.retry_count=2".to_owned(),
            "index.unassigned.node_left.delayed_timeout=30s".to_owned(),
        ];
        let mut cmd = Command::new(&self.binary);
        for s in &settings {
            cmd.arg("-E").arg(s);
        }
        let child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::from(log.try_clone().map_err(|e| e.to_string())?))
            .stderr(Stdio::from(log))
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", self.binary.display()))?;
        self.procs[i].child = Some(child);
        self.procs[i].view.set(RUNNING);
        Ok(())
    }

    pub fn kill(&mut self, i: usize) {
        if let Some(mut child) = self.procs[i].child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.procs[i].view.set(DOWN);
    }

    /// SIGTERM; returns an error text when the node does not end within `limit`.
    pub fn term(&mut self, i: usize, limit: Duration) -> Result<(), String> {
        let Some(mut child) = self.procs[i].child.take() else {
            return Ok(());
        };
        if self.procs[i].view.life() == FROZEN {
            kill_cmd("CONT", child.id());
        }
        kill_cmd("TERM", child.id());
        self.procs[i].view.set(DOWN);
        let end = Instant::now() + limit;
        loop {
            if let Ok(Some(_)) = child.try_wait() {
                return Ok(());
            }
            if Instant::now() >= end {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "{} did not end within {}s after SIGTERM",
                    self.procs[i].view.name,
                    limit.as_secs()
                ));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn freeze(&mut self, i: usize) {
        if let Some(child) = &self.procs[i].child {
            kill_cmd("STOP", child.id());
            self.procs[i].view.set(FROZEN);
        }
    }

    pub fn thaw(&mut self, i: usize) {
        if let Some(child) = &self.procs[i].child {
            kill_cmd("CONT", child.id());
            self.procs[i].view.set(RUNNING);
        }
    }

    /// Finds nodes that ended without being asked to, records them and marks them down.
    pub fn watch(&mut self) {
        for i in 0..self.procs.len() {
            let Some(child) = self.procs[i].child.as_mut() else {
                continue;
            };
            if let Ok(Some(status)) = child.try_wait() {
                self.deaths.push(format!(
                    "{} ended by itself with {status}",
                    self.procs[i].view.name
                ));
                self.procs[i].child = None;
                self.procs[i].view.set(DOWN);
            }
        }
    }

    /// Stops every process for good (end of the run).
    pub fn shutdown(&mut self) {
        for i in 0..self.procs.len() {
            if self.procs[i].view.life() == FROZEN {
                self.thaw(i);
            }
            self.kill(i);
        }
    }

    pub fn remove_data(&self) {
        for p in &self.procs {
            let _ = fs::remove_dir_all(&p.dir);
        }
    }
}
