//! Identity of a node on disk: its id and the exclusive lock on its data directories.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use quorix_common::{IndexUuid, NodeId, OsRng, QuorixError, QuorixResult};

const NODE_ID_FILE: &str = "node_id";
const LOCK_FILE: &str = "node.lock";
const MAX_NODE_ID_LEN: usize = 128;

fn io_error(what: &str, path: &Path, err: &std::io::Error) -> QuorixError {
    QuorixError::Io {
        reason: format!("{what} {}: {err}", path.display()),
        caused_by: None,
    }
}

/// Writes `bytes` to `path` so that a crash leaves either the old or the new content.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut tmp_name = path
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_default();
    tmp_name.push(".tmp");
    let tmp = dir.join(tmp_name);
    {
        let mut file = File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    // A directory can be synced on Unix only; elsewhere the rename is as durable as it gets.
    if let Ok(dir_file) = File::open(dir) {
        let _ = dir_file.sync_all();
    }
    Ok(())
}

fn valid_node_id(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= MAX_NODE_ID_LEN
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Reads the node id of this data directory, creating a random one on the first start.
///
/// A file that cannot be read back is an error: a new id would orphan the node's state.
pub fn load_or_create_node_id(state_dir: &Path) -> QuorixResult<NodeId> {
    let path = state_dir.join(NODE_ID_FILE);
    match fs::read_to_string(&path) {
        Ok(content) => {
            let id = content.trim();
            if !valid_node_id(id) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "the node id file {} is damaged; restore it from a backup, or delete it \
                         only when the node should join a cluster as a new node",
                        path.display()
                    ),
                });
            }
            NodeId::new(id)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let id = IndexUuid::generate(&mut OsRng::new()).to_hyphenated_string();
            write_atomic(&path, id.as_bytes())
                .map_err(|err| io_error("failed to write the node id", &path, &err))?;
            NodeId::new(id)
        }
        Err(err) => Err(io_error("failed to read the node id", &path, &err)),
    }
}

/// Exclusive locks on the data directories of a node, held until it is dropped.
#[derive(Debug)]
pub struct DataDirLock {
    _files: Vec<File>,
}

impl DataDirLock {
    /// Locks every data directory. Fails with a clear text when another process holds one.
    pub fn acquire(path_data: &[PathBuf]) -> QuorixResult<Self> {
        let mut files = Vec::with_capacity(path_data.len());
        for dir in path_data {
            let node_dir = dir.join("nodes").join("0");
            fs::create_dir_all(&node_dir)
                .map_err(|err| io_error("failed to create", &node_dir, &err))?;
            let path = node_dir.join(LOCK_FILE);
            let file = OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&path)
                .map_err(|err| io_error("failed to open the lock file", &path, &err))?;
            match file.try_lock() {
                Ok(()) => files.push(file),
                Err(fs::TryLockError::WouldBlock) => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "the data directory {} is in use by another quorix process",
                            dir.display()
                        ),
                    });
                }
                Err(fs::TryLockError::Error(err)) => {
                    return Err(io_error("failed to lock", &path, &err));
                }
            }
        }
        Ok(Self { _files: files })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "quorix-identity-{name}-{}-{}",
            std::process::id(),
            IndexUuid::generate(&mut OsRng::new()).to_hyphenated_string()
        ));
        fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn node_id_is_created_once_and_kept() {
        let dir = temp_dir("id");
        let first = load_or_create_node_id(&dir).expect("create");
        let second = load_or_create_node_id(&dir).expect("read");
        assert_eq!(first, second);
        fs::write(dir.join(NODE_ID_FILE), "bad id\n").expect("damage");
        assert!(load_or_create_node_id(&dir).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn second_lock_on_the_same_directory_is_refused() {
        let dir = temp_dir("lock");
        let first = DataDirLock::acquire(std::slice::from_ref(&dir)).expect("first lock");
        let err = DataDirLock::acquire(std::slice::from_ref(&dir)).expect_err("second lock");
        assert!(err.to_string().contains("in use by another quorix process"));
        drop(first);
        DataDirLock::acquire(std::slice::from_ref(&dir)).expect("lock after release");
        fs::remove_dir_all(&dir).ok();
    }
}
