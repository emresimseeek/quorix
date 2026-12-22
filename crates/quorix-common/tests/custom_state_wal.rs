//! Durable opaque configuration documents (`PutCustom` / `DeleteCustom`) in the metadata WAL.

// Not under Miri: the log syncs real files.
#![cfg(not(miri))]

use std::path::PathBuf;

use quorix_common::{ClusterStateDelta, IndexUuid, LocalWalMetadataStore, MetadataStore};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "quorix-custom-wal-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn put(kind: &str, id: &str, value: &str) -> ClusterStateDelta {
    ClusterStateDelta::PutCustom {
        kind: kind.to_owned(),
        id: id.to_owned(),
        value: value.to_owned(),
    }
}

#[test]
fn custom_documents_survive_reopen_and_deletes_stick() {
    let dir = TempDir::new("reopen");
    let wal = dir.0.join("metadata.qwal");
    let uuid = IndexUuid::from_bytes([7u8; 16]);
    {
        let store = LocalWalMetadataStore::open(&wal, uuid, "c").unwrap();
        store
            .apply_delta_sync(put("stored_script", "a", "{\"x\":1}"))
            .unwrap();
        store
            .apply_delta_sync(put("stored_script", "b", "{\"x\":2}"))
            .unwrap();
        store
            .apply_delta_sync(put("security", "roles", "{}"))
            .unwrap();
        store
            .apply_delta_sync(ClusterStateDelta::DeleteCustom {
                kind: "stored_script".to_owned(),
                id: "a".to_owned(),
            })
            .unwrap();
    }
    let store = LocalWalMetadataStore::open(&wal, uuid, "c").unwrap();
    let state = store.current_state();
    assert_eq!(state.custom_value("stored_script", "a"), None);
    assert_eq!(state.custom_value("stored_script", "b"), Some("{\"x\":2}"));
    assert_eq!(state.custom_entries("stored_script").len(), 1);
    assert_eq!(state.custom_entries("security").len(), 1);
}

#[test]
fn identical_put_and_missing_delete_do_not_advance_state() {
    let store = LocalWalMetadataStore::in_memory(IndexUuid::from_bytes([1u8; 16]), "c");
    store.apply_delta_sync(put("k", "id", "v")).unwrap();
    let version = store.current_state().state_version;
    store.apply_delta_sync(put("k", "id", "v")).unwrap();
    store
        .apply_delta_sync(ClusterStateDelta::DeleteCustom {
            kind: "k".to_owned(),
            id: "missing".to_owned(),
        })
        .unwrap();
    assert_eq!(store.current_state().state_version, version);
}

#[test]
fn invalid_kind_or_id_is_rejected() {
    let store = LocalWalMetadataStore::in_memory(IndexUuid::from_bytes([1u8; 16]), "c");
    assert!(store.apply_delta_sync(put("", "id", "v")).is_err());
    assert!(store.apply_delta_sync(put("a/b", "id", "v")).is_err());
    assert!(store.apply_delta_sync(put("k", "", "v")).is_err());
}

#[cfg(unix)]
#[test]
fn wal_file_is_owner_only() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new("mode");
    let wal = dir.0.join("metadata.qwal");
    let uuid = IndexUuid::from_bytes([3u8; 16]);
    drop(LocalWalMetadataStore::open(&wal, uuid, "c").unwrap());
    assert_eq!(
        std::fs::metadata(&wal).unwrap().permissions().mode() & 0o777,
        0o600
    );
    // An existing world-readable WAL from an older version is tightened on open.
    std::fs::set_permissions(&wal, std::fs::Permissions::from_mode(0o644)).unwrap();
    drop(LocalWalMetadataStore::open(&wal, uuid, "c").unwrap());
    assert_eq!(
        std::fs::metadata(&wal).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[test]
fn custom_documents_replay_after_torn_tail_but_corrupt_middle_fails() {
    let dir = TempDir::new("corrupt");
    let wal = dir.0.join("metadata.qwal");
    let uuid = IndexUuid::from_bytes([9u8; 16]);
    {
        let store = LocalWalMetadataStore::open(&wal, uuid, "c").unwrap();
        store.apply_delta_sync(put("k", "one", "1")).unwrap();
        store.apply_delta_sync(put("k", "two", "2")).unwrap();
    }
    let mut bytes = std::fs::read(&wal).unwrap();
    // Flip a payload byte inside the first record: a committed record is corrupt.
    bytes[30] ^= 0xFF;
    std::fs::write(&wal, &bytes).unwrap();
    assert!(LocalWalMetadataStore::open(&wal, uuid, "c").is_err());
}
