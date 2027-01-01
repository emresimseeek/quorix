//! Brings the files of one shard from the repository to a directory of our own, a blob part at a
//! time, and checks each against its length and checksum before it is read.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use super::lucene::input::Input;
use super::lucene::{Files, segments};
use super::{Blobs, ShardFile};

/// How much of a blob is asked for at once.
const STEP: u64 = 8 * 1024 * 1024;

pub struct Fetched<'a, B> {
    blobs: &'a B,
    /// `indices/<id>/<shard>`.
    directory: String,
    files: BTreeMap<String, &'a ShardFile>,
    local: PathBuf,
}

impl<'a, B: Blobs> Fetched<'a, B> {
    /// `local` is an empty directory of this shard alone.
    pub fn new(blobs: &'a B, directory: String, files: &'a [ShardFile], local: PathBuf) -> Self {
        Self {
            blobs,
            directory,
            files: files.iter().map(|file| (file.name.clone(), file)).collect(),
            local,
        }
    }

    /// The name of the list of segments.
    pub fn commit(&self) -> Result<&str, String> {
        self.files
            .keys()
            .find(|name| name.starts_with("segments_"))
            .map(String::as_str)
            .ok_or_else(|| format!("{}: no list of segments", self.directory))
    }

    /// Removes the fetched files of a segment that is done with.
    pub fn forget(&self, segment: &str) -> Result<(), String> {
        let own = [format!("{segment}."), format!("{segment}_")];
        for name in self.files.keys() {
            if own.iter().any(|start| name.starts_with(start)) {
                match std::fs::remove_file(self.local.join(name)) {
                    Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
                        return Err(format!("{name}: {err}"));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    async fn fetch(&self, file: &ShardFile, to: &mut File) -> Result<(), String> {
        let named =
            |why: String| format!("{}/{} ({}): {why}", self.directory, file.blob, file.name);
        if let Some(inline) = &file.inline {
            let bytes = base64(inline).ok_or_else(|| named("content that is not base64".into()))?;
            to.write_all(&bytes).map_err(|e| named(e.to_string()))?;
        } else {
            let parts = file.length.div_ceil(file.part_size);
            if parts > 100_000 {
                return Err(named("too many parts".into()));
            }
            for part in 0..parts.max(1) {
                let blob = if parts > 1 {
                    format!("{}/{}.part{part}", self.directory, file.blob)
                } else {
                    format!("{}/{}", self.directory, file.blob)
                };
                let length = file.part_size.min(file.length - part * file.part_size);
                let mut at = 0;
                while at < length {
                    let end = length.min(at + STEP);
                    let bytes = self.blobs.read_range(&blob, at..end).await?;
                    if bytes.len() as u64 != end - at {
                        return Err(named("the blob is cut short".into()));
                    }
                    to.write_all(&bytes).map_err(|e| named(e.to_string()))?;
                    at = end;
                }
            }
        }
        verify(to, file).map_err(named)
    }
}

/// Why the documents of a shard cannot be read, as far as the `.si` files that the list itself
/// holds tell it.
pub fn refusal(files: &[ShardFile]) -> Result<Option<String>, String> {
    for file in files {
        let Some(bytes) = file
            .inline
            .as_deref()
            .filter(|_| file.name.ends_with(".si"))
        else {
            continue;
        };
        let bytes = base64(bytes).ok_or_else(|| format!("{}: not base64", file.name))?;
        let mut input = Input::new(file.name.clone(), bytes.as_slice(), bytes.len() as u64);
        let info = segments::info(&mut input, None)?;
        if let Some(mode) = info.attributes.iter().find(|(key, value)| {
            key.contains("CustomStoredFieldsFormat")
                && !matches!(value.as_str(), "ZSTD" | "ZSTD_NO_DICT")
        }) {
            return Ok(Some(format!(
                "its stored fields are compressed with [{}] (a hardware codec of `index.codec`), which is not read",
                mode.1
            )));
        }
    }
    Ok(None)
}

/// The length the list gives, and the CRC32 in the footer of the file: over its bytes, and as
/// the list has it.
fn verify(file: &mut File, listed: &ShardFile) -> Result<(), String> {
    let io = |err: std::io::Error| err.to_string();
    let length = file.seek(SeekFrom::End(0)).map_err(io)?;
    if length != listed.length || length < 16 {
        return Err(format!(
            "{length} bytes, and the list says {}",
            listed.length
        ));
    }
    file.seek(SeekFrom::Start(0)).map_err(io)?;
    let mut crc = flate2::Crc::new();
    let mut left = length - 8;
    let mut buffer = vec![0; 64 * 1024];
    while left > 0 {
        let step = left.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..step]).map_err(io)?;
        crc.update(&buffer[..step]);
        left -= step as u64;
    }
    let mut stored = [0; 8];
    file.read_exact(&mut stored).map_err(io)?;
    let stored = u64::from_be_bytes(stored);
    if stored != u64::from(crc.sum()) {
        return Err("damaged: the checksum does not match".to_owned());
    }
    if listed.checksum != base36(stored) {
        return Err("not the file the snapshot lists: another checksum".to_owned());
    }
    file.seek(SeekFrom::Start(0)).map_err(io)?;
    Ok(())
}

fn base36(mut number: u64) -> String {
    let mut digits = Vec::new();
    loop {
        digits.push(char::from_digit((number % 36) as u32, 36).unwrap_or('0'));
        number /= 36;
        if number == 0 {
            return digits.into_iter().rev().collect();
        }
    }
}

fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut bits, mut have) = (0_u32, 0);
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            _ => return None,
        };
        bits = (bits << 6) | u32::from(value);
        have += 6;
        if have >= 8 {
            have -= 8;
            out.push((bits >> have) as u8);
        }
    }
    Some(out)
}

impl<B: Blobs> Files for Fetched<'_, B> {
    async fn open(&self, name: &str) -> Result<File, String> {
        let file = self
            .files
            .get(name)
            .ok_or_else(|| format!("{}: the snapshot has no file [{name}]", self.directory))?;
        // The name is a plain one: the list was checked when it was read.
        let path = self.local.join(name);
        if let Ok(done) = File::open(&path) {
            return Ok(done);
        }
        let partial = self.local.join(format!("{name}.partial"));
        let mut to = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&partial)
            .map_err(|err| format!("{}: {err}", partial.display()))?;
        self.fetch(file, &mut to).await?;
        std::fs::rename(&partial, &path).map_err(|err| format!("{}: {err}", path.display()))?;
        File::open(&path).map_err(|err| format!("{}: {err}", path.display()))
    }
}
