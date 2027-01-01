//! The readers of `migrate snapshot-import` on bytes that nobody wrote: a repository is a foreign
//! file, and every length and offset in it has to be checked before it is used.
//!
//! The first byte picks the reader, the rest is the file.

#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use quorix_cli::migrate::opensearch::lucene::{deletes, fields, input::Input, segments};
use quorix_cli::migrate::opensearch::{codec, document};

fn input(bytes: &[u8]) -> Input<&[u8]> {
    Input::new("fuzz", bytes, bytes.len() as u64)
}

fuzz_target!(|data: &[u8]| {
    let Some((&pick, bytes)) = data.split_first() else {
        return;
    };
    match pick % 11 {
        0 => {
            for name in ["snapshot", "metadata", "index-metadata"] {
                let _ = codec::decode_metadata("fuzz", name, bytes);
            }
        }
        1 => {
            let _ = segments::commit(&mut input(bytes));
        }
        2 => {
            let _ = segments::info(&mut input(bytes), None);
        }
        3 => {
            let _ = segments::compound(&mut input(bytes));
        }
        4 => {
            let _ = fields::infos(&mut input(bytes));
        }
        5 => {
            let _ = fields::chunk_size(&mut input(bytes));
        }
        6 => {
            let wanted = fields::Wanted {
                id: Some(0),
                source: Some(1),
                routing: Some(2),
            };
            if let Ok(mut documents) = fields::Documents::new(input(bytes), 1 << 16, 10_000) {
                while let Ok(Some(found)) = documents.next(wanted) {
                    let _ = document::create("fuzz", found, &mut Vec::new());
                }
            }
        }
        7 => {
            let _ = deletes::hard(&mut input(bytes), 100_000);
        }
        8 => {
            let field = fields::Field {
                name: "__soft_deletes".to_owned(),
                number: 0,
                soft_deletes: true,
                skip_index: bytes.len() % 2 == 0,
                doc_values_suffix: None,
            };
            let (meta, values) = bytes.split_at(bytes.len() / 2);
            let _ = deletes::soft(
                &mut input(meta),
                &mut Cursor::new(values),
                values.len() as u64,
                &[field],
                0,
                100_000,
                i32::from(pick / 11 % 4),
            );
        }
        9 => {
            let mut meta = input(bytes);
            let _ = deletes::doc_values_version(&mut meta);
        }
        _ => {
            let _ = document::id(bytes);
        }
    }
});
