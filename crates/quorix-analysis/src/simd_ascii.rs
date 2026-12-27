//! Isolated SIMD 64-byte/16-byte ASCII classification and fused lowercase kernels.
//!
//! Covers AArch64 NEON and x86_64 AVX2 (64-byte) / SSSE3+SSE4.1 (16-byte and 64-byte) behind a
//! single dispatcher and shared mask/emission logic. Only fixed-size vector loads/stores,
//! `str::from_utf8_unchecked`, and entering `#[target_feature]` functions require `unsafe`; all
//! register arithmetic, nibble lookups, and bitmask ops inside the kernels are safe intrinsics.

#![allow(unsafe_code)]

use crate::fast_ascii::{lowercase_general, scan_table_next, try_for_each_table};
use crate::pipeline::{TokenFilter, TokenizerCursor};
use crate::standard_tokenizer::StandardTokenizer;
use crate::token::{TokenKind, TokenRef};

// Zero-collision 2-table 16-byte nibble classifier over all 256 byte values:
//   bit 0 (0x01): hi=2 & lo in {7,C,E} -> '\'', ',', '.'
//   bit 1 (0x02): hi=3 & lo in {A,B}   -> ':', ';'
//   bit 2 (0x04): hi=5 & lo=F          -> '_'
//   bit 3 (0x08): hi=8..15             -> >= 0x80
//   bit 4 (0x10): hi=3 & lo in 0..9    -> '0'..'9'
//   bit 5 (0x20): hi in {4,6} & lo=1..F-> 'A'..'O', 'a'..'o'
//   bit 6 (0x40): hi in {5,7} & lo=0..A-> 'P'..'Z', 'p'..'z'
//   bit 7 (0x80): hi=2 & lo in {3,A}   -> '#', '*'
const HI_LUT: [u8; 16] = [
    0x00, 0x00, 0x81, 0x12, 0x20, 0x44, 0x20, 0x40, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
];
const LO_LUT: [u8; 16] = [
    0x58, 0x78, 0x78, 0xF8, 0x78, 0x78, 0x78, 0x79, 0x78, 0x78, 0xEA, 0x2A, 0x29, 0x28, 0x29, 0x2C,
];

/// 1-bit-per-byte classification masks for a 64-byte block.
#[derive(Clone, Copy)]
struct Masks64 {
    a: u64,
    l: u64,
    u: u64,
    m: u64,
    h: u64,
}

/// 1-bit-per-byte classification masks for a 16-byte chunk (low 16 bits used).
#[derive(Clone, Copy)]
struct Masks16 {
    a: u32,
    l: u32,
    u: u32,
    m: u32,
    h: u32,
}

#[inline(always)]
fn split_64(bytes: &[u8; 64]) -> [&[u8; 16]; 4] {
    let (q0, r) = bytes.split_first_chunk::<16>().expect("64 >= 16");
    let (q1, r) = r.split_first_chunk::<16>().expect("48 >= 16");
    let (q2, r) = r.split_first_chunk::<16>().expect("32 >= 16");
    let (q3, _) = r.split_first_chunk::<16>().expect("16 >= 16");
    [q0, q1, q2, q3]
}

#[inline(always)]
fn split_64_mut(bytes: &mut [u8; 64]) -> [&mut [u8; 16]; 4] {
    let (q0, r) = bytes.split_first_chunk_mut::<16>().expect("64 >= 16");
    let (q1, r) = r.split_first_chunk_mut::<16>().expect("48 >= 16");
    let (q2, r) = r.split_first_chunk_mut::<16>().expect("32 >= 16");
    let (q3, _) = r.split_first_chunk_mut::<16>().expect("16 >= 16");
    [q0, q1, q2, q3]
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn split_64_32(bytes: &[u8; 64]) -> [&[u8; 32]; 2] {
    let (lo, r) = bytes.split_first_chunk::<32>().expect("64 >= 32");
    let (hi, _) = r.split_first_chunk::<32>().expect("32 >= 32");
    [lo, hi]
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn split_64_mut_32(bytes: &mut [u8; 64]) -> [&mut [u8; 32]; 2] {
    let (lo, r) = bytes.split_first_chunk_mut::<32>().expect("64 >= 32");
    let (hi, _) = r.split_first_chunk_mut::<32>().expect("32 >= 32");
    [lo, hi]
}

#[inline(always)]
fn ascii_str(bytes: &[u8]) -> &str {
    // SAFETY: Callers pass slices originating exclusively from ASCII alphanumeric spans (`A-Z`,
    // `a-z`, `0-9`) optionally lowercased with `| 0x20`, so every byte is strictly `< 0x80`.
    unsafe { std::str::from_utf8_unchecked(bytes) }
}

// ---------------------------------------------------------------------------
// Shared mask/token emission helpers (architecture-independent)
// ---------------------------------------------------------------------------

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn emit_token_64<const TRACK_UTF16: bool, E, F>(
    input: &str,
    tmp64: &[u8; 64],
    block_start: usize,
    block_u16: u32,
    s: u32,
    e: u32,
    u: u64,
    l: u64,
    visit: &mut F,
) -> Result<(), E>
where
    F: FnMut(TokenRef<'_>) -> Result<(), E>,
{
    let mask = ((1u64 << (e - s)) - 1) << s;
    let text = if (u & mask) != 0 {
        ascii_str(&tmp64[s as usize..e as usize])
    } else {
        &input[block_start + s as usize..block_start + e as usize]
    };
    let (su16, eu16) = if TRACK_UTF16 {
        (block_u16.saturating_add(s), block_u16.saturating_add(e))
    } else {
        (0, 0)
    };
    visit(TokenRef {
        text,
        start_utf16: su16,
        end_utf16: eu16,
        pos_inc: 1,
        pos_len: 1,
        kind: if (l & mask) != 0 {
            TokenKind::Alphanum
        } else {
            TokenKind::Num
        },
    })
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn drain_block_64<const TRACK_UTF16: bool, E, F>(
    input: &str,
    tmp64: &[u8; 64],
    masks: Masks64,
    tokenizer: &StandardTokenizer,
    cursor: &mut TokenizerCursor,
    buf: &mut String,
    lc_filter: &dyn TokenFilter,
    pos: &mut usize,
    cur_utf16: &mut u32,
    dead_enl_end: &mut usize,
    visit: &mut F,
) -> Result<Option<u32>, E>
where
    F: FnMut(TokenRef<'_>) -> Result<(), E>,
{
    let prev_a = masks.a << 1;
    // Conservatively treat byte 64 as non-break so a trailing mid_punct is checked properly.
    let next_nb = ((masks.a | masks.m | masks.h) >> 1) | (1u64 << 63);
    let mut active_spec = masks.h | (masks.m & prev_a & next_nb);
    let mut starts = masks.a & !prev_a;
    let mut ends = (!masks.a) & prev_a;
    let block_start = *pos;
    let block_u16 = *cur_utf16;

    if active_spec == 0 {
        while ends != 0 {
            let s = starts.trailing_zeros();
            let e = ends.trailing_zeros();
            starts &= starts.wrapping_sub(1);
            ends &= ends.wrapping_sub(1);
            emit_token_64::<TRACK_UTF16, E, F>(
                input,
                tmp64,
                block_start,
                block_u16,
                s,
                e,
                masks.u,
                masks.l,
                visit,
            )?;
        }
        let adv = if starts != 0 {
            starts.trailing_zeros() as usize
        } else {
            64
        };
        if adv == 0 {
            let dfa_u16 = if TRACK_UTF16 { block_u16 } else { 0 };
            let Some(mut tok) =
                tokenizer.scan_dfa_at(input, cursor, block_start, dfa_u16, *dead_enl_end)
            else {
                return Ok(Some(cursor.state));
            };
            tok.text = lowercase_general(tok.text, buf, lc_filter);
            visit(tok)?;
            *pos = cursor.byte_pos;
            if TRACK_UTF16 {
                *cur_utf16 = cursor.utf16_pos;
            }
            *dead_enl_end = if cursor.state as usize > *pos {
                cursor.state as usize
            } else {
                0
            };
            return Ok(None);
        }
        *pos = block_start + adv;
        if TRACK_UTF16 {
            *cur_utf16 = block_u16.saturating_add(adv as u32);
        }
        if *dead_enl_end <= *pos {
            *dead_enl_end = 0;
        }
        return Ok(None);
    }

    let mut cursor_rel = 0usize;
    while active_spec != 0 {
        let stop_bit = active_spec.trailing_zeros();
        while ends != 0 {
            let s = starts.trailing_zeros();
            let e = ends.trailing_zeros();
            if e >= stop_bit {
                break;
            }
            starts &= starts.wrapping_sub(1);
            ends &= ends.wrapping_sub(1);
            emit_token_64::<TRACK_UTF16, E, F>(
                input,
                tmp64,
                block_start,
                block_u16,
                s,
                e,
                masks.u,
                masks.l,
                visit,
            )?;
            cursor_rel = e as usize;
        }
        let dfa_rel = if starts != 0 {
            starts.trailing_zeros().min(stop_bit) as usize
        } else {
            stop_bit as usize
        }
        .max(cursor_rel);
        let dfa_pos = block_start + dfa_rel;
        let dfa_u16 = if TRACK_UTF16 {
            block_u16.saturating_add(dfa_rel as u32)
        } else {
            0
        };
        if *dead_enl_end <= dfa_pos {
            *dead_enl_end = 0;
        }
        let Some(mut tok) = tokenizer.scan_dfa_at(input, cursor, dfa_pos, dfa_u16, *dead_enl_end)
        else {
            return Ok(Some(cursor.state));
        };
        tok.text = lowercase_general(tok.text, buf, lc_filter);
        visit(tok)?;
        let next_pos = cursor.byte_pos;
        *dead_enl_end = if cursor.state as usize > next_pos {
            cursor.state as usize
        } else {
            0
        };
        if next_pos >= block_start + 64
            || ((masks.a >> (next_pos - block_start)) & 1) != 0
            || (TRACK_UTF16
                && block_u16.saturating_add((next_pos - block_start) as u32) != cursor.utf16_pos)
        {
            *pos = next_pos;
            if TRACK_UTF16 {
                *cur_utf16 = cursor.utf16_pos;
            }
            return Ok(None);
        }
        let skip_bits = next_pos - block_start;
        let keep = u64::MAX << skip_bits;
        starts &= keep;
        ends &= if skip_bits >= 63 {
            0
        } else {
            u64::MAX << (skip_bits + 1)
        };
        active_spec &= keep;
        cursor_rel = skip_bits;
    }

    while ends != 0 {
        let s = starts.trailing_zeros();
        let e = ends.trailing_zeros();
        starts &= starts.wrapping_sub(1);
        ends &= ends.wrapping_sub(1);
        emit_token_64::<TRACK_UTF16, E, F>(
            input,
            tmp64,
            block_start,
            block_u16,
            s,
            e,
            masks.u,
            masks.l,
            visit,
        )?;
    }
    let adv = if starts != 0 {
        starts.trailing_zeros() as usize
    } else {
        64
    };
    *pos = block_start + adv;
    if TRACK_UTF16 {
        *cur_utf16 = block_u16.saturating_add(adv as u32);
    }
    if *dead_enl_end <= *pos {
        *dead_enl_end = 0;
    }
    Ok(None)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn drain_block_16<const TRACK_UTF16: bool, E, F>(
    input: &str,
    tmp16: &[u8; 16],
    masks: Masks16,
    tokenizer: &StandardTokenizer,
    cursor: &mut TokenizerCursor,
    buf: &mut String,
    lc_filter: &dyn TokenFilter,
    pos: &mut usize,
    cur_utf16: &mut u32,
    dead_enl_end: &mut usize,
    visit: &mut F,
) -> Result<Option<u32>, E>
where
    F: FnMut(TokenRef<'_>) -> Result<(), E>,
{
    let a = masks.a & 0xFFFF;
    let m = masks.m & 0xFFFF;
    let h = masks.h & 0xFFFF;
    let prev_a = (a << 1) & 0xFFFF;
    let next_nb = ((a | m | h) >> 1) | 0x8000;
    let active_spec = h | (m & prev_a & next_nb);
    let mut starts = a & !prev_a;
    let mut ends = (!a) & prev_a;
    let block_start = *pos;
    let block_u16 = *cur_utf16;

    let stop_bit = if active_spec != 0 {
        active_spec.trailing_zeros()
    } else if (a & 0x8000) != 0 {
        15
    } else {
        16
    };
    let mut cur_delta = 0usize;
    while ends != 0 {
        let s = starts.trailing_zeros();
        let e = ends.trailing_zeros();
        if e >= stop_bit {
            break;
        }
        starts &= starts.wrapping_sub(1);
        ends &= ends.wrapping_sub(1);
        let mask = ((1u32 << (e - s)) - 1) << s;
        let text = if (masks.u & mask) != 0 {
            ascii_str(&tmp16[s as usize..e as usize])
        } else {
            &input[block_start + s as usize..block_start + e as usize]
        };
        let (su16, eu16) = if TRACK_UTF16 {
            (block_u16.saturating_add(s), block_u16.saturating_add(e))
        } else {
            (0, 0)
        };
        visit(TokenRef {
            text,
            start_utf16: su16,
            end_utf16: eu16,
            pos_inc: 1,
            pos_len: 1,
            kind: if (masks.l & mask) != 0 {
                TokenKind::Alphanum
            } else {
                TokenKind::Num
            },
        })?;
        cur_delta = e as usize;
    }

    let next_start = if starts != 0 {
        starts.trailing_zeros().min(stop_bit) as usize
    } else {
        stop_bit as usize
    };
    if stop_bit == 16 {
        *pos = block_start + 16;
        if TRACK_UTF16 {
            *cur_utf16 = block_u16.saturating_add(16);
        }
        if *dead_enl_end <= *pos {
            *dead_enl_end = 0;
        }
        return Ok(None);
    }
    let cur = next_start.max(cur_delta);
    let abs_cur = block_start + cur;
    if TRACK_UTF16 {
        *cur_utf16 = block_u16.saturating_add(cur as u32);
    }
    if *dead_enl_end <= abs_cur {
        *dead_enl_end = 0;
    }
    if cur > 0 && (active_spec == 0 || cur < stop_bit as usize) {
        *pos = abs_cur;
        return Ok(None);
    }

    let dfa_u16 = if TRACK_UTF16 { *cur_utf16 } else { 0 };
    let Some(mut tok) = tokenizer.scan_dfa_at(input, cursor, abs_cur, dfa_u16, *dead_enl_end)
    else {
        return Ok(Some(cursor.state));
    };
    tok.text = lowercase_general(tok.text, buf, lc_filter);
    visit(tok)?;
    *pos = cursor.byte_pos;
    if TRACK_UTF16 {
        *cur_utf16 = cursor.utf16_pos;
    }
    *dead_enl_end = if cursor.state as usize > *pos {
        cursor.state as usize
    } else {
        0
    };
    Ok(None)
}

/// Cached 64-byte classified block allowing `AnalyzerPipeline::next_token` to reuse one SIMD
/// pass across consecutive tokens.
#[derive(Debug, Clone)]
pub(crate) struct FastBlockState {
    pub(crate) active: bool,
    block_start: usize,
    block_u16: u32,
    cursor_rel: usize,
    dead_enl_end: usize,
    a: u64,
    l: u64,
    u: u64,
    starts: u64,
    ends: u64,
    active_spec: u64,
    tmp64: [u8; 64],
}

impl FastBlockState {
    pub(crate) const fn new() -> Self {
        Self {
            active: false,
            block_start: 0,
            block_u16: 0,
            cursor_rel: 0,
            dead_enl_end: 0,
            a: 0,
            l: 0,
            u: 0,
            starts: 0,
            ends: 0,
            active_spec: 0,
            tmp64: [0u8; 64],
        }
    }

    #[inline(always)]
    fn load_masks(&mut self, pos: usize, cur_utf16: u32, dead_enl_end: usize, masks: Masks64) {
        let prev_a = masks.a << 1;
        let next_nb = ((masks.a | masks.m | masks.h) >> 1) | (1u64 << 63);
        self.active = true;
        self.block_start = pos;
        self.block_u16 = cur_utf16;
        self.cursor_rel = 0;
        self.dead_enl_end = if dead_enl_end > pos { dead_enl_end } else { 0 };
        self.a = masks.a;
        self.l = masks.l;
        self.u = masks.u;
        self.starts = masks.a & !prev_a;
        self.ends = (!masks.a) & prev_a;
        self.active_spec = masks.h | (masks.m & prev_a & next_nb);
    }
}

/// Shared `next_token` driver over `FastBlockState`.
#[inline(always)]
pub(crate) fn next_standard_lowercase_simd<'a, 'b, const TRACK_UTF16: bool>(
    input: &'a str,
    cursor: &mut TokenizerCursor,
    buf: &'b mut String,
    fb: &'b mut FastBlockState,
    max_token_length: usize,
    lc_filter: &dyn TokenFilter,
) -> Option<TokenRef<'b>>
where
    'a: 'b,
{
    if fb.active && fb.active_spec == 0 && fb.ends != 0 {
        let s = fb.starts.trailing_zeros();
        let e = fb.ends.trailing_zeros();
        fb.starts &= fb.starts.wrapping_sub(1);
        fb.ends &= fb.ends.wrapping_sub(1);
        let mask = ((1u64 << (e - s)) - 1) << s;
        let text = if (fb.u & mask) != 0 {
            ascii_str(&fb.tmp64[s as usize..e as usize])
        } else {
            &input[fb.block_start + s as usize..fb.block_start + e as usize]
        };
        let (su16, eu16) = if TRACK_UTF16 {
            (
                fb.block_u16.saturating_add(s),
                fb.block_u16.saturating_add(e),
            )
        } else {
            (0, 0)
        };
        return Some(TokenRef {
            text,
            start_utf16: su16,
            end_utf16: eu16,
            pos_inc: 1,
            pos_len: 1,
            kind: if (fb.l & mask) != 0 {
                TokenKind::Alphanum
            } else {
                TokenKind::Num
            },
        });
    }
    if !fb.active && input.len() < 64 {
        return scan_table_next::<TRACK_UTF16>(input, cursor, buf, max_token_length, lc_filter);
    }
    next_standard_lowercase_slow::<TRACK_UTF16>(input, cursor, buf, fb, max_token_length, lc_filter)
}

#[inline(never)]
fn next_standard_lowercase_slow<'a, 'b, const TRACK_UTF16: bool>(
    input: &'a str,
    cursor: &mut TokenizerCursor,
    buf: &'b mut String,
    fb: &'b mut FastBlockState,
    max_token_length: usize,
    lc_filter: &dyn TokenFilter,
) -> Option<TokenRef<'b>>
where
    'a: 'b,
{
    if max_token_length < 64 {
        return scan_table_next::<TRACK_UTF16>(input, cursor, buf, max_token_length, lc_filter);
    }
    let bytes = input.as_bytes();
    let len = bytes.len();
    let tokenizer = StandardTokenizer::with_max_token_length(max_token_length);

    loop {
        if fb.active {
            let block_start = fb.block_start;
            let block_u16 = fb.block_u16;
            if fb.active_spec == 0 {
                if fb.ends != 0 {
                    let s = fb.starts.trailing_zeros();
                    let e = fb.ends.trailing_zeros();
                    fb.starts &= fb.starts.wrapping_sub(1);
                    fb.ends &= fb.ends.wrapping_sub(1);
                    let mask = ((1u64 << (e - s)) - 1) << s;
                    let text = if (fb.u & mask) != 0 {
                        ascii_str(&fb.tmp64[s as usize..e as usize])
                    } else {
                        &input[block_start + s as usize..block_start + e as usize]
                    };
                    let (su16, eu16) = if TRACK_UTF16 {
                        (block_u16.saturating_add(s), block_u16.saturating_add(e))
                    } else {
                        (0, 0)
                    };
                    return Some(TokenRef {
                        text,
                        start_utf16: su16,
                        end_utf16: eu16,
                        pos_inc: 1,
                        pos_len: 1,
                        kind: if (fb.l & mask) != 0 {
                            TokenKind::Alphanum
                        } else {
                            TokenKind::Num
                        },
                    });
                }
                let adv = if fb.starts != 0 {
                    fb.starts.trailing_zeros() as usize
                } else {
                    64
                };
                fb.active = false;
                let dead = if fb.dead_enl_end > block_start + adv {
                    fb.dead_enl_end
                } else {
                    0
                };
                if adv == 0 {
                    let dfa_u16 = if TRACK_UTF16 { block_u16 } else { 0 };
                    let mut tok =
                        tokenizer.scan_dfa_at(input, cursor, block_start, dfa_u16, dead)?;
                    tok.text = lowercase_general(tok.text, buf, lc_filter);
                    return Some(tok);
                }
                cursor.byte_pos = block_start + adv;
                cursor.utf16_byte_pos = cursor.byte_pos;
                if TRACK_UTF16 {
                    cursor.utf16_pos = block_u16.saturating_add(adv as u32);
                }
                cursor.state = if cursor.byte_pos < len {
                    u32::try_from(dead).unwrap_or(0)
                } else {
                    0
                };
                continue;
            }

            let stop_bit = fb.active_spec.trailing_zeros();
            if fb.ends != 0 {
                let s = fb.starts.trailing_zeros();
                let e = fb.ends.trailing_zeros();
                if e < stop_bit {
                    fb.starts &= fb.starts.wrapping_sub(1);
                    fb.ends &= fb.ends.wrapping_sub(1);
                    fb.cursor_rel = e as usize;
                    let mask = ((1u64 << (e - s)) - 1) << s;
                    let text = if (fb.u & mask) != 0 {
                        ascii_str(&fb.tmp64[s as usize..e as usize])
                    } else {
                        &input[block_start + s as usize..block_start + e as usize]
                    };
                    let (su16, eu16) = if TRACK_UTF16 {
                        (block_u16.saturating_add(s), block_u16.saturating_add(e))
                    } else {
                        (0, 0)
                    };
                    return Some(TokenRef {
                        text,
                        start_utf16: su16,
                        end_utf16: eu16,
                        pos_inc: 1,
                        pos_len: 1,
                        kind: if (fb.l & mask) != 0 {
                            TokenKind::Alphanum
                        } else {
                            TokenKind::Num
                        },
                    });
                }
            }

            let dfa_rel = if fb.starts != 0 {
                fb.starts.trailing_zeros().min(stop_bit) as usize
            } else {
                stop_bit as usize
            }
            .max(fb.cursor_rel);
            let dfa_pos = block_start + dfa_rel;
            let dfa_u16 = if TRACK_UTF16 {
                block_u16.saturating_add(dfa_rel as u32)
            } else {
                0
            };
            let dead = if fb.dead_enl_end > dfa_pos {
                fb.dead_enl_end
            } else {
                0
            };
            let Some(mut tok) = tokenizer.scan_dfa_at(input, cursor, dfa_pos, dfa_u16, dead) else {
                fb.active = false;
                return None;
            };
            let next_pos = cursor.byte_pos;
            let next_dead = cursor.state as usize;
            fb.dead_enl_end = if next_dead > next_pos { next_dead } else { 0 };
            if next_pos >= block_start + 64
                || ((fb.a >> (next_pos - block_start)) & 1) != 0
                || (TRACK_UTF16
                    && block_u16.saturating_add((next_pos - block_start) as u32)
                        != cursor.utf16_pos)
            {
                fb.active = false;
            } else {
                let skip_bits = next_pos - block_start;
                let keep = u64::MAX << skip_bits;
                fb.starts &= keep;
                fb.ends &= if skip_bits >= 63 {
                    0
                } else {
                    u64::MAX << (skip_bits + 1)
                };
                fb.active_spec &= keep;
                fb.cursor_rel = skip_bits;
            }
            tok.text = lowercase_general(tok.text, buf, lc_filter);
            return Some(tok);
        }

        let pos = cursor.byte_pos;
        if pos >= len {
            return None;
        }
        if let Some(b64) = bytes[pos..].first_chunk::<64>() {
            let cur_utf16 = if TRACK_UTF16 {
                if cursor.utf16_byte_pos == pos {
                    cursor.utf16_pos
                } else {
                    cursor.advance_utf16(input, pos)
                }
            } else {
                0
            };
            let dead = if cursor.state as usize > pos {
                cursor.state as usize
            } else {
                0
            };
            if let Some(masks) = classify_64_dispatch(b64, &mut fb.tmp64) {
                fb.load_masks(pos, cur_utf16, dead, masks);
                continue;
            }
        }
        return scan_table_next::<TRACK_UTF16>(input, cursor, buf, max_token_length, lc_filter);
    }
}

/// Dispatches `try_for_each_standard_lowercase` to the best runtime-supported SIMD kernel.
#[inline(always)]
pub(crate) fn try_for_each_standard_lowercase_simd<const TRACK_UTF16: bool, E, F>(
    input: &str,
    buf: &mut String,
    max_token_length: usize,
    lc_filter: &dyn TokenFilter,
    visit: F,
) -> Result<u32, E>
where
    F: FnMut(TokenRef<'_>) -> Result<(), E>,
{
    if max_token_length < 64 {
        return try_for_each_table::<TRACK_UTF16, E, F>(
            input,
            buf,
            max_token_length,
            lc_filter,
            visit,
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        aarch64_impl::try_for_each::<TRACK_UTF16, E, F>(
            input,
            buf,
            max_token_length,
            lc_filter,
            visit,
        )
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_impl::try_for_each::<TRACK_UTF16, E, F>(input, buf, max_token_length, lc_filter, visit)
    }
}

#[inline(always)]
fn classify_64_dispatch(b64: &[u8; 64], tmp64: &mut [u8; 64]) -> Option<Masks64> {
    #[cfg(target_arch = "aarch64")]
    {
        aarch64_impl::classify_64(b64, tmp64)
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_impl::classify_64(b64, tmp64)
    }
}

/// Returns the active SIMD tier label selected at runtime (for tests and diagnostics).
#[cfg(test)]
pub(crate) fn active_simd_tier() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        if aarch64_impl::has_neon() {
            "neon"
        } else {
            "scalar"
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        match x86_impl::detect_tier() {
            x86_impl::TIER_AVX2 => "avx2",
            x86_impl::TIER_SSSE3 => "ssse3+sse4.1",
            _ => "scalar",
        }
    }
}

/// Shared 64B -> 16B -> tail loop expanded inside each `#[target_feature]` function so all calls
/// stay inside the caller's target feature set without repeating the loop logic or adding `unsafe`.
macro_rules! run_simd_blocks {
    ($input:expr, $buf:expr, $max_token_length:expr, $lc_filter:expr, $visit:expr, $c64:path, $c16:path) => {{
        let input = $input;
        let buf = $buf;
        let max_token_length = $max_token_length;
        let lc_filter = $lc_filter;
        let mut visit = $visit;
        let bytes = input.as_bytes();
        let mut pos = 0usize;
        let mut cur_utf16 = 0u32;
        let mut dead_enl_end = 0usize;
        let mut cursor = TokenizerCursor::new();
        let mut tmp64 = [0u8; 64];
        let mut tmp16 = [0u8; 16];
        let tokenizer = StandardTokenizer::with_max_token_length(max_token_length);

        while let Some(b64) = bytes[pos..].first_chunk::<64>() {
            let masks = $c64(b64, &mut tmp64);
            if let Some(trailing) = drain_block_64::<TRACK_UTF16, E, F>(
                input,
                &tmp64,
                masks,
                &tokenizer,
                &mut cursor,
                buf,
                lc_filter,
                &mut pos,
                &mut cur_utf16,
                &mut dead_enl_end,
                &mut visit,
            )? {
                return Ok(trailing);
            }
        }
        while let Some(b16) = bytes[pos..].first_chunk::<16>() {
            let masks = $c16(b16, &mut tmp16);
            if let Some(trailing) = drain_block_16::<TRACK_UTF16, E, F>(
                input,
                &tmp16,
                masks,
                &tokenizer,
                &mut cursor,
                buf,
                lc_filter,
                &mut pos,
                &mut cur_utf16,
                &mut dead_enl_end,
                &mut visit,
            )? {
                return Ok(trailing);
            }
        }
        if pos < bytes.len() {
            return try_for_each_table_from::<TRACK_UTF16, E, F>(
                input,
                pos,
                cur_utf16,
                dead_enl_end,
                buf,
                max_token_length,
                lc_filter,
                visit,
            );
        }
        Ok(0)
    }};
}

// ---------------------------------------------------------------------------
// AArch64 NEON backend
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod aarch64_impl {
    use std::arch::aarch64::{
        uint8x16_t, vandq_u8, vcltq_u8, vdupq_n_u8, vgetq_lane_u32, vgetq_lane_u64, vld1q_u8,
        vorrq_u8, vpaddq_u8, vqtbl1q_u8, vreinterpretq_u32_u8, vreinterpretq_u64_u8, vshrq_n_u8,
        vst1q_u8, vsubq_u8, vtstq_u8,
    };

    use super::{
        HI_LUT, LO_LUT, Masks16, Masks64, drain_block_16, drain_block_64, split_64, split_64_mut,
    };
    use crate::fast_ascii::{try_for_each_table, try_for_each_table_from};
    use crate::pipeline::{TokenFilter, TokenizerCursor};
    use crate::standard_tokenizer::StandardTokenizer;
    use crate::token::TokenRef;

    const BIT_W: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    #[inline(always)]
    pub(super) fn has_neon() -> bool {
        #[cfg(target_feature = "neon")]
        {
            true
        }
        #[cfg(not(target_feature = "neon"))]
        {
            std::arch::is_aarch64_feature_detected!("neon")
        }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn load_16(bytes: &[u8; 16]) -> uint8x16_t {
        // SAFETY: `bytes` is a valid, initialized 16-byte array reference.
        unsafe { vld1q_u8(bytes.as_ptr()) }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn store_16(dst: &mut [u8; 16], v: uint8x16_t) {
        // SAFETY: `dst` is a valid, exclusively borrowed 16-byte array reference.
        unsafe { vst1q_u8(dst.as_mut_ptr(), v) }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn movemask_64(
        b0: uint8x16_t,
        b1: uint8x16_t,
        b2: uint8x16_t,
        b3: uint8x16_t,
        w: uint8x16_t,
    ) -> u64 {
        let a01 = vpaddq_u8(vandq_u8(b0, w), vandq_u8(b1, w));
        let a23 = vpaddq_u8(vandq_u8(b2, w), vandq_u8(b3, w));
        let b0123 = vpaddq_u8(a01, a23);
        let c = vpaddq_u8(b0123, b0123);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(c))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn movemask_16(v: uint8x16_t, w: uint8x16_t) -> u32 {
        let p0 = vpaddq_u8(vandq_u8(v, w), vandq_u8(v, w));
        let p1 = vpaddq_u8(p0, p0);
        let p2 = vpaddq_u8(p1, p1);
        vgetq_lane_u32::<0>(vreinterpretq_u32_u8(p2)) & 0xFFFF
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn classify_and_lower_64_neon(b64: &[u8; 64], tmp64: &mut [u8; 64]) -> Masks64 {
        let hi_lut = load_16(&HI_LUT);
        let lo_lut = load_16(&LO_LUT);
        let bit_w = load_16(&BIT_W);
        let mask_0f = vdupq_n_u8(0x0F);
        let mask_70 = vdupq_n_u8(0x70);
        let mask_60 = vdupq_n_u8(0x60);
        let mask_03 = vdupq_n_u8(0x03);
        let mask_8c = vdupq_n_u8(0x8C);
        let big_a = vdupq_n_u8(b'A');
        let alpha_len = vdupq_n_u8(26);
        let bit_20 = vdupq_n_u8(0x20);

        let [q0, q1, q2, q3] = split_64(b64);
        let v0 = load_16(q0);
        let v1 = load_16(q1);
        let v2 = load_16(q2);
        let v3 = load_16(q3);

        let c0 = vandq_u8(
            vqtbl1q_u8(hi_lut, vshrq_n_u8::<4>(v0)),
            vqtbl1q_u8(lo_lut, vandq_u8(v0, mask_0f)),
        );
        let c1 = vandq_u8(
            vqtbl1q_u8(hi_lut, vshrq_n_u8::<4>(v1)),
            vqtbl1q_u8(lo_lut, vandq_u8(v1, mask_0f)),
        );
        let c2 = vandq_u8(
            vqtbl1q_u8(hi_lut, vshrq_n_u8::<4>(v2)),
            vqtbl1q_u8(lo_lut, vandq_u8(v2, mask_0f)),
        );
        let c3 = vandq_u8(
            vqtbl1q_u8(hi_lut, vshrq_n_u8::<4>(v3)),
            vqtbl1q_u8(lo_lut, vandq_u8(v3, mask_0f)),
        );

        let a = movemask_64(
            vtstq_u8(c0, mask_70),
            vtstq_u8(c1, mask_70),
            vtstq_u8(c2, mask_70),
            vtstq_u8(c3, mask_70),
            bit_w,
        );
        let m = movemask_64(
            vtstq_u8(c0, mask_03),
            vtstq_u8(c1, mask_03),
            vtstq_u8(c2, mask_03),
            vtstq_u8(c3, mask_03),
            bit_w,
        );
        let h = movemask_64(
            vtstq_u8(c0, mask_8c),
            vtstq_u8(c1, mask_8c),
            vtstq_u8(c2, mask_8c),
            vtstq_u8(c3, mask_8c),
            bit_w,
        );
        let u0 = vcltq_u8(vsubq_u8(v0, big_a), alpha_len);
        let u1 = vcltq_u8(vsubq_u8(v1, big_a), alpha_len);
        let u2 = vcltq_u8(vsubq_u8(v2, big_a), alpha_len);
        let u3 = vcltq_u8(vsubq_u8(v3, big_a), alpha_len);
        let u = movemask_64(u0, u1, u2, u3, bit_w);
        let l = movemask_64(
            vtstq_u8(c0, mask_60),
            vtstq_u8(c1, mask_60),
            vtstq_u8(c2, mask_60),
            vtstq_u8(c3, mask_60),
            bit_w,
        );

        if (u & a) != 0 {
            let [t0, t1, t2, t3] = split_64_mut(tmp64);
            store_16(t0, vorrq_u8(v0, vandq_u8(u0, bit_20)));
            store_16(t1, vorrq_u8(v1, vandq_u8(u1, bit_20)));
            store_16(t2, vorrq_u8(v2, vandq_u8(u2, bit_20)));
            store_16(t3, vorrq_u8(v3, vandq_u8(u3, bit_20)));
        }
        Masks64 { a, l, u, m, h }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn classify_and_lower_16_neon(b16: &[u8; 16], tmp16: &mut [u8; 16]) -> Masks16 {
        let hi_lut = load_16(&HI_LUT);
        let lo_lut = load_16(&LO_LUT);
        let bit_w = load_16(&BIT_W);
        let v = load_16(b16);
        let c = vandq_u8(
            vqtbl1q_u8(hi_lut, vshrq_n_u8::<4>(v)),
            vqtbl1q_u8(lo_lut, vandq_u8(v, vdupq_n_u8(0x0F))),
        );
        let a = movemask_16(vtstq_u8(c, vdupq_n_u8(0x70)), bit_w);
        let l = movemask_16(vtstq_u8(c, vdupq_n_u8(0x60)), bit_w);
        let m = movemask_16(vtstq_u8(c, vdupq_n_u8(0x03)), bit_w);
        let h = movemask_16(vtstq_u8(c, vdupq_n_u8(0x8C)), bit_w);
        let up = vcltq_u8(vsubq_u8(v, vdupq_n_u8(b'A')), vdupq_n_u8(26));
        let u = movemask_16(up, bit_w);
        if (u & a) != 0 {
            store_16(tmp16, vorrq_u8(v, vandq_u8(up, vdupq_n_u8(0x20))));
        }
        Masks16 { a, l, u, m, h }
    }

    #[inline(always)]
    pub(super) fn classify_64(b64: &[u8; 64], tmp64: &mut [u8; 64]) -> Option<Masks64> {
        if !has_neon() {
            return None;
        }
        // SAFETY: `has_neon()` verified NEON support.
        Some(unsafe { classify_and_lower_64_neon(b64, tmp64) })
    }

    #[inline(always)]
    pub(super) fn try_for_each<const TRACK_UTF16: bool, E, F>(
        input: &str,
        buf: &mut String,
        max_token_length: usize,
        lc_filter: &dyn TokenFilter,
        visit: F,
    ) -> Result<u32, E>
    where
        F: FnMut(TokenRef<'_>) -> Result<(), E>,
    {
        if !has_neon() {
            return try_for_each_table::<TRACK_UTF16, E, F>(
                input,
                buf,
                max_token_length,
                lc_filter,
                visit,
            );
        }
        // SAFETY: `has_neon()` verified NEON support.
        unsafe {
            try_for_each_neon::<TRACK_UTF16, E, F>(input, buf, max_token_length, lc_filter, visit)
        }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn try_for_each_neon<const TRACK_UTF16: bool, E, F>(
        input: &str,
        buf: &mut String,
        max_token_length: usize,
        lc_filter: &dyn TokenFilter,
        visit: F,
    ) -> Result<u32, E>
    where
        F: FnMut(TokenRef<'_>) -> Result<(), E>,
    {
        run_simd_blocks!(
            input,
            buf,
            max_token_length,
            lc_filter,
            visit,
            classify_and_lower_64_neon,
            classify_and_lower_16_neon
        )
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 (64-byte) and SSSE3+SSE4.1 (64-byte/16-byte) backend
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod x86_impl {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_add_epi8, _mm_and_si128, _mm_cmpeq_epi8, _mm_cmpgt_epi8,
        _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8, _mm_setzero_si128,
        _mm_shuffle_epi8, _mm_srli_epi16, _mm_storeu_si128, _mm256_add_epi8, _mm256_and_si256,
        _mm256_broadcastsi128_si256, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8, _mm256_loadu_si256,
        _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256,
    };
    use std::sync::atomic::{AtomicU8, Ordering};

    use super::{
        HI_LUT, LO_LUT, Masks16, Masks64, drain_block_16, drain_block_64, split_64, split_64_32,
        split_64_mut, split_64_mut_32,
    };
    use crate::fast_ascii::{try_for_each_table, try_for_each_table_from};
    use crate::pipeline::{TokenFilter, TokenizerCursor};
    use crate::standard_tokenizer::StandardTokenizer;
    use crate::token::TokenRef;

    const TIER_UNINIT: u8 = 0;
    pub(super) const TIER_SCALAR: u8 = 1;
    pub(super) const TIER_SSSE3: u8 = 2;
    pub(super) const TIER_AVX2: u8 = 3;

    static CACHED_TIER: AtomicU8 = AtomicU8::new(TIER_UNINIT);

    // Signed byte range mapping: `b + (-128 - 'A') < -128 + 26` holds iff `b` in `'A'..='Z'`.
    const UPPER_SHIFT: i8 = (-128i8).wrapping_sub(b'A' as i8);
    const UPPER_LIMIT: i8 = -128i8 + 26;

    #[inline(always)]
    pub(super) fn detect_tier() -> u8 {
        let cached = CACHED_TIER.load(Ordering::Relaxed);
        if cached != TIER_UNINIT {
            return cached;
        }
        detect_tier_slow()
    }

    #[cold]
    fn detect_tier_slow() -> u8 {
        let tier = if std::arch::is_x86_feature_detected!("avx2") {
            TIER_AVX2
        } else if std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            TIER_SSSE3
        } else {
            TIER_SCALAR
        };
        CACHED_TIER.store(tier, Ordering::Relaxed);
        tier
    }

    #[target_feature(enable = "ssse3")]
    #[inline]
    fn load_16(bytes: &[u8; 16]) -> __m128i {
        // SAFETY: `bytes` is a valid, initialized 16-byte array; `_mm_loadu_si128` allows any alignment.
        unsafe { _mm_loadu_si128(bytes.as_ptr().cast::<__m128i>()) }
    }

    #[target_feature(enable = "ssse3")]
    #[inline]
    fn store_16(dst: &mut [u8; 16], v: __m128i) {
        // SAFETY: `dst` is a valid, exclusively borrowed 16-byte array; `_mm_storeu_si128` allows any alignment.
        unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast::<__m128i>(), v) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn load_32(bytes: &[u8; 32]) -> __m256i {
        // SAFETY: `bytes` is a valid, initialized 32-byte array; `_mm256_loadu_si256` allows any alignment.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().cast::<__m256i>()) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn store_32(dst: &mut [u8; 32], v: __m256i) {
        // SAFETY: `dst` is a valid, exclusively borrowed 32-byte array; `_mm256_storeu_si256` allows any alignment.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), v) }
    }

    #[target_feature(enable = "ssse3,sse4.1")]
    #[inline]
    fn classify_and_lower_16_ssse3(b16: &[u8; 16], tmp16: &mut [u8; 16]) -> Masks16 {
        let hi_lut = load_16(&HI_LUT);
        let lo_lut = load_16(&LO_LUT);
        let zero = _mm_setzero_si128();
        let mask_0f = _mm_set1_epi8(0x0F);
        let v = load_16(b16);
        let lo = _mm_and_si128(v, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), mask_0f);
        let cls = _mm_and_si128(_mm_shuffle_epi8(hi_lut, hi), _mm_shuffle_epi8(lo_lut, lo));

        let a = _mm_movemask_epi8(_mm_cmpgt_epi8(
            _mm_and_si128(cls, _mm_set1_epi8(0x70)),
            zero,
        )) as u32;
        let l = _mm_movemask_epi8(_mm_cmpgt_epi8(
            _mm_and_si128(cls, _mm_set1_epi8(0x60)),
            zero,
        )) as u32;
        let m = _mm_movemask_epi8(_mm_cmpgt_epi8(
            _mm_and_si128(cls, _mm_set1_epi8(0x03)),
            zero,
        )) as u32;
        // Bit 7 (`0x80`) is negative as `i8`, so test equality against zero and invert.
        let h_zero = _mm_movemask_epi8(_mm_cmpeq_epi8(
            _mm_and_si128(cls, _mm_set1_epi8(0x8Cu8 as i8)),
            zero,
        )) as u32;
        let h = (!h_zero) & 0xFFFF;
        let up = _mm_cmpgt_epi8(
            _mm_set1_epi8(UPPER_LIMIT),
            _mm_add_epi8(v, _mm_set1_epi8(UPPER_SHIFT)),
        );
        let u = _mm_movemask_epi8(up) as u32;
        if (u & a) != 0 {
            store_16(
                tmp16,
                _mm_or_si128(v, _mm_and_si128(up, _mm_set1_epi8(0x20))),
            );
        }
        Masks16 { a, l, u, m, h }
    }

    #[target_feature(enable = "ssse3,sse4.1")]
    #[inline]
    fn classify_and_lower_64_ssse3(b64: &[u8; 64], tmp64: &mut [u8; 64]) -> Masks64 {
        let [q0, q1, q2, q3] = split_64(b64);
        let [t0, t1, t2, t3] = split_64_mut(tmp64);
        let m0 = classify_and_lower_16_ssse3(q0, t0);
        let m1 = classify_and_lower_16_ssse3(q1, t1);
        let m2 = classify_and_lower_16_ssse3(q2, t2);
        let m3 = classify_and_lower_16_ssse3(q3, t3);
        let combine = |a: u32, b: u32, c: u32, d: u32| {
            u64::from(a) | (u64::from(b) << 16) | (u64::from(c) << 32) | (u64::from(d) << 48)
        };
        // A token crossing a 16B boundary into an all-lowercase quarter also needs that quarter
        // present in `tmp64` whenever `(u & a) != 0`.
        let u = combine(m0.u, m1.u, m2.u, m3.u);
        let a = combine(m0.a, m1.a, m2.a, m3.a);
        if (u & a) != 0 {
            if (m0.u & m0.a) == 0 {
                t0.copy_from_slice(q0);
            }
            if (m1.u & m1.a) == 0 {
                t1.copy_from_slice(q1);
            }
            if (m2.u & m2.a) == 0 {
                t2.copy_from_slice(q2);
            }
            if (m3.u & m3.a) == 0 {
                t3.copy_from_slice(q3);
            }
        }
        Masks64 {
            a,
            l: combine(m0.l, m1.l, m2.l, m3.l),
            u,
            m: combine(m0.m, m1.m, m2.m, m3.m),
            h: combine(m0.h, m1.h, m2.h, m3.h),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn classify_and_lower_32_avx2(
        b32: &[u8; 32],
        hi_lut: __m256i,
        lo_lut: __m256i,
    ) -> (__m256i, u32, u32, u32, u32, u32) {
        let zero = _mm256_setzero_si256();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let v = load_32(b32);
        let lo = _mm256_and_si256(v, mask_0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask_0f);
        let cls = _mm256_and_si256(
            _mm256_shuffle_epi8(hi_lut, hi),
            _mm256_shuffle_epi8(lo_lut, lo),
        );
        let a = _mm256_movemask_epi8(_mm256_cmpgt_epi8(
            _mm256_and_si256(cls, _mm256_set1_epi8(0x70)),
            zero,
        )) as u32;
        let l = _mm256_movemask_epi8(_mm256_cmpgt_epi8(
            _mm256_and_si256(cls, _mm256_set1_epi8(0x60)),
            zero,
        )) as u32;
        let m = _mm256_movemask_epi8(_mm256_cmpgt_epi8(
            _mm256_and_si256(cls, _mm256_set1_epi8(0x03)),
            zero,
        )) as u32;
        let h_zero = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_and_si256(cls, _mm256_set1_epi8(0x8Cu8 as i8)),
            zero,
        )) as u32;
        let h = !h_zero;
        let up = _mm256_cmpgt_epi8(
            _mm256_set1_epi8(UPPER_LIMIT),
            _mm256_add_epi8(v, _mm256_set1_epi8(UPPER_SHIFT)),
        );
        let u = _mm256_movemask_epi8(up) as u32;
        let lower = _mm256_or_si256(v, _mm256_and_si256(up, _mm256_set1_epi8(0x20)));
        (lower, a, l, u, m, h)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn classify_and_lower_64_avx2(b64: &[u8; 64], tmp64: &mut [u8; 64]) -> Masks64 {
        let hi_lut = _mm256_broadcastsi128_si256(load_16(&HI_LUT));
        let lo_lut = _mm256_broadcastsi128_si256(load_16(&LO_LUT));
        let [lo32, hi32] = split_64_32(b64);
        let (low0, a0, l0, u0, m0, h0) = classify_and_lower_32_avx2(lo32, hi_lut, lo_lut);
        let (low1, a1, l1, u1, m1, h1) = classify_and_lower_32_avx2(hi32, hi_lut, lo_lut);
        let a = u64::from(a0) | (u64::from(a1) << 32);
        let u = u64::from(u0) | (u64::from(u1) << 32);
        if (u & a) != 0 {
            let [t0, t1] = split_64_mut_32(tmp64);
            store_32(t0, low0);
            store_32(t1, low1);
        }
        Masks64 {
            a,
            l: u64::from(l0) | (u64::from(l1) << 32),
            u,
            m: u64::from(m0) | (u64::from(m1) << 32),
            h: u64::from(h0) | (u64::from(h1) << 32),
        }
    }

    #[inline(always)]
    pub(super) fn classify_64(b64: &[u8; 64], tmp64: &mut [u8; 64]) -> Option<Masks64> {
        match detect_tier() {
            TIER_AVX2 => {
                // SAFETY: `detect_tier()` verified `avx2`.
                Some(unsafe { classify_and_lower_64_avx2(b64, tmp64) })
            }
            TIER_SSSE3 => {
                // SAFETY: `detect_tier()` verified `ssse3` and `sse4.1`.
                Some(unsafe { classify_and_lower_64_ssse3(b64, tmp64) })
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub(super) fn try_for_each<const TRACK_UTF16: bool, E, F>(
        input: &str,
        buf: &mut String,
        max_token_length: usize,
        lc_filter: &dyn TokenFilter,
        visit: F,
    ) -> Result<u32, E>
    where
        F: FnMut(TokenRef<'_>) -> Result<(), E>,
    {
        match detect_tier() {
            TIER_AVX2 => {
                // SAFETY: `detect_tier()` verified `avx2`.
                unsafe {
                    try_for_each_avx2::<TRACK_UTF16, E, F>(
                        input,
                        buf,
                        max_token_length,
                        lc_filter,
                        visit,
                    )
                }
            }
            TIER_SSSE3 => {
                // SAFETY: `detect_tier()` verified `ssse3` and `sse4.1`.
                unsafe {
                    try_for_each_ssse3::<TRACK_UTF16, E, F>(
                        input,
                        buf,
                        max_token_length,
                        lc_filter,
                        visit,
                    )
                }
            }
            _ => try_for_each_table::<TRACK_UTF16, E, F>(
                input,
                buf,
                max_token_length,
                lc_filter,
                visit,
            ),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn try_for_each_avx2<const TRACK_UTF16: bool, E, F>(
        input: &str,
        buf: &mut String,
        max_token_length: usize,
        lc_filter: &dyn TokenFilter,
        visit: F,
    ) -> Result<u32, E>
    where
        F: FnMut(TokenRef<'_>) -> Result<(), E>,
    {
        run_simd_blocks!(
            input,
            buf,
            max_token_length,
            lc_filter,
            visit,
            classify_and_lower_64_avx2,
            classify_and_lower_16_ssse3
        )
    }

    #[target_feature(enable = "ssse3,sse4.1")]
    #[inline]
    unsafe fn try_for_each_ssse3<const TRACK_UTF16: bool, E, F>(
        input: &str,
        buf: &mut String,
        max_token_length: usize,
        lc_filter: &dyn TokenFilter,
        visit: F,
    ) -> Result<u32, E>
    where
        F: FnMut(TokenRef<'_>) -> Result<(), E>,
    {
        run_simd_blocks!(
            input,
            buf,
            max_token_length,
            lc_filter,
            visit,
            classify_and_lower_64_ssse3,
            classify_and_lower_16_ssse3
        )
    }

    #[cfg(test)]
    pub(super) fn parity_check_available_tiers(
        input: &str,
        max_token_length: usize,
        expected: &[crate::token::OwnedToken],
    ) {
        let lc = crate::filters::IcuLowercaseFilter::root();
        let mut buf = String::new();
        if std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            let mut got = Vec::new();
            // SAFETY: runtime detection verified `ssse3` and `sse4.1`.
            unsafe {
                try_for_each_ssse3::<true, (), _>(input, &mut buf, max_token_length, &lc, |t| {
                    got.push(t.to_owned_token());
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(
                got.as_slice(),
                expected,
                "ssse3+sse4.1 mismatch on {input:?}"
            );
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut got = Vec::new();
            // SAFETY: runtime detection verified `avx2`.
            unsafe {
                try_for_each_avx2::<true, (), _>(input, &mut buf, max_token_length, &lc, |t| {
                    got.push(t.to_owned_token());
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(got.as_slice(), expected, "avx2 mismatch on {input:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::active_simd_tier;

    #[test]
    fn reports_active_simd_tier_and_checks_all_supported_x86_tiers() {
        let tier = active_simd_tier();
        eprintln!("active_simd_tier={tier}");
        #[cfg(target_arch = "x86_64")]
        {
            use crate::filters::IcuLowercaseFilter;
            use crate::pipeline::{TokenBuffer, TokenEmitter, TokenFilter};
            use crate::standard_tokenizer::StandardTokenizer;
            use crate::token::TokenStream;

            eprintln!(
                "x86_features: avx2={} ssse3={} sse4.1={}",
                std::arch::is_x86_feature_detected!("avx2"),
                std::arch::is_x86_feature_detected!("ssse3"),
                std::arch::is_x86_feature_detected!("sse4.1"),
            );
            let lc = IcuLowercaseFilter::root();
            let tok = StandardTokenizer::with_max_token_length(255);
            let mut buf = TokenBuffer::new();
            let cases = [
                "",
                "The quick brown FOX jumps over 13 lazy dogs! GET /api/v1/items/42.json HTTP/1.1",
                "ABCDEFGHIJKLMNOPQRSTUVWX YZ0123456789 abcdefghijklmnop qrstuvwxyz_123.456'789,012",
                "İstanbul'da hava çok güzel, ŞĞÖÜÇ ılgaz 🚀 a\u{0300}b AB.CD ef.GH #tag *star",
                "aaaaaaaaaaaaaaa,b aaaaaaaaaaaaaaa.b AAAAAAAAAAAAAAA_B",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaA",
            ];
            let long_case = format!(
                "{} {} {} {}",
                "A".repeat(63),
                "b".repeat(64),
                "C".repeat(65),
                "d".repeat(260)
            );
            let boundary_a = format!("{} {} {}", "a".repeat(16), "B".repeat(16), "c".repeat(48));
            for input in cases
                .iter()
                .copied()
                .chain([long_case.as_str(), boundary_a.as_str()])
            {
                let mut ref_stream = tok.reference_stream(input);
                let mut expected = Vec::new();
                while let Some(t) = ref_stream.next_token() {
                    buf.clear();
                    let mut em = TokenEmitter::new(&mut buf);
                    lc.apply(t, &mut em);
                    while let Some(lt) = buf.pop_token() {
                        expected.push(lt.to_owned_token());
                    }
                }
                super::x86_impl::parity_check_available_tiers(input, 255, &expected);
            }
        }
    }
}
