//! Per-block numeric/date/boolean codecs (`CONST`, `GCD_FOR_BP`, `TABLE_DICT`, `RAW_64B`),
//! exact `i128` quotient-bound math, and safe `pulp` SIMD evaluation kernels
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::cmp::Ordering;

use pulp::{Arch, Simd, WithSimd, bytemuck};
use quorix_common::SELECTION_MASK_WORDS;

use crate::doc_values::format::{
    BP128_CHUNKS_PER_BLOCK, ColumnKind, DOC_VALUES_ALIGN, DOC_VALUES_BLOCK_DOCS, DocValuesError,
    NumericBlockHeader, NumericEncoding, TABLE_DICT_MAX_LEN,
};
use crate::doc_values::presence::PresenceKind;
use crate::postings::{BLOCK_LEN, Bp128Codec, MAX_ENCODED_BYTES, encoded_bytes};

/// Computes the Euclidean greatest common divisor of two `u128` integers.
#[must_use]
#[inline]
pub const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Computes the Euclidean greatest common divisor of two `u64` integers.
#[must_use]
#[inline]
pub const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Builds the 64B header for an `ALL_MISSING` single-valued block (`0` extra bytes).
#[must_use]
pub const fn encode_all_missing_header(value_count: u32) -> NumericBlockHeader {
    NumericBlockHeader {
        encoding: NumericEncoding::Const.as_u8(),
        bit_width: 0,
        dict_len: 0,
        presence_kind: PresenceKind::AllMissing.as_u8(),
        value_count,
        min_val: 0,
        gcd: 0,
        payload_len: 0,
        reserved: 0,
        chunk_bit_widths: [0u8; BP128_CHUNKS_PER_BLOCK],
    }
}

/// Encodes a non-empty single-valued `i64` / `DateMillis` block (`<= 4096` dense values) using
/// the smallest encoding among `CONST`, `GCD_FOR_BP`, `TABLE_DICT`, and `RAW_64B`.
pub fn encode_i64_block(
    values: &[i64],
    presence_kind: PresenceKind,
    codec: &Bp128Codec,
) -> Result<(NumericBlockHeader, Vec<u8>), DocValuesError> {
    debug_assert!(!values.is_empty() && values.len() <= DOC_VALUES_BLOCK_DOCS);
    let first = values[0];
    let mut min_val = first;
    let mut all_equal = true;
    for &v in &values[1..] {
        if v != first {
            all_equal = false;
        }
        if v < min_val {
            min_val = v;
        }
    }
    if all_equal {
        return Ok((
            make_const_header(presence_kind, values.len() as u32, first),
            Vec::new(),
        ));
    }

    let raw_bytes_len = values.len() * 8;
    let mut best_encoding = NumericEncoding::Raw64B;
    let mut best_payload_len = raw_bytes_len;

    // Candidate 1: GCD_FOR_BP (only when max quotient fits in u32).
    let mut gcd = 0u128;
    let mut max_diff = 0u128;
    for &v in values {
        let diff = (i128::from(v) - i128::from(min_val)) as u128;
        gcd = gcd_u128(gcd, diff);
        if diff > max_diff {
            max_diff = diff;
        }
    }
    let gcd_candidate = if gcd > 0 && (max_diff / gcd) <= u128::from(u32::MAX) {
        let (widths, max_bw, payload) = encode_gcd_i64_payload(values, min_val, gcd, codec)?;
        if payload.len() < best_payload_len {
            best_encoding = NumericEncoding::GcdForBp;
            best_payload_len = payload.len();
        }
        Some((gcd as u64, widths, max_bw, payload))
    } else {
        None
    };

    // Candidate 2: TABLE_DICT (when <= 64 distinct values).
    let dict_candidate = try_build_dict_i64(values)
        .map(|(dict, dict_len)| {
            encode_table_dict_payload(&dict[..dict_len], values, i64::cmp, codec)
        })
        .transpose()?;
    if let Some((_, _, _, ref payload)) = dict_candidate
        && payload.len() < best_payload_len
    {
        best_encoding = NumericEncoding::TableDict;
    }

    match best_encoding {
        NumericEncoding::GcdForBp => {
            let (gcd_u64, chunk_bit_widths, bit_width, payload) =
                gcd_candidate.expect("gcd candidate selected");
            let header = NumericBlockHeader {
                encoding: NumericEncoding::GcdForBp.as_u8(),
                bit_width,
                dict_len: 0,
                presence_kind: presence_kind.as_u8(),
                value_count: values.len() as u32,
                min_val,
                gcd: gcd_u64,
                payload_len: payload.len() as u32,
                reserved: 0,
                chunk_bit_widths,
            };
            Ok((header, payload))
        }
        NumericEncoding::TableDict => {
            let (dict_len, chunk_bit_widths, bit_width, payload) =
                dict_candidate.expect("dict candidate selected");
            let header = NumericBlockHeader {
                encoding: NumericEncoding::TableDict.as_u8(),
                bit_width,
                dict_len,
                presence_kind: presence_kind.as_u8(),
                value_count: values.len() as u32,
                min_val: 0,
                gcd: 0,
                payload_len: payload.len() as u32,
                reserved: 0,
                chunk_bit_widths,
            };
            Ok((header, payload))
        }
        NumericEncoding::Raw64B => {
            let mut payload = Vec::with_capacity(raw_bytes_len);
            for &v in values {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            Ok((
                make_raw_header(presence_kind, values.len() as u32, payload.len() as u32),
                payload,
            ))
        }
        NumericEncoding::Const => unreachable!("all_equal returned early"),
    }
}

/// Encodes a non-empty single-valued `u64` block (`<= 4096` dense values) using the smallest
/// encoding among `CONST`, `GCD_FOR_BP`, `TABLE_DICT`, and `RAW_64B`.
pub fn encode_u64_block(
    values: &[u64],
    presence_kind: PresenceKind,
    codec: &Bp128Codec,
) -> Result<(NumericBlockHeader, Vec<u8>), DocValuesError> {
    debug_assert!(!values.is_empty() && values.len() <= DOC_VALUES_BLOCK_DOCS);
    let first = values[0];
    let mut min_val = first;
    let mut all_equal = true;
    for &v in &values[1..] {
        if v != first {
            all_equal = false;
        }
        if v < min_val {
            min_val = v;
        }
    }
    if all_equal {
        return Ok((
            make_const_header(presence_kind, values.len() as u32, first as i64),
            Vec::new(),
        ));
    }

    let raw_bytes_len = values.len() * 8;
    let mut best_encoding = NumericEncoding::Raw64B;
    let mut best_payload_len = raw_bytes_len;

    let mut gcd = 0u64;
    let mut max_diff = 0u64;
    for &v in values {
        let diff = v - min_val;
        gcd = gcd_u64(gcd, diff);
        if diff > max_diff {
            max_diff = diff;
        }
    }
    let gcd_candidate = if gcd > 0 && (max_diff / gcd) <= u64::from(u32::MAX) {
        let (widths, max_bw, payload) = encode_gcd_u64_payload(values, min_val, gcd, codec)?;
        if payload.len() < best_payload_len {
            best_encoding = NumericEncoding::GcdForBp;
            best_payload_len = payload.len();
        }
        Some((gcd, widths, max_bw, payload))
    } else {
        None
    };

    let dict_candidate = try_build_dict_u64(values)
        .map(|(dict, dict_len)| {
            encode_table_dict_payload_u64(&dict[..dict_len], values, u64::cmp, codec)
        })
        .transpose()?;
    if let Some((_, _, _, ref payload)) = dict_candidate
        && payload.len() < best_payload_len
    {
        best_encoding = NumericEncoding::TableDict;
    }

    match best_encoding {
        NumericEncoding::GcdForBp => {
            let (gcd_u64, chunk_bit_widths, bit_width, payload) =
                gcd_candidate.expect("gcd candidate selected");
            let header = NumericBlockHeader {
                encoding: NumericEncoding::GcdForBp.as_u8(),
                bit_width,
                dict_len: 0,
                presence_kind: presence_kind.as_u8(),
                value_count: values.len() as u32,
                min_val: min_val as i64,
                gcd: gcd_u64,
                payload_len: payload.len() as u32,
                reserved: 0,
                chunk_bit_widths,
            };
            Ok((header, payload))
        }
        NumericEncoding::TableDict => {
            let (dict_len, chunk_bit_widths, bit_width, payload) =
                dict_candidate.expect("dict candidate selected");
            let header = NumericBlockHeader {
                encoding: NumericEncoding::TableDict.as_u8(),
                bit_width,
                dict_len,
                presence_kind: presence_kind.as_u8(),
                value_count: values.len() as u32,
                min_val: 0,
                gcd: 0,
                payload_len: payload.len() as u32,
                reserved: 0,
                chunk_bit_widths,
            };
            Ok((header, payload))
        }
        NumericEncoding::Raw64B => {
            let mut payload = Vec::with_capacity(raw_bytes_len);
            for &v in values {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            Ok((
                make_raw_header(presence_kind, values.len() as u32, payload.len() as u32),
                payload,
            ))
        }
        NumericEncoding::Const => unreachable!("all_equal returned early"),
    }
}

/// Encodes a non-empty single-valued `f64` block (`<= 4096` dense values) using the smallest
/// encoding among `CONST`, `TABLE_DICT`, and `RAW_64B`.
///
/// Exact bit patterns are preserved via [`f64::to_bits`] (so `-0.0` and `+0.0`, subnormals, and
/// `NaN` bit payloads round-trip without canonicalization loss).
pub fn encode_f64_block(
    values: &[f64],
    presence_kind: PresenceKind,
    codec: &Bp128Codec,
) -> Result<(NumericBlockHeader, Vec<u8>), DocValuesError> {
    debug_assert!(!values.is_empty() && values.len() <= DOC_VALUES_BLOCK_DOCS);
    let first_bits = values[0].to_bits();
    let all_equal = values[1..].iter().all(|v| v.to_bits() == first_bits);
    if all_equal {
        return Ok((
            make_const_header(presence_kind, values.len() as u32, first_bits as i64),
            Vec::new(),
        ));
    }

    let raw_bytes_len = values.len() * 8;
    if let Some((dict, dict_len)) = try_build_dict_f64(values) {
        let (dict_len_u8, chunk_bit_widths, bit_width, payload) =
            encode_table_dict_payload_f64(&dict[..dict_len], values, codec)?;
        if payload.len() < raw_bytes_len {
            let header = NumericBlockHeader {
                encoding: NumericEncoding::TableDict.as_u8(),
                bit_width,
                dict_len: dict_len_u8,
                presence_kind: presence_kind.as_u8(),
                value_count: values.len() as u32,
                min_val: 0,
                gcd: 0,
                payload_len: payload.len() as u32,
                reserved: 0,
                chunk_bit_widths,
            };
            return Ok((header, payload));
        }
    }

    let mut payload = Vec::with_capacity(raw_bytes_len);
    for &v in values {
        payload.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    Ok((
        make_raw_header(presence_kind, values.len() as u32, payload.len() as u32),
        payload,
    ))
}

/// Encodes a non-empty single-valued `bool` block (`<= 4096` dense values) using the smallest
/// encoding among `CONST`, `GCD_FOR_BP` (1-bit packed), and `RAW_64B` (1 byte per bool).
pub fn encode_bool_block(
    values: &[bool],
    presence_kind: PresenceKind,
    codec: &Bp128Codec,
) -> Result<(NumericBlockHeader, Vec<u8>), DocValuesError> {
    debug_assert!(!values.is_empty() && values.len() <= DOC_VALUES_BLOCK_DOCS);
    let first = values[0];
    if values[1..].iter().all(|&v| v == first) {
        return Ok((
            make_const_header(presence_kind, values.len() as u32, i64::from(first)),
            Vec::new(),
        ));
    }

    let raw_bytes_len = values.len();
    let (chunk_bit_widths, bit_width, bp_payload) = encode_gcd_bool_payload(values, codec)?;
    if bp_payload.len() < raw_bytes_len {
        let header = NumericBlockHeader {
            encoding: NumericEncoding::GcdForBp.as_u8(),
            bit_width,
            dict_len: 0,
            presence_kind: presence_kind.as_u8(),
            value_count: values.len() as u32,
            min_val: 0,
            gcd: 1,
            payload_len: bp_payload.len() as u32,
            reserved: 0,
            chunk_bit_widths,
        };
        Ok((header, bp_payload))
    } else {
        let payload: Vec<u8> = values.iter().map(|&b| u8::from(b)).collect();
        Ok((
            make_raw_header(presence_kind, values.len() as u32, payload.len() as u32),
            payload,
        ))
    }
}

const fn make_const_header(
    presence_kind: PresenceKind,
    value_count: u32,
    min_val: i64,
) -> NumericBlockHeader {
    NumericBlockHeader {
        encoding: NumericEncoding::Const.as_u8(),
        bit_width: 0,
        dict_len: 0,
        presence_kind: presence_kind.as_u8(),
        value_count,
        min_val,
        gcd: 0,
        payload_len: 0,
        reserved: 0,
        chunk_bit_widths: [0u8; BP128_CHUNKS_PER_BLOCK],
    }
}

const fn make_raw_header(
    presence_kind: PresenceKind,
    value_count: u32,
    payload_len: u32,
) -> NumericBlockHeader {
    NumericBlockHeader {
        encoding: NumericEncoding::Raw64B.as_u8(),
        bit_width: 0,
        dict_len: 0,
        presence_kind: presence_kind.as_u8(),
        value_count,
        min_val: 0,
        gcd: 0,
        payload_len,
        reserved: 0,
        chunk_bit_widths: [0u8; BP128_CHUNKS_PER_BLOCK],
    }
}

fn encode_gcd_i64_payload(
    values: &[i64],
    min_val: i64,
    gcd: u128,
    codec: &Bp128Codec,
) -> Result<([u8; BP128_CHUNKS_PER_BLOCK], u8, Vec<u8>), DocValuesError> {
    let mut widths = [0u8; BP128_CHUNKS_PER_BLOCK];
    let mut max_bw = 0u8;
    let mut payload = Vec::new();
    let mut scratch = [0u32; BLOCK_LEN];
    let mut pack_buf = [0u8; MAX_ENCODED_BYTES];

    for (chunk_idx, chunk) in values.chunks(BLOCK_LEN).enumerate() {
        scratch.fill(0);
        for (dst, &v) in scratch.iter_mut().zip(chunk) {
            let diff = (i128::from(v) - i128::from(min_val)) as u128;
            *dst = (diff / gcd) as u32;
        }
        let (bw, written) = codec.pack_raw(&scratch, &mut pack_buf)?;
        widths[chunk_idx] = bw;
        if bw > max_bw {
            max_bw = bw;
        }
        payload.extend_from_slice(&pack_buf[..written]);
    }
    Ok((widths, max_bw, payload))
}

fn encode_gcd_u64_payload(
    values: &[u64],
    min_val: u64,
    gcd: u64,
    codec: &Bp128Codec,
) -> Result<([u8; BP128_CHUNKS_PER_BLOCK], u8, Vec<u8>), DocValuesError> {
    let mut widths = [0u8; BP128_CHUNKS_PER_BLOCK];
    let mut max_bw = 0u8;
    let mut payload = Vec::new();
    let mut scratch = [0u32; BLOCK_LEN];
    let mut pack_buf = [0u8; MAX_ENCODED_BYTES];

    for (chunk_idx, chunk) in values.chunks(BLOCK_LEN).enumerate() {
        scratch.fill(0);
        for (dst, &v) in scratch.iter_mut().zip(chunk) {
            *dst = ((v - min_val) / gcd) as u32;
        }
        let (bw, written) = codec.pack_raw(&scratch, &mut pack_buf)?;
        widths[chunk_idx] = bw;
        if bw > max_bw {
            max_bw = bw;
        }
        payload.extend_from_slice(&pack_buf[..written]);
    }
    Ok((widths, max_bw, payload))
}

fn encode_gcd_bool_payload(
    values: &[bool],
    codec: &Bp128Codec,
) -> Result<([u8; BP128_CHUNKS_PER_BLOCK], u8, Vec<u8>), DocValuesError> {
    let mut widths = [0u8; BP128_CHUNKS_PER_BLOCK];
    let mut max_bw = 0u8;
    let mut payload = Vec::new();
    let mut scratch = [0u32; BLOCK_LEN];
    let mut pack_buf = [0u8; MAX_ENCODED_BYTES];

    for (chunk_idx, chunk) in values.chunks(BLOCK_LEN).enumerate() {
        scratch.fill(0);
        for (dst, &v) in scratch.iter_mut().zip(chunk) {
            *dst = u32::from(v);
        }
        let (bw, written) = codec.pack_raw(&scratch, &mut pack_buf)?;
        widths[chunk_idx] = bw;
        if bw > max_bw {
            max_bw = bw;
        }
        payload.extend_from_slice(&pack_buf[..written]);
    }
    Ok((widths, max_bw, payload))
}

fn try_build_dict_i64(values: &[i64]) -> Option<([i64; TABLE_DICT_MAX_LEN], usize)> {
    let mut dict = [0i64; TABLE_DICT_MAX_LEN];
    let mut len = 0usize;
    for &v in values {
        match dict[..len].binary_search(&v) {
            Ok(_) => {}
            Err(pos) => {
                if len == TABLE_DICT_MAX_LEN {
                    return None;
                }
                dict.copy_within(pos..len, pos + 1);
                dict[pos] = v;
                len += 1;
            }
        }
    }
    Some((dict, len))
}

fn try_build_dict_u64(values: &[u64]) -> Option<([u64; TABLE_DICT_MAX_LEN], usize)> {
    let mut dict = [0u64; TABLE_DICT_MAX_LEN];
    let mut len = 0usize;
    for &v in values {
        match dict[..len].binary_search(&v) {
            Ok(_) => {}
            Err(pos) => {
                if len == TABLE_DICT_MAX_LEN {
                    return None;
                }
                dict.copy_within(pos..len, pos + 1);
                dict[pos] = v;
                len += 1;
            }
        }
    }
    Some((dict, len))
}

fn try_build_dict_f64(values: &[f64]) -> Option<([f64; TABLE_DICT_MAX_LEN], usize)> {
    let mut dict = [0.0_f64; TABLE_DICT_MAX_LEN];
    let mut len = 0usize;
    for &v in values {
        match dict[..len].binary_search_by(|probe| probe.total_cmp(&v)) {
            Ok(_) => {}
            Err(pos) => {
                if len == TABLE_DICT_MAX_LEN {
                    return None;
                }
                dict.copy_within(pos..len, pos + 1);
                dict[pos] = v;
                len += 1;
            }
        }
    }
    Some((dict, len))
}

fn encode_table_dict_payload(
    dict: &[i64],
    values: &[i64],
    cmp: fn(&i64, &i64) -> Ordering,
    codec: &Bp128Codec,
) -> Result<(u8, [u8; BP128_CHUNKS_PER_BLOCK], u8, Vec<u8>), DocValuesError> {
    let dict_padded = (dict.len() * 8).next_multiple_of(DOC_VALUES_ALIGN);
    let mut payload = Vec::with_capacity(dict_padded + values.len());
    for &entry in dict {
        payload.extend_from_slice(&entry.to_le_bytes());
    }
    payload.resize(dict_padded, 0u8);

    let mut widths = [0u8; BP128_CHUNKS_PER_BLOCK];
    let mut max_bw = 0u8;
    let mut scratch = [0u32; BLOCK_LEN];
    let mut pack_buf = [0u8; MAX_ENCODED_BYTES];
    for (chunk_idx, chunk) in values.chunks(BLOCK_LEN).enumerate() {
        scratch.fill(0);
        for (dst, &v) in scratch.iter_mut().zip(chunk) {
            let ord = dict
                .binary_search_by(|probe| cmp(probe, &v))
                .expect("dictionary built from block values");
            *dst = ord as u32;
        }
        let (bw, written) = codec.pack_raw(&scratch, &mut pack_buf)?;
        widths[chunk_idx] = bw;
        if bw > max_bw {
            max_bw = bw;
        }
        payload.extend_from_slice(&pack_buf[..written]);
    }
    Ok((dict.len() as u8, widths, max_bw, payload))
}

fn encode_table_dict_payload_u64(
    dict: &[u64],
    values: &[u64],
    cmp: fn(&u64, &u64) -> Ordering,
    codec: &Bp128Codec,
) -> Result<(u8, [u8; BP128_CHUNKS_PER_BLOCK], u8, Vec<u8>), DocValuesError> {
    let dict_padded = (dict.len() * 8).next_multiple_of(DOC_VALUES_ALIGN);
    let mut payload = Vec::with_capacity(dict_padded + values.len());
    for &entry in dict {
        payload.extend_from_slice(&entry.to_le_bytes());
    }
    payload.resize(dict_padded, 0u8);

    let mut widths = [0u8; BP128_CHUNKS_PER_BLOCK];
    let mut max_bw = 0u8;
    let mut scratch = [0u32; BLOCK_LEN];
    let mut pack_buf = [0u8; MAX_ENCODED_BYTES];
    for (chunk_idx, chunk) in values.chunks(BLOCK_LEN).enumerate() {
        scratch.fill(0);
        for (dst, &v) in scratch.iter_mut().zip(chunk) {
            let ord = dict
                .binary_search_by(|probe| cmp(probe, &v))
                .expect("dictionary built from block values");
            *dst = ord as u32;
        }
        let (bw, written) = codec.pack_raw(&scratch, &mut pack_buf)?;
        widths[chunk_idx] = bw;
        if bw > max_bw {
            max_bw = bw;
        }
        payload.extend_from_slice(&pack_buf[..written]);
    }
    Ok((dict.len() as u8, widths, max_bw, payload))
}

fn encode_table_dict_payload_f64(
    dict: &[f64],
    values: &[f64],
    codec: &Bp128Codec,
) -> Result<(u8, [u8; BP128_CHUNKS_PER_BLOCK], u8, Vec<u8>), DocValuesError> {
    let dict_padded = (dict.len() * 8).next_multiple_of(DOC_VALUES_ALIGN);
    let mut payload = Vec::with_capacity(dict_padded + values.len());
    for &entry in dict {
        payload.extend_from_slice(&entry.to_bits().to_le_bytes());
    }
    payload.resize(dict_padded, 0u8);

    let mut widths = [0u8; BP128_CHUNKS_PER_BLOCK];
    let mut max_bw = 0u8;
    let mut scratch = [0u32; BLOCK_LEN];
    let mut pack_buf = [0u8; MAX_ENCODED_BYTES];
    for (chunk_idx, chunk) in values.chunks(BLOCK_LEN).enumerate() {
        scratch.fill(0);
        for (dst, &v) in scratch.iter_mut().zip(chunk) {
            let ord = dict
                .binary_search_by(|probe| probe.total_cmp(&v))
                .expect("dictionary built from block values");
            *dst = ord as u32;
        }
        let (bw, written) = codec.pack_raw(&scratch, &mut pack_buf)?;
        widths[chunk_idx] = bw;
        if bw > max_bw {
            max_bw = bw;
        }
        payload.extend_from_slice(&pack_buf[..written]);
    }
    Ok((dict.len() as u8, widths, max_bw, payload))
}

/// Exact `i128` ceiling/floor conversion of an `i64` range query into inclusive `u32` quotient
/// bounds `[q_lo, q_hi]` for a `GCD_FOR_BP` block `(min_val, gcd)`.
///
/// Returns `None` when no integer `q in 0..=u32::MAX` satisfies `min_val + q * gcd` inside the
/// requested range (zero rounding or overflow errors across `i64::MIN..=i64::MAX`).
#[must_use]
pub fn compute_i64_gcd_quotient_bounds(
    min_val: i64,
    gcd: u64,
    lo: Option<i64>,
    hi: Option<i64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
) -> Option<(u32, u32)> {
    debug_assert!(gcd > 0);
    let eff_lo = match lo {
        None => i128::from(i64::MIN),
        Some(x) => i128::from(x) + i128::from(!lo_inclusive),
    };
    let eff_hi = match hi {
        None => i128::from(i64::MAX),
        Some(y) => i128::from(y) - i128::from(!hi_inclusive),
    };
    if eff_lo > eff_hi {
        return None;
    }
    let min_128 = i128::from(min_val);
    let gcd_128 = u128::from(gcd);

    let delta_lo = eff_lo - min_128;
    let q_lo_128 = if delta_lo <= 0 {
        0u128
    } else {
        (delta_lo as u128).div_ceil(gcd_128)
    };
    if q_lo_128 > u128::from(u32::MAX) {
        return None;
    }

    let delta_hi = eff_hi - min_128;
    if delta_hi < 0 {
        return None;
    }
    let q_hi_128 = (delta_hi as u128) / gcd_128;
    let q_lo = q_lo_128 as u32;
    let q_hi = q_hi_128.min(u128::from(u32::MAX)) as u32;
    if q_lo > q_hi {
        None
    } else {
        Some((q_lo, q_hi))
    }
}

/// Exact `i128` ceiling/floor conversion of a `u64` range query into inclusive `u32` quotient
/// bounds `[q_lo, q_hi]` for a `GCD_FOR_BP` block `(min_val, gcd)`.
#[must_use]
pub fn compute_u64_gcd_quotient_bounds(
    min_val: u64,
    gcd: u64,
    lo: Option<u64>,
    hi: Option<u64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
) -> Option<(u32, u32)> {
    debug_assert!(gcd > 0);
    let eff_lo = match lo {
        None => 0i128,
        Some(x) => i128::from(x) + i128::from(!lo_inclusive),
    };
    let eff_hi = match hi {
        None => i128::from(u64::MAX),
        Some(y) => i128::from(y) - i128::from(!hi_inclusive),
    };
    if eff_lo > eff_hi {
        return None;
    }
    let min_128 = i128::from(min_val);
    let gcd_128 = u128::from(gcd);

    let delta_lo = eff_lo - min_128;
    let q_lo_128 = if delta_lo <= 0 {
        0u128
    } else {
        (delta_lo as u128).div_ceil(gcd_128)
    };
    if q_lo_128 > u128::from(u32::MAX) {
        return None;
    }

    let delta_hi = eff_hi - min_128;
    if delta_hi < 0 {
        return None;
    }
    let q_hi_128 = (delta_hi as u128) / gcd_128;
    let q_lo = q_lo_128 as u32;
    let q_hi = q_hi_128.min(u128::from(u32::MAX)) as u32;
    if q_lo > q_hi {
        None
    } else {
        Some((q_lo, q_hi))
    }
}

/// Evaluates whether a scalar `i64` falls inside the specified range bounds.
#[must_use]
#[inline]
pub const fn matches_i64_range(
    v: i64,
    lo: Option<i64>,
    hi: Option<i64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
) -> bool {
    let lo_ok = match lo {
        None => true,
        Some(x) => {
            if lo_inclusive {
                v >= x
            } else {
                v > x
            }
        }
    };
    let hi_ok = match hi {
        None => true,
        Some(y) => {
            if hi_inclusive {
                v <= y
            } else {
                v < y
            }
        }
    };
    lo_ok && hi_ok
}

/// Evaluates whether a scalar `u64` falls inside the specified range bounds.
#[must_use]
#[inline]
pub const fn matches_u64_range(
    v: u64,
    lo: Option<u64>,
    hi: Option<u64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
) -> bool {
    let lo_ok = match lo {
        None => true,
        Some(x) => {
            if lo_inclusive {
                v >= x
            } else {
                v > x
            }
        }
    };
    let hi_ok = match hi {
        None => true,
        Some(y) => {
            if hi_inclusive {
                v <= y
            } else {
                v < y
            }
        }
    };
    lo_ok && hi_ok
}

/// Evaluates whether a scalar `f64` falls inside the specified IEEE-754 range bounds.
#[must_use]
#[inline]
pub fn matches_f64_range(
    v: f64,
    lo: Option<f64>,
    hi: Option<f64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
) -> bool {
    let lo_ok = match lo {
        None => true,
        Some(x) => {
            if lo_inclusive {
                v >= x
            } else {
                v > x
            }
        }
    };
    let hi_ok = match hi {
        None => true,
        Some(y) => {
            if hi_inclusive {
                v <= y
            } else {
                v < y
            }
        }
    };
    lo_ok && hi_ok
}

/// Computes the byte offset of chunk `chunk_idx` inside a `SIMD-BP128` stream.
#[must_use]
#[inline]
pub fn chunk_byte_offset(
    chunk_bit_widths: &[u8; BP128_CHUNKS_PER_BLOCK],
    chunk_idx: usize,
) -> usize {
    chunk_bit_widths[..chunk_idx]
        .iter()
        .map(|&bw| encoded_bytes(bw))
        .sum()
}

/// Decodes a `u64` dictionary entry at `ord` from a `TABLE_DICT` payload.
#[must_use]
#[inline]
pub fn read_dict_u64(payload: &[u8], ord: usize) -> u64 {
    let start = ord * 8;
    let bytes: [u8; 8] = payload[start..start + 8]
        .try_into()
        .expect("payload slice too short for u64 entry");
    u64::from_le_bytes(bytes)
}

/// Decodes a `u64` value at `idx` from a `RAW_64B` payload.
#[must_use]
#[inline]
pub fn read_raw_u64(payload: &[u8], idx: usize) -> u64 {
    read_dict_u64(payload, idx)
}

/// Returns the aligned byte offset of the `SIMD-BP128` ordinal stream inside a `TABLE_DICT`
/// payload.
#[must_use]
#[inline]
pub const fn table_dict_ordinals_offset(dict_len: u8) -> usize {
    ((dict_len as usize) * 8).next_multiple_of(DOC_VALUES_ALIGN)
}

/// Unpacks a single value `in_chunk` (`0..128`) from chunk `chunk_idx` inside a `SIMD-BP128`
/// stream without decoding the remaining 127 values.
#[inline]
pub fn unpack_chunk_one(
    bp_bytes: &[u8],
    chunk_bit_widths: &[u8; BP128_CHUNKS_PER_BLOCK],
    chunk_idx: usize,
    in_chunk: usize,
) -> Result<u32, DocValuesError> {
    let off = chunk_byte_offset(chunk_bit_widths, chunk_idx);
    let bw = chunk_bit_widths[chunk_idx];
    let len = encoded_bytes(bw);
    let slice = bp_bytes
        .get(off..off + len)
        .ok_or_else(|| DocValuesError::CorruptBlock {
            block_idx: 0,
            reason: format!("truncated SIMD-BP128 chunk {chunk_idx}"),
        })?;
    Ok(crate::postings::unpack_one(bw, slice, in_chunk)?)
}

/// Unpacks a single 128-value chunk from a `GCD_FOR_BP` or `TABLE_DICT` packed stream.
pub fn unpack_chunk_128(
    bp_bytes: &[u8],
    chunk_bit_widths: &[u8; BP128_CHUNKS_PER_BLOCK],
    chunk_idx: usize,
    codec: &Bp128Codec,
    out: &mut [u32; BLOCK_LEN],
) -> Result<(), DocValuesError> {
    let off = chunk_byte_offset(chunk_bit_widths, chunk_idx);
    let bw = chunk_bit_widths[chunk_idx];
    let len = encoded_bytes(bw);
    let slice = bp_bytes
        .get(off..off + len)
        .ok_or_else(|| DocValuesError::CorruptBlock {
            block_idx: 0,
            reason: format!("truncated SIMD-BP128 chunk {chunk_idx}"),
        })?;
    codec.unpack_raw(bw, slice, out)?;
    Ok(())
}

/// Validates and decodes a `GCD_FOR_BP` signed `i64` value without silent wraparound.
#[inline]
pub fn reconstruct_i64(
    min_val: i64,
    gcd: u64,
    quotient: u32,
    block_idx: usize,
) -> Result<i64, DocValuesError> {
    let value_128 = i128::from(min_val) + i128::from(quotient) * i128::from(gcd);
    i64::try_from(value_128).map_err(|_| DocValuesError::CorruptBlock {
        block_idx,
        reason: format!("GCD_FOR_BP i64 reconstruction overflow (q={quotient}, gcd={gcd})"),
    })
}

/// Validates and decodes a `GCD_FOR_BP` unsigned `u64` value without silent wraparound.
#[inline]
pub fn reconstruct_u64(
    min_val: u64,
    gcd: u64,
    quotient: u32,
    block_idx: usize,
) -> Result<u64, DocValuesError> {
    let value_128 = u128::from(min_val) + u128::from(quotient) * u128::from(gcd);
    u64::try_from(value_128).map_err(|_| DocValuesError::CorruptBlock {
        block_idx,
        reason: format!("GCD_FOR_BP u64 reconstruction overflow (q={quotient}, gcd={gcd})"),
    })
}

/// Evaluates `q_lo <= q <= q_hi` directly on unpacked `u32` quotients for a 1024-doc micro-batch
/// via `pulp::Simd`, returning the number of matching documents masked by `active_mask`.
pub fn eval_u32_range_chunks_1024(
    arch: Arch,
    chunks: &[[u32; BLOCK_LEN]; 8],
    q_lo: u32,
    q_hi: u32,
    active_mask: &[u64; SELECTION_MASK_WORDS],
    out_mask: &mut [u64; SELECTION_MASK_WORDS],
) -> u32 {
    arch.dispatch(EvalU32RangeChunksKernel {
        chunks,
        q_lo,
        q_hi,
        active_mask,
        out_mask,
    })
}

struct EvalU32RangeChunksKernel<'a> {
    chunks: &'a [[u32; BLOCK_LEN]; 8],
    q_lo: u32,
    q_hi: u32,
    active_mask: &'a [u64; SELECTION_MASK_WORDS],
    out_mask: &'a mut [u64; SELECTION_MASK_WORDS],
}

impl WithSimd for EvalU32RangeChunksKernel<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let v_lo = simd.splat_u32s(self.q_lo);
        let span = self.q_hi - self.q_lo;
        let v_span = simd.splat_u32s(span);
        let ones = simd.splat_u32s(1);
        let zeros = simd.splat_u32s(0);
        let mut flags = [0u32; 64];
        let mut total = 0u32;

        for (c, chunk) in self.chunks.iter().enumerate() {
            for half in 0..2 {
                let w = c * 2 + half;
                let act = self.active_mask[w];
                if act == 0 {
                    self.out_mask[w] = 0;
                    continue;
                }
                let src = &chunk[half * 64..(half + 1) * 64];
                let (s_head, s_tail) = S::as_simd_u32s(src);
                let (f_head, f_tail) = S::as_mut_simd_u32s(&mut flags);
                for (dst, &qv) in f_head.iter_mut().zip(s_head) {
                    let shifted = simd.sub_u32s(qv, v_lo);
                    let in_range = simd.less_than_or_equal_u32s(shifted, v_span);
                    *dst = simd.select_u32s(in_range, ones, zeros);
                }
                for (dst, &q) in f_tail.iter_mut().zip(s_tail) {
                    *dst = u32::from(q.wrapping_sub(self.q_lo) <= span);
                }
                let mut bits = 0u64;
                for (i, &flag) in flags.iter().enumerate() {
                    bits |= u64::from(flag) << i;
                }
                let matched = bits & act;
                self.out_mask[w] = matched;
                total += matched.count_ones();
            }
        }
        total
    }
}

/// Evaluates an `i64` range directly over a 1024-doc `RAW_64B` byte slice via `pulp::Simd`.
///
/// Uses a zero-copy aligned cast when `raw_bytes` is 8B-aligned on little-endian hosts and falls
/// back to a 64-element stack staging buffer otherwise (safe under Miri and arbitrary slices).
#[allow(clippy::too_many_arguments)]
pub fn eval_raw_i64_range_1024(
    arch: Arch,
    raw_bytes: &[u8],
    valid_docs: usize,
    lo: Option<i64>,
    hi: Option<i64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
    active_mask: &[u64; SELECTION_MASK_WORDS],
    out_mask: &mut [u64; SELECTION_MASK_WORDS],
) -> u32 {
    if cfg!(target_endian = "little")
        && let Ok(aligned) = bytemuck::try_cast_slice::<u8, i64>(&raw_bytes[..valid_docs * 8])
    {
        return arch.dispatch(EvalI64RangeKernel {
            values: aligned,
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
            active_mask,
            out_mask,
        });
    }
    eval_raw_i64_range_staged(
        arch,
        raw_bytes,
        valid_docs,
        lo,
        hi,
        lo_inclusive,
        hi_inclusive,
        active_mask,
        out_mask,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_raw_i64_range_staged(
    arch: Arch,
    raw_bytes: &[u8],
    valid_docs: usize,
    lo: Option<i64>,
    hi: Option<i64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
    active_mask: &[u64; SELECTION_MASK_WORDS],
    out_mask: &mut [u64; SELECTION_MASK_WORDS],
) -> u32 {
    let mut stage = [0i64; 64];
    let mut total = 0u32;
    for w in 0..SELECTION_MASK_WORDS {
        let act = active_mask[w];
        let start_doc = w * 64;
        if act == 0 || start_doc >= valid_docs {
            out_mask[w] = 0;
            continue;
        }
        let len = (valid_docs - start_doc).min(64);
        for (i, slot) in stage[..len].iter_mut().enumerate() {
            *slot = read_raw_u64(raw_bytes, start_doc + i) as i64;
        }
        let word = arch.dispatch(EvalI64WordKernel {
            values: &stage[..len],
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        });
        let matched = word & act;
        out_mask[w] = matched;
        total += matched.count_ones();
    }
    total
}

struct EvalI64RangeKernel<'a> {
    values: &'a [i64],
    lo: Option<i64>,
    hi: Option<i64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
    active_mask: &'a [u64; SELECTION_MASK_WORDS],
    out_mask: &'a mut [u64; SELECTION_MASK_WORDS],
}

impl WithSimd for EvalI64RangeKernel<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let mut flags = [0u64; 64];
        let mut total = 0u32;
        for w in 0..SELECTION_MASK_WORDS {
            let act = self.active_mask[w];
            let start = w * 64;
            if act == 0 || start >= self.values.len() {
                self.out_mask[w] = 0;
                continue;
            }
            let end = (start + 64).min(self.values.len());
            let matched = eval_i64_slice_word(
                simd,
                &self.values[start..end],
                self.lo,
                self.hi,
                self.lo_inclusive,
                self.hi_inclusive,
                &mut flags,
            ) & act;
            self.out_mask[w] = matched;
            total += matched.count_ones();
        }
        total
    }
}

struct EvalI64WordKernel<'a> {
    values: &'a [i64],
    lo: Option<i64>,
    hi: Option<i64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
}

impl WithSimd for EvalI64WordKernel<'_> {
    type Output = u64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let mut flags = [0u64; 64];
        eval_i64_slice_word(
            simd,
            self.values,
            self.lo,
            self.hi,
            self.lo_inclusive,
            self.hi_inclusive,
            &mut flags,
        )
    }
}

#[inline(always)]
fn eval_i64_slice_word<S: Simd>(
    simd: S,
    slice: &[i64],
    lo: Option<i64>,
    hi: Option<i64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
    flags: &mut [u64; 64],
) -> u64 {
    let ones = simd.splat_u64s(1);
    let zeros = simd.splat_u64s(0);
    let (s_head, s_tail) = S::as_simd_i64s(slice);
    let (f_head, _) = S::as_mut_simd_u64s(&mut flags[..s_head.len() * S::I64_LANES]);
    for (dst, &v) in f_head.iter_mut().zip(s_head) {
        let ok = match (lo, hi) {
            (None, None) => {
                *dst = ones;
                continue;
            }
            (Some(x), None) => {
                let vx = simd.splat_i64s(x);
                if lo_inclusive {
                    simd.greater_than_or_equal_i64s(v, vx)
                } else {
                    simd.greater_than_i64s(v, vx)
                }
            }
            (None, Some(y)) => {
                let vy = simd.splat_i64s(y);
                if hi_inclusive {
                    simd.less_than_or_equal_i64s(v, vy)
                } else {
                    simd.less_than_i64s(v, vy)
                }
            }
            (Some(x), Some(y)) => {
                let vx = simd.splat_i64s(x);
                let vy = simd.splat_i64s(y);
                let lo_m = if lo_inclusive {
                    simd.greater_than_or_equal_i64s(v, vx)
                } else {
                    simd.greater_than_i64s(v, vx)
                };
                let hi_m = if hi_inclusive {
                    simd.less_than_or_equal_i64s(v, vy)
                } else {
                    simd.less_than_i64s(v, vy)
                };
                simd.and_m64s(lo_m, hi_m)
            }
        };
        *dst = simd.select_u64s(ok, ones, zeros);
    }
    let tail_start = s_head.len() * S::I64_LANES;
    for (i, &v) in s_tail.iter().enumerate() {
        flags[tail_start + i] = u64::from(matches_i64_range(v, lo, hi, lo_inclusive, hi_inclusive));
    }
    let mut word = 0u64;
    for (i, &flag) in flags[..slice.len()].iter().enumerate() {
        word |= flag << i;
    }
    word
}

/// Evaluates a `u64` range directly over a 1024-doc `RAW_64B` byte slice via `pulp::Simd`.
#[allow(clippy::too_many_arguments)]
pub fn eval_raw_u64_range_1024(
    arch: Arch,
    raw_bytes: &[u8],
    valid_docs: usize,
    lo: Option<u64>,
    hi: Option<u64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
    active_mask: &[u64; SELECTION_MASK_WORDS],
    out_mask: &mut [u64; SELECTION_MASK_WORDS],
) -> u32 {
    if cfg!(target_endian = "little")
        && let Ok(aligned) = bytemuck::try_cast_slice::<u8, u64>(&raw_bytes[..valid_docs * 8])
    {
        return arch.dispatch(EvalU64RangeKernel {
            values: aligned,
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
            active_mask,
            out_mask,
        });
    }
    let mut stage = [0u64; 64];
    let mut total = 0u32;
    for w in 0..SELECTION_MASK_WORDS {
        let act = active_mask[w];
        let start_doc = w * 64;
        if act == 0 || start_doc >= valid_docs {
            out_mask[w] = 0;
            continue;
        }
        let len = (valid_docs - start_doc).min(64);
        for (i, slot) in stage[..len].iter_mut().enumerate() {
            *slot = read_raw_u64(raw_bytes, start_doc + i);
        }
        let word = arch.dispatch(EvalU64WordKernel {
            values: &stage[..len],
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        });
        let matched = word & act;
        out_mask[w] = matched;
        total += matched.count_ones();
    }
    total
}

struct EvalU64RangeKernel<'a> {
    values: &'a [u64],
    lo: Option<u64>,
    hi: Option<u64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
    active_mask: &'a [u64; SELECTION_MASK_WORDS],
    out_mask: &'a mut [u64; SELECTION_MASK_WORDS],
}

impl WithSimd for EvalU64RangeKernel<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let mut flags = [0u64; 64];
        let mut total = 0u32;
        for w in 0..SELECTION_MASK_WORDS {
            let act = self.active_mask[w];
            let start = w * 64;
            if act == 0 || start >= self.values.len() {
                self.out_mask[w] = 0;
                continue;
            }
            let end = (start + 64).min(self.values.len());
            let matched = eval_u64_slice_word(
                simd,
                &self.values[start..end],
                self.lo,
                self.hi,
                self.lo_inclusive,
                self.hi_inclusive,
                &mut flags,
            ) & act;
            self.out_mask[w] = matched;
            total += matched.count_ones();
        }
        total
    }
}

struct EvalU64WordKernel<'a> {
    values: &'a [u64],
    lo: Option<u64>,
    hi: Option<u64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
}

impl WithSimd for EvalU64WordKernel<'_> {
    type Output = u64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let mut flags = [0u64; 64];
        eval_u64_slice_word(
            simd,
            self.values,
            self.lo,
            self.hi,
            self.lo_inclusive,
            self.hi_inclusive,
            &mut flags,
        )
    }
}

#[inline(always)]
fn eval_u64_slice_word<S: Simd>(
    simd: S,
    slice: &[u64],
    lo: Option<u64>,
    hi: Option<u64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
    flags: &mut [u64; 64],
) -> u64 {
    let ones = simd.splat_u64s(1);
    let zeros = simd.splat_u64s(0);
    let (s_head, s_tail) = S::as_simd_u64s(slice);
    let (f_head, _) = S::as_mut_simd_u64s(&mut flags[..s_head.len() * S::U64_LANES]);
    for (dst, &v) in f_head.iter_mut().zip(s_head) {
        let ok = match (lo, hi) {
            (None, None) => {
                *dst = ones;
                continue;
            }
            (Some(x), None) => {
                let vx = simd.splat_u64s(x);
                if lo_inclusive {
                    simd.greater_than_or_equal_u64s(v, vx)
                } else {
                    simd.greater_than_u64s(v, vx)
                }
            }
            (None, Some(y)) => {
                let vy = simd.splat_u64s(y);
                if hi_inclusive {
                    simd.less_than_or_equal_u64s(v, vy)
                } else {
                    simd.less_than_u64s(v, vy)
                }
            }
            (Some(x), Some(y)) => {
                let vx = simd.splat_u64s(x);
                let vy = simd.splat_u64s(y);
                let lo_m = if lo_inclusive {
                    simd.greater_than_or_equal_u64s(v, vx)
                } else {
                    simd.greater_than_u64s(v, vx)
                };
                let hi_m = if hi_inclusive {
                    simd.less_than_or_equal_u64s(v, vy)
                } else {
                    simd.less_than_u64s(v, vy)
                };
                simd.and_m64s(lo_m, hi_m)
            }
        };
        *dst = simd.select_u64s(ok, ones, zeros);
    }
    let tail_start = s_head.len() * S::U64_LANES;
    for (i, &v) in s_tail.iter().enumerate() {
        flags[tail_start + i] = u64::from(matches_u64_range(v, lo, hi, lo_inclusive, hi_inclusive));
    }
    let mut word = 0u64;
    for (i, &flag) in flags[..slice.len()].iter().enumerate() {
        word |= flag << i;
    }
    word
}

/// Evaluates an IEEE-754 `f64` range directly over a 1024-doc `RAW_64B` byte slice via
/// `pulp::Simd`.
#[allow(clippy::too_many_arguments)]
pub fn eval_raw_f64_range_1024(
    arch: Arch,
    raw_bytes: &[u8],
    valid_docs: usize,
    lo: Option<f64>,
    hi: Option<f64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
    active_mask: &[u64; SELECTION_MASK_WORDS],
    out_mask: &mut [u64; SELECTION_MASK_WORDS],
) -> u32 {
    if cfg!(target_endian = "little")
        && let Ok(aligned) = bytemuck::try_cast_slice::<u8, f64>(&raw_bytes[..valid_docs * 8])
    {
        return arch.dispatch(EvalF64RangeKernel {
            values: aligned,
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
            active_mask,
            out_mask,
        });
    }
    let mut stage = [0.0_f64; 64];
    let mut total = 0u32;
    for w in 0..SELECTION_MASK_WORDS {
        let act = active_mask[w];
        let start_doc = w * 64;
        if act == 0 || start_doc >= valid_docs {
            out_mask[w] = 0;
            continue;
        }
        let len = (valid_docs - start_doc).min(64);
        for (i, slot) in stage[..len].iter_mut().enumerate() {
            *slot = f64::from_bits(read_raw_u64(raw_bytes, start_doc + i));
        }
        let word = arch.dispatch(EvalF64WordKernel {
            values: &stage[..len],
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        });
        let matched = word & act;
        out_mask[w] = matched;
        total += matched.count_ones();
    }
    total
}

struct EvalF64RangeKernel<'a> {
    values: &'a [f64],
    lo: Option<f64>,
    hi: Option<f64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
    active_mask: &'a [u64; SELECTION_MASK_WORDS],
    out_mask: &'a mut [u64; SELECTION_MASK_WORDS],
}

impl WithSimd for EvalF64RangeKernel<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let mut flags = [0u64; 64];
        let mut total = 0u32;
        for w in 0..SELECTION_MASK_WORDS {
            let act = self.active_mask[w];
            let start = w * 64;
            if act == 0 || start >= self.values.len() {
                self.out_mask[w] = 0;
                continue;
            }
            let end = (start + 64).min(self.values.len());
            let matched = eval_f64_slice_word(
                simd,
                &self.values[start..end],
                self.lo,
                self.hi,
                self.lo_inclusive,
                self.hi_inclusive,
                &mut flags,
            ) & act;
            self.out_mask[w] = matched;
            total += matched.count_ones();
        }
        total
    }
}

struct EvalF64WordKernel<'a> {
    values: &'a [f64],
    lo: Option<f64>,
    hi: Option<f64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
}

impl WithSimd for EvalF64WordKernel<'_> {
    type Output = u64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let mut flags = [0u64; 64];
        eval_f64_slice_word(
            simd,
            self.values,
            self.lo,
            self.hi,
            self.lo_inclusive,
            self.hi_inclusive,
            &mut flags,
        )
    }
}

#[inline(always)]
fn eval_f64_slice_word<S: Simd>(
    simd: S,
    slice: &[f64],
    lo: Option<f64>,
    hi: Option<f64>,
    lo_inclusive: bool,
    hi_inclusive: bool,
    flags: &mut [u64; 64],
) -> u64 {
    let ones = simd.splat_u64s(1);
    let zeros = simd.splat_u64s(0);
    let (s_head, s_tail) = S::as_simd_f64s(slice);
    let (f_head, _) = S::as_mut_simd_u64s(&mut flags[..s_head.len() * S::F64_LANES]);
    for (dst, &v) in f_head.iter_mut().zip(s_head) {
        let ok = match (lo, hi) {
            (None, None) => {
                *dst = ones;
                continue;
            }
            (Some(x), None) => {
                let vx = simd.splat_f64s(x);
                if lo_inclusive {
                    simd.greater_than_or_equal_f64s(v, vx)
                } else {
                    simd.greater_than_f64s(v, vx)
                }
            }
            (None, Some(y)) => {
                let vy = simd.splat_f64s(y);
                if hi_inclusive {
                    simd.less_than_or_equal_f64s(v, vy)
                } else {
                    simd.less_than_f64s(v, vy)
                }
            }
            (Some(x), Some(y)) => {
                let vx = simd.splat_f64s(x);
                let vy = simd.splat_f64s(y);
                let lo_m = if lo_inclusive {
                    simd.greater_than_or_equal_f64s(v, vx)
                } else {
                    simd.greater_than_f64s(v, vx)
                };
                let hi_m = if hi_inclusive {
                    simd.less_than_or_equal_f64s(v, vy)
                } else {
                    simd.less_than_f64s(v, vy)
                };
                simd.and_m64s(lo_m, hi_m)
            }
        };
        *dst = simd.select_u64s(ok, ones, zeros);
    }
    let tail_start = s_head.len() * S::F64_LANES;
    for (i, &v) in s_tail.iter().enumerate() {
        flags[tail_start + i] = u64::from(matches_f64_range(v, lo, hi, lo_inclusive, hi_inclusive));
    }
    let mut word = 0u64;
    for (i, &flag) in flags[..slice.len()].iter().enumerate() {
        word |= flag << i;
    }
    word
}

/// Evaluates `TABLE_DICT` ordinals against a precomputed 64-bit matching dictionary mask.
pub fn eval_table_dict_match_chunks_1024(
    chunks: &[[u32; BLOCK_LEN]; 8],
    dict_len: u8,
    match_bits: u64,
    active_mask: &[u64; SELECTION_MASK_WORDS],
    out_mask: &mut [u64; SELECTION_MASK_WORDS],
    block_idx: usize,
) -> Result<u32, DocValuesError> {
    let mut total = 0u32;
    for (c, chunk) in chunks.iter().enumerate() {
        for half in 0..2 {
            let w = c * 2 + half;
            let mut act = active_mask[w];
            if act == 0 {
                out_mask[w] = 0;
                continue;
            }
            let src = &chunk[half * 64..(half + 1) * 64];
            let mut matched = 0u64;
            while act != 0 {
                let bit_idx = act.trailing_zeros() as usize;
                let ord = src[bit_idx];
                if ord >= u32::from(dict_len) {
                    return Err(DocValuesError::DictOrdinalOutOfBounds {
                        block_idx,
                        ordinal: ord,
                        dict_len,
                    });
                }
                if ((match_bits >> ord) & 1) != 0 {
                    matched |= 1u64 << bit_idx;
                }
                act &= act - 1;
            }
            out_mask[w] = matched;
            total += matched.count_ones();
        }
    }
    Ok(total)
}

/// Returns the expected `ColumnKind` check helper message name for `i64`/`DateMillis`.
#[must_use]
#[inline]
pub const fn is_i64_or_date(kind: ColumnKind) -> bool {
    matches!(kind, ColumnKind::NumericI64 | ColumnKind::DateMillis)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doc_values_gcd_quotient_bounds_exact_edges() {
        // min = 1000, gcd = 100 -> encoded values: 1000, 1100, 1200, ...
        assert_eq!(
            compute_i64_gcd_quotient_bounds(1000, 100, Some(1001), Some(1199), true, true),
            Some((1, 1))
        );
        assert_eq!(
            compute_i64_gcd_quotient_bounds(1000, 100, Some(1001), Some(1099), true, true),
            None
        );
        assert_eq!(
            compute_i64_gcd_quotient_bounds(1000, 100, Some(1000), Some(1100), false, false),
            None
        );
        assert_eq!(
            compute_i64_gcd_quotient_bounds(1000, 100, Some(1000), Some(1200), false, false),
            Some((1, 1))
        );
        assert_eq!(
            compute_i64_gcd_quotient_bounds(
                i64::MIN,
                u64::MAX,
                Some(i64::MIN),
                Some(i64::MAX),
                true,
                false
            ),
            Some((0, 0))
        );
        assert_eq!(
            compute_i64_gcd_quotient_bounds(i64::MIN, u64::MAX, Some(i64::MAX), None, false, true),
            None
        );
        assert_eq!(
            compute_u64_gcd_quotient_bounds(10, 5, Some(11), Some(19), true, true),
            Some((1, 1))
        );
        assert_eq!(
            compute_u64_gcd_quotient_bounds(u64::MAX - 10, 10, Some(u64::MAX), None, true, true),
            Some((1, 1))
        );
        assert_eq!(
            compute_u64_gcd_quotient_bounds(u64::MAX - 10, 10, Some(u64::MAX), None, false, true),
            None
        );
    }

    #[test]
    fn doc_values_codecs_select_expected_encoding() {
        let codec = Bp128Codec::new();
        let const_vals = [42i64; 4096];
        let (h, p) =
            encode_i64_block(&const_vals, PresenceKind::AllPresent, &codec).expect("const");
        assert_eq!(h.encoding_kind(), Ok(NumericEncoding::Const));
        assert!(p.is_empty());

        let ts_vals: Vec<i64> = (0..4096).map(|i| 1_700_000_000_000 + i * 1_000).collect();
        let (h, p) = encode_i64_block(&ts_vals, PresenceKind::AllPresent, &codec).expect("ts");
        assert_eq!(h.encoding_kind(), Ok(NumericEncoding::GcdForBp));
        assert_eq!(h.gcd, 1_000);
        assert!(p.len() * 3 < ts_vals.len() * 8);

        let dict_vals: Vec<i64> = (0..4096)
            .map(|i| {
                let k = (i % 13) as i64;
                k * 1_000_000_000_007 + (k & 1)
            })
            .collect();
        let (h, _) = encode_i64_block(&dict_vals, PresenceKind::AllPresent, &codec).expect("dict");
        assert_eq!(h.encoding_kind(), Ok(NumericEncoding::TableDict));
        assert_eq!(h.dict_len, 13);

        let raw_vals: Vec<f64> = (0..4096)
            .map(|i| (i as f64) * 1.123_456_789_012_3)
            .collect();
        let (h, p) = encode_f64_block(&raw_vals, PresenceKind::AllPresent, &codec).expect("raw");
        assert_eq!(h.encoding_kind(), Ok(NumericEncoding::Raw64B));
        assert_eq!(p.len(), 4096 * 8);
    }
}
