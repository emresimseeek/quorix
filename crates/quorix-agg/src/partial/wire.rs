//! The bytes of a [`PartialAggs`] on their way between two nodes.
//!
//! The format is written by hand: the nesting of a request may be deeper than the message format
//! of the other node-to-node traffic reads, and all bits of a number have to arrive. It starts
//! with its version. Counts and lengths are variable-length integers, floating-point numbers are
//! their eight bytes, and a name is written once and repeated by its number.

use std::collections::BTreeMap;

use quorix_common::QuorixResult;
use quorix_index::ColumnKind;
use quorix_query::ScriptValue;

use super::damaged;
use super::{Bucket, Buckets, ColumnInfo, Columns, Key, MetricState, Part, PartialAggs, Parts};
use crate::ast::{BucketKey, RawJsonSource, TopHitEntry, TopValue};
use crate::parser::MAX_AGG_DEPTH;
use crate::percentiles::HdrCounts;
use crate::top_hits::SentRow;

/// Version of the format. A node refuses every other one.
const VERSION: u8 = 1;

impl PartialAggs {
    /// The bytes that [`Self::from_bytes`] reads.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Writer::default();
        out.buf.push(VERSION);
        out.count(self.columns.len());
        for (name, info) in &self.columns {
            out.text(name);
            out.buf.push(info.kind.map_or(0, kind_code));
            out.text(&info.type_name);
            out.option(info.date_format.as_deref(), Writer::text);
            out.buf.push(u8::from(info.mixed));
        }
        out.level(&self.aggs);
        out.buf
    }

    /// Reads what [`Self::to_bytes`] wrote. Damaged bytes give an error.
    pub fn from_bytes(bytes: &[u8]) -> QuorixResult<Self> {
        let mut input = Reader {
            rest: bytes,
            names: Vec::new(),
        };
        let version = input.byte()?;
        if version != VERSION {
            return Err(damaged(&format!(
                "its format has the unknown version {version}"
            )));
        }
        let mut columns = Columns::new();
        for _ in 0..input.count(5)? {
            let name = input.text()?;
            let info = ColumnInfo {
                kind: kind_of(input.byte()?)?,
                type_name: input.text()?,
                date_format: input.option(Reader::text)?,
                mixed: input.byte()? != 0,
            };
            columns.insert(name, info);
        }
        let aggs = input.level(1)?;
        if !input.rest.is_empty() {
            return Err(damaged("bytes are left over"));
        }
        Ok(Self { columns, aggs })
    }
}

/// The bytes of a key, which are equal for equal keys only.
pub(super) fn key_bytes(key: &Key) -> Vec<u8> {
    let mut out = Writer::default();
    out.key(key);
    out.buf
}

const fn kind_code(kind: ColumnKind) -> u8 {
    match kind {
        ColumnKind::NumericI64 => 1,
        ColumnKind::NumericU64 => 2,
        ColumnKind::NumericF64 => 3,
        ColumnKind::Boolean => 4,
        ColumnKind::DateMillis => 5,
        ColumnKind::SortedKeyword => 6,
    }
}

fn kind_of(code: u8) -> QuorixResult<Option<ColumnKind>> {
    Ok(Some(match code {
        0 => return Ok(None),
        1 => ColumnKind::NumericI64,
        2 => ColumnKind::NumericU64,
        3 => ColumnKind::NumericF64,
        4 => ColumnKind::Boolean,
        5 => ColumnKind::DateMillis,
        6 => ColumnKind::SortedKeyword,
        _ => return Err(damaged("a field has an unknown kind")),
    }))
}

#[derive(Default)]
struct Writer {
    buf: Vec<u8>,
    names: BTreeMap<String, u64>,
}

impl Writer {
    fn number(&mut self, mut value: u64) {
        while value >= 0x80 {
            self.buf.push(value as u8 | 0x80);
            value >>= 7;
        }
        self.buf.push(value as u8);
    }

    fn count(&mut self, value: usize) {
        self.number(value as u64);
    }

    fn signed(&mut self, value: i64) {
        self.number(((value << 1) ^ (value >> 63)) as u64);
    }

    fn float(&mut self, value: f64) {
        self.buf.extend_from_slice(&value.to_bits().to_le_bytes());
    }

    fn bytes(&mut self, value: &[u8]) {
        self.count(value.len());
        self.buf.extend_from_slice(value);
    }

    fn text(&mut self, value: &str) {
        self.bytes(value.as_bytes());
    }

    fn option<T: ?Sized>(&mut self, value: Option<&T>, write: impl Fn(&mut Self, &T)) {
        self.buf.push(u8::from(value.is_some()));
        if let Some(value) = value {
            write(self, value);
        }
    }

    fn name(&mut self, name: &str) {
        let next = self.names.len() as u64;
        match self.names.get(name) {
            Some(&at) => self.number(at),
            None => {
                self.number(next);
                self.text(name);
                self.names.insert(name.to_owned(), next);
            }
        }
    }

    fn level(&mut self, parts: &Parts) {
        self.count(parts.len());
        for (name, part) in parts {
            self.name(name);
            match part {
                Part::Metric(state) => self.state(state),
                Part::Buckets(buckets) => {
                    self.buf.push(TAG_BUCKETS);
                    self.buckets(buckets);
                }
            }
        }
    }

    fn buckets(&mut self, buckets: &Buckets) {
        self.number(buckets.shards);
        self.option(buckets.error.as_ref(), |out, &error| out.number(error));
        self.number(buckets.other);
        self.hashes(&buckets.extra);
        self.count(buckets.list.len());
        for bucket in &buckets.list {
            self.key(&bucket.key);
            self.number(bucket.doc_count);
            self.signed(bucket.aside);
            self.level(&bucket.aggs);
        }
    }

    fn key(&mut self, key: &Key) {
        match key {
            Key::Place => self.buf.push(0),
            Key::Value(value) => self.value(value),
            Key::Many(values) => {
                self.buf.push(TAG_MANY);
                self.values(values);
            }
        }
    }

    fn values(&mut self, values: &[Option<BucketKey>]) {
        self.count(values.len());
        for value in values {
            match value {
                None => self.buf.push(0),
                Some(value) => self.value(value),
            }
        }
    }

    fn hashes(&mut self, hashes: &[u64]) {
        self.count(hashes.len());
        for hash in hashes {
            self.buf.extend_from_slice(&hash.to_le_bytes());
        }
    }

    fn row(&mut self, row: &SentRow) {
        let hit = &row.hit;
        self.values(&row.keys);
        self.option(hit.index.as_deref(), Self::text);
        self.text(&hit.id);
        self.option(hit.score.as_ref(), |out, &score| out.float(score));
        for number in [hit.version, hit.seq_no, hit.primary_term] {
            self.option(number.as_ref(), |out, &number| out.number(number));
        }
        self.option(hit.routing.as_deref(), Self::text);
        self.option(hit.source.as_ref(), |out, source| out.text(&source.0));
        self.count(hit.fields.len());
        for (name, values) in &hit.fields {
            self.name(name);
            let values: Vec<_> = values.iter().cloned().map(top_value_key).collect();
            self.values(&values);
        }
        self.option(hit.nested.as_ref(), |out, place| {
            out.text(&place.to_string())
        });
    }

    fn script(&mut self, value: &ScriptValue) {
        match value {
            ScriptValue::Null => self.buf.push(0),
            ScriptValue::String(text) => {
                self.buf.push(1);
                self.text(text);
            }
            ScriptValue::Int(v) => {
                self.buf.push(2);
                self.signed(*v);
            }
            ScriptValue::Float(v) => {
                self.buf.push(4);
                self.float(*v);
            }
            ScriptValue::Bool(v) => {
                self.buf.push(5);
                self.buf.push(u8::from(*v));
            }
            ScriptValue::Array(items) => {
                self.buf.push(6);
                self.count(items.len());
                for item in items {
                    self.script(item);
                }
            }
            ScriptValue::Object(map) => {
                self.buf.push(7);
                self.count(map.len());
                for (name, value) in map {
                    self.name(name);
                    self.script(value);
                }
            }
        }
    }

    fn value(&mut self, value: &BucketKey) {
        match value {
            BucketKey::String(text) => {
                self.buf.push(1);
                self.text(text);
            }
            BucketKey::Integer(v) => {
                self.buf.push(2);
                self.signed(*v);
            }
            BucketKey::Unsigned(v) => {
                self.buf.push(3);
                self.number(*v);
            }
            BucketKey::Float(v) => {
                self.buf.push(4);
                // All values that are not a number are one key; the two zeros are two.
                self.float(if v.is_nan() { f64::NAN } else { *v });
            }
            BucketKey::Bool(v) => {
                self.buf.push(5);
                self.buf.push(u8::from(*v));
            }
        }
    }

    fn state(&mut self, state: &MetricState) {
        match state {
            MetricState::Numbers { count, values } => {
                self.buf.push(TAG_NUMBERS);
                self.number(*count);
                self.count(values.len());
                for &value in values {
                    self.float(value);
                }
            }
            MetricState::Hashes(hashes) => {
                self.buf.push(TAG_HASHES);
                self.hashes(hashes);
            }
            MetricState::Registers(registers) => {
                self.buf.push(TAG_REGISTERS);
                self.bytes(registers);
            }
            MetricState::Digests { shards, value } => {
                self.buf.push(TAG_DIGESTS);
                self.option(value.as_ref(), |out, &value| out.float(value));
                self.count(shards.len());
                for shard in shards {
                    self.count(shard.len());
                    for &(mean, weight) in shard {
                        self.float(mean);
                        self.float(weight);
                    }
                }
            }
            MetricState::Rows {
                total,
                max_score,
                rows,
            } => {
                self.buf.push(TAG_ROWS);
                self.number(*total);
                self.option(max_score.as_ref(), |out, &score| out.float(score));
                self.count(rows.len());
                for row in rows {
                    self.row(row);
                }
            }
            MetricState::Scripts(states) => {
                self.buf.push(TAG_SCRIPTS);
                self.count(states.len());
                for state in states {
                    self.script(state);
                }
            }
            MetricState::Hdr(counts) => {
                self.buf.push(TAG_HDR);
                self.float(counts.min);
                self.float(counts.max);
                self.number(counts.zero);
                for side in [&counts.positive, &counts.negative] {
                    self.count(side.len());
                    for (&(exp, at), &n) in side {
                        self.signed(i64::from(exp));
                        self.number(u64::from(at));
                        self.number(n);
                    }
                }
            }
        }
    }
}

const TAG_BUCKETS: u8 = 1;
const TAG_NUMBERS: u8 = 2;
const TAG_HASHES: u8 = 3;
const TAG_REGISTERS: u8 = 4;
const TAG_DIGESTS: u8 = 5;
const TAG_HDR: u8 = 6;
const TAG_ROWS: u8 = 7;
const TAG_SCRIPTS: u8 = 8;
/// Follows the tags of the single keys.
const TAG_MANY: u8 = 6;

/// How deep the state of a script may be nested.
const MAX_SCRIPT_DEPTH: usize = 100;

fn top_value_key(value: TopValue) -> Option<BucketKey> {
    Some(match value {
        TopValue::Null => return None,
        TopValue::Bool(v) => BucketKey::Bool(v),
        TopValue::I64(v) => BucketKey::Integer(v),
        TopValue::U64(v) => BucketKey::Unsigned(v),
        TopValue::F64(v) => BucketKey::Float(v),
        TopValue::String(v) => BucketKey::String(v),
    })
}

fn key_top_value(key: Option<BucketKey>) -> TopValue {
    match key {
        None => TopValue::Null,
        Some(BucketKey::Bool(v)) => TopValue::Bool(v),
        Some(BucketKey::Integer(v)) => TopValue::I64(v),
        Some(BucketKey::Unsigned(v)) => TopValue::U64(v),
        Some(BucketKey::Float(v)) => TopValue::F64(v),
        Some(BucketKey::String(v)) => TopValue::String(v),
    }
}

struct Reader<'a> {
    rest: &'a [u8],
    names: Vec<String>,
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> QuorixResult<&'a [u8]> {
        let (head, rest) = self
            .rest
            .split_at_checked(len)
            .ok_or_else(|| damaged("it ends too early"))?;
        self.rest = rest;
        Ok(head)
    }

    fn byte(&mut self) -> QuorixResult<u8> {
        Ok(self.take(1)?[0])
    }

    fn eight(&mut self) -> QuorixResult<u64> {
        let mut raw = [0_u8; 8];
        raw.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(raw))
    }

    fn number(&mut self) -> QuorixResult<u64> {
        let mut out = 0_u64;
        for shift in (0..64).step_by(7) {
            let byte = self.byte()?;
            let bits = u64::from(byte & 0x7f);
            if shift == 63 && bits > 1 {
                break;
            }
            out |= bits << shift;
            if byte & 0x80 == 0 {
                return Ok(out);
            }
        }
        Err(damaged("a number is too long"))
    }

    /// The number of items of a list, each of which has at least `least` bytes. What the rest of
    /// the bytes cannot hold is refused before anything is allocated.
    fn count(&mut self, least: usize) -> QuorixResult<usize> {
        usize::try_from(self.number()?)
            .ok()
            .filter(|&n| n <= self.rest.len() / least)
            .ok_or_else(|| damaged("a list is longer than the bytes"))
    }

    fn signed(&mut self) -> QuorixResult<i64> {
        let raw = self.number()?;
        Ok((raw >> 1) as i64 ^ -((raw & 1) as i64))
    }

    fn float(&mut self) -> QuorixResult<f64> {
        self.eight().map(f64::from_bits)
    }

    fn text(&mut self) -> QuorixResult<String> {
        let len = self.count(1)?;
        core::str::from_utf8(self.take(len)?)
            .map(str::to_owned)
            .map_err(|_| damaged("a text is not UTF-8"))
    }

    fn option<T>(
        &mut self,
        read: impl Fn(&mut Self) -> QuorixResult<T>,
    ) -> QuorixResult<Option<T>> {
        if self.byte()? == 0 {
            return Ok(None);
        }
        read(self).map(Some)
    }

    fn list<T>(
        &mut self,
        least: usize,
        read: impl Fn(&mut Self) -> QuorixResult<T>,
    ) -> QuorixResult<Vec<T>> {
        let len = self.count(least)?;
        (0..len).map(|_| read(self)).collect()
    }

    fn name(&mut self) -> QuorixResult<String> {
        let at = usize::try_from(self.number()?).unwrap_or(usize::MAX);
        if at == self.names.len() {
            let name = self.text()?;
            self.names.push(name);
        }
        self.names
            .get(at)
            .cloned()
            .ok_or_else(|| damaged("a name is missing"))
    }

    fn level(&mut self, depth: usize) -> QuorixResult<Parts> {
        let mut out = Parts::new();
        let len = self.count(3)?;
        // The level below the deepest aggregation is there, but empty.
        if len > 0 && depth > MAX_AGG_DEPTH {
            return Err(damaged("it is nested too deep"));
        }
        for _ in 0..len {
            let name = self.name()?;
            let part = match self.byte()? {
                TAG_BUCKETS => Part::Buckets(self.buckets(depth)?),
                tag => Part::Metric(self.state(tag)?),
            };
            out.insert(name, part);
        }
        Ok(out)
    }

    fn buckets(&mut self, depth: usize) -> QuorixResult<Buckets> {
        Ok(Buckets {
            shards: self.number()?,
            error: self.option(Self::number)?,
            other: self.number()?,
            extra: self.list(8, Self::eight)?,
            list: self.list(4, |input| {
                Ok(Bucket {
                    key: input.key()?,
                    doc_count: input.number()?,
                    aside: input.signed()?,
                    aggs: input.level(depth + 1)?,
                })
            })?,
        })
    }

    fn key(&mut self) -> QuorixResult<Key> {
        match self.byte()? {
            0 => Ok(Key::Place),
            TAG_MANY => self.values().map(Key::Many),
            tag => self.value(tag).map(Key::Value),
        }
    }

    fn value(&mut self, tag: u8) -> QuorixResult<BucketKey> {
        Ok(match tag {
            1 => BucketKey::String(self.text()?),
            2 => BucketKey::Integer(self.signed()?),
            3 => BucketKey::Unsigned(self.number()?),
            4 => BucketKey::Float(self.float()?),
            5 => BucketKey::Bool(self.byte()? != 0),
            _ => return Err(damaged("a key has an unknown type")),
        })
    }

    fn values(&mut self) -> QuorixResult<Vec<Option<BucketKey>>> {
        self.list(1, |input| match input.byte()? {
            0 => Ok(None),
            tag => input.value(tag).map(Some),
        })
    }

    fn row(&mut self) -> QuorixResult<SentRow> {
        let keys = self.values()?;
        let index = self.option(Self::text)?;
        let id = self.text()?;
        let score = self.option(Self::float)?;
        let version = self.option(Self::number)?;
        let seq_no = self.option(Self::number)?;
        let primary_term = self.option(Self::number)?;
        let routing = self.option(Self::text)?;
        let source = self.option(Self::text)?.map(RawJsonSource);
        let mut fields = BTreeMap::new();
        for _ in 0..self.count(2)? {
            let name = self.name()?;
            let values = self.values()?.into_iter().map(key_top_value).collect();
            fields.insert(name, values);
        }
        let nested = self
            .option(Self::text)?
            .map(|text| serde_json::from_str(&text))
            .transpose()
            .map_err(|_| damaged("the place of a nested document is not readable"))?;
        Ok(SentRow {
            keys,
            hit: TopHitEntry {
                index,
                id,
                score,
                version,
                seq_no,
                primary_term,
                routing,
                source,
                fields,
                sort: Vec::new(),
                nested,
            },
        })
    }

    fn script(&mut self, depth: usize) -> QuorixResult<ScriptValue> {
        if depth > MAX_SCRIPT_DEPTH {
            return Err(damaged("the state of a script is nested too deep"));
        }
        Ok(match self.byte()? {
            0 => ScriptValue::Null,
            1 => ScriptValue::String(self.text()?),
            2 => ScriptValue::Int(self.signed()?),
            4 => ScriptValue::Float(self.float()?),
            5 => ScriptValue::Bool(self.byte()? != 0),
            6 => ScriptValue::Array(self.list(1, |input| input.script(depth + 1))?),
            7 => {
                let mut map = BTreeMap::new();
                for _ in 0..self.count(2)? {
                    let name = self.name()?;
                    map.insert(name, self.script(depth + 1)?);
                }
                ScriptValue::Object(map)
            }
            _ => return Err(damaged("a script value has an unknown type")),
        })
    }

    fn state(&mut self, tag: u8) -> QuorixResult<MetricState> {
        Ok(match tag {
            TAG_NUMBERS => MetricState::Numbers {
                count: self.number()?,
                values: self.list(8, Self::float)?,
            },
            TAG_HASHES => MetricState::Hashes(self.list(8, Self::eight)?),
            TAG_REGISTERS => {
                let len = self.count(1)?;
                MetricState::Registers(self.take(len)?.to_vec())
            }
            TAG_DIGESTS => MetricState::Digests {
                value: self.option(Self::float)?,
                shards: self.list(1, |input| {
                    input.list(16, |input| Ok((input.float()?, input.float()?)))
                })?,
            },
            TAG_ROWS => MetricState::Rows {
                total: self.number()?,
                max_score: self.option(Self::float)?,
                rows: self.list(11, Self::row)?,
            },
            TAG_SCRIPTS => MetricState::Scripts(self.list(1, |input| input.script(1))?),
            TAG_HDR => MetricState::Hdr(HdrCounts {
                min: self.float()?,
                max: self.float()?,
                zero: self.number()?,
                positive: self.hdr_side()?,
                negative: self.hdr_side()?,
            }),
            _ => return Err(damaged("an aggregation has an unknown kind")),
        })
    }

    fn hdr_side(&mut self) -> QuorixResult<BTreeMap<(i32, u32), u64>> {
        let buckets = self.list(3, |input| {
            let exp = i32::try_from(input.signed()?);
            let at = u32::try_from(input.number()?);
            match (exp, at) {
                (Ok(exp), Ok(at)) => Ok(((exp, at), input.number()?)),
                _ => Err(damaged("a histogram has an impossible bucket")),
            }
        })?;
        Ok(buckets.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_nan_is_one_key_and_the_zeros_are_two() {
        let bytes = |v: f64| key_bytes(&Key::Value(BucketKey::Float(v)));
        assert_eq!(bytes(f64::NAN), bytes(-f64::NAN));
        assert_eq!(
            bytes(f64::NAN),
            bytes(f64::from_bits(0x7ff8_0000_0000_0001))
        );
        assert_ne!(bytes(0.0), bytes(-0.0));
    }
}
