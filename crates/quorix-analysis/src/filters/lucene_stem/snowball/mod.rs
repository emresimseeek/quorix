//! Runtime of the Snowball programs Lucene ships (cursor, slices, `among` tables and groupings)
//! and the programs of the languages that have no stemmer in the `rust-stemmers` crate.

mod armenian;
mod basque;
mod catalan;
mod estonian;
mod irish;
mod lithuanian;

pub use armenian::armenian_stem;
pub use basque::basque_stem;
pub use catalan::catalan_stem;
pub use estonian::estonian_stem;
pub use irish::irish_stem;
pub use lithuanian::lithuanian_stem;

/// One entry of a Snowball `among` table.
pub struct Among {
    s: Vec<char>,
    substring_i: i32,
    result: i32,
}

/// Builds an `among` table from `(text, index of the longest proper suffix entry, result)` rows.
pub fn among(rows: &[(&str, i32, i32)]) -> Vec<Among> {
    rows.iter()
        .map(|&(s, substring_i, result)| Among {
            s: s.chars().collect(),
            substring_i,
            result,
        })
        .collect()
}

/// The string being stemmed and the cursors of a Snowball program.
pub struct Program {
    current: Vec<char>,
    pub cursor: i32,
    pub limit: i32,
    pub limit_backward: i32,
    pub bra: i32,
    pub ket: i32,
}

impl Program {
    pub fn new(word: &str) -> Self {
        let current: Vec<char> = word.chars().collect();
        let len = i32::try_from(current.len()).unwrap_or(i32::MAX);
        Self {
            current,
            cursor: 0,
            limit: len,
            limit_backward: 0,
            bra: 0,
            ket: len,
        }
    }

    /// Length of the text as it is now.
    pub fn length(&self) -> i32 {
        self.current.len() as i32
    }

    /// The text as it is now.
    pub fn current(&self) -> String {
        self.current.iter().collect()
    }

    fn at(&self, i: i32) -> u32 {
        self.current[i as usize] as u32
    }

    fn in_set(s: &[u8], ch: u32, min: u32, max: u32) -> bool {
        if ch > max || ch < min {
            return false;
        }
        let c = ch - min;
        s.get((c >> 3) as usize)
            .is_some_and(|b| u32::from(*b) & (1 << (c & 7)) != 0)
    }

    pub fn in_grouping(&mut self, s: &[u8], min: u32, max: u32) -> bool {
        if self.cursor >= self.limit {
            return false;
        }
        if !Self::in_set(s, self.at(self.cursor), min, max) {
            return false;
        }
        self.cursor += 1;
        true
    }

    pub fn in_grouping_b(&mut self, s: &[u8], min: u32, max: u32) -> bool {
        if self.cursor <= self.limit_backward {
            return false;
        }
        if !Self::in_set(s, self.at(self.cursor - 1), min, max) {
            return false;
        }
        self.cursor -= 1;
        true
    }

    pub fn out_grouping(&mut self, s: &[u8], min: u32, max: u32) -> bool {
        if self.cursor >= self.limit {
            return false;
        }
        if Self::in_set(s, self.at(self.cursor), min, max) {
            return false;
        }
        self.cursor += 1;
        true
    }

    pub fn out_grouping_b(&mut self, s: &[u8], min: u32, max: u32) -> bool {
        if self.cursor <= self.limit_backward {
            return false;
        }
        if Self::in_set(s, self.at(self.cursor - 1), min, max) {
            return false;
        }
        self.cursor -= 1;
        true
    }

    pub fn eq_s(&mut self, s: &str) -> bool {
        let s: Vec<char> = s.chars().collect();
        let n = s.len() as i32;
        if self.limit - self.cursor < n {
            return false;
        }
        for (i, ch) in s.iter().enumerate() {
            if self.current[self.cursor as usize + i] != *ch {
                return false;
            }
        }
        self.cursor += n;
        true
    }

    pub fn eq_s_b(&mut self, s: &str) -> bool {
        let s: Vec<char> = s.chars().collect();
        let n = s.len() as i32;
        if self.cursor - self.limit_backward < n {
            return false;
        }
        let from = (self.cursor - n) as usize;
        for (i, ch) in s.iter().enumerate() {
            if self.current[from + i] != *ch {
                return false;
            }
        }
        self.cursor -= n;
        true
    }

    pub fn find_among(&mut self, v: &[Among]) -> i32 {
        let mut i = 0_i32;
        let mut j = v.len() as i32;
        let c = self.cursor;
        let l = self.limit;
        let mut common_i = 0_i32;
        let mut common_j = 0_i32;
        let mut first_key_inspected = false;
        loop {
            let k = i + ((j - i) >> 1);
            let mut diff = 0_i64;
            let mut common = common_i.min(common_j);
            let w = &v[k as usize];
            for i2 in common as usize..w.s.len() {
                if c + common == l {
                    diff = -1;
                    break;
                }
                diff = i64::from(self.at(c + common)) - i64::from(w.s[i2] as u32);
                if diff != 0 {
                    break;
                }
                common += 1;
            }
            if diff < 0 {
                j = k;
                common_j = common;
            } else {
                i = k;
                common_i = common;
            }
            if j - i <= 1 {
                if i > 0 || j == i || first_key_inspected {
                    break;
                }
                first_key_inspected = true;
            }
        }
        loop {
            let w = &v[i as usize];
            if common_i >= w.s.len() as i32 {
                self.cursor = c + w.s.len() as i32;
                return w.result;
            }
            i = w.substring_i;
            if i < 0 {
                return 0;
            }
        }
    }

    pub fn find_among_b(&mut self, v: &[Among]) -> i32 {
        let mut i = 0_i32;
        let mut j = v.len() as i32;
        let c = self.cursor;
        let lb = self.limit_backward;
        let mut common_i = 0_i32;
        let mut common_j = 0_i32;
        let mut first_key_inspected = false;
        loop {
            let k = i + ((j - i) >> 1);
            let mut diff = 0_i64;
            let mut common = common_i.min(common_j);
            let w = &v[k as usize];
            let mut i2 = w.s.len() as i32 - 1 - common;
            while i2 >= 0 {
                if c - common == lb {
                    diff = -1;
                    break;
                }
                diff = i64::from(self.at(c - 1 - common)) - i64::from(w.s[i2 as usize] as u32);
                if diff != 0 {
                    break;
                }
                common += 1;
                i2 -= 1;
            }
            if diff < 0 {
                j = k;
                common_j = common;
            } else {
                i = k;
                common_i = common;
            }
            if j - i <= 1 {
                if i > 0 || j == i || first_key_inspected {
                    break;
                }
                first_key_inspected = true;
            }
        }
        loop {
            let w = &v[i as usize];
            if common_i >= w.s.len() as i32 {
                self.cursor = c - w.s.len() as i32;
                return w.result;
            }
            i = w.substring_i;
            if i < 0 {
                return 0;
            }
        }
    }

    fn replace_s(&mut self, c_bra: i32, c_ket: i32, s: &str) -> i32 {
        let new: Vec<char> = s.chars().collect();
        let adjustment = new.len() as i32 - (c_ket - c_bra);
        self.current
            .splice(c_bra as usize..c_ket as usize, new);
        self.limit += adjustment;
        if self.cursor >= c_ket {
            self.cursor += adjustment;
        } else if self.cursor > c_bra {
            self.cursor = c_bra;
        }
        adjustment
    }

    pub fn slice_from(&mut self, s: &str) {
        self.replace_s(self.bra, self.ket, s);
    }

    pub fn slice_del(&mut self) {
        self.slice_from("");
    }

    pub fn insert(&mut self, c_bra: i32, c_ket: i32, s: &str) {
        let adjustment = self.replace_s(c_bra, c_ket, s);
        if c_bra <= self.bra {
            self.bra += adjustment;
        }
        if c_bra <= self.ket {
            self.ket += adjustment;
        }
    }
}
