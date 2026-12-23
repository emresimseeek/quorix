use super::{delete_n, ends_with, starts_with};

const REMOVED_KE: u32 = 1;
const REMOVED_PENG: u32 = 2;
const REMOVED_DI: u32 = 4;
const REMOVED_MENG: u32 = 8;
const REMOVED_TER: u32 = 16;
const REMOVED_BER: u32 = 32;
const REMOVED_PE: u32 = 64;

struct Indonesian {
    syllables: usize,
    flags: u32,
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')
}

impl Indonesian {
    fn particle(&mut self, s: &[char], len: usize) -> usize {
        if ["kah", "lah", "pun"].iter().any(|x| ends_with(s, len, x)) {
            self.syllables -= 1;
            return len - 3;
        }
        len
    }

    fn possessive(&mut self, s: &[char], len: usize) -> usize {
        if ends_with(s, len, "ku") || ends_with(s, len, "mu") {
            self.syllables -= 1;
            return len - 2;
        }
        if ends_with(s, len, "nya") {
            self.syllables -= 1;
            return len - 3;
        }
        len
    }

    fn drop_prefix(&mut self, s: &mut [char], len: usize, n: usize, flag: u32) -> usize {
        self.flags |= flag;
        self.syllables -= 1;
        delete_n(s, 0, len, n)
    }

    fn first_order_prefix(&mut self, s: &mut [char], len: usize) -> usize {
        if starts_with(s, len, "meng") {
            return self.drop_prefix(s, len, 4, REMOVED_MENG);
        }
        if starts_with(s, len, "meny") && len > 4 && is_vowel(s[4]) {
            s[3] = 's';
            return self.drop_prefix(s, len, 3, REMOVED_MENG);
        }
        if starts_with(s, len, "men") || starts_with(s, len, "mem") {
            return self.drop_prefix(s, len, 3, REMOVED_MENG);
        }
        if starts_with(s, len, "me") {
            return self.drop_prefix(s, len, 2, REMOVED_MENG);
        }
        if starts_with(s, len, "peng") {
            return self.drop_prefix(s, len, 4, REMOVED_PENG);
        }
        if starts_with(s, len, "peny") && len > 4 && is_vowel(s[4]) {
            s[3] = 's';
            return self.drop_prefix(s, len, 3, REMOVED_PENG);
        }
        if starts_with(s, len, "peny") {
            return self.drop_prefix(s, len, 4, REMOVED_PENG);
        }
        if starts_with(s, len, "pen") && len > 3 && is_vowel(s[3]) {
            s[2] = 't';
            return self.drop_prefix(s, len, 2, REMOVED_PENG);
        }
        if starts_with(s, len, "pen") || starts_with(s, len, "pem") {
            return self.drop_prefix(s, len, 3, REMOVED_PENG);
        }
        if starts_with(s, len, "di") {
            return self.drop_prefix(s, len, 2, REMOVED_DI);
        }
        if starts_with(s, len, "ter") {
            return self.drop_prefix(s, len, 3, REMOVED_TER);
        }
        if starts_with(s, len, "ke") {
            return self.drop_prefix(s, len, 2, REMOVED_KE);
        }
        len
    }

    fn second_order_prefix(&mut self, s: &mut [char], len: usize) -> usize {
        if starts_with(s, len, "ber") {
            return self.drop_prefix(s, len, 3, REMOVED_BER);
        }
        if len == 7 && starts_with(s, len, "belajar") {
            return self.drop_prefix(s, len, 3, REMOVED_BER);
        }
        if starts_with(s, len, "be")
            && len > 4
            && !is_vowel(s[2])
            && s[3] == 'e'
            && s[4] == 'r'
        {
            return self.drop_prefix(s, len, 2, REMOVED_BER);
        }
        if starts_with(s, len, "per") {
            return self.drop_prefix(s, len, 3, 0);
        }
        if len == 7 && starts_with(s, len, "pelajar") {
            return self.drop_prefix(s, len, 3, 0);
        }
        if starts_with(s, len, "pe") {
            return self.drop_prefix(s, len, 2, REMOVED_PE);
        }
        len
    }

    fn suffix(&mut self, s: &[char], len: usize) -> usize {
        let f = self.flags;
        if ends_with(s, len, "kan") && f & (REMOVED_KE | REMOVED_PENG | REMOVED_PE) == 0 {
            self.syllables -= 1;
            return len - 3;
        }
        if ends_with(s, len, "an") && f & (REMOVED_DI | REMOVED_MENG | REMOVED_TER) == 0 {
            self.syllables -= 1;
            return len - 2;
        }
        if ends_with(s, len, "i")
            && !ends_with(s, len, "si")
            && f & (REMOVED_BER | REMOVED_KE | REMOVED_PENG) == 0
        {
            self.syllables -= 1;
            return len - 1;
        }
        len
    }

    fn derivational(&mut self, s: &mut [char], mut len: usize) -> usize {
        let mut old = len;
        if self.syllables > 2 {
            len = self.first_order_prefix(s, len);
        }
        if old != len {
            old = len;
            if self.syllables > 2 {
                len = self.suffix(s, len);
            }
            if old != len && self.syllables > 2 {
                len = self.second_order_prefix(s, len);
            }
        } else {
            if self.syllables > 2 {
                len = self.second_order_prefix(s, len);
            }
            if self.syllables > 2 {
                len = self.suffix(s, len);
            }
        }
        len
    }
}

/// Indonesian stemmer (particles, possessive pronouns, then the derivational affixes).
pub fn indonesian_stem(s: &mut [char], mut len: usize) -> usize {
    let mut st = Indonesian {
        syllables: s[..len].iter().filter(|c| is_vowel(**c)).count(),
        flags: 0,
    };
    if st.syllables > 2 {
        len = st.particle(s, len);
    }
    if st.syllables > 2 {
        len = st.possessive(s, len);
    }
    st.derivational(s, len)
}

/// Sorani (Central Kurdish) stemmer for postpositions, possessives and noun endings.
pub fn sorani_stem(s: &mut [char], mut len: usize) -> usize {
    if len > 5 && ends_with(s, len, "دا") {
        len -= 2;
    } else if len > 4 && ends_with(s, len, "نا") {
        len -= 1;
    } else if len > 6 && ends_with(s, len, "ەوە") {
        len -= 3;
    }
    if len > 6
        && (ends_with(s, len, "مان") || ends_with(s, len, "یان") || ends_with(s, len, "تان"))
    {
        len -= 3;
    }
    let rules: [(usize, &[&str], usize); 17] = [
        (6, &["ێکی"], 3),
        (7, &["یەکی"], 4),
        (5, &["ێک"], 2),
        (6, &["یەک"], 3),
        (6, &["ەکە"], 3),
        (5, &["کە"], 2),
        (7, &["ەکان"], 4),
        (6, &["کان"], 3),
        (7, &["یانی"], 4),
        (6, &["انی"], 3),
        (6, &["یان"], 3),
        (5, &["ان"], 2),
        (7, &["یانە"], 4),
        (6, &["انە"], 3),
        (5, &["ایە", "ەیە"], 2),
        (4, &["ە"], 1),
        (4, &["ی"], 1),
    ];
    for (min, suffixes, cut) in rules {
        if len > min && suffixes.iter().any(|x| ends_with(s, len, x)) {
            return len - cut;
        }
    }
    len
}
