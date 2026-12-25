//! Language stemmers and normalizers that operate on a UTF-16 style character buffer, written
//! after the behaviour of Lucene 10.6 (`StemmerUtil` helpers included).

mod arabic;
mod brazilian;
mod galician;
mod greek;
mod indic;
mod indic_normalizer;
mod indonesian;
mod light;
mod portuguese;
mod slavic;
mod snowball;

pub use arabic::{arabic_stem, persian_stem};
pub use brazilian::brazilian_stem;
pub use galician::{
    galician_minimal_stem, galician_stem, portuguese_minimal_stem, portuguese_rslp_stem,
};
pub use greek::{greek_lowercase, greek_stem};
pub use indic::{bengali_normalize, bengali_stem, hindi_normalize, hindi_stem};
pub use indic_normalizer::indic_normalize;
pub use indonesian::{indonesian_stem, sorani_stem};
pub use light::{
    NorwegianVariant, english_minimal_stem, english_possessive_stem, finnish_light_stem,
    french_minimal_stem, german_classic_stem, german_minimal_stem, hungarian_light_stem,
    italian_light_stem, norwegian_light_stem, norwegian_minimal_stem, russian_light_stem,
    spanish_light_stem, swedish_light_stem,
};
pub use portuguese::{portuguese_light_stem, romanian_normalize};
pub use slavic::{bulgarian_stem, czech_stem, latvian_stem};
pub use snowball::{
    armenian_stem, basque_stem, catalan_stem, estonian_stem, irish_stem, lithuanian_stem,
};

/// Returns `true` when `s[..len]` ends with `suffix` (the suffix is compared by `char`).
pub(crate) fn ends_with(s: &[char], len: usize, suffix: &str) -> bool {
    let n = suffix.chars().count();
    if n > len {
        return false;
    }
    s[len - n..len].iter().copied().eq(suffix.chars())
}

/// Returns `true` when `s[..len]` starts with `prefix`.
pub(crate) fn starts_with(s: &[char], len: usize, prefix: &str) -> bool {
    let n = prefix.chars().count();
    if n > len {
        return false;
    }
    s[..n].iter().copied().eq(prefix.chars())
}

/// Removes `s[pos]` and returns the new length.
pub(crate) fn delete(s: &mut [char], pos: usize, len: usize) -> usize {
    if pos < len {
        s.copy_within(pos + 1..len, pos);
    }
    len - 1
}

/// Removes `n` characters starting at `pos` and returns the new length.
pub(crate) fn delete_n(s: &mut [char], pos: usize, len: usize, n: usize) -> usize {
    if pos + n < len {
        s.copy_within(pos + n..len, pos);
    }
    len - n
}

/// Applies a buffer stemmer to `word`, returning the stemmed text.
pub fn apply(word: &str, stem: impl FnOnce(&mut Vec<char>, usize) -> usize) -> String {
    let mut buf: Vec<char> = word.chars().collect();
    let len = buf.len();
    let new_len = stem(&mut buf, len);
    buf[..new_len].iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer_stem(stem: fn(&mut [char], usize) -> usize, word: &str) -> String {
        let mut buf: Vec<char> = word.chars().collect();
        let len = buf.len();
        let new_len = stem(&mut buf, len);
        buf[..new_len].iter().collect()
    }

    #[test]
    fn light_stemmers_follow_lucene() {
        assert_eq!(buffer_stem(spanish_light_stem, "canciones"), "cancion");
        assert_eq!(buffer_stem(italian_light_stem, "ragazzi"), "ragazz");
        assert_eq!(buffer_stem(russian_light_stem, "книгами"), "книг");
        assert_eq!(buffer_stem(swedish_light_stem, "flickorna"), "flick");
        assert_eq!(buffer_stem(hungarian_light_stem, "házakban"), "haz");
        assert_eq!(buffer_stem(finnish_light_stem, "kirjoja"), "kirjo");
        assert_eq!(buffer_stem(german_minimal_stem, "kindern"), "kinder");
        assert_eq!(german_classic_stem("Häuser").as_deref(), Some("hau"));
        assert_eq!(german_classic_stem("aufgegeben").as_deref(), Some("aufgeb"));
        assert_eq!(portuguese_rslp_stem("meninos").as_deref(), Some("menin"));
    }

    #[test]
    fn snowball_and_rule_stemmers_follow_lucene() {
        assert_eq!(irish_stem("siopadóireacht").as_deref(), Some("siopadóir"));
        assert_eq!(
            galician_stem("corresponderá").as_deref(),
            Some("correspond")
        );
        assert_eq!(
            buffer_stem(portuguese_light_stem, "quilométricas"),
            "quilometric"
        );
        assert_eq!(buffer_stem(greek_stem, "κουκλα"), "κουκλ");
        assert_eq!(buffer_stem(romanian_normalize, "absenţa"), "absența");
    }
}
