use super::ends_with;

/// Czech light stemmer: case endings, possessives, then a small normalization.
pub fn czech_stem(s: &mut [char], len: usize) -> usize {
    let mut len = czech_remove_case(s, len);
    len = czech_remove_possessives(s, len);
    if len > 0 {
        len = czech_normalize(s, len);
    }
    len
}

fn czech_remove_case(s: &[char], len: usize) -> usize {
    if len > 7 && ends_with(s, len, "atech") {
        return len - 5;
    }
    if len > 6
        && ["ětem", "etem", "atům"]
            .iter()
            .any(|x| ends_with(s, len, x))
    {
        return len - 4;
    }
    if len > 5
        && [
            "ech", "ich", "ích", "ého", "ěmi", "emi", "ému", "ěte", "ete", "ěti", "eti", "ího",
            "iho", "ími", "ímu", "imu", "ách", "ata", "aty", "ých", "ama", "ami", "ové", "ovi",
            "ými",
        ]
        .iter()
        .any(|x| ends_with(s, len, x))
    {
        return len - 3;
    }
    if len > 4
        && [
            "em", "es", "ém", "ím", "ům", "at", "ám", "os", "us", "ým", "mi", "ou",
        ]
        .iter()
        .any(|x| ends_with(s, len, x))
    {
        return len - 2;
    }
    if len > 3
        && matches!(
            s[len - 1],
            'a' | 'e' | 'i' | 'o' | 'u' | 'ů' | 'y' | 'á' | 'é' | 'í' | 'ý' | 'ě'
        )
    {
        return len - 1;
    }
    len
}

fn czech_remove_possessives(s: &[char], len: usize) -> usize {
    if len > 5 && ["ov", "in", "ův"].iter().any(|x| ends_with(s, len, x)) {
        return len - 2;
    }
    len
}

fn czech_normalize(s: &mut [char], len: usize) -> usize {
    if ends_with(s, len, "čt") {
        s[len - 2] = 'c';
        s[len - 1] = 'k';
        return len;
    }
    if ends_with(s, len, "št") {
        s[len - 2] = 's';
        s[len - 1] = 'k';
        return len;
    }
    match s[len - 1] {
        'c' | 'č' => {
            s[len - 1] = 'k';
            return len;
        }
        'z' | 'ž' => {
            s[len - 1] = 'h';
            return len;
        }
        _ => {}
    }
    if len > 1 && s[len - 2] == 'e' {
        s[len - 2] = s[len - 1];
        return len - 1;
    }
    if len > 2 && s[len - 2] == 'ů' {
        s[len - 2] = 'o';
        return len;
    }
    len
}

/// Bulgarian light stemmer.
pub fn bulgarian_stem(s: &mut [char], len: usize) -> usize {
    if len < 4 {
        return len;
    }
    if len > 5 && ends_with(s, len, "ища") {
        return len - 3;
    }
    let mut len = bulgarian_remove_article(s, len);
    len = bulgarian_remove_plural(s, len);
    if len > 3 {
        if ends_with(s, len, "я") {
            len -= 1;
        }
        if ends_with(s, len, "а") || ends_with(s, len, "о") || ends_with(s, len, "е") {
            len -= 1;
        }
    }
    if len > 4 && ends_with(s, len, "ен") {
        s[len - 2] = 'н';
        len -= 1;
    }
    if len > 5 && s[len - 2] == 'ъ' {
        s[len - 2] = s[len - 1];
        len -= 1;
    }
    len
}

fn bulgarian_remove_article(s: &[char], len: usize) -> usize {
    if len > 6 && ends_with(s, len, "ият") {
        return len - 3;
    }
    if len > 5
        && ["ът", "то", "те", "та", "ия"]
            .iter()
            .any(|x| ends_with(s, len, x))
    {
        return len - 2;
    }
    if len > 4 && ends_with(s, len, "ят") {
        return len - 2;
    }
    len
}

fn bulgarian_remove_plural(s: &mut [char], len: usize) -> usize {
    if len > 6 {
        if ends_with(s, len, "овци") || ends_with(s, len, "ове") {
            return len - 3;
        }
        if ends_with(s, len, "еве") {
            s[len - 3] = 'й';
            return len - 2;
        }
    }
    if len > 5 {
        if ends_with(s, len, "ища") {
            return len - 3;
        }
        if ends_with(s, len, "та") {
            return len - 2;
        }
        if ends_with(s, len, "ци") {
            s[len - 2] = 'к';
            return len - 1;
        }
        if ends_with(s, len, "зи") {
            s[len - 2] = 'г';
            return len - 1;
        }
        if s[len - 3] == 'е' && s[len - 1] == 'и' {
            s[len - 3] = 'я';
            return len - 1;
        }
    }
    if len > 4 {
        if ends_with(s, len, "си") {
            s[len - 2] = 'х';
            return len - 1;
        }
        if ends_with(s, len, "и") {
            return len - 1;
        }
    }
    len
}

const LATVIAN_AFFIXES: [(&str, usize, bool); 38] = [
    ("ajiem", 3, false),
    ("ajai", 3, false),
    ("ajam", 2, false),
    ("ajām", 2, false),
    ("ajos", 2, false),
    ("ajās", 2, false),
    ("iem", 2, true),
    ("ajā", 2, false),
    ("ais", 2, false),
    ("ai", 2, false),
    ("ei", 2, false),
    ("ām", 1, false),
    ("am", 1, false),
    ("ēm", 1, false),
    ("īm", 1, false),
    ("im", 1, false),
    ("um", 1, false),
    ("us", 1, true),
    ("as", 1, false),
    ("ās", 1, false),
    ("es", 1, false),
    ("os", 1, true),
    ("ij", 1, false),
    ("īs", 1, false),
    ("ēs", 1, false),
    ("is", 1, false),
    ("ie", 1, false),
    ("u", 1, true),
    ("a", 1, true),
    ("i", 1, true),
    ("e", 1, false),
    ("ā", 1, false),
    ("ē", 1, false),
    ("ī", 1, false),
    ("ū", 1, false),
    ("o", 1, false),
    ("s", 0, false),
    ("š", 0, false),
];

/// Latvian stemmer with palatalization repair.
pub fn latvian_stem(s: &mut [char], len: usize) -> usize {
    let vowels = s[..len]
        .iter()
        .filter(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'ā' | 'ī' | 'ē' | 'ū'))
        .count();
    for (affix, vc, palatalizes) in LATVIAN_AFFIXES {
        let n = affix.chars().count();
        if vowels > vc && len >= n + 3 && ends_with(s, len, affix) {
            let len = len - n;
            return if palatalizes {
                latvian_unpalatalize(s, len)
            } else {
                len
            };
        }
    }
    len
}

fn latvian_unpalatalize(s: &mut [char], mut len: usize) -> usize {
    if s[len] == 'u' {
        if ends_with(s, len, "kš") {
            len += 1;
            s[len - 2] = 's';
            s[len - 1] = 't';
            return len;
        }
        if ends_with(s, len, "ņņ") {
            s[len - 2] = 'n';
            s[len - 1] = 'n';
            return len;
        }
    }
    if ["pj", "bj", "mj", "vj"]
        .iter()
        .any(|x| ends_with(s, len, x))
    {
        return len - 1;
    }
    for (suffix, a, b) in [
        ("šņ", 's', 'n'),
        ("žņ", 'z', 'n'),
        ("šļ", 's', 'l'),
        ("žļ", 'z', 'l'),
        ("ļņ", 'l', 'n'),
        ("ļļ", 'l', 'l'),
    ] {
        if ends_with(s, len, suffix) {
            s[len - 2] = a;
            s[len - 1] = b;
            return len;
        }
    }
    match s[len - 1] {
        'č' => s[len - 1] = 'c',
        'ļ' => s[len - 1] = 'l',
        'ņ' => s[len - 1] = 'n',
        _ => {}
    }
    len
}
