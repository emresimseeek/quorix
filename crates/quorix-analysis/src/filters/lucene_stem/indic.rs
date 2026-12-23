use super::{delete, ends_with};

fn bengali_table() -> &'static [(usize, usize, &'static [&'static str])] {
    &[
        (
            9,
            8,
            &[
                "\u{9BF}\u{9DF}\u{9BE}\u{99B}\u{9BF}\u{9B2}\u{9BE}\u{9AE}",
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}\u{9BF}\u{9B2}\u{9BE}\u{9AE}",
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}\u{9BF}\u{9B2}\u{9C7}\u{9A8}",
                "\u{987}\u{9A4}\u{9C7}\u{99B}\u{9BF}\u{9B2}\u{9C7}\u{9A8}",
                "\u{9BF}\u{9DF}\u{9BE}\u{99B}\u{9BF}\u{9B2}\u{9C7}\u{9A8}",
                "\u{987}\u{9DF}\u{9BE}\u{99B}\u{9BF}\u{9B2}\u{9C7}\u{9A8}",
            ],
        ),
        (
            8,
            7,
            &[
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}\u{9BF}\u{9B2}\u{9BF}",
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}\u{9BF}\u{9B2}\u{9C7}",
                "\u{9BF}\u{9DF}\u{9BE}\u{99B}\u{9BF}\u{9B2}\u{9BE}",
                "\u{9BF}\u{9DF}\u{9BE}\u{99B}\u{9BF}\u{9B2}\u{9C7}",
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}\u{9BF}\u{9B2}\u{9BE}",
                "\u{9BF}\u{9DF}\u{9BE}\u{99B}\u{9BF}\u{9B2}\u{9BF}",
                "\u{9DF}\u{9C7}\u{9A6}\u{9C7}\u{9B0}\u{995}\u{9C7}",
            ],
        ),
        (
            7,
            6,
            &[
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}\u{9BF}\u{9B8}",
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}\u{9C7}\u{9A8}",
                "\u{9BF}\u{9DF}\u{9BE}\u{99B}\u{9BF}\u{9B8}",
                "\u{9BF}\u{9DF}\u{9BE}\u{99B}\u{9C7}\u{9A8}",
                "\u{9C7}\u{99B}\u{9BF}\u{9B2}\u{9BE}\u{9AE}",
                "\u{9C7}\u{99B}\u{9BF}\u{9B2}\u{9C7}\u{9A8}",
                "\u{9C7}\u{9A6}\u{9C7}\u{9B0}\u{995}\u{9C7}",
            ],
        ),
        (
            6,
            5,
            &[
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}\u{9BF}",
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}\u{9BE}",
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}\u{9C7}",
                "\u{99B}\u{9BF}\u{9B2}\u{9BE}\u{9AE}",
                "\u{99B}\u{9BF}\u{9B2}\u{9C7}\u{9A8}",
                "\u{9BF}\u{9DF}\u{9BE}\u{99B}\u{9BF}",
                "\u{9BF}\u{9DF}\u{9BE}\u{99B}\u{9BE}",
                "\u{9BF}\u{9DF}\u{9BE}\u{99B}\u{9C7}",
                "\u{9C7}\u{99B}\u{9BF}\u{9B2}\u{9C7}",
                "\u{9C7}\u{99B}\u{9BF}\u{9B2}\u{9BE}",
                "\u{9DF}\u{9C7}\u{9A6}\u{9C7}\u{9B0}",
                "\u{9A6}\u{9C7}\u{9B0}\u{995}\u{9C7}",
            ],
        ),
        (
            5,
            4,
            &[
                "\u{9BF}\u{9B2}\u{9BE}\u{9AE}",
                "\u{9BF}\u{9B2}\u{9C7}\u{9A8}",
                "\u{9BF}\u{9A4}\u{9BE}\u{9AE}",
                "\u{9BF}\u{9A4}\u{9C7}\u{9A8}",
                "\u{9BF}\u{9AC}\u{9C7}\u{9A8}",
                "\u{99B}\u{9BF}\u{9B2}\u{9BF}",
                "\u{99B}\u{9BF}\u{9B2}\u{9C7}",
                "\u{99B}\u{9BF}\u{9B2}\u{9BE}",
                "\u{9A4}\u{9C7}\u{99B}\u{9C7}",
                "\u{9BF}\u{9A4}\u{9C7}\u{99B}",
                "\u{996}\u{9BE}\u{9A8}\u{9BE}",
                "\u{996}\u{9BE}\u{9A8}\u{9BF}",
                "\u{997}\u{9C1}\u{9B2}\u{9CB}",
                "\u{997}\u{9C1}\u{9B2}\u{9BF}",
                "\u{9DF}\u{9C7}\u{9B0}\u{9BE}",
                "\u{9C7}\u{9A6}\u{9C7}\u{9B0}",
            ],
        ),
        (
            4,
            3,
            &[
                "\u{9B2}\u{9BE}\u{9AE}",
                "\u{9BF}\u{9B2}\u{9BF}",
                "\u{987}\u{9B2}\u{9BF}",
                "\u{9BF}\u{9B2}\u{9C7}",
                "\u{987}\u{9B2}\u{9C7}",
                "\u{9B2}\u{9C7}\u{9A8}",
                "\u{9BF}\u{9B2}\u{9BE}",
                "\u{987}\u{9B2}\u{9BE}",
                "\u{9A4}\u{9BE}\u{9AE}",
                "\u{9BF}\u{9A4}\u{9BF}",
                "\u{987}\u{9A4}\u{9BF}",
                "\u{9BF}\u{9A4}\u{9C7}",
                "\u{987}\u{9A4}\u{9C7}",
                "\u{9A4}\u{9C7}\u{9A8}",
                "\u{9BF}\u{9A4}\u{9BE}",
                "\u{9BF}\u{9AC}\u{9BE}",
                "\u{987}\u{9AC}\u{9BE}",
                "\u{9BF}\u{9AC}\u{9BF}",
                "\u{987}\u{9AC}\u{9BF}",
                "\u{9AC}\u{9C7}\u{9A8}",
                "\u{9BF}\u{9AC}\u{9C7}",
                "\u{987}\u{9AC}\u{9C7}",
                "\u{99B}\u{9C7}\u{9A8}",
                "\u{9DF}\u{9CB}\u{9A8}",
                "\u{9DF}\u{9C7}\u{9B0}",
                "\u{9C7}\u{9B0}\u{9BE}",
                "\u{9A6}\u{9C7}\u{9B0}",
            ],
        ),
        (
            3,
            2,
            &[
                "\u{9BF}\u{9B8}",
                "\u{9C7}\u{9A8}",
                "\u{9B2}\u{9BF}",
                "\u{9B2}\u{9C7}",
                "\u{9B2}\u{9BE}",
                "\u{9A4}\u{9BF}",
                "\u{9A4}\u{9C7}",
                "\u{9A4}\u{9BE}",
                "\u{9AC}\u{9BF}",
                "\u{9AC}\u{9C7}",
                "\u{9AC}\u{9BE}",
                "\u{99B}\u{9BF}",
                "\u{99B}\u{9BE}",
                "\u{99B}\u{9C7}",
                "\u{9C1}\u{9A8}",
                "\u{9C1}\u{995}",
                "\u{99F}\u{9BE}",
                "\u{99F}\u{9BF}",
                "\u{9A8}\u{9BF}",
                "\u{9C7}\u{9B0}",
                "\u{9A4}\u{9C7}",
                "\u{9B0}\u{9BE}",
                "\u{995}\u{9C7}",
            ],
        ),
        (
            2,
            1,
            &[
                "\u{9BF}", "\u{9C0}", "\u{9BE}", "\u{9CB}", "\u{9C7}", "\u{9AC}", "\u{9A4}",
            ],
        ),
    ]
}

fn hindi_table() -> &'static [(usize, usize, &'static [&'static str])] {
    &[
        (
            6,
            5,
            &[
                "\u{93E}\u{90F}\u{902}\u{917}\u{940}",
                "\u{93E}\u{90F}\u{902}\u{917}\u{947}",
                "\u{93E}\u{90A}\u{902}\u{917}\u{940}",
                "\u{93E}\u{90A}\u{902}\u{917}\u{93E}",
                "\u{93E}\u{907}\u{92F}\u{93E}\u{901}",
                "\u{93E}\u{907}\u{92F}\u{94B}\u{902}",
                "\u{93E}\u{907}\u{92F}\u{93E}\u{902}",
            ],
        ),
        (
            5,
            4,
            &[
                "\u{93E}\u{90F}\u{917}\u{940}",
                "\u{93E}\u{90F}\u{917}\u{93E}",
                "\u{93E}\u{913}\u{917}\u{940}",
                "\u{93E}\u{913}\u{917}\u{947}",
                "\u{90F}\u{902}\u{917}\u{940}",
                "\u{947}\u{902}\u{917}\u{940}",
                "\u{90F}\u{902}\u{917}\u{947}",
                "\u{947}\u{902}\u{917}\u{947}",
                "\u{942}\u{902}\u{917}\u{940}",
                "\u{942}\u{902}\u{917}\u{93E}",
                "\u{93E}\u{924}\u{940}\u{902}",
                "\u{928}\u{93E}\u{913}\u{902}",
                "\u{928}\u{93E}\u{90F}\u{902}",
                "\u{924}\u{93E}\u{913}\u{902}",
                "\u{924}\u{93E}\u{90F}\u{902}",
                "\u{93F}\u{92F}\u{93E}\u{901}",
                "\u{93F}\u{92F}\u{94B}\u{902}",
                "\u{93F}\u{92F}\u{93E}\u{902}",
            ],
        ),
        (
            4,
            3,
            &[
                "\u{93E}\u{915}\u{930}",
                "\u{93E}\u{907}\u{90F}",
                "\u{93E}\u{908}\u{902}",
                "\u{93E}\u{92F}\u{93E}",
                "\u{947}\u{917}\u{940}",
                "\u{947}\u{917}\u{93E}",
                "\u{94B}\u{917}\u{940}",
                "\u{94B}\u{917}\u{947}",
                "\u{93E}\u{928}\u{947}",
                "\u{93E}\u{928}\u{93E}",
                "\u{93E}\u{924}\u{947}",
                "\u{93E}\u{924}\u{940}",
                "\u{93E}\u{924}\u{93E}",
                "\u{924}\u{940}\u{902}",
                "\u{93E}\u{913}\u{902}",
                "\u{93E}\u{90F}\u{902}",
                "\u{941}\u{913}\u{902}",
                "\u{941}\u{90F}\u{902}",
                "\u{941}\u{906}\u{902}",
            ],
        ),
        (
            3,
            2,
            &[
                "\u{915}\u{930}",
                "\u{93E}\u{913}",
                "\u{93F}\u{90F}",
                "\u{93E}\u{908}",
                "\u{93E}\u{90F}",
                "\u{928}\u{947}",
                "\u{928}\u{940}",
                "\u{928}\u{93E}",
                "\u{924}\u{947}",
                "\u{940}\u{902}",
                "\u{924}\u{940}",
                "\u{924}\u{93E}",
                "\u{93E}\u{901}",
                "\u{93E}\u{902}",
                "\u{94B}\u{902}",
                "\u{947}\u{902}",
            ],
        ),
        (
            2,
            1,
            &[
                "\u{94B}", "\u{947}", "\u{942}", "\u{941}", "\u{940}", "\u{93F}", "\u{93E}",
            ],
        ),
    ]
}

fn table_stem(table: &[(usize, usize, &[&str])], buffer: &[char], len: usize) -> usize {
    for &(min_len, cut, suffixes) in table {
        if len > min_len && suffixes.iter().any(|s| ends_with(buffer, len, s)) {
            return len - cut;
        }
    }
    len
}

/// Bengali light stemmer (longest suffix groups first).
pub fn bengali_stem(buffer: &mut [char], len: usize) -> usize {
    table_stem(bengali_table(), buffer, len)
}

/// Hindi light stemmer (longest suffix groups first).
pub fn hindi_stem(buffer: &mut [char], len: usize) -> usize {
    table_stem(hindi_table(), buffer, len)
}

/// Bengali character normalization: drops chandrabindu, folds long vowel signs, sibilants and
/// the khanda ta, and resolves ya/ba phala conjuncts.
pub fn bengali_normalize(s: &mut [char], mut len: usize) -> usize {
    let mut i = 0usize;
    while i < len {
        match s[i] {
            '\u{981}' => {
                len = delete(s, i, len);
                i = i.wrapping_sub(1);
            }
            '\u{9C0}' => s[i] = '\u{9BF}',
            '\u{9C2}' => s[i] = '\u{9C1}',
            '\u{995}' => {
                if i + 2 < len && s[i + 1] == '\u{9CD}' && s[i + 2] == '\u{9BF}' {
                    if i == 0 {
                        s[i] = '\u{996}';
                        len = delete(s, i + 2, len);
                        len = delete(s, i + 1, len);
                    } else {
                        s[i + 1] = '\u{996}';
                        len = delete(s, i + 2, len);
                    }
                }
            }
            '\u{999}' => s[i] = '\u{982}',
            '\u{9AF}' => {
                if i == 2 && s[i - 1] == '\u{9CD}' {
                    s[i - 1] = '\u{9C7}';
                    if i + 1 < len && s[i + 1] == '\u{9BE}' {
                        len = delete(s, i + 1, len);
                    }
                    len = delete(s, i, len);
                    i = i.wrapping_sub(1);
                } else if i >= 1 && s[i - 1] == '\u{9CD}' {
                    len = delete(s, i, len);
                    len = delete(s, i - 1, len);
                    i = i.wrapping_sub(2);
                }
            }
            '\u{9AC}' => {
                if (i >= 1 && s[i - 1] != '\u{9CD}') || i == 0 {
                    // plain ba
                } else if i == 2 || (i >= 5 && s[i - 3] == '\u{9CD}') {
                    len = delete(s, i, len);
                    len = delete(s, i - 1, len);
                    i = i.wrapping_sub(2);
                } else if i >= 2 {
                    s[i - 1] = s[i - 2];
                    len = delete(s, i, len);
                    i = i.wrapping_sub(1);
                }
            }
            '\u{983}' => {
                if i + 1 == len {
                    if len <= 3 {
                        s[i] = '\u{9B9}';
                    } else {
                        len = delete(s, i, len);
                    }
                } else {
                    s[i] = s[i + 1];
                }
            }
            '\u{9B6}' | '\u{9B7}' => s[i] = '\u{9B8}',
            '\u{9A3}' => s[i] = '\u{9A8}',
            '\u{9DC}' | '\u{9DD}' => s[i] = '\u{9B0}',
            '\u{9CE}' => s[i] = '\u{9A4}',
            _ => {}
        }
        i = i.wrapping_add(1);
    }
    len
}

/// Hindi character normalization: nukta, virama and joiner removal, vowel shortening.
pub fn hindi_normalize(s: &mut [char], mut len: usize) -> usize {
    let mut i = 0usize;
    while i < len {
        match s[i] {
            '\u{928}' => {
                if i + 1 < len && s[i + 1] == '\u{94D}' {
                    s[i] = '\u{902}';
                    len = delete(s, i + 1, len);
                }
            }
            '\u{93C}' | '\u{200D}' | '\u{200C}' | '\u{94D}' => {
                len = delete(s, i, len);
                i = i.wrapping_sub(1);
            }
            c => {
                if let Some(mapped) = hindi_map(c) {
                    s[i] = mapped;
                }
            }
        }
        i = i.wrapping_add(1);
    }
    len
}

fn hindi_map(c: char) -> Option<char> {
    Some(match c {
        '\u{901}' => '\u{902}',
        '\u{929}' => '\u{928}',
        '\u{931}' => '\u{930}',
        '\u{934}' => '\u{933}',
        '\u{958}' => '\u{915}',
        '\u{959}' => '\u{916}',
        '\u{95A}' => '\u{917}',
        '\u{95B}' => '\u{91C}',
        '\u{95C}' => '\u{921}',
        '\u{95D}' => '\u{922}',
        '\u{95E}' => '\u{92B}',
        '\u{95F}' => '\u{92F}',
        '\u{945}' | '\u{946}' | '\u{948}' => '\u{947}',
        '\u{949}' | '\u{94A}' | '\u{94C}' => '\u{94B}',
        '\u{90D}' | '\u{90E}' | '\u{910}' => '\u{90F}',
        '\u{911}' | '\u{912}' | '\u{914}' => '\u{913}',
        '\u{972}' | '\u{906}' => '\u{905}',
        '\u{908}' => '\u{907}',
        '\u{90A}' => '\u{909}',
        '\u{960}' => '\u{90B}',
        '\u{961}' => '\u{90C}',
        '\u{940}' => '\u{93F}',
        '\u{942}' => '\u{941}',
        '\u{944}' => '\u{943}',
        '\u{963}' => '\u{962}',
        _ => return None,
    })
}
