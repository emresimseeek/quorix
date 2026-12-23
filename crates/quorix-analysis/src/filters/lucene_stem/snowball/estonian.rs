//! Snowball `Estonian` stemmer, following the program Lucene 10.6 ships for it.

#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    unused_parens,
    unused_assignments,
    unused_mut,
    unused_variables,
    unreachable_code,
    unused_labels,
    non_snake_case
)]

use std::sync::LazyLock;

use super::{Among, Program, among};

static A_0: LazyLock<Vec<Among>> = LazyLock::new(|| among(&[("gi", -1, 1), ("ki", -1, 2)]));

static A_1: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("da", -1, 3),
        ("mata", -1, 1),
        ("b", -1, 3),
        ("ksid", -1, 1),
        ("nuksid", 3, 1),
        ("me", -1, 3),
        ("sime", 5, 1),
        ("ksime", 6, 1),
        ("nuksime", 7, 1),
        ("akse", -1, 2),
        ("dakse", 9, 1),
        ("takse", 9, 1),
        ("site", -1, 1),
        ("ksite", 12, 1),
        ("nuksite", 13, 1),
        ("n", -1, 3),
        ("sin", 15, 1),
        ("ksin", 16, 1),
        ("nuksin", 17, 1),
        ("daks", -1, 1),
        ("taks", -1, 1),
    ])
});

static A_2: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("aa", -1, -1),
        ("ee", -1, -1),
        ("ii", -1, -1),
        ("oo", -1, -1),
        ("uu", -1, -1),
        ("\u{00E4}\u{00E4}", -1, -1),
        ("\u{00F5}\u{00F5}", -1, -1),
        ("\u{00F6}\u{00F6}", -1, -1),
        ("\u{00FC}\u{00FC}", -1, -1),
    ])
});

static A_3: LazyLock<Vec<Among>> = LazyLock::new(|| among(&[("i", -1, 1)]));

static A_4: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("lane", -1, 1),
        ("line", -1, 3),
        ("mine", -1, 2),
        ("lasse", -1, 1),
        ("lisse", -1, 3),
        ("misse", -1, 2),
        ("lasi", -1, 1),
        ("lisi", -1, 3),
        ("misi", -1, 2),
        ("last", -1, 1),
        ("list", -1, 3),
        ("mist", -1, 2),
    ])
});

static A_5: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("ga", -1, 1),
        ("ta", -1, 1),
        ("le", -1, 1),
        ("sse", -1, 1),
        ("l", -1, 1),
        ("s", -1, 1),
        ("ks", 5, 1),
        ("t", -1, 2),
        ("lt", 7, 1),
        ("st", 7, 1),
    ])
});

static A_6: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("", -1, 2),
        ("las", 0, 1),
        ("lis", 0, 1),
        ("mis", 0, 1),
        ("t", 0, -1),
    ])
});

static A_7: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("d", -1, 4),
        ("sid", 0, 2),
        ("de", -1, 4),
        ("ikkude", 2, 1),
        ("ike", -1, 1),
        ("ikke", -1, 1),
        ("te", -1, 3),
    ])
});

static A_8: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("va", -1, -1),
        ("du", -1, -1),
        ("nu", -1, -1),
        ("tu", -1, -1),
    ])
});

static A_9: LazyLock<Vec<Among>> =
    LazyLock::new(|| among(&[("kk", -1, 1), ("pp", -1, 2), ("tt", -1, 3)]));

static A_10: LazyLock<Vec<Among>> =
    LazyLock::new(|| among(&[("ma", -1, 2), ("mai", -1, 1), ("m", -1, 1)]));

static A_11: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("joob", -1, 1),
        ("jood", -1, 1),
        ("joodakse", 1, 1),
        ("jooma", -1, 1),
        ("joomata", 3, 1),
        ("joome", -1, 1),
        ("joon", -1, 1),
        ("joote", -1, 1),
        ("joovad", -1, 1),
        ("juua", -1, 1),
        ("juuakse", 9, 1),
        ("j\u{00E4}i", -1, 12),
        ("j\u{00E4}id", 11, 12),
        ("j\u{00E4}ime", 11, 12),
        ("j\u{00E4}in", 11, 12),
        ("j\u{00E4}ite", 11, 12),
        ("j\u{00E4}\u{00E4}b", -1, 12),
        ("j\u{00E4}\u{00E4}d", -1, 12),
        ("j\u{00E4}\u{00E4}da", 17, 12),
        ("j\u{00E4}\u{00E4}dakse", 18, 12),
        ("j\u{00E4}\u{00E4}di", 17, 12),
        ("j\u{00E4}\u{00E4}ks", -1, 12),
        ("j\u{00E4}\u{00E4}ksid", 21, 12),
        ("j\u{00E4}\u{00E4}ksime", 21, 12),
        ("j\u{00E4}\u{00E4}ksin", 21, 12),
        ("j\u{00E4}\u{00E4}ksite", 21, 12),
        ("j\u{00E4}\u{00E4}ma", -1, 12),
        ("j\u{00E4}\u{00E4}mata", 26, 12),
        ("j\u{00E4}\u{00E4}me", -1, 12),
        ("j\u{00E4}\u{00E4}n", -1, 12),
        ("j\u{00E4}\u{00E4}te", -1, 12),
        ("j\u{00E4}\u{00E4}vad", -1, 12),
        ("j\u{00F5}i", -1, 1),
        ("j\u{00F5}id", 32, 1),
        ("j\u{00F5}ime", 32, 1),
        ("j\u{00F5}in", 32, 1),
        ("j\u{00F5}ite", 32, 1),
        ("keeb", -1, 4),
        ("keed", -1, 4),
        ("keedakse", 38, 4),
        ("keeks", -1, 4),
        ("keeksid", 40, 4),
        ("keeksime", 40, 4),
        ("keeksin", 40, 4),
        ("keeksite", 40, 4),
        ("keema", -1, 4),
        ("keemata", 45, 4),
        ("keeme", -1, 4),
        ("keen", -1, 4),
        ("kees", -1, 4),
        ("keeta", -1, 4),
        ("keete", -1, 4),
        ("keevad", -1, 4),
        ("k\u{00E4}ia", -1, 8),
        ("k\u{00E4}iakse", 53, 8),
        ("k\u{00E4}ib", -1, 8),
        ("k\u{00E4}id", -1, 8),
        ("k\u{00E4}idi", 56, 8),
        ("k\u{00E4}iks", -1, 8),
        ("k\u{00E4}iksid", 58, 8),
        ("k\u{00E4}iksime", 58, 8),
        ("k\u{00E4}iksin", 58, 8),
        ("k\u{00E4}iksite", 58, 8),
        ("k\u{00E4}ima", -1, 8),
        ("k\u{00E4}imata", 63, 8),
        ("k\u{00E4}ime", -1, 8),
        ("k\u{00E4}in", -1, 8),
        ("k\u{00E4}is", -1, 8),
        ("k\u{00E4}ite", -1, 8),
        ("k\u{00E4}ivad", -1, 8),
        ("laob", -1, 16),
        ("laod", -1, 16),
        ("laoks", -1, 16),
        ("laoksid", 72, 16),
        ("laoksime", 72, 16),
        ("laoksin", 72, 16),
        ("laoksite", 72, 16),
        ("laome", -1, 16),
        ("laon", -1, 16),
        ("laote", -1, 16),
        ("laovad", -1, 16),
        ("loeb", -1, 14),
        ("loed", -1, 14),
        ("loeks", -1, 14),
        ("loeksid", 83, 14),
        ("loeksime", 83, 14),
        ("loeksin", 83, 14),
        ("loeksite", 83, 14),
        ("loeme", -1, 14),
        ("loen", -1, 14),
        ("loete", -1, 14),
        ("loevad", -1, 14),
        ("loob", -1, 7),
        ("lood", -1, 7),
        ("loodi", 93, 7),
        ("looks", -1, 7),
        ("looksid", 95, 7),
        ("looksime", 95, 7),
        ("looksin", 95, 7),
        ("looksite", 95, 7),
        ("looma", -1, 7),
        ("loomata", 100, 7),
        ("loome", -1, 7),
        ("loon", -1, 7),
        ("loote", -1, 7),
        ("loovad", -1, 7),
        ("luua", -1, 7),
        ("luuakse", 106, 7),
        ("l\u{00F5}i", -1, 6),
        ("l\u{00F5}id", 108, 6),
        ("l\u{00F5}ime", 108, 6),
        ("l\u{00F5}in", 108, 6),
        ("l\u{00F5}ite", 108, 6),
        ("l\u{00F6}\u{00F6}b", -1, 5),
        ("l\u{00F6}\u{00F6}d", -1, 5),
        ("l\u{00F6}\u{00F6}dakse", 114, 5),
        ("l\u{00F6}\u{00F6}di", 114, 5),
        ("l\u{00F6}\u{00F6}ks", -1, 5),
        ("l\u{00F6}\u{00F6}ksid", 117, 5),
        ("l\u{00F6}\u{00F6}ksime", 117, 5),
        ("l\u{00F6}\u{00F6}ksin", 117, 5),
        ("l\u{00F6}\u{00F6}ksite", 117, 5),
        ("l\u{00F6}\u{00F6}ma", -1, 5),
        ("l\u{00F6}\u{00F6}mata", 122, 5),
        ("l\u{00F6}\u{00F6}me", -1, 5),
        ("l\u{00F6}\u{00F6}n", -1, 5),
        ("l\u{00F6}\u{00F6}te", -1, 5),
        ("l\u{00F6}\u{00F6}vad", -1, 5),
        ("l\u{00FC}\u{00FC}a", -1, 5),
        ("l\u{00FC}\u{00FC}akse", 128, 5),
        ("m\u{00FC}\u{00FC}a", -1, 13),
        ("m\u{00FC}\u{00FC}akse", 130, 13),
        ("m\u{00FC}\u{00FC}b", -1, 13),
        ("m\u{00FC}\u{00FC}d", -1, 13),
        ("m\u{00FC}\u{00FC}di", 133, 13),
        ("m\u{00FC}\u{00FC}ks", -1, 13),
        ("m\u{00FC}\u{00FC}ksid", 135, 13),
        ("m\u{00FC}\u{00FC}ksime", 135, 13),
        ("m\u{00FC}\u{00FC}ksin", 135, 13),
        ("m\u{00FC}\u{00FC}ksite", 135, 13),
        ("m\u{00FC}\u{00FC}ma", -1, 13),
        ("m\u{00FC}\u{00FC}mata", 140, 13),
        ("m\u{00FC}\u{00FC}me", -1, 13),
        ("m\u{00FC}\u{00FC}n", -1, 13),
        ("m\u{00FC}\u{00FC}s", -1, 13),
        ("m\u{00FC}\u{00FC}te", -1, 13),
        ("m\u{00FC}\u{00FC}vad", -1, 13),
        ("n\u{00E4}eb", -1, 18),
        ("n\u{00E4}ed", -1, 18),
        ("n\u{00E4}eks", -1, 18),
        ("n\u{00E4}eksid", 149, 18),
        ("n\u{00E4}eksime", 149, 18),
        ("n\u{00E4}eksin", 149, 18),
        ("n\u{00E4}eksite", 149, 18),
        ("n\u{00E4}eme", -1, 18),
        ("n\u{00E4}en", -1, 18),
        ("n\u{00E4}ete", -1, 18),
        ("n\u{00E4}evad", -1, 18),
        ("n\u{00E4}gema", -1, 18),
        ("n\u{00E4}gemata", 158, 18),
        ("n\u{00E4}ha", -1, 18),
        ("n\u{00E4}hakse", 160, 18),
        ("n\u{00E4}hti", -1, 18),
        ("p\u{00F5}eb", -1, 15),
        ("p\u{00F5}ed", -1, 15),
        ("p\u{00F5}eks", -1, 15),
        ("p\u{00F5}eksid", 165, 15),
        ("p\u{00F5}eksime", 165, 15),
        ("p\u{00F5}eksin", 165, 15),
        ("p\u{00F5}eksite", 165, 15),
        ("p\u{00F5}eme", -1, 15),
        ("p\u{00F5}en", -1, 15),
        ("p\u{00F5}ete", -1, 15),
        ("p\u{00F5}evad", -1, 15),
        ("saab", -1, 2),
        ("saad", -1, 2),
        ("saada", 175, 2),
        ("saadakse", 176, 2),
        ("saadi", 175, 2),
        ("saaks", -1, 2),
        ("saaksid", 179, 2),
        ("saaksime", 179, 2),
        ("saaksin", 179, 2),
        ("saaksite", 179, 2),
        ("saama", -1, 2),
        ("saamata", 184, 2),
        ("saame", -1, 2),
        ("saan", -1, 2),
        ("saate", -1, 2),
        ("saavad", -1, 2),
        ("sai", -1, 2),
        ("said", 190, 2),
        ("saime", 190, 2),
        ("sain", 190, 2),
        ("saite", 190, 2),
        ("s\u{00F5}i", -1, 9),
        ("s\u{00F5}id", 195, 9),
        ("s\u{00F5}ime", 195, 9),
        ("s\u{00F5}in", 195, 9),
        ("s\u{00F5}ite", 195, 9),
        ("s\u{00F6}\u{00F6}b", -1, 9),
        ("s\u{00F6}\u{00F6}d", -1, 9),
        ("s\u{00F6}\u{00F6}dakse", 201, 9),
        ("s\u{00F6}\u{00F6}di", 201, 9),
        ("s\u{00F6}\u{00F6}ks", -1, 9),
        ("s\u{00F6}\u{00F6}ksid", 204, 9),
        ("s\u{00F6}\u{00F6}ksime", 204, 9),
        ("s\u{00F6}\u{00F6}ksin", 204, 9),
        ("s\u{00F6}\u{00F6}ksite", 204, 9),
        ("s\u{00F6}\u{00F6}ma", -1, 9),
        ("s\u{00F6}\u{00F6}mata", 209, 9),
        ("s\u{00F6}\u{00F6}me", -1, 9),
        ("s\u{00F6}\u{00F6}n", -1, 9),
        ("s\u{00F6}\u{00F6}te", -1, 9),
        ("s\u{00F6}\u{00F6}vad", -1, 9),
        ("s\u{00FC}\u{00FC}a", -1, 9),
        ("s\u{00FC}\u{00FC}akse", 215, 9),
        ("teeb", -1, 17),
        ("teed", -1, 17),
        ("teeks", -1, 17),
        ("teeksid", 219, 17),
        ("teeksime", 219, 17),
        ("teeksin", 219, 17),
        ("teeksite", 219, 17),
        ("teeme", -1, 17),
        ("teen", -1, 17),
        ("teete", -1, 17),
        ("teevad", -1, 17),
        ("tegema", -1, 17),
        ("tegemata", 228, 17),
        ("teha", -1, 17),
        ("tehakse", 230, 17),
        ("tehti", -1, 17),
        ("toob", -1, 10),
        ("tood", -1, 10),
        ("toodi", 234, 10),
        ("tooks", -1, 10),
        ("tooksid", 236, 10),
        ("tooksime", 236, 10),
        ("tooksin", 236, 10),
        ("tooksite", 236, 10),
        ("tooma", -1, 10),
        ("toomata", 241, 10),
        ("toome", -1, 10),
        ("toon", -1, 10),
        ("toote", -1, 10),
        ("toovad", -1, 10),
        ("tuua", -1, 10),
        ("tuuakse", 247, 10),
        ("t\u{00F5}i", -1, 10),
        ("t\u{00F5}id", 249, 10),
        ("t\u{00F5}ime", 249, 10),
        ("t\u{00F5}in", 249, 10),
        ("t\u{00F5}ite", 249, 10),
        ("viia", -1, 3),
        ("viiakse", 254, 3),
        ("viib", -1, 3),
        ("viid", -1, 3),
        ("viidi", 257, 3),
        ("viiks", -1, 3),
        ("viiksid", 259, 3),
        ("viiksime", 259, 3),
        ("viiksin", 259, 3),
        ("viiksite", 259, 3),
        ("viima", -1, 3),
        ("viimata", 264, 3),
        ("viime", -1, 3),
        ("viin", -1, 3),
        ("viisime", -1, 3),
        ("viisin", -1, 3),
        ("viisite", -1, 3),
        ("viite", -1, 3),
        ("viivad", -1, 3),
        ("v\u{00F5}ib", -1, 11),
        ("v\u{00F5}id", -1, 11),
        ("v\u{00F5}ida", 274, 11),
        ("v\u{00F5}idakse", 275, 11),
        ("v\u{00F5}idi", 274, 11),
        ("v\u{00F5}iks", -1, 11),
        ("v\u{00F5}iksid", 278, 11),
        ("v\u{00F5}iksime", 278, 11),
        ("v\u{00F5}iksin", 278, 11),
        ("v\u{00F5}iksite", 278, 11),
        ("v\u{00F5}ima", -1, 11),
        ("v\u{00F5}imata", 283, 11),
        ("v\u{00F5}ime", -1, 11),
        ("v\u{00F5}in", -1, 11),
        ("v\u{00F5}is", -1, 11),
        ("v\u{00F5}ite", -1, 11),
        ("v\u{00F5}ivad", -1, 11),
    ])
});

static G_V1: [u8; 20] = [
    17, 65, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 48, 8,
];

static G_RV: [u8; 3] = [17, 65, 16];

static G_KI: [u8; 36] = [
    117, 66, 6, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    128, 0, 0, 0, 16,
];

static G_GI: [u8; 20] = [
    21, 123, 243, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 48, 8,
];

pub struct Stemmer {
    p: Program,

    i_p1: i32,
}

impl std::ops::Deref for Stemmer {
    type Target = Program;
    fn deref(&self) -> &Program {
        &self.p
    }
}
impl std::ops::DerefMut for Stemmer {
    fn deref_mut(&mut self) -> &mut Program {
        &mut self.p
    }
}

impl Stemmer {
    pub fn new(word: &str) -> Self {
        Self {
            p: Program::new(word),

            i_p1: 0,
        }
    }

    fn r_mark_regions(&mut self) -> bool {
        self.i_p1 = self.limit;
        'golab0: loop {
            let v_1 = self.cursor;
            'lab1: {
                if !(self.in_grouping(&G_V1, 97, 252)) {
                    break 'lab1;
                }
                self.cursor = v_1;
                break 'golab0;
            }
            self.cursor = v_1;
            if self.cursor >= self.limit {
                return false;
            }
            self.cursor += 1;
        }
        'golab2: loop {
            'lab3: {
                if !(self.out_grouping(&G_V1, 97, 252)) {
                    break 'lab3;
                }
                break 'golab2;
            }
            if self.cursor >= self.limit {
                return false;
            }
            self.cursor += 1;
        }
        self.i_p1 = self.cursor;
        return true;
    }
    fn r_emphasis(&mut self) -> bool {
        let mut among_var: i32 = 0;
        if self.cursor < self.i_p1 {
            return false;
        }
        let v_2 = self.limit_backward;
        self.limit_backward = self.i_p1;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_0);
        if among_var == 0 {
            self.limit_backward = v_2;
            return false;
        }
        self.bra = self.cursor;
        self.limit_backward = v_2;
        let v_3 = self.limit - self.cursor;
        {
            let c = self.cursor - 4;
            if c < self.limit_backward {
                return false;
            }
            self.cursor = c;
        }
        self.cursor = self.limit - v_3;
        match among_var {
            1 => {
                let v_4 = self.limit - self.cursor;
                if !(self.in_grouping_b(&G_GI, 97, 252)) {
                    return false;
                }
                self.cursor = self.limit - v_4;
                {
                    let v_5 = self.limit - self.cursor;
                    'lab0: {
                        if !self.r_LONGV() {
                            break 'lab0;
                        }
                        return false;
                    }
                    self.cursor = self.limit - v_5;
                }
                self.slice_del();
            }
            2 => {
                if !(self.in_grouping_b(&G_KI, 98, 382)) {
                    return false;
                }
                self.slice_del();
            }
            _ => {}
        }
        return true;
    }
    fn r_verb(&mut self) -> bool {
        let mut among_var: i32 = 0;
        if self.cursor < self.i_p1 {
            return false;
        }
        let v_2 = self.limit_backward;
        self.limit_backward = self.i_p1;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_1);
        if among_var == 0 {
            self.limit_backward = v_2;
            return false;
        }
        self.bra = self.cursor;
        self.limit_backward = v_2;
        match among_var {
            1 => {
                self.slice_del();
            }
            2 => {
                self.slice_from("a");
            }
            3 => {
                if !(self.in_grouping_b(&G_V1, 97, 252)) {
                    return false;
                }
                self.slice_del();
            }
            _ => {}
        }
        return true;
    }
    fn r_LONGV(&mut self) -> bool {
        if self.find_among_b(&A_2) == 0 {
            return false;
        }
        return true;
    }
    fn r_i_plural(&mut self) -> bool {
        if self.cursor < self.i_p1 {
            return false;
        }
        let v_2 = self.limit_backward;
        self.limit_backward = self.i_p1;
        self.ket = self.cursor;
        if self.find_among_b(&A_3) == 0 {
            self.limit_backward = v_2;
            return false;
        }
        self.bra = self.cursor;
        self.limit_backward = v_2;
        if !(self.in_grouping_b(&G_RV, 97, 117)) {
            return false;
        }
        self.slice_del();
        return true;
    }
    fn r_special_noun_endings(&mut self) -> bool {
        let mut among_var: i32 = 0;
        if self.cursor < self.i_p1 {
            return false;
        }
        let v_2 = self.limit_backward;
        self.limit_backward = self.i_p1;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_4);
        if among_var == 0 {
            self.limit_backward = v_2;
            return false;
        }
        self.bra = self.cursor;
        self.limit_backward = v_2;
        match among_var {
            1 => {
                self.slice_from("lase");
            }
            2 => {
                self.slice_from("mise");
            }
            3 => {
                self.slice_from("lise");
            }
            _ => {}
        }
        return true;
    }
    fn r_case_ending(&mut self) -> bool {
        let mut among_var: i32 = 0;
        if self.cursor < self.i_p1 {
            return false;
        }
        let v_2 = self.limit_backward;
        self.limit_backward = self.i_p1;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_5);
        if among_var == 0 {
            self.limit_backward = v_2;
            return false;
        }
        self.bra = self.cursor;
        self.limit_backward = v_2;
        match among_var {
            1 => 'lab0: {
                let v_3 = self.limit - self.cursor;
                'lab1: {
                    if !(self.in_grouping_b(&G_RV, 97, 117)) {
                        break 'lab1;
                    }
                    break 'lab0;
                }
                self.cursor = self.limit - v_3;
                if !self.r_LONGV() {
                    return false;
                }
            }
            2 => {
                let v_4 = self.limit - self.cursor;
                {
                    let c = self.cursor - 4;
                    if c < self.limit_backward {
                        return false;
                    }
                    self.cursor = c;
                }
                self.cursor = self.limit - v_4;
            }
            _ => {}
        }
        self.slice_del();
        return true;
    }
    fn r_plural_three_first_cases(&mut self) -> bool {
        let mut among_var: i32 = 0;
        if self.cursor < self.i_p1 {
            return false;
        }
        let v_2 = self.limit_backward;
        self.limit_backward = self.i_p1;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_7);
        if among_var == 0 {
            self.limit_backward = v_2;
            return false;
        }
        self.bra = self.cursor;
        self.limit_backward = v_2;
        match among_var {
            1 => {
                self.slice_from("iku");
            }
            2 => {
                {
                    let v_3 = self.limit - self.cursor;
                    'lab0: {
                        if !self.r_LONGV() {
                            break 'lab0;
                        }
                        return false;
                    }
                    self.cursor = self.limit - v_3;
                }
                self.slice_del();
            }
            3 => 'lab1: {
                let v_4 = self.limit - self.cursor;
                'lab2: {
                    let v_5 = self.limit - self.cursor;
                    {
                        let c = self.cursor - 4;
                        if c < self.limit_backward {
                            break 'lab2;
                        }
                        self.cursor = c;
                    }
                    self.cursor = self.limit - v_5;
                    among_var = self.find_among_b(&A_6);
                    match among_var {
                        1 => {
                            self.slice_from("e");
                        }
                        2 => {
                            self.slice_del();
                        }
                        _ => {}
                    }
                    break 'lab1;
                }
                self.cursor = self.limit - v_4;
                self.slice_from("t");
            }
            4 => {
                'lab3: {
                    let v_6 = self.limit - self.cursor;
                    'lab4: {
                        if !(self.in_grouping_b(&G_RV, 97, 117)) {
                            break 'lab4;
                        }
                        break 'lab3;
                    }
                    self.cursor = self.limit - v_6;
                    if !self.r_LONGV() {
                        return false;
                    }
                }
                self.slice_del();
            }
            _ => {}
        }
        return true;
    }
    fn r_nu(&mut self) -> bool {
        if self.cursor < self.i_p1 {
            return false;
        }
        let v_2 = self.limit_backward;
        self.limit_backward = self.i_p1;
        self.ket = self.cursor;
        if self.find_among_b(&A_8) == 0 {
            self.limit_backward = v_2;
            return false;
        }
        self.bra = self.cursor;
        self.limit_backward = v_2;
        self.slice_del();
        return true;
    }
    fn r_undouble_kpt(&mut self) -> bool {
        let mut among_var: i32 = 0;
        if !(self.in_grouping_b(&G_V1, 97, 252)) {
            return false;
        }
        if self.i_p1 > self.cursor {
            return false;
        }
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_9);
        if among_var == 0 {
            return false;
        }
        self.bra = self.cursor;
        match among_var {
            1 => {
                self.slice_from("k");
            }
            2 => {
                self.slice_from("p");
            }
            3 => {
                self.slice_from("t");
            }
            _ => {}
        }
        return true;
    }
    fn r_degrees(&mut self) -> bool {
        let mut among_var: i32 = 0;
        if self.cursor < self.i_p1 {
            return false;
        }
        let v_2 = self.limit_backward;
        self.limit_backward = self.i_p1;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_10);
        if among_var == 0 {
            self.limit_backward = v_2;
            return false;
        }
        self.bra = self.cursor;
        self.limit_backward = v_2;
        match among_var {
            1 => {
                if !(self.in_grouping_b(&G_RV, 97, 117)) {
                    return false;
                }
                self.slice_del();
            }
            2 => {
                self.slice_del();
            }
            _ => {}
        }
        return true;
    }
    fn r_substantive(&mut self) -> bool {
        let v_1 = self.limit - self.cursor;
        self.r_special_noun_endings();
        self.cursor = self.limit - v_1;
        let v_2 = self.limit - self.cursor;
        self.r_case_ending();
        self.cursor = self.limit - v_2;
        let v_3 = self.limit - self.cursor;
        self.r_plural_three_first_cases();
        self.cursor = self.limit - v_3;
        let v_4 = self.limit - self.cursor;
        self.r_degrees();
        self.cursor = self.limit - v_4;
        let v_5 = self.limit - self.cursor;
        self.r_i_plural();
        self.cursor = self.limit - v_5;
        let v_6 = self.limit - self.cursor;
        self.r_nu();
        self.cursor = self.limit - v_6;
        return true;
    }
    fn r_verb_exceptions(&mut self) -> bool {
        let mut among_var: i32 = 0;
        self.bra = self.cursor;
        among_var = self.find_among(&A_11);
        if among_var == 0 {
            return false;
        }
        self.ket = self.cursor;
        if self.cursor < self.limit {
            return false;
        }
        match among_var {
            1 => {
                self.slice_from("joo");
            }
            2 => {
                self.slice_from("saa");
            }
            3 => {
                self.slice_from("viima");
            }
            4 => {
                self.slice_from("keesi");
            }
            5 => {
                self.slice_from("l\u{00F6}\u{00F6}");
            }
            6 => {
                self.slice_from("l\u{00F5}i");
            }
            7 => {
                self.slice_from("loo");
            }
            8 => {
                self.slice_from("k\u{00E4}isi");
            }
            9 => {
                self.slice_from("s\u{00F6}\u{00F6}");
            }
            10 => {
                self.slice_from("too");
            }
            11 => {
                self.slice_from("v\u{00F5}isi");
            }
            12 => {
                self.slice_from("j\u{00E4}\u{00E4}ma");
            }
            13 => {
                self.slice_from("m\u{00FC}\u{00FC}si");
            }
            14 => {
                self.slice_from("luge");
            }
            15 => {
                self.slice_from("p\u{00F5}de");
            }
            16 => {
                self.slice_from("ladu");
            }
            17 => {
                self.slice_from("tegi");
            }
            18 => {
                self.slice_from("n\u{00E4}gi");
            }
            _ => {}
        }
        return true;
    }
    pub fn stem(&mut self) -> bool {
        {
            let v_1 = self.cursor;
            'lab0: {
                if !self.r_verb_exceptions() {
                    break 'lab0;
                }
                return false;
            }
            self.cursor = v_1;
        }
        let v_2 = self.cursor;
        self.r_mark_regions();
        self.cursor = v_2;
        self.limit_backward = self.cursor;
        self.cursor = self.limit;
        let v_3 = self.limit - self.cursor;
        self.r_emphasis();
        self.cursor = self.limit - v_3;
        let v_4 = self.limit - self.cursor;
        'lab1: {
            'lab2: {
                let v_5 = self.limit - self.cursor;
                'lab3: {
                    if !self.r_verb() {
                        break 'lab3;
                    }
                    break 'lab2;
                }
                self.cursor = self.limit - v_5;
                self.r_substantive();
            }
        }
        self.cursor = self.limit - v_4;
        let v_6 = self.limit - self.cursor;
        self.r_undouble_kpt();
        self.cursor = self.limit - v_6;
        self.cursor = self.limit_backward;
        return true;
    }
}

/// Stems `word` with the `Estonian` program.
pub fn estonian_stem(word: &str) -> Option<String> {
    let mut s = Stemmer::new(word);
    s.stem();
    let out = s.current();
    (out != word).then_some(out)
}
