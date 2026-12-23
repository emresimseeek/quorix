//! Snowball `Lithuanian` stemmer, following the program Lucene 10.6 ships for it.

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

static A_0: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("a", -1, -1),
        ("ia", 0, -1),
        ("eria", 1, -1),
        ("osna", 0, -1),
        ("iosna", 3, -1),
        ("uosna", 3, -1),
        ("iuosna", 5, -1),
        ("ysna", 0, -1),
        ("\u{0117}sna", 0, -1),
        ("e", -1, -1),
        ("ie", 9, -1),
        ("enie", 10, -1),
        ("erie", 10, -1),
        ("oje", 9, -1),
        ("ioje", 13, -1),
        ("uje", 9, -1),
        ("iuje", 15, -1),
        ("yje", 9, -1),
        ("enyje", 17, -1),
        ("eryje", 17, -1),
        ("\u{0117}je", 9, -1),
        ("ame", 9, -1),
        ("iame", 21, -1),
        ("sime", 9, -1),
        ("ome", 9, -1),
        ("\u{0117}me", 9, -1),
        ("tum\u{0117}me", 25, -1),
        ("ose", 9, -1),
        ("iose", 27, -1),
        ("uose", 27, -1),
        ("iuose", 29, -1),
        ("yse", 9, -1),
        ("enyse", 31, -1),
        ("eryse", 31, -1),
        ("\u{0117}se", 9, -1),
        ("ate", 9, -1),
        ("iate", 35, -1),
        ("ite", 9, -1),
        ("kite", 37, -1),
        ("site", 37, -1),
        ("ote", 9, -1),
        ("tute", 9, -1),
        ("\u{0117}te", 9, -1),
        ("tum\u{0117}te", 42, -1),
        ("i", -1, -1),
        ("ai", 44, -1),
        ("iai", 45, -1),
        ("eriai", 46, -1),
        ("ei", 44, -1),
        ("tumei", 48, -1),
        ("ki", 44, -1),
        ("imi", 44, -1),
        ("erimi", 51, -1),
        ("umi", 44, -1),
        ("iumi", 53, -1),
        ("si", 44, -1),
        ("asi", 55, -1),
        ("iasi", 56, -1),
        ("esi", 55, -1),
        ("iesi", 58, -1),
        ("siesi", 59, -1),
        ("isi", 55, -1),
        ("aisi", 61, -1),
        ("eisi", 61, -1),
        ("tumeisi", 63, -1),
        ("uisi", 61, -1),
        ("osi", 55, -1),
        ("\u{0117}josi", 66, -1),
        ("uosi", 66, -1),
        ("iuosi", 68, -1),
        ("siuosi", 69, -1),
        ("usi", 55, -1),
        ("ausi", 71, -1),
        ("\u{010D}iausi", 72, -1),
        ("\u{0105}si", 55, -1),
        ("\u{0117}si", 55, -1),
        ("\u{0173}si", 55, -1),
        ("t\u{0173}si", 76, -1),
        ("ti", 44, -1),
        ("enti", 78, -1),
        ("inti", 78, -1),
        ("oti", 78, -1),
        ("ioti", 81, -1),
        ("uoti", 81, -1),
        ("iuoti", 83, -1),
        ("auti", 78, -1),
        ("iauti", 85, -1),
        ("yti", 78, -1),
        ("\u{0117}ti", 78, -1),
        ("tel\u{0117}ti", 88, -1),
        ("in\u{0117}ti", 88, -1),
        ("ter\u{0117}ti", 88, -1),
        ("ui", 44, -1),
        ("iui", 92, -1),
        ("eniui", 93, -1),
        ("oj", -1, -1),
        ("\u{0117}j", -1, -1),
        ("k", -1, -1),
        ("am", -1, -1),
        ("iam", 98, -1),
        ("iem", -1, -1),
        ("im", -1, -1),
        ("sim", 101, -1),
        ("om", -1, -1),
        ("tum", -1, -1),
        ("\u{0117}m", -1, -1),
        ("tum\u{0117}m", 105, -1),
        ("an", -1, -1),
        ("on", -1, -1),
        ("ion", 108, -1),
        ("un", -1, -1),
        ("iun", 110, -1),
        ("\u{0117}n", -1, -1),
        ("o", -1, -1),
        ("io", 113, -1),
        ("enio", 114, -1),
        ("\u{0117}jo", 113, -1),
        ("uo", 113, -1),
        ("s", -1, -1),
        ("as", 118, -1),
        ("ias", 119, -1),
        ("es", 118, -1),
        ("ies", 121, -1),
        ("is", 118, -1),
        ("ais", 123, -1),
        ("iais", 124, -1),
        ("tumeis", 123, -1),
        ("imis", 123, -1),
        ("enimis", 127, -1),
        ("omis", 123, -1),
        ("iomis", 129, -1),
        ("umis", 123, -1),
        ("\u{0117}mis", 123, -1),
        ("enis", 123, -1),
        ("asis", 123, -1),
        ("ysis", 123, -1),
        ("ams", 118, -1),
        ("iams", 136, -1),
        ("iems", 118, -1),
        ("ims", 118, -1),
        ("enims", 139, -1),
        ("erims", 139, -1),
        ("oms", 118, -1),
        ("ioms", 142, -1),
        ("ums", 118, -1),
        ("\u{0117}ms", 118, -1),
        ("ens", 118, -1),
        ("os", 118, -1),
        ("ios", 147, -1),
        ("uos", 147, -1),
        ("iuos", 149, -1),
        ("ers", 118, -1),
        ("us", 118, -1),
        ("aus", 152, -1),
        ("iaus", 153, -1),
        ("ius", 152, -1),
        ("ys", 118, -1),
        ("enys", 156, -1),
        ("erys", 156, -1),
        ("\u{0105}s", 118, -1),
        ("i\u{0105}s", 159, -1),
        ("\u{0117}s", 118, -1),
        ("am\u{0117}s", 161, -1),
        ("iam\u{0117}s", 162, -1),
        ("im\u{0117}s", 161, -1),
        ("kim\u{0117}s", 164, -1),
        ("sim\u{0117}s", 164, -1),
        ("om\u{0117}s", 161, -1),
        ("\u{0117}m\u{0117}s", 161, -1),
        ("tum\u{0117}m\u{0117}s", 168, -1),
        ("at\u{0117}s", 161, -1),
        ("iat\u{0117}s", 170, -1),
        ("sit\u{0117}s", 161, -1),
        ("ot\u{0117}s", 161, -1),
        ("\u{0117}t\u{0117}s", 161, -1),
        ("tum\u{0117}t\u{0117}s", 174, -1),
        ("\u{012F}s", 118, -1),
        ("\u{016B}s", 118, -1),
        ("t\u{0173}s", 118, -1),
        ("at", -1, -1),
        ("iat", 179, -1),
        ("it", -1, -1),
        ("sit", 181, -1),
        ("ot", -1, -1),
        ("\u{0117}t", -1, -1),
        ("tum\u{0117}t", 184, -1),
        ("u", -1, -1),
        ("au", 186, -1),
        ("iau", 187, -1),
        ("\u{010D}iau", 188, -1),
        ("iu", 186, -1),
        ("eniu", 190, -1),
        ("siu", 190, -1),
        ("y", -1, -1),
        ("\u{0105}", -1, -1),
        ("i\u{0105}", 194, -1),
        ("\u{0117}", -1, -1),
        ("\u{0119}", -1, -1),
        ("\u{012F}", -1, -1),
        ("en\u{012F}", 198, -1),
        ("er\u{012F}", 198, -1),
        ("\u{0173}", -1, -1),
        ("i\u{0173}", 201, -1),
        ("er\u{0173}", 201, -1),
    ])
});

static A_1: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("ing", -1, -1),
        ("aj", -1, -1),
        ("iaj", 1, -1),
        ("iej", -1, -1),
        ("oj", -1, -1),
        ("ioj", 4, -1),
        ("uoj", 4, -1),
        ("iuoj", 6, -1),
        ("auj", -1, -1),
        ("\u{0105}j", -1, -1),
        ("i\u{0105}j", 9, -1),
        ("\u{0117}j", -1, -1),
        ("\u{0173}j", -1, -1),
        ("i\u{0173}j", 12, -1),
        ("ok", -1, -1),
        ("iok", 14, -1),
        ("iuk", -1, -1),
        ("uliuk", 16, -1),
        ("u\u{010D}iuk", 16, -1),
        ("i\u{0161}k", -1, -1),
        ("iul", -1, -1),
        ("yl", -1, -1),
        ("\u{0117}l", -1, -1),
        ("am", -1, -1),
        ("dam", 23, -1),
        ("jam", 23, -1),
        ("zgan", -1, -1),
        ("ain", -1, -1),
        ("esn", -1, -1),
        ("op", -1, -1),
        ("iop", 29, -1),
        ("ias", -1, -1),
        ("ies", -1, -1),
        ("ais", -1, -1),
        ("iais", 33, -1),
        ("os", -1, -1),
        ("ios", 35, -1),
        ("uos", 35, -1),
        ("iuos", 37, -1),
        ("aus", -1, -1),
        ("iaus", 39, -1),
        ("\u{0105}s", -1, -1),
        ("i\u{0105}s", 41, -1),
        ("\u{0119}s", -1, -1),
        ("ut\u{0117}ait", -1, -1),
        ("ant", -1, -1),
        ("iant", 45, -1),
        ("siant", 46, -1),
        ("int", -1, -1),
        ("ot", -1, -1),
        ("uot", 49, -1),
        ("iuot", 50, -1),
        ("yt", -1, -1),
        ("\u{0117}t", -1, -1),
        ("yk\u{0161}t", -1, -1),
        ("iau", -1, -1),
        ("dav", -1, -1),
        ("sv", -1, -1),
        ("\u{0161}v", -1, -1),
        ("yk\u{0161}\u{010D}", -1, -1),
        ("\u{0119}", -1, -1),
        ("\u{0117}j\u{0119}", 60, -1),
    ])
});

static A_2: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("ojime", -1, 7),
        ("\u{0117}jime", -1, 3),
        ("avime", -1, 6),
        ("okate", -1, 8),
        ("aite", -1, 1),
        ("uote", -1, 2),
        ("asius", -1, 5),
        ("okat\u{0117}s", -1, 8),
        ("ait\u{0117}s", -1, 1),
        ("uot\u{0117}s", -1, 2),
        ("esiu", -1, 4),
    ])
});

static A_3: LazyLock<Vec<Among>> =
    LazyLock::new(|| among(&[("\u{010D}", -1, 1), ("d\u{017E}", -1, 2)]));

static A_4: LazyLock<Vec<Among>> = LazyLock::new(|| among(&[("gd", -1, 1)]));

static G_V: [u8; 35] = [
    17, 65, 16, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 0, 64, 1, 0, 64, 0, 0, 0, 0,
    0, 0, 0, 4, 4,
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

    fn r_step1(&mut self) -> bool {
        if self.cursor < self.i_p1 {
            return false;
        }
        let v_2 = self.limit_backward;
        self.limit_backward = self.i_p1;
        self.ket = self.cursor;
        if self.find_among_b(&A_0) == 0 {
            self.limit_backward = v_2;
            return false;
        }
        self.bra = self.cursor;
        self.limit_backward = v_2;
        self.slice_del();
        return true;
    }
    fn r_step2(&mut self) -> bool {
        'w1: loop {
            let v_1 = self.limit - self.cursor;
            'lab0: {
                if self.cursor < self.i_p1 {
                    break 'lab0;
                }
                let v_3 = self.limit_backward;
                self.limit_backward = self.i_p1;
                self.ket = self.cursor;
                if self.find_among_b(&A_1) == 0 {
                    self.limit_backward = v_3;
                    break 'lab0;
                }
                self.bra = self.cursor;
                self.limit_backward = v_3;
                self.slice_del();
                continue 'w1;
            }
            self.cursor = self.limit - v_1;
            break 'w1;
        }
        return true;
    }
    fn r_fix_conflicts(&mut self) -> bool {
        let mut among_var: i32 = 0;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_2);
        if among_var == 0 {
            return false;
        }
        self.bra = self.cursor;
        match among_var {
            1 => {
                self.slice_from("ait\u{0117}");
            }
            2 => {
                self.slice_from("uot\u{0117}");
            }
            3 => {
                self.slice_from("\u{0117}jimas");
            }
            4 => {
                self.slice_from("esys");
            }
            5 => {
                self.slice_from("asys");
            }
            6 => {
                self.slice_from("avimas");
            }
            7 => {
                self.slice_from("ojimas");
            }
            8 => {
                self.slice_from("okat\u{0117}");
            }
            _ => {}
        }
        return true;
    }
    fn r_fix_chdz(&mut self) -> bool {
        let mut among_var: i32 = 0;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_3);
        if among_var == 0 {
            return false;
        }
        self.bra = self.cursor;
        match among_var {
            1 => {
                self.slice_from("t");
            }
            2 => {
                self.slice_from("d");
            }
            _ => {}
        }
        return true;
    }
    fn r_fix_gd(&mut self) -> bool {
        self.ket = self.cursor;
        if self.find_among_b(&A_4) == 0 {
            return false;
        }
        self.bra = self.cursor;
        self.slice_from("g");
        return true;
    }
    pub fn stem(&mut self) -> bool {
        self.i_p1 = self.limit;
        let v_1 = self.cursor;
        'lab0: {
            let v_2 = self.cursor;
            'lab1: {
                let v_3 = self.cursor;
                if !(self.eq_s("a")) {
                    self.cursor = v_2;
                    break 'lab1;
                }
                self.cursor = v_3;
                if self.length() <= 6 {
                    self.cursor = v_2;
                    break 'lab1;
                }
                {
                    let c = self.cursor + 1;
                    if c > self.limit {
                        self.cursor = v_2;
                        break 'lab1;
                    }
                    self.cursor = c;
                }
            }
            'golab2: loop {
                'lab3: {
                    if !(self.in_grouping(&G_V, 97, 371)) {
                        break 'lab3;
                    }
                    break 'golab2;
                }
                if self.cursor >= self.limit {
                    break 'lab0;
                }
                self.cursor += 1;
            }
            'golab4: loop {
                'lab5: {
                    if !(self.out_grouping(&G_V, 97, 371)) {
                        break 'lab5;
                    }
                    break 'golab4;
                }
                if self.cursor >= self.limit {
                    break 'lab0;
                }
                self.cursor += 1;
            }
            self.i_p1 = self.cursor;
        }
        self.cursor = v_1;
        self.limit_backward = self.cursor;
        self.cursor = self.limit;
        let v_6 = self.limit - self.cursor;
        self.r_fix_conflicts();
        self.cursor = self.limit - v_6;
        let v_7 = self.limit - self.cursor;
        self.r_step1();
        self.cursor = self.limit - v_7;
        let v_8 = self.limit - self.cursor;
        self.r_fix_chdz();
        self.cursor = self.limit - v_8;
        let v_9 = self.limit - self.cursor;
        self.r_step2();
        self.cursor = self.limit - v_9;
        let v_10 = self.limit - self.cursor;
        self.r_fix_chdz();
        self.cursor = self.limit - v_10;
        let v_11 = self.limit - self.cursor;
        self.r_fix_gd();
        self.cursor = self.limit - v_11;
        self.cursor = self.limit_backward;
        return true;
    }
}

/// Stems `word` with the `Lithuanian` program.
pub fn lithuanian_stem(word: &str) -> Option<String> {
    let mut s = Stemmer::new(word);
    s.stem();
    let out = s.current();
    (out != word).then_some(out)
}
