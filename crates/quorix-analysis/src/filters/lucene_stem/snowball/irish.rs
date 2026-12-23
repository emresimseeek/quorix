//! Snowball `Irish` stemmer, following the program Lucene 10.6 ships for it.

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
        ("b'", -1, 1),
        ("bh", -1, 4),
        ("bhf", 1, 2),
        ("bp", -1, 8),
        ("ch", -1, 5),
        ("d'", -1, 1),
        ("d'fh", 5, 2),
        ("dh", -1, 6),
        ("dt", -1, 9),
        ("fh", -1, 2),
        ("gc", -1, 5),
        ("gh", -1, 7),
        ("h-", -1, 1),
        ("m'", -1, 1),
        ("mb", -1, 4),
        ("mh", -1, 10),
        ("n-", -1, 1),
        ("nd", -1, 6),
        ("ng", -1, 7),
        ("ph", -1, 8),
        ("sh", -1, 3),
        ("t-", -1, 1),
        ("th", -1, 9),
        ("ts", -1, 3),
    ])
});

static A_1: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("\u{00ED}ochta", -1, 1),
        ("a\u{00ED}ochta", 0, 1),
        ("ire", -1, 2),
        ("aire", 2, 2),
        ("abh", -1, 1),
        ("eabh", 4, 1),
        ("ibh", -1, 1),
        ("aibh", 6, 1),
        ("amh", -1, 1),
        ("eamh", 8, 1),
        ("imh", -1, 1),
        ("aimh", 10, 1),
        ("\u{00ED}ocht", -1, 1),
        ("a\u{00ED}ocht", 12, 1),
        ("ir\u{00ED}", -1, 2),
        ("air\u{00ED}", 14, 2),
    ])
});

static A_2: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("\u{00F3}ideacha", -1, 6),
        ("patacha", -1, 5),
        ("achta", -1, 1),
        ("arcachta", 2, 2),
        ("eachta", 2, 1),
        ("grafa\u{00ED}ochta", -1, 4),
        ("paite", -1, 5),
        ("ach", -1, 1),
        ("each", 7, 1),
        ("\u{00F3}ideach", 8, 6),
        ("gineach", 8, 3),
        ("patach", 7, 5),
        ("grafa\u{00ED}och", -1, 4),
        ("pataigh", -1, 5),
        ("\u{00F3}idigh", -1, 6),
        ("acht\u{00FA}il", -1, 1),
        ("eacht\u{00FA}il", 15, 1),
        ("gineas", -1, 3),
        ("ginis", -1, 3),
        ("acht", -1, 1),
        ("arcacht", 19, 2),
        ("eacht", 19, 1),
        ("grafa\u{00ED}ocht", -1, 4),
        ("arcachta\u{00ED}", -1, 2),
        ("grafa\u{00ED}ochta\u{00ED}", -1, 4),
    ])
});

static A_3: LazyLock<Vec<Among>> = LazyLock::new(|| {
    among(&[
        ("imid", -1, 1),
        ("aimid", 0, 1),
        ("\u{00ED}mid", -1, 1),
        ("a\u{00ED}mid", 2, 1),
        ("adh", -1, 2),
        ("eadh", 4, 2),
        ("faidh", -1, 1),
        ("fidh", -1, 1),
        ("\u{00E1}il", -1, 2),
        ("ain", -1, 2),
        ("tear", -1, 2),
        ("tar", -1, 2),
    ])
});

static G_V: [u8; 20] = [
    17, 65, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 17, 4, 2,
];

pub struct Stemmer {
    p: Program,

    i_p2: i32,

    i_p1: i32,

    i_pv: i32,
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

            i_p2: 0,

            i_p1: 0,

            i_pv: 0,
        }
    }

    fn r_mark_regions(&mut self) -> bool {
        self.i_pv = self.limit;
        self.i_p1 = self.limit;
        self.i_p2 = self.limit;
        let v_1 = self.cursor;
        'lab0: {
            'golab1: loop {
                'lab2: {
                    if !(self.in_grouping(&G_V, 97, 250)) {
                        break 'lab2;
                    }
                    break 'golab1;
                }
                if self.cursor >= self.limit {
                    break 'lab0;
                }
                self.cursor += 1;
            }
            self.i_pv = self.cursor;
            'golab3: loop {
                'lab4: {
                    if !(self.out_grouping(&G_V, 97, 250)) {
                        break 'lab4;
                    }
                    break 'golab3;
                }
                if self.cursor >= self.limit {
                    break 'lab0;
                }
                self.cursor += 1;
            }
            self.i_p1 = self.cursor;
            'golab5: loop {
                'lab6: {
                    if !(self.in_grouping(&G_V, 97, 250)) {
                        break 'lab6;
                    }
                    break 'golab5;
                }
                if self.cursor >= self.limit {
                    break 'lab0;
                }
                self.cursor += 1;
            }
            'golab7: loop {
                'lab8: {
                    if !(self.out_grouping(&G_V, 97, 250)) {
                        break 'lab8;
                    }
                    break 'golab7;
                }
                if self.cursor >= self.limit {
                    break 'lab0;
                }
                self.cursor += 1;
            }
            self.i_p2 = self.cursor;
        }
        self.cursor = v_1;
        return true;
    }
    fn r_initial_morph(&mut self) -> bool {
        let mut among_var: i32 = 0;
        self.bra = self.cursor;
        among_var = self.find_among(&A_0);
        if among_var == 0 {
            return false;
        }
        self.ket = self.cursor;
        match among_var {
            1 => {
                self.slice_del();
            }
            2 => {
                self.slice_from("f");
            }
            3 => {
                self.slice_from("s");
            }
            4 => {
                self.slice_from("b");
            }
            5 => {
                self.slice_from("c");
            }
            6 => {
                self.slice_from("d");
            }
            7 => {
                self.slice_from("g");
            }
            8 => {
                self.slice_from("p");
            }
            9 => {
                self.slice_from("t");
            }
            10 => {
                self.slice_from("m");
            }
            _ => {}
        }
        return true;
    }
    fn r_RV(&mut self) -> bool {
        return self.i_pv <= self.cursor;
    }
    fn r_R1(&mut self) -> bool {
        return self.i_p1 <= self.cursor;
    }
    fn r_R2(&mut self) -> bool {
        return self.i_p2 <= self.cursor;
    }
    fn r_noun_sfx(&mut self) -> bool {
        let mut among_var: i32 = 0;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_1);
        if among_var == 0 {
            return false;
        }
        self.bra = self.cursor;
        match among_var {
            1 => {
                if !self.r_R1() {
                    return false;
                }
                self.slice_del();
            }
            2 => {
                if !self.r_R2() {
                    return false;
                }
                self.slice_del();
            }
            _ => {}
        }
        return true;
    }
    fn r_deriv(&mut self) -> bool {
        let mut among_var: i32 = 0;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_2);
        if among_var == 0 {
            return false;
        }
        self.bra = self.cursor;
        match among_var {
            1 => {
                if !self.r_R2() {
                    return false;
                }
                self.slice_del();
            }
            2 => {
                self.slice_from("arc");
            }
            3 => {
                self.slice_from("gin");
            }
            4 => {
                self.slice_from("graf");
            }
            5 => {
                self.slice_from("paite");
            }
            6 => {
                self.slice_from("\u{00F3}id");
            }
            _ => {}
        }
        return true;
    }
    fn r_verb_sfx(&mut self) -> bool {
        let mut among_var: i32 = 0;
        self.ket = self.cursor;
        among_var = self.find_among_b(&A_3);
        if among_var == 0 {
            return false;
        }
        self.bra = self.cursor;
        match among_var {
            1 => {
                if !self.r_RV() {
                    return false;
                }
                self.slice_del();
            }
            2 => {
                if !self.r_R1() {
                    return false;
                }
                self.slice_del();
            }
            _ => {}
        }
        return true;
    }
    pub fn stem(&mut self) -> bool {
        let v_1 = self.cursor;
        self.r_initial_morph();
        self.cursor = v_1;
        self.r_mark_regions();
        self.limit_backward = self.cursor;
        self.cursor = self.limit;
        let v_3 = self.limit - self.cursor;
        self.r_noun_sfx();
        self.cursor = self.limit - v_3;
        let v_4 = self.limit - self.cursor;
        self.r_deriv();
        self.cursor = self.limit - v_4;
        let v_5 = self.limit - self.cursor;
        self.r_verb_sfx();
        self.cursor = self.limit - v_5;
        self.cursor = self.limit_backward;
        return true;
    }
}

/// Stems `word` with the `Irish` program.
pub fn irish_stem(word: &str) -> Option<String> {
    let mut s = Stemmer::new(word);
    s.stem();
    let out = s.current();
    (out != word).then_some(out)
}
