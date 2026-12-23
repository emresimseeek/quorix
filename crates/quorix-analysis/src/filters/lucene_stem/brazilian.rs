//! Brazilian Portuguese stemmer following Lucene's `BrazilianStemmer` (RSLP style, with its
//! documented quirks kept: the `logias` rule has no effect and `ira` removes `ava`).

type Chars = Vec<char>;

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')
}

fn ends(value: Option<&Chars>, suffix: &str) -> bool {
    value.is_some_and(|v| {
        let n = suffix.chars().count();
        n <= v.len() && v[v.len() - n..].iter().copied().eq(suffix.chars())
    })
}

fn remove_suffix(value: &Chars, suffix: &str) -> Chars {
    if ends(Some(value), suffix) {
        value[..value.len() - suffix.chars().count()].to_vec()
    } else {
        value.clone()
    }
}

fn replace_suffix(value: &Chars, from: &str, to: &str) -> Chars {
    if ends(Some(value), from) {
        let mut out = remove_suffix(value, from);
        out.extend(to.chars());
        out
    } else {
        value.clone()
    }
}

fn suffix_preceded(value: &Chars, suffix: &str, preceded: &str) -> bool {
    ends(Some(value), suffix) && ends(Some(&remove_suffix(value, suffix)), preceded)
}

fn region_r1(value: &Chars) -> Option<Chars> {
    let i = value.len().checked_sub(1)?;
    let mut j = 0;
    while j < i && !is_vowel(value[j]) {
        j += 1;
    }
    if j >= i {
        return None;
    }
    while j < i && is_vowel(value[j]) {
        j += 1;
    }
    if j >= i {
        return None;
    }
    Some(value[j + 1..].to_vec())
}

fn region_rv(value: &Chars) -> Option<Chars> {
    let i = value.len().checked_sub(1)?;
    if i > 0 && !is_vowel(value[1]) {
        let mut j = 2;
        while j < i && !is_vowel(value[j]) {
            j += 1;
        }
        if j < i {
            return Some(value[j + 1..].to_vec());
        }
    }
    if i > 1 && is_vowel(value[0]) && is_vowel(value[1]) {
        let mut j = 2;
        while j < i && is_vowel(value[j]) {
            j += 1;
        }
        if j < i {
            return Some(value[j + 1..].to_vec());
        }
    }
    if i > 2 {
        return Some(value[3..].to_vec());
    }
    None
}

fn change_term(value: &str) -> Chars {
    let mut out = Chars::new();
    for c in value.to_lowercase().chars() {
        out.push(match c {
            'á' | 'â' | 'ã' => 'a',
            'é' | 'ê' => 'e',
            'í' => 'i',
            'ó' | 'ô' | 'õ' => 'o',
            'ú' | 'ü' => 'u',
            'ç' => 'c',
            'ñ' => 'n',
            other => other,
        });
    }
    out
}

fn create_ct(term: &str) -> Chars {
    let mut ct = change_term(term);
    if ct.len() < 2 {
        return ct;
    }
    if matches!(ct[0], '"' | '\'' | '-' | ',' | ';' | '.' | '?' | '!') {
        ct.remove(0);
    }
    if ct.len() < 2 {
        return ct;
    }
    if matches!(
        ct[ct.len() - 1],
        '-' | ',' | ';' | '.' | '?' | '!' | '\'' | '"'
    ) {
        ct.pop();
    }
    ct
}

struct State {
    ct: Chars,
    r1: Option<Chars>,
    r2: Option<Chars>,
    rv: Option<Chars>,
}

impl State {
    fn step1(&mut self) -> bool {
        for &(min, suffix, region, preceded, assign, replacement) in STEP1 {
            if self.ct.len() < min || !ends(Some(&self.ct), suffix) {
                continue;
            }
            let region = match region {
                1 => self.r1.as_ref(),
                2 => self.r2.as_ref(),
                _ => self.rv.as_ref(),
            };
            if !ends(region, suffix) {
                continue;
            }
            if let Some(p) = preceded
                && !suffix_preceded(&self.ct, suffix, p)
            {
                continue;
            }
            let next = match replacement {
                Some(to) => replace_suffix(&self.ct, suffix, to),
                None => remove_suffix(&self.ct, suffix),
            };
            if assign {
                self.ct = next;
            }
            return true;
        }
        false
    }

    fn step2(&mut self) -> bool {
        let Some(rv) = self.rv.as_ref() else {
            return false;
        };
        for &(min, suffix, removal) in STEP2 {
            if rv.len() >= min && ends(Some(rv), suffix) {
                self.ct = remove_suffix(&self.ct, removal);
                return true;
            }
        }
        false
    }

    fn step3(&mut self) {
        if let Some(rv) = self.rv.as_ref()
            && ends(Some(rv), "i")
            && suffix_preceded(rv, "i", "c")
        {
            self.ct = remove_suffix(&self.ct, "i");
        }
    }

    fn step4(&mut self) {
        let Some(rv) = self.rv.as_ref() else {
            return;
        };
        for suffix in ["os", "a", "i", "o"] {
            if ends(Some(rv), suffix) {
                self.ct = remove_suffix(&self.ct, suffix);
                return;
            }
        }
    }

    fn step5(&mut self) {
        let Some(rv) = self.rv.as_ref() else {
            return;
        };
        if !ends(Some(rv), "e") {
            return;
        }
        if suffix_preceded(rv, "e", "gu") {
            self.ct = remove_suffix(&self.ct, "e");
            self.ct = remove_suffix(&self.ct, "u");
        } else if suffix_preceded(rv, "e", "ci") {
            self.ct = remove_suffix(&self.ct, "e");
            self.ct = remove_suffix(&self.ct, "i");
        } else {
            self.ct = remove_suffix(&self.ct, "e");
        }
    }
}

/// Stems `term`; `None` means the term is not indexable and stays as it is.
pub fn brazilian_stem(term: &str) -> Option<String> {
    let ct = create_ct(term);
    if !(ct.len() < 30 && ct.len() > 2) {
        return None;
    }
    if !ct.iter().all(|c| c.is_alphabetic()) {
        return Some(ct.iter().collect());
    }
    let r1 = region_r1(&ct);
    let r2 = r1.as_ref().and_then(region_r1);
    let rv = region_rv(&ct);
    let mut state = State { ct, r1, r2, rv };
    let altered = state.step1() || state.step2();
    if altered {
        state.step3();
    } else {
        state.step4();
    }
    state.step5();
    Some(state.ct.iter().collect())
}

/// Minimum length, suffix, region (1, 2 or RV as 3), required preceding text, whether the result
/// is kept, replacement.
type Step1Rule = (
    usize,
    &'static str,
    u8,
    Option<&'static str>,
    bool,
    Option<&'static str>,
);

const STEP1: &[Step1Rule] = &[
    (0, "uciones", 2, None, true, Some("u")),
    (6, "imentos", 2, None, true, None),
    (6, "amentos", 2, None, true, None),
    (6, "adores", 2, None, true, None),
    (6, "adoras", 2, None, true, None),
    (6, "logias", 2, None, false, Some("log")),
    (6, "encias", 2, None, true, Some("ente")),
    (6, "amente", 1, None, true, None),
    (6, "idades", 2, None, true, None),
    (5, "acoes", 2, None, true, None),
    (5, "imento", 2, None, true, None),
    (5, "amento", 2, None, true, None),
    (5, "adora", 2, None, true, None),
    (5, "ismos", 2, None, true, None),
    (5, "istas", 2, None, true, None),
    (5, "logia", 2, None, true, Some("log")),
    (5, "ucion", 2, None, true, Some("u")),
    (5, "encia", 2, None, true, Some("ente")),
    (5, "mente", 2, None, true, None),
    (5, "idade", 2, None, true, None),
    (4, "acao", 2, None, true, None),
    (4, "ezas", 2, None, true, None),
    (4, "icos", 2, None, true, None),
    (4, "icas", 2, None, true, None),
    (4, "ismo", 2, None, true, None),
    (4, "avel", 2, None, true, None),
    (4, "ivel", 2, None, true, None),
    (4, "ista", 2, None, true, None),
    (4, "osos", 2, None, true, None),
    (4, "osas", 2, None, true, None),
    (4, "ador", 2, None, true, None),
    (4, "ivas", 2, None, true, None),
    (4, "ivos", 2, None, true, None),
    (4, "iras", 3, Some("e"), true, Some("ir")),
    (3, "eza", 2, None, true, None),
    (3, "ico", 2, None, true, None),
    (3, "ica", 2, None, true, None),
    (3, "oso", 2, None, true, None),
    (3, "osa", 2, None, true, None),
    (3, "iva", 2, None, true, None),
    (3, "ivo", 2, None, true, None),
    (3, "ira", 3, Some("e"), true, Some("ir")),
];

const STEP2: &[(usize, &str, &str)] = &[
    (7, "issemos", "issemos"),
    (7, "essemos", "essemos"),
    (7, "assemos", "assemos"),
    (7, "ariamos", "ariamos"),
    (7, "eriamos", "eriamos"),
    (7, "iriamos", "iriamos"),
    (6, "iremos", "iremos"),
    (6, "eremos", "eremos"),
    (6, "aremos", "aremos"),
    (6, "avamos", "avamos"),
    (6, "iramos", "iramos"),
    (6, "eramos", "eramos"),
    (6, "aramos", "aramos"),
    (6, "asseis", "asseis"),
    (6, "esseis", "esseis"),
    (6, "isseis", "isseis"),
    (6, "arieis", "arieis"),
    (6, "erieis", "erieis"),
    (6, "irieis", "irieis"),
    (5, "irmos", "irmos"),
    (5, "iamos", "iamos"),
    (5, "armos", "armos"),
    (5, "ermos", "ermos"),
    (5, "areis", "areis"),
    (5, "ereis", "ereis"),
    (5, "ireis", "ireis"),
    (5, "asses", "asses"),
    (5, "esses", "esses"),
    (5, "isses", "isses"),
    (5, "astes", "astes"),
    (5, "assem", "assem"),
    (5, "essem", "essem"),
    (5, "issem", "issem"),
    (5, "ardes", "ardes"),
    (5, "erdes", "erdes"),
    (5, "irdes", "irdes"),
    (5, "ariam", "ariam"),
    (5, "eriam", "eriam"),
    (5, "iriam", "iriam"),
    (5, "arias", "arias"),
    (5, "erias", "erias"),
    (5, "irias", "irias"),
    (5, "estes", "estes"),
    (5, "istes", "istes"),
    (5, "areis", "areis"),
    (5, "aveis", "aveis"),
    (4, "aria", "aria"),
    (4, "eria", "eria"),
    (4, "iria", "iria"),
    (4, "asse", "asse"),
    (4, "esse", "esse"),
    (4, "isse", "isse"),
    (4, "aste", "aste"),
    (4, "este", "este"),
    (4, "iste", "iste"),
    (4, "arei", "arei"),
    (4, "erei", "erei"),
    (4, "irei", "irei"),
    (4, "aram", "aram"),
    (4, "eram", "eram"),
    (4, "iram", "iram"),
    (4, "avam", "avam"),
    (4, "arem", "arem"),
    (4, "erem", "erem"),
    (4, "irem", "irem"),
    (4, "ando", "ando"),
    (4, "endo", "endo"),
    (4, "indo", "indo"),
    (4, "arao", "arao"),
    (4, "erao", "erao"),
    (4, "irao", "irao"),
    (4, "adas", "adas"),
    (4, "idas", "idas"),
    (4, "aras", "aras"),
    (4, "eras", "eras"),
    (4, "iras", "iras"),
    (4, "avas", "avas"),
    (4, "ares", "ares"),
    (4, "eres", "eres"),
    (4, "ires", "ires"),
    (4, "ados", "ados"),
    (4, "idos", "idos"),
    (4, "amos", "amos"),
    (4, "emos", "emos"),
    (4, "imos", "imos"),
    (4, "iras", "iras"),
    (4, "ieis", "ieis"),
    (3, "ada", "ada"),
    (3, "ida", "ida"),
    (3, "ara", "ara"),
    (3, "era", "era"),
    (3, "ira", "ava"),
    (3, "iam", "iam"),
    (3, "ado", "ado"),
    (3, "ido", "ido"),
    (3, "ias", "ias"),
    (3, "ais", "ais"),
    (3, "eis", "eis"),
    (3, "ira", "ira"),
    (3, "ear", "ear"),
    (2, "ia", "ia"),
    (2, "ei", "ei"),
    (2, "am", "am"),
    (2, "em", "em"),
    (2, "ar", "ar"),
    (2, "er", "er"),
    (2, "ir", "ir"),
    (2, "as", "as"),
    (2, "es", "es"),
    (2, "is", "is"),
    (2, "eu", "eu"),
    (2, "iu", "iu"),
    (2, "iu", "iu"),
    (2, "ou", "ou"),
];
