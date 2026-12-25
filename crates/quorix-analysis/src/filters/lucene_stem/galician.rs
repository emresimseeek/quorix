//! Galician stemmer: the RSLP step rules of Lucene 10.6 (`galician.rslp`) applied the way its
//! `GalicianStemmer` does.

use std::sync::LazyLock;

const RULES: &str = include_str!("galician.rslp");

struct Rule {
    suffix: Vec<char>,
    replacement: Vec<char>,
    min: usize,
    /// Words, or word endings, that the rule must not touch.
    exceptions: Vec<Vec<char>>,
    whole_word_exceptions: bool,
}

struct Step {
    name: String,
    rules: Vec<Rule>,
    min: usize,
    suffixes: Vec<Vec<char>>,
}

enum Tok {
    Str(String),
    Num(usize),
    List(Vec<String>),
}

fn tokens(line: &str) -> Vec<Tok> {
    let chars: Vec<char> = line.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    let mut depth = 0;
    let mut list: Vec<String> = Vec::new();
    while i < chars.len() {
        match chars[i] {
            '"' => {
                let mut j = i + 1;
                while j < chars.len() && chars[j] != '"' {
                    j += 1;
                }
                let text: String = chars[i + 1..j].iter().collect();
                if depth >= 2 {
                    list.push(text);
                } else {
                    out.push(Tok::Str(text));
                }
                i = j;
            }
            '{' => {
                depth += 1;
                if depth == 2 {
                    list.clear();
                }
            }
            '}' => {
                if depth == 2 {
                    out.push(Tok::List(std::mem::take(&mut list)));
                }
                depth -= 1;
            }
            c if c.is_ascii_digit() && depth == 1 => {
                let mut j = i;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
                let n: String = chars[i..j].iter().collect();
                out.push(Tok::Num(n.parse().unwrap_or(0)));
                i = j - 1;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

fn parse(text: &str) -> Vec<Step> {
    let mut steps = Vec::new();
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    while let Some(header) = lines.next() {
        let toks = tokens(header);
        let (Some(Tok::Str(name)), Some(Tok::Num(min)), Some(Tok::Num(kind))) =
            (toks.first(), toks.get(1), toks.get(2))
        else {
            continue;
        };
        let suffixes: Vec<Vec<char>> = match toks.get(3) {
            Some(Tok::List(l)) => l.iter().map(|s| s.chars().collect()).collect(),
            _ => Vec::new(),
        };
        let mut rules = Vec::new();
        for line in lines.by_ref() {
            let t = tokens(line);
            if let (Some(Tok::Str(suffix)), Some(Tok::Num(rmin))) = (t.first(), t.get(1)) {
                let replacement = match t.get(2) {
                    Some(Tok::Str(r)) => r.chars().collect(),
                    _ => Vec::new(),
                };
                let exceptions = match t.last() {
                    Some(Tok::List(l)) => l.iter().map(|s| s.chars().collect()).collect(),
                    _ => Vec::new(),
                };
                rules.push(Rule {
                    suffix: suffix.chars().collect(),
                    replacement,
                    min: *rmin,
                    exceptions,
                    whole_word_exceptions: *kind == 1,
                });
            }
            if line.ends_with(';') {
                break;
            }
        }
        let min = if *min == 0 {
            rules
                .iter()
                .map(|r| r.min + r.suffix.len())
                .min()
                .unwrap_or(usize::MAX)
        } else {
            *min
        };
        steps.push(Step {
            name: name.clone(),
            rules,
            min,
            suffixes,
        });
    }
    steps
}

fn ends_with(s: &[char], suffix: &[char]) -> bool {
    s.len() >= suffix.len() && s[s.len() - suffix.len()..] == *suffix
}

impl Rule {
    fn matches(&self, s: &[char]) -> bool {
        if s.len() < self.suffix.len() + self.min || !ends_with(s, &self.suffix) {
            return false;
        }
        if self.whole_word_exceptions {
            !self.exceptions.iter().any(|e| e.as_slice() == s)
        } else {
            !self.exceptions.iter().any(|e| ends_with(s, e))
        }
    }
}

impl Step {
    fn apply(&self, s: &mut Vec<char>) {
        if s.len() < self.min {
            return;
        }
        if !self.suffixes.is_empty() && !self.suffixes.iter().any(|suf| ends_with(s, suf)) {
            return;
        }
        for rule in &self.rules {
            if rule.matches(s) {
                let keep = s.len() - rule.suffix.len();
                s.truncate(keep);
                s.extend_from_slice(&rule.replacement);
                return;
            }
        }
    }
}

struct Steps {
    plural: Step,
    unification: Step,
    adverb: Step,
    augmentative: Step,
    noun: Step,
    verb: Step,
    vowel: Step,
}

static STEPS: LazyLock<Steps> = LazyLock::new(|| {
    let mut all = parse(RULES);
    let mut take = |name: &str| {
        let at = all.iter().position(|s| s.name == name);
        at.map(|i| all.swap_remove(i)).unwrap_or_else(|| Step {
            name: name.to_owned(),
            rules: Vec::new(),
            min: usize::MAX,
            suffixes: Vec::new(),
        })
    };
    Steps {
        plural: take("Plural"),
        unification: take("Unification"),
        adverb: take("Adverb"),
        augmentative: take("Augmentative"),
        noun: take("Noun"),
        verb: take("Verb"),
        vowel: take("Vowel"),
    }
});

/// `minimal_galician`: the plural rules only; `None` when the word stays as it is.
pub fn galician_minimal_stem(word: &str) -> Option<String> {
    let mut s: Vec<char> = word.chars().collect();
    STEPS.plural.apply(&mut s);
    let stemmed: String = s.into_iter().collect();
    (stemmed != word).then_some(stemmed)
}

/// Stems `word`; `None` when it stays as it is.
pub fn galician_stem(word: &str) -> Option<String> {
    let steps = &*STEPS;
    let mut s: Vec<char> = word.chars().collect();
    steps.plural.apply(&mut s);
    steps.unification.apply(&mut s);
    steps.adverb.apply(&mut s);
    loop {
        let before = s.len();
        steps.augmentative.apply(&mut s);
        if s.len() == before {
            break;
        }
    }
    let before = s.len();
    steps.noun.apply(&mut s);
    if s.len() == before {
        steps.verb.apply(&mut s);
    }
    steps.vowel.apply(&mut s);
    for c in &mut s {
        *c = match *c {
            'á' => 'a',
            'é' | 'ê' => 'e',
            'í' => 'i',
            'ó' => 'o',
            'ú' => 'u',
            other => other,
        };
    }
    let out: String = s.into_iter().collect();
    (out != word).then_some(out)
}

const PORTUGUESE_RULES: &str = include_str!("portuguese.rslp");

struct PortugueseSteps {
    plural: Step,
    adverb: Step,
    feminine: Step,
    augmentative: Step,
    noun: Step,
    verb: Step,
    vowel: Step,
}

static PORTUGUESE_STEPS: LazyLock<PortugueseSteps> = LazyLock::new(|| {
    let mut all = parse(PORTUGUESE_RULES);
    let mut take = |name: &str| {
        let at = all.iter().position(|s| s.name == name);
        at.map(|i| all.swap_remove(i)).unwrap_or_else(|| Step {
            name: name.to_owned(),
            rules: Vec::new(),
            min: usize::MAX,
            suffixes: Vec::new(),
        })
    };
    PortugueseSteps {
        plural: take("Plural"),
        adverb: take("Adverb"),
        feminine: take("Feminine"),
        augmentative: take("Augmentative"),
        noun: take("Noun"),
        verb: take("Verb"),
        vowel: take("Vowel"),
    }
});

/// `portuguese_rslp`: the RSLP stemmer of Lucene's `PortugueseStemmer`; `None` when unchanged.
pub fn portuguese_rslp_stem(word: &str) -> Option<String> {
    let steps = &*PORTUGUESE_STEPS;
    let mut s: Vec<char> = word.chars().collect();
    steps.plural.apply(&mut s);
    steps.adverb.apply(&mut s);
    steps.feminine.apply(&mut s);
    steps.augmentative.apply(&mut s);
    let before = s.len();
    steps.noun.apply(&mut s);
    if s.len() == before {
        let before = s.len();
        steps.verb.apply(&mut s);
        if s.len() == before {
            steps.vowel.apply(&mut s);
        }
    }
    for c in &mut s {
        *c = match *c {
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
            'ç' => 'c',
            'è' | 'é' | 'ê' | 'ë' => 'e',
            'ì' | 'í' | 'î' | 'ï' => 'i',
            'ñ' => 'n',
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
            'ù' | 'ú' | 'û' | 'ü' => 'u',
            'ý' | 'ÿ' => 'y',
            other => other,
        };
    }
    let out: String = s.into_iter().collect();
    (out != word).then_some(out)
}

/// `minimal_portuguese`: only the plural step of the RSLP rules.
pub fn portuguese_minimal_stem(word: &str) -> Option<String> {
    let mut s: Vec<char> = word.chars().collect();
    PORTUGUESE_STEPS.plural.apply(&mut s);
    let out: String = s.into_iter().collect();
    (out != word).then_some(out)
}
