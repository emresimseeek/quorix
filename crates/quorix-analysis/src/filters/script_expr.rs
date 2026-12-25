//! Small expression language for analysis predicates (`predicate_token_filter`, `condition`).
//!
//! It covers the token view of OpenSearch's predicate script context (`token.term`,
//! `token.position`, `token.positionIncrement`, `token.positionLength`, `token.startOffset`,
//! `token.endOffset`, `token.type`, `token.keyword`) with comparison, boolean and arithmetic
//! operators and the common `String` methods. Nothing here runs arbitrary code.

use quorix_common::{QuorixError, QuorixResult};

const MAX_SOURCE_LEN: usize = 4096;
const MAX_DEPTH: usize = 400;

/// Facts about one token handed to a predicate.
#[derive(Debug, Clone, Copy)]
pub struct TokenFacts<'a> {
    /// Token text.
    pub term: &'a str,
    /// Absolute position of the token.
    pub position: i64,
    /// Position increment.
    pub pos_inc: u32,
    /// Position length.
    pub pos_len: u32,
    /// Start offset in UTF-16 code units.
    pub start: u32,
    /// End offset in UTF-16 code units.
    pub end: u32,
    /// Token type string.
    pub kind: &'a str,
    /// Keyword attribute.
    pub keyword: bool,
}

#[derive(Debug, Clone, PartialEq)]
enum Value {
    Int(i64),
    Bool(bool),
    Str(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
}

#[derive(Debug, Clone)]
enum Node {
    Lit(Value),
    Var(&'static str),
    Not(Box<Node>),
    Neg(Box<Node>),
    Bin(Op, Box<Node>, Box<Node>),
    Call(Box<Node>, String, Vec<Node>),
}

/// A parsed predicate expression.
#[derive(Debug, Clone)]
pub struct ScriptExpr {
    source: String,
    root: Node,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Int(i64),
    Str(String),
    Ident(String),
    Sym(&'static str),
}

fn err(reason: String) -> QuorixError {
    QuorixError::IllegalArgument { reason }
}

fn lex(src: &str) -> QuorixResult<Vec<Tok>> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            if i < chars.len() && matches!(chars[i], 'L' | 'l') {
                i += 1;
            }
            let digits: String = chars[start..i]
                .iter()
                .filter(|d| d.is_ascii_digit())
                .collect();
            out.push(Tok::Int(digits.parse().map_err(|_| {
                err(format!("invalid number [{digits}] in script"))
            })?));
        } else if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(Tok::Ident(chars[start..i].iter().collect()));
        } else if c == '"' || c == '\'' {
            let quote = c;
            i += 1;
            let mut text = String::new();
            loop {
                let Some(&ch) = chars.get(i) else {
                    return Err(err("unterminated string literal in script".to_owned()));
                };
                i += 1;
                if ch == quote {
                    break;
                }
                if ch == '\\' {
                    let Some(&esc) = chars.get(i) else {
                        return Err(err("unterminated string literal in script".to_owned()));
                    };
                    i += 1;
                    text.push(match esc {
                        'n' => '\n',
                        't' => '\t',
                        other => other,
                    });
                } else {
                    text.push(ch);
                }
            }
            out.push(Tok::Str(text));
        } else {
            let two: String = chars[i..chars.len().min(i + 2)].iter().collect();
            let sym = match two.as_str() {
                "&&" => Some("&&"),
                "||" => Some("||"),
                "==" => Some("=="),
                "!=" => Some("!="),
                "<=" => Some("<="),
                ">=" => Some(">="),
                _ => None,
            };
            if let Some(sym) = sym {
                out.push(Tok::Sym(sym));
                i += 2;
                continue;
            }
            let sym = match c {
                '(' => "(",
                ')' => ")",
                ',' => ",",
                '.' => ".",
                '!' => "!",
                '<' => "<",
                '>' => ">",
                '+' => "+",
                '-' => "-",
                '*' => "*",
                '/' => "/",
                '%' => "%",
                ';' => ";",
                other => return Err(err(format!("unexpected character [{other}] in script"))),
            };
            out.push(Tok::Sym(sym));
            i += 1;
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn peek_sym(&self, sym: &str) -> bool {
        matches!(self.toks.get(self.pos), Some(Tok::Sym(s)) if *s == sym)
    }

    fn eat_sym(&mut self, sym: &str) -> bool {
        if self.peek_sym(sym) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn binary(&mut self, level: usize) -> QuorixResult<Node> {
        const LEVELS: [&[(&str, Op)]; 6] = [
            &[("||", Op::Or)],
            &[("&&", Op::And)],
            &[("==", Op::Eq), ("!=", Op::Ne)],
            &[("<=", Op::Le), (">=", Op::Ge), ("<", Op::Lt), (">", Op::Gt)],
            &[("+", Op::Add), ("-", Op::Sub)],
            &[("*", Op::Mul), ("/", Op::Div), ("%", Op::Rem)],
        ];
        if level == LEVELS.len() {
            return self.unary();
        }
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(err("script expression is nested too deeply".to_owned()));
        }
        let mut lhs = self.binary(level + 1)?;
        'outer: loop {
            for &(sym, op) in LEVELS[level] {
                if self.eat_sym(sym) {
                    let rhs = self.binary(level + 1)?;
                    lhs = Node::Bin(op, Box::new(lhs), Box::new(rhs));
                    continue 'outer;
                }
            }
            break;
        }
        self.depth -= 1;
        Ok(lhs)
    }

    fn unary(&mut self) -> QuorixResult<Node> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(err("script expression is nested too deeply".to_owned()));
        }
        let node = if self.eat_sym("!") {
            Node::Not(Box::new(self.unary()?))
        } else if self.eat_sym("-") {
            Node::Neg(Box::new(self.unary()?))
        } else {
            self.postfix()?
        };
        self.depth -= 1;
        Ok(node)
    }

    fn postfix(&mut self) -> QuorixResult<Node> {
        let mut node = self.primary()?;
        while self.eat_sym(".") {
            let Some(Tok::Ident(name)) = self.toks.get(self.pos).cloned() else {
                return Err(err("expected a member name after [.] in script".to_owned()));
            };
            self.pos += 1;
            let mut args = Vec::new();
            if self.eat_sym("(") && !self.eat_sym(")") {
                loop {
                    args.push(self.binary(0)?);
                    if self.eat_sym(")") {
                        break;
                    }
                    if !self.eat_sym(",") {
                        return Err(err("expected [,] or [)] in script call".to_owned()));
                    }
                }
            }
            node = Node::Call(Box::new(node), name, args);
        }
        Ok(node)
    }

    fn primary(&mut self) -> QuorixResult<Node> {
        let Some(tok) = self.toks.get(self.pos).cloned() else {
            return Err(err("unexpected end of script".to_owned()));
        };
        self.pos += 1;
        match tok {
            Tok::Int(n) => Ok(Node::Lit(Value::Int(n))),
            Tok::Str(s) => Ok(Node::Lit(Value::Str(s))),
            Tok::Sym("(") => {
                let inner = self.binary(0)?;
                if !self.eat_sym(")") {
                    return Err(err("expected [)] in script".to_owned()));
                }
                Ok(inner)
            }
            Tok::Ident(name) => match name.as_str() {
                "true" => Ok(Node::Lit(Value::Bool(true))),
                "false" => Ok(Node::Lit(Value::Bool(false))),
                "token" => {
                    if !self.eat_sym(".") {
                        return Err(err("expected a token member in script".to_owned()));
                    }
                    let Some(Tok::Ident(member)) = self.toks.get(self.pos).cloned() else {
                        return Err(err("expected a token member in script".to_owned()));
                    };
                    self.pos += 1;
                    if member == "getTerm" {
                        if !(self.eat_sym("(") && self.eat_sym(")")) {
                            return Err(err("expected [getTerm()] in script".to_owned()));
                        }
                        return variable("term");
                    }
                    variable(&member)
                }
                other => variable(other),
            },
            Tok::Sym(s) => Err(err(format!("unexpected [{s}] in script"))),
        }
    }
}

fn variable(name: &str) -> QuorixResult<Node> {
    let var = match name {
        "term" => "term",
        "position" => "position",
        "positionIncrement" | "pos_inc" => "positionIncrement",
        "positionLength" | "pos_len" => "positionLength",
        "startOffset" => "startOffset",
        "endOffset" => "endOffset",
        "type" => "type",
        "keyword" | "is_keyword" => "keyword",
        "length" => {
            return Ok(Node::Call(
                Box::new(Node::Var("term")),
                "length".to_owned(),
                vec![],
            ));
        }
        other => return Err(err(format!("unknown variable [{other}] in script"))),
    };
    Ok(Node::Var(var))
}

impl ScriptExpr {
    /// Parses `source`, refusing oversized or too deeply nested input.
    pub fn parse(source: &str) -> QuorixResult<Self> {
        if source.len() > MAX_SOURCE_LEN {
            return Err(err("script source is too long".to_owned()));
        }
        let trimmed = source.trim().trim_end_matches(';').trim();
        let toks = lex(trimmed)?;
        if toks.is_empty() {
            return Err(err("empty script source".to_owned()));
        }
        let mut parser = Parser {
            toks,
            pos: 0,
            depth: 0,
        };
        let root = parser.binary(0)?;
        if parser.pos != parser.toks.len() {
            return Err(err(format!(
                "unexpected trailing input in script [{source}]"
            )));
        }
        Ok(Self {
            source: source.to_owned(),
            root,
        })
    }

    /// Returns the original source.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Evaluates the predicate for one token; non-boolean results count as `false`.
    #[must_use]
    pub fn test(&self, facts: &TokenFacts<'_>) -> bool {
        matches!(eval(&self.root, facts), Some(Value::Bool(true)))
    }
}

fn eval(node: &Node, f: &TokenFacts<'_>) -> Option<Value> {
    match node {
        Node::Lit(v) => Some(v.clone()),
        Node::Var(name) => Some(match *name {
            "term" => Value::Str(f.term.to_owned()),
            "position" => Value::Int(f.position),
            "positionIncrement" => Value::Int(i64::from(f.pos_inc)),
            "positionLength" => Value::Int(i64::from(f.pos_len)),
            "startOffset" => Value::Int(i64::from(f.start)),
            "endOffset" => Value::Int(i64::from(f.end)),
            "type" => Value::Str(f.kind.to_owned()),
            _ => Value::Bool(f.keyword),
        }),
        Node::Not(inner) => match eval(inner, f)? {
            Value::Bool(b) => Some(Value::Bool(!b)),
            _ => None,
        },
        Node::Neg(inner) => match eval(inner, f)? {
            Value::Int(n) => Some(Value::Int(n.checked_neg()?)),
            _ => None,
        },
        Node::Bin(Op::And, a, b) => match eval(a, f)? {
            Value::Bool(false) => Some(Value::Bool(false)),
            Value::Bool(true) => eval(b, f),
            _ => None,
        },
        Node::Bin(Op::Or, a, b) => match eval(a, f)? {
            Value::Bool(true) => Some(Value::Bool(true)),
            Value::Bool(false) => eval(b, f),
            _ => None,
        },
        Node::Bin(op, a, b) => binary(*op, eval(a, f)?, eval(b, f)?),
        Node::Call(target, name, args) => {
            let Value::Str(s) = eval(target, f)? else {
                return None;
            };
            let arg = |i: usize| match args.get(i).map(|n| eval(n, f)) {
                Some(Some(Value::Str(v))) => Some(v),
                _ => None,
            };
            Some(match name.as_str() {
                "length" => Value::Int(i64::try_from(s.encode_utf16().count()).ok()?),
                "isEmpty" => Value::Bool(s.is_empty()),
                "startsWith" | "starts_with" => Value::Bool(s.starts_with(&arg(0)?)),
                "endsWith" | "ends_with" => Value::Bool(s.ends_with(&arg(0)?)),
                "contains" => Value::Bool(s.contains(&arg(0)?)),
                "equals" => Value::Bool(s == arg(0)?),
                "toString" => Value::Str(s),
                _ => return None,
            })
        }
    }
}

fn binary(op: Op, a: Value, b: Value) -> Option<Value> {
    use Value::{Bool, Int, Str};
    Some(match (op, a, b) {
        (Op::Eq, a, b) => Bool(a == b),
        (Op::Ne, a, b) => Bool(a != b),
        (Op::Lt, Int(a), Int(b)) => Bool(a < b),
        (Op::Le, Int(a), Int(b)) => Bool(a <= b),
        (Op::Gt, Int(a), Int(b)) => Bool(a > b),
        (Op::Ge, Int(a), Int(b)) => Bool(a >= b),
        (Op::Add, Int(a), Int(b)) => Int(a.checked_add(b)?),
        (Op::Add, Str(a), Str(b)) => Str(a + &b),
        (Op::Sub, Int(a), Int(b)) => Int(a.checked_sub(b)?),
        (Op::Mul, Int(a), Int(b)) => Int(a.checked_mul(b)?),
        (Op::Div, Int(a), Int(b)) => Int(a.checked_div(b)?),
        (Op::Rem, Int(a), Int(b)) => Int(a.checked_rem(b)?),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(term: &str, position: i64) -> TokenFacts<'_> {
        TokenFacts {
            term,
            position,
            pos_inc: 1,
            pos_len: 1,
            start: 4,
            end: 9,
            kind: "word",
            keyword: false,
        }
    }

    #[test]
    fn evaluates_term_and_position_predicates() {
        let long = ScriptExpr::parse("token.term.length() > 5").unwrap();
        assert!(long.test(&facts("Vorsprung", 0)));
        assert!(!long.test(&facts("Durch", 1)));
        let multi = ScriptExpr::parse(
            "token.position >= 1 && token.positionIncrement > 0 && token.startOffset > 0 && (token.positionLength == 1 || token.type == \"a\" || token.keyword)",
        )
        .unwrap();
        assert!(multi.test(&facts("x", 1)));
        assert!(!multi.test(&facts("x", 0)));
    }

    #[test]
    fn accepts_get_term_call() {
        let expr = ScriptExpr::parse("token.getTerm().length() < 5").unwrap();
        assert!(expr.test(&facts("the", 0)));
        assert!(!expr.test(&facts("foxes", 1)));
        assert!(ScriptExpr::parse("token.getTerm").is_err());
    }

    #[test]
    fn rejects_unknown_input_without_panicking() {
        assert!(ScriptExpr::parse("token.nope > 1").is_err());
        assert!(ScriptExpr::parse(&"(".repeat(500)).is_err());
        assert!(ScriptExpr::parse("").is_err());
    }
}
