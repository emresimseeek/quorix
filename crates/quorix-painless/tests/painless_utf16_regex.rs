//! Tests for UTF-16 `java.lang.String` parity, Java -> Rust
//! regex translation, and bounded fancy-regex ReDoS termination.

use quorix_painless::{
    CASE_INSENSITIVE, CompiledPattern, DOTALL, ERR_REGEX_LIMIT_EXCEEDED, LITERAL, MULTILINE,
    PainlessString, RegexConfig, RegexEngineKind, ScriptArena, ScriptError,
    UNICODE_CHARACTER_CLASS, translate_java_regex, utf16_len,
};

fn compile(pattern: &str, flags: u32) -> CompiledPattern {
    CompiledPattern::compile(pattern, flags, RegexConfig::default()).expect("compile pattern")
}

#[test]
fn ascii_utf16_operations_are_exact() {
    let s = PainlessString::new("hello");
    assert!(s.is_ascii());
    assert_eq!(s.utf16_len(), 5);
    assert_eq!(s.length(), 5);
    assert_eq!(s.char_at(1), Ok(u16::from(b'e')));
    assert_eq!(s.char_at(5), Err(ScriptError::IndexOutOfBounds));
    assert_eq!(s.code_point_at(0), Ok(u32::from(b'h')));
    assert_eq!(s.substring(1), Ok("ello".to_owned()));
    assert_eq!(s.substring_range(1, 4), Ok("ell".to_owned()));
    assert_eq!(s.substring_range(4, 1), Err(ScriptError::IndexOutOfBounds));
    assert_eq!(s.substring(6), Err(ScriptError::IndexOutOfBounds));
    assert_eq!(s.index_of("ll", 0), 2);
    assert_eq!(s.index_of("ll", -10), 2);
    assert_eq!(s.index_of("ll", 3), -1);
    assert_eq!(s.last_index_of("l", 10), 3);
    assert_eq!(s.last_index_of("l", 2), 2);
    assert_eq!(s.last_index_of("l", -1), -1);
    assert!(s.contains("ell"));
    assert!(!s.contains("xyz"));
    assert!(s.starts_with("he", 0));
    assert!(s.starts_with("ll", 2));
    assert!(!s.starts_with("ll", 6));
    assert!(s.ends_with("lo"));
    assert_eq!(s.replace_literal("l", "L"), "heLLo");
    assert_eq!(s.utf8_byte_to_utf16_offset(3), 3);
    assert_eq!(s.utf16_offset_to_utf8_byte(3), Ok(3));
}

#[test]
fn turkish_and_cjk_utf16_parity() {
    let turkish = PainlessString::new("İstanbul ğüşöçİı");
    assert!(!turkish.is_ascii());
    assert_eq!(turkish.utf16_len(), 16);
    assert_eq!(turkish.char_at(0), Ok(0x0130));
    assert_eq!(turkish.code_point_at(0), Ok(0x0130));
    assert_eq!(turkish.char_at(9), Ok('ğ' as u16));
    assert_eq!(turkish.substring_range(0, 1), Ok("İ".to_owned()));
    assert_eq!(turkish.substring(9), Ok("ğüşöçİı".to_owned()));
    assert_eq!(turkish.index_of("ğüşöç", 0), 9);
    assert_eq!(turkish.index_of("İ", 1), 14);
    assert_eq!(turkish.last_index_of("İ", 16), 14);
    assert!(turkish.starts_with("stanbul", 1));
    assert_eq!(turkish.utf8_byte_to_utf16_offset("İ".len()), 1);
    assert_eq!(turkish.utf16_offset_to_utf8_byte(1), Ok("İ".len()));

    let cjk = PainlessString::new("日本語テスト");
    assert!(!cjk.is_ascii());
    assert_eq!(cjk.utf16_len(), 6);
    assert_eq!(cjk.char_at(0), Ok('日' as u16));
    assert_eq!(cjk.code_point_at(1), Ok(u32::from('本')));
    assert_eq!(cjk.index_of("テスト", 0), 3);
    assert_eq!(cjk.last_index_of("本", 6), 1);
    assert_eq!(cjk.substring(3), Ok("テスト".to_owned()));
    assert_eq!(cjk.substring_range(0, 3), Ok("日本語".to_owned()));
    assert!(cjk.starts_with("語テ", 2));
    assert!(cjk.ends_with("スト"));
    assert_eq!(utf16_len("日本語テスト"), 6);
}

#[test]
fn supplementary_plane_emoji_uses_utf16_surrogate_units() {
    let s = PainlessString::new("a😀b🚀c");
    assert!(!s.is_ascii());
    assert_eq!(s.utf16_len(), 7);
    assert_eq!("😀".chars().count(), 1);
    assert_eq!(PainlessString::new("😀").utf16_len(), 2);

    // a=0, 😀=1..3 (D83D DE00), b=3, 🚀=4..6 (D83D DE80), c=6
    assert_eq!(s.char_at(0), Ok(u16::from(b'a')));
    assert_eq!(s.char_at(1), Ok(0xD83D));
    assert_eq!(s.char_at(2), Ok(0xDE00));
    assert_eq!(s.char_at(3), Ok(u16::from(b'b')));
    assert_eq!(s.char_at(4), Ok(0xD83D));
    assert_eq!(s.char_at(5), Ok(0xDE80));
    assert_eq!(s.code_point_at(1), Ok(0x1F600));
    assert_eq!(s.code_point_at(4), Ok(0x1F680));
    assert_eq!(s.code_point_at(2), Ok(0xDE00));

    assert_eq!(s.index_of("b", 0), 3);
    assert_eq!(s.index_of("c", 0), 6);
    assert_eq!(s.index_of("🚀", 0), 4);
    assert_eq!(s.index_of("a", -3), 0);
    assert_eq!(s.index_of("b", 3), 3);
    assert_eq!(s.index_of("🚀", 5), -1);
    assert_eq!(s.last_index_of("a", 10), 0);
    assert_eq!(s.last_index_of("🚀", 10), 4);
    assert_eq!(s.last_index_of("b", 2), -1);

    assert_eq!(s.substring(1), Ok("😀b🚀c".to_owned()));
    assert_eq!(s.substring_range(0, 1), Ok("a".to_owned()));
    assert_eq!(s.substring_range(1, 3), Ok("😀".to_owned()));
    assert_eq!(s.substring_range(3, 4), Ok("b".to_owned()));
    assert_eq!(s.substring_range(1, 7), Ok("😀b🚀c".to_owned()));
    // Splitting a surrogate pair cannot be represented as UTF-8.
    assert_eq!(s.substring_range(1, 2), Err(ScriptError::IllegalArgument));
    assert_eq!(s.substring_range(2, 3), Err(ScriptError::IllegalArgument));
    assert_eq!(s.substring_range(0, 2), Err(ScriptError::IllegalArgument));
    assert_eq!(s.substring_range(4, 5), Err(ScriptError::IllegalArgument));
    assert_eq!(s.substring_range(5, 2), Err(ScriptError::IndexOutOfBounds));
    assert_eq!(s.substring(8), Err(ScriptError::IndexOutOfBounds));

    assert!(s.starts_with("😀", 1));
    assert!(!s.starts_with("😀", 2));
    assert!(s.starts_with("b🚀", 3));
    assert!(s.ends_with("🚀c"));
    assert!(s.contains("b🚀c"));
    assert_eq!(s.replace_literal("b", "B"), "a😀B🚀c");

    assert_eq!(s.utf8_byte_to_utf16_offset(1), 1);
    assert_eq!(s.utf8_byte_to_utf16_offset(5), 3);
    assert_eq!(s.utf8_byte_to_utf16_offset(10), 6);
    assert_eq!(s.utf16_offset_to_utf8_byte(3), Ok(5));
    assert_eq!(
        s.utf16_offset_to_utf8_byte(2),
        Err(ScriptError::IllegalArgument)
    );
    assert_eq!(s.utf16_offset_to_utf8_byte(7), Ok(11));
    assert_eq!(
        s.utf16_offset_to_utf8_byte(8),
        Err(ScriptError::IndexOutOfBounds)
    );
}

#[test]
fn arena_helpers_round_trip_painless_strings() {
    let mut arena = ScriptArena::with_default_limits();
    let value = arena.alloc_painless_str("a😀b").expect("alloc str");
    let view = arena.painless_str_from_handle(value).expect("string view");
    assert_eq!(view.utf16_len(), 4);
    assert_eq!(view.index_of("b", 0), 3);
    assert_eq!(view.substring_range(1, 3), Ok("😀".to_owned()));
    let view_free = quorix_painless::painless_str_from_handle(&arena, value).expect("free helper");
    assert_eq!(view_free.as_str(), "a😀b");
    let arena_alloc = quorix_painless::alloc_painless_str(&mut arena, "ğ").expect("free alloc");
    let view_second = arena.painless_str_from_handle(arena_alloc).unwrap();
    assert_eq!(view_second.utf16_len(), 1);
}

#[test]
fn java_ascii_shorthand_digits_exclude_arabic_indic_digits() {
    let translated = translate_java_regex(r"\d+", 0).unwrap();
    assert_eq!(translated.engine, RegexEngineKind::Linear);
    assert!(translated.pattern.contains("(?-u"));
    let pattern = compile(r"\d+", 0);
    assert_eq!(pattern.engine(), RegexEngineKind::Linear);

    let mut matcher = pattern.matcher("١٢٣ 456");
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.group_zero().unwrap(), Some("456"));
    assert_eq!((matcher.start(), matcher.end()), (4, 7));
    assert!(!matcher.find().unwrap());

    let mut full = pattern.matcher("123");
    assert!(full.matches().unwrap());
    assert_eq!((full.start(), full.end()), (0, 3));
    let mut not_full = pattern.matcher("١٢٣");
    assert!(!not_full.matches().unwrap());

    // Fancy patterns cannot use (?-u) on &str; shorthands expand to ASCII classes.
    let fancy_translated = translate_java_regex(r"(?=4)\d+", 0).unwrap();
    assert_eq!(fancy_translated.engine, RegexEngineKind::Fancy);
    assert!(fancy_translated.pattern.contains("[0-9]"));
    assert!(!fancy_translated.pattern.contains("\\d"));
    let fancy = compile(r"(?=4)\d+", 0);
    let mut fancy_matcher = fancy.matcher("١٢٣ 456");
    assert!(fancy_matcher.find().unwrap());
    assert_eq!(fancy_matcher.group_zero().unwrap(), Some("456"));
    assert_eq!((fancy_matcher.start(), fancy_matcher.end()), (4, 7));
}

#[test]
fn unicode_character_class_and_inline_u_keep_unicode_digits() {
    let pattern = compile(r"\d+", UNICODE_CHARACTER_CLASS);
    let mut matcher = pattern.matcher("١٢٣ 456");
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.group_zero().unwrap(), Some("١٢٣"));
    assert_eq!((matcher.start(), matcher.end()), (0, 3));

    let inline = compile(r"(?U)\d+", 0);
    assert_eq!(inline.engine(), RegexEngineKind::Linear);
    let mut matcher = inline.matcher("١٢٣ 456");
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.group_zero().unwrap(), Some("١٢٣"));
}

#[test]
fn flags_preserve_case_insensitivity_multiline_dotall_and_literal() {
    let ci = compile("abc", CASE_INSENSITIVE | MULTILINE | DOTALL);
    assert!(ci.matcher("xxABCyy").find().unwrap());
    let mut matcher = ci.matcher("xxABCyy");
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.group_zero().unwrap(), Some("ABC"));

    let literal = compile("a.b", LITERAL);
    assert_eq!(literal.engine(), RegexEngineKind::Linear);
    assert!(!literal.matcher("axb").find().unwrap());
    let mut matcher = literal.matcher("xa.by");
    assert!(matcher.find().unwrap());
    assert_eq!((matcher.start(), matcher.end()), (1, 4));

    let dotall = compile("a.b", DOTALL);
    let mut matcher = dotall.matcher("a\nb");
    assert!(matcher.find().unwrap());
    assert_eq!((matcher.start(), matcher.end()), (0, 3));
}

#[test]
fn character_class_intersections_and_subtractions_match_java() {
    let consonants = compile("[a-z&&[^aeiou]]", 0);
    assert_eq!(consonants.engine(), RegexEngineKind::Linear);
    let mut matcher = consonants.matcher("aeiobc");
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.group_zero().unwrap(), Some("b"));
    assert_eq!((matcher.start(), matcher.end()), (4, 5));
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.group_zero().unwrap(), Some("c"));
    assert!(!matcher.find().unwrap());

    let d_to_f = compile("[a-z&&[d-f]]", 0);
    let mut matcher = d_to_f.matcher("agdefz");
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.group_zero().unwrap(), Some("d"));
    for expected in ["e", "f"] {
        assert!(matcher.find().unwrap());
        assert_eq!(matcher.group_zero().unwrap(), Some(expected));
    }
    assert!(!matcher.find().unwrap());

    let nested = compile("[[a-c]&&[^b]]", 0);
    let mut matcher = nested.matcher("abc");
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.group_zero().unwrap(), Some("a"));
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.group_zero().unwrap(), Some("c"));
    assert!(!matcher.find().unwrap());
}

#[test]
fn possessive_quantifier_routes_to_fancy_engine() {
    let translated = translate_java_regex("a++", 0).unwrap();
    assert_eq!(translated.engine, RegexEngineKind::Fancy);
    let pattern = compile("a++", 0);
    assert_eq!(pattern.engine(), RegexEngineKind::Fancy);

    let mut matcher = pattern.matcher("aaa");
    assert!(matcher.matches().unwrap());
    assert_eq!((matcher.start(), matcher.end()), (0, 3));

    let possessive_then_a = compile("a++a", 0);
    assert_eq!(possessive_then_a.engine(), RegexEngineKind::Fancy);
    let mut matcher = possessive_then_a.matcher("aaaa");
    assert!(!matcher.matches().unwrap());
}

#[test]
fn find_vs_full_match_and_looking_at() {
    let pattern = compile("foo", 0);
    let mut find_matcher = pattern.matcher("xxfooYY");
    assert!(find_matcher.find().unwrap());
    assert_eq!((find_matcher.start(), find_matcher.end()), (2, 5));
    assert_eq!(find_matcher.group_zero().unwrap(), Some("foo"));

    let mut full_matcher = pattern.matcher("xxfooYY");
    assert!(!full_matcher.matches().unwrap());
    let mut exact = pattern.matcher("foo");
    assert!(exact.matches().unwrap());
    assert_eq!((exact.start(), exact.end()), (0, 3));

    // Alternation full-match must consider all branches.
    let alt = compile("a|ab", 0);
    let mut alt_matcher = alt.matcher("ab");
    assert!(alt_matcher.matches().unwrap());
    assert_eq!(alt_matcher.group_zero().unwrap(), Some("ab"));

    let mut looking = pattern.matcher("foobar");
    assert!(looking.looking_at().unwrap());
    assert_eq!((looking.start(), looking.end()), (0, 3));
    let mut not_looking = pattern.matcher("xfoo");
    assert!(!not_looking.looking_at().unwrap());
}

#[test]
fn matcher_utf16_offsets_on_emoji_input() {
    let pattern = compile("foo", 0);
    let mut matcher = pattern.matcher("a😀foo");
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.start(), 3);
    assert_eq!(matcher.end(), 6);
    assert_eq!(matcher.span(), (3, 6));
    assert_eq!(matcher.start_group(0).unwrap(), Some(3));
    assert_eq!(matcher.end_group(0).unwrap(), Some(6));
    assert_eq!(matcher.group_zero().unwrap(), Some("foo"));

    let digits = compile("[0-9]+", 0);
    let mut matcher = digits.matcher("a😀42b");
    assert!(matcher.find().unwrap());
    assert_eq!((matcher.start(), matcher.end()), (3, 5));
    assert_eq!(matcher.group_zero().unwrap(), Some("42"));
}

#[test]
fn named_groups_captures_and_replacement_expansion() {
    let pattern = compile(r"(?<id>\d+)-(\w+)", 0);
    assert_eq!(pattern.group_count(), 2);
    let mut matcher = pattern.matcher("item 42-abc");
    assert!(matcher.find().unwrap());
    assert_eq!(matcher.group_count(), 2);
    assert_eq!(matcher.group(0).unwrap(), Some("42-abc"));
    assert_eq!(matcher.group(1).unwrap(), Some("42"));
    assert_eq!(matcher.group(2).unwrap(), Some("abc"));
    assert_eq!(matcher.group(3), Err(ScriptError::IndexOutOfBounds));
    assert_eq!(matcher.named_group("id").unwrap(), Some("42"));
    assert_eq!(
        matcher.named_group("missing"),
        Err(ScriptError::IllegalArgument)
    );
    assert_eq!(matcher.start_group(1).unwrap(), Some(5));
    assert_eq!(matcher.end_group(2).unwrap(), Some(11));

    let replaced = matcher.replace_all("${id}:$2:$0").unwrap();
    assert_eq!(replaced, "item 42:abc:42-abc");

    let mut matcher = pattern.matcher("item 42-abc");
    assert!(matcher.find().unwrap());
    let first = matcher.replace_first("[$1]").unwrap();
    assert_eq!(first, "item [42]");

    let input = PainlessString::new("item 42-abc");
    assert_eq!(input.replace_all(&pattern, "<${id}>").unwrap(), "item <42>");
    assert_eq!(input.replace_first(&pattern, "<$1>").unwrap(), "item <42>");

    // Replacement on emoji input uses byte spans but preserves UTF-16 offsets.
    let emoji_pattern = compile(r"(\d+)", 0);
    let emoji_input = PainlessString::new("😀42🚀7");
    assert_eq!(
        emoji_input.replace_all(&emoji_pattern, "#$1").unwrap(),
        "😀#42🚀#7"
    );
    let mut emoji_matcher = emoji_pattern.matcher("😀42🚀7");
    assert!(emoji_matcher.find().unwrap());
    assert_eq!((emoji_matcher.start(), emoji_matcher.end()), (2, 4));
    assert!(emoji_matcher.find().unwrap());
    assert_eq!((emoji_matcher.start(), emoji_matcher.end()), (6, 7));
}

#[test]
fn matcher_reset_and_find_from() {
    let pattern = compile("ab", 0);
    let mut matcher = pattern.matcher("abxxab");
    assert!(matcher.find().unwrap());
    assert_eq!((matcher.start(), matcher.end()), (0, 2));
    assert!(matcher.find().unwrap());
    assert_eq!((matcher.start(), matcher.end()), (4, 6));
    assert!(!matcher.find().unwrap());
    matcher.reset();
    assert!(matcher.find().unwrap());
    assert_eq!((matcher.start(), matcher.end()), (0, 2));

    assert!(matcher.find_from(1).unwrap());
    assert_eq!((matcher.start(), matcher.end()), (4, 6));
    assert!(!matcher.find_from(6).unwrap());

    let emoji = compile("🚀", 0);
    let mut matcher = emoji.matcher("a😀b🚀c");
    assert!(matcher.find_from(4).unwrap());
    assert_eq!((matcher.start(), matcher.end()), (4, 6));
}

#[test]
fn string_split_matches_java_limit_semantics() {
    let comma = compile(",", 0);

    let s = PainlessString::new("a,b,c");
    assert_eq!(s.split(&comma, 0).unwrap(), vec!["a", "b", "c"]);
    assert_eq!(s.split(&comma, -1).unwrap(), vec!["a", "b", "c"]);
    assert_eq!(s.split(&comma, 2).unwrap(), vec!["a", "b,c"]);
    assert_eq!(s.split(&comma, 1).unwrap(), vec!["a,b,c"]);

    let trailing = PainlessString::new("a,b,,");
    assert_eq!(trailing.split(&comma, 0).unwrap(), vec!["a", "b"]);
    assert_eq!(trailing.split(&comma, -1).unwrap(), vec!["a", "b", "", ""]);
    assert_eq!(trailing.split(&comma, 5).unwrap(), vec!["a", "b", "", ""]);
    assert_eq!(trailing.split(&comma, 2).unwrap(), vec!["a", "b,,"]);

    assert_eq!(
        PainlessString::new(",").split(&comma, 0).unwrap(),
        Vec::<String>::new()
    );
    assert_eq!(PainlessString::new("").split(&comma, 0).unwrap(), vec![""]);
    assert_eq!(
        PainlessString::new("a,,b").split(&comma, -1).unwrap(),
        vec!["a", "", "b"]
    );

    let whitespace = compile(r"\s+", 0);
    let spaced = PainlessString::new("a  😀   b");
    assert_eq!(spaced.split(&whitespace, 0).unwrap(), vec!["a", "😀", "b"]);
}

#[test]
fn regex_limit_exceeded_maps_to_script_exception_400() {
    let scale = if cfg!(miri) { 8usize } else { 40usize };
    let config = RegexConfig {
        limit_factor: 6,
        min_backtrack_limit: if cfg!(miri) { 32 } else { 1024 },
    };
    assert_eq!(config.backtrack_limit_for(1), config.min_backtrack_limit);
    assert_eq!(RegexConfig::default().limit_factor, 6);

    let hard_backref = CompiledPattern::compile(r"^(a+)+\1$", 0, config).expect("compile backref");
    assert_eq!(hard_backref.engine(), RegexEngineKind::Fancy);
    let input = "a".repeat(scale) + "!";
    let mut matcher = hard_backref.matcher(&input);
    let err = matcher.find().expect_err("backtracking must be bounded");
    assert_eq!(err, ScriptError::RegexLimitExceeded);
    assert_eq!(err.error_code(), ERR_REGEX_LIMIT_EXCEEDED);
    assert_eq!(err.error_code(), 13);
    assert_eq!(err.error_type(), "script_exception");
    let envelope = err.to_envelope();
    assert_eq!(envelope.status, 400);
    assert_eq!(envelope.error.error_type, "script_exception");
    assert_eq!(err.cause_type(), "regex_limit_exceeded");

    let hard_lookahead =
        CompiledPattern::compile(r"(?:(?=a+)a+)+b", 0, config).expect("compile lookahead");
    assert_eq!(hard_lookahead.engine(), RegexEngineKind::Fancy);
    let mut matcher = hard_lookahead.matcher(&input);
    let err = matcher
        .find()
        .expect_err("lookaround backtracking must be bounded");
    assert_eq!(err, ScriptError::RegexLimitExceeded);
    assert_eq!(err.to_envelope().status, 400);

    // Linear engine is immune to catastrophic backtracking.
    let linear = CompiledPattern::compile(r"(a+)+b", 0, config).expect("compile linear");
    assert_eq!(linear.engine(), RegexEngineKind::Linear);
    let linear_scale = if cfg!(miri) { 64usize } else { 2_000usize };
    let linear_input = "a".repeat(linear_scale) + "!";
    let mut matcher = linear.matcher(&linear_input);
    assert!(!matcher.find().unwrap());
}
