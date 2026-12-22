//! 560+ multilingual golden test suite for Lucene 10.6.0 `StandardTokenizer` parity.

use quorix_analysis::{
    AnalysisScratch, Analyzer, CharReplaceFilter, DEFAULT_MAX_TOKEN_LENGTH, LowercaseTokenFilter,
    ResettableTokenStream, StandardTokenizer, StopWordFilter, TokenKind, TokenStream,
    utf8_to_utf16_len,
};

const A: TokenKind = TokenKind::Alphanum;
const N: TokenKind = TokenKind::Num;
const I: TokenKind = TokenKind::Ideographic;
const HI: TokenKind = TokenKind::Hiragana;
const KA: TokenKind = TokenKind::Katakana;
const HA: TokenKind = TokenKind::Hangul;
const E: TokenKind = TokenKind::Emoji;
const SA: TokenKind = TokenKind::SoutheastAsian;

/// Curated multilingual golden cases: `(input, &[(expected_text, expected_kind), ...])`.
///
/// Exact UTF-16 `start_utf16`/`end_utf16`, `pos_inc == 1`, `pos_len == 1`, and parity between
/// `StandardTokenStream` and `Analyzer::from_tokenizer(StandardTokenizer::new())` are verified
/// for every case.
const CURATED_GOLDEN: &[(&str, &[(&str, TokenKind)])] = &[
    // --- Empty, whitespace & punctuation ---
    ("", &[]),
    (" ", &[]),
    ("   \t\r\n\u{000B}\u{000C}  ", &[]),
    (".", &[]),
    ("...", &[]),
    ("?!;:,\"'()[]{}<>", &[]),
    ("---///\\\\\\", &[]),
    ("___", &[]),
    ("\u{200D}\u{200D}", &[]),
    ("\u{0300}\u{0301}", &[]),
    // --- English prose, contractions, possessives, quotes & delimiters ---
    (
        "David has 5000 bones",
        &[("David", A), ("has", A), ("5000", N), ("bones", A)],
    ),
    (
        "C embedded developers wanted",
        &[("C", A), ("embedded", A), ("developers", A), ("wanted", A)],
    ),
    (
        "foo bar FOO BAR",
        &[("foo", A), ("bar", A), ("FOO", A), ("BAR", A)],
    ),
    (
        "foo      bar .  FOO <> BAR",
        &[("foo", A), ("bar", A), ("FOO", A), ("BAR", A)],
    ),
    ("\"QUOTED\" word", &[("QUOTED", A), ("word", A)]),
    ("O'Reilly", &[("O'Reilly", A)]),
    ("you're", &[("you're", A)]),
    ("she's", &[("she's", A)]),
    ("Jim's", &[("Jim's", A)]),
    ("don't", &[("don't", A)]),
    ("O'Reilly's", &[("O'Reilly's", A)]),
    (
        "it’s smart-quoted",
        &[("it’s", A), ("smart", A), ("quoted", A)],
    ),
    ("rock'n'roll", &[("rock'n'roll", A)]),
    (
        "can't stop won't stop",
        &[("can't", A), ("stop", A), ("won't", A), ("stop", A)],
    ),
    ("I'm ready.", &[("I'm", A), ("ready", A)]),
    ("'leading'", &[("leading", A)]),
    ("trailing'", &[("trailing", A)]),
    (
        "some-dashed-phrase",
        &[("some", A), ("dashed", A), ("phrase", A)],
    ),
    ("dogs,chase,cats", &[("dogs", A), ("chase", A), ("cats", A)]),
    ("ac/dc", &[("ac", A), ("dc", A)]),
    (
        "alpha+beta=gamma",
        &[("alpha", A), ("beta", A), ("gamma", A)],
    ),
    ("foo@bar", &[("foo", A), ("bar", A)]),
    (
        "a&b|c^d~e",
        &[("a", A), ("b", A), ("c", A), ("d", A), ("e", A)],
    ),
    ("hello\r\nworld", &[("hello", A), ("world", A)]),
    (
        "one\u{00A0}two\u{2003}three",
        &[("one", A), ("two", A), ("three", A)],
    ),
    ("mo\u{0364}chte", &[("mo\u{0364}chte", A)]),
    (
        "café résumé naïve",
        &[("café", A), ("résumé", A), ("naïve", A)],
    ),
    ("e\u{0301}clair", &[("e\u{0301}clair", A)]),
    ("co\u{00AD}operate", &[("co\u{00AD}operate", A)]),
    ("word\u{200B}split", &[("word", A), ("split", A)]),
    // --- MidLetter / MidNum / MidNumLet / ExtendNumLet ---
    ("A:B", &[("A:B", A)]),
    ("A::B", &[("A", A), ("B", A)]),
    ("A.B", &[("A.B", A)]),
    ("A..B", &[("A", A), ("B", A)]),
    ("1.2", &[("1.2", N)]),
    ("1..2", &[("1", N), ("2", N)]),
    ("1,2", &[("1,2", N)]),
    ("1,,2", &[("1", N), ("2", N)]),
    ("A.:B", &[("A", A), ("B", A)]),
    ("A:.B", &[("A", A), ("B", A)]),
    ("1,.2", &[("1", N), ("2", N)]),
    ("1.,2", &[("1", N), ("2", N)]),
    ("A:B_A:B", &[("A:B_A:B", A)]),
    ("A:B_A::B", &[("A:B_A", A), ("B", A)]),
    ("1.2_1.2", &[("1.2_1.2", N)]),
    ("A.B_A.B", &[("A.B_A.B", A)]),
    ("1.2_1..2", &[("1.2_1", N), ("2", N)]),
    ("A.B_A..B", &[("A.B_A", A), ("B", A)]),
    ("1,2_1,2", &[("1,2_1,2", N)]),
    ("1,2_1,,2", &[("1,2_1", N), ("2", N)]),
    ("C_A.:B", &[("C_A", A), ("B", A)]),
    ("C_A:.B", &[("C_A", A), ("B", A)]),
    ("3_1,.2", &[("3_1", N), ("2", N)]),
    ("3_1.,2", &[("3_1", N), ("2", N)]),
    ("U.S.A.", &[("U.S.A", A)]),
    ("e.g.", &[("e.g", A)]),
    ("i.e.", &[("i.e", A)]),
    ("Ph.D.", &[("Ph.D", A)]),
    ("foo_bar_baz", &[("foo_bar_baz", A)]),
    ("_leading", &[("_leading", A)]),
    ("trailing_", &[("trailing_", A)]),
    ("__both__", &[("__both__", A)]),
    ("_123_", &[("_123_", N)]),
    ("a_1_b", &[("a_1_b", A)]),
    ("1_a", &[("1_a", A)]),
    ("a_1", &[("a_1", A)]),
    ("A__B", &[("A__B", A)]),
    ("1__2", &[("1__2", N)]),
    ("a\u{FF3F}b", &[("a\u{FF3F}b", A)]),
    // --- Numbers, decimals, versions, IPs, alphanumerics ---
    ("0", &[("0", N)]),
    ("42", &[("42", N)]),
    ("21.35", &[("21.35", N)]),
    ("1,000,000.99", &[("1,000,000.99", N)]),
    ("3.10.1", &[("3.10.1", N)]),
    ("10.6.0", &[("10.6.0", N)]),
    ("216.239.63.104", &[("216.239.63.104", N)]),
    ("192.168.0.1:9200", &[("192.168.0.1", N), ("9200", N)]),
    ("127.0.0.1", &[("127.0.0.1", N)]),
    ("2026-12-18", &[("2026", N), ("12", N), ("18", N)]),
    ("12:34:56", &[("12", N), ("34", N), ("56", N)]),
    ("1;2", &[("1;2", N)]),
    ("3'456", &[("3'456", N)]),
    ("B2B", &[("B2B", A)]),
    ("2B", &[("2B", A)]),
    ("R2D2 C3PO", &[("R2D2", A), ("C3PO", A)]),
    ("v1.100.1", &[("v1.100.1", A)]),
    ("utf8", &[("utf8", A)]),
    ("UTF-16", &[("UTF", A), ("16", N)]),
    ("1e10", &[("1e10", A)]),
    ("3.14e-2", &[("3.14e", A), ("2", N)]),
    ("0xDEADBEEF", &[("0xDEADBEEF", A)]),
    ("100%", &[("100", N)]),
    ("$99.95", &[("99.95", N)]),
    ("€1,234.50", &[("1,234.50", N)]),
    ("１２３４ Ｔｅｓｔｓ", &[("１２３４", N), ("Ｔｅｓｔｓ", A)]),
    ("١٢٣٤٥", &[("١٢٣٤٥", N)]),
    ("۲۵ ۱۳۷۹", &[("۲۵", N), ("۱۳۷۹", N)]),
    ("๑๒๓๔", &[("๑๒๓๔", N)]),
    ("200টিরও", &[("200টিরও", A)]),
    // --- URLs, emails, paths & identifiers ---
    (
        "https://opensearch.org/docs/latest/index.html",
        &[
            ("https", A),
            ("opensearch.org", A),
            ("docs", A),
            ("latest", A),
            ("index.html", A),
        ],
    ),
    (
        "http://localhost:9200/_search?q=test&size=10",
        &[
            ("http", A),
            ("localhost", A),
            ("9200", N),
            ("_search", A),
            ("q", A),
            ("test", A),
            ("size", A),
            ("10", N),
        ],
    ),
    (
        "user.name+tag@example.com",
        &[("user.name", A), ("tag", A), ("example.com", A)],
    ),
    ("dev@quorix.io", &[("dev", A), ("quorix.io", A)]),
    (
        "crates/quorix-analysis/src/standard_tokenizer.rs",
        &[
            ("crates", A),
            ("quorix", A),
            ("analysis", A),
            ("src", A),
            ("standard_tokenizer.rs", A),
        ],
    ),
    (
        "std::collections::HashMap",
        &[("std", A), ("collections", A), ("HashMap", A)],
    ),
    ("quorix_common_v2", &[("quorix_common_v2", A)]),
    ("a.b.c:d.e.f", &[("a.b.c:d.e.f", A)]),
    ("example.com:8080", &[("example.com", A), ("8080", N)]),
    (
        "foo?bar=baz#anchor",
        &[("foo", A), ("bar", A), ("baz", A), ("anchor", A)],
    ),
    // --- Turkish ---
    ("İstanbul", &[("İstanbul", A)]),
    ("ılgaz", &[("ılgaz", A)]),
    ("şğöüç", &[("şğöüç", A)]),
    ("ŞĞÖÜÇİI", &[("ŞĞÖÜÇİI", A)]),
    ("Türkiye'nin", &[("Türkiye'nin", A)]),
    ("İstanbul'un", &[("İstanbul'un", A)]),
    ("Ankara’dan", &[("Ankara’dan", A)]),
    ("2026'da", &[("2026", N), ("da", A)]),
    (
        "Iğdır İzmir Özgürlük",
        &[("Iğdır", A), ("İzmir", A), ("Özgürlük", A)],
    ),
    (
        "İstanbul'da hava çok güzel, sıcaklık 23,5°C.",
        &[
            ("İstanbul'da", A),
            ("hava", A),
            ("çok", A),
            ("güzel", A),
            ("sıcaklık", A),
            ("23,5", N),
            ("C", A),
        ],
    ),
    (
        "Türkçe karakterler: çÇ ğĞ ıI İi öÖ şŞ üÜ",
        &[
            ("Türkçe", A),
            ("karakterler", A),
            ("çÇ", A),
            ("ğĞ", A),
            ("ıI", A),
            ("İi", A),
            ("öÖ", A),
            ("şŞ", A),
            ("üÜ", A),
        ],
    ),
    ("İ\u{0307}stanbul", &[("İ\u{0307}stanbul", A)]),
    (
        "AŞ'ye bağlı şirketler",
        &[("AŞ'ye", A), ("bağlı", A), ("şirketler", A)],
    ),
    ("T.C. İstanbul", &[("T.C", A), ("İstanbul", A)]),
    (
        "işçi-işveren ilişkisi",
        &[("işçi", A), ("işveren", A), ("ilişkisi", A)],
    ),
    // --- Arabic, Persian & Aramaic ---
    (
        "الفيلم الوثائقي الأول عن ويكيبيديا يسمى \"الحقيقة بالأرقام: قصة ويكيبيديا\" (بالإنجليزية: Truth in Numbers: The Wikipedia Story)، سيتم إطلاقه في 2008.",
        &[
            ("الفيلم", A),
            ("الوثائقي", A),
            ("الأول", A),
            ("عن", A),
            ("ويكيبيديا", A),
            ("يسمى", A),
            ("الحقيقة", A),
            ("بالأرقام", A),
            ("قصة", A),
            ("ويكيبيديا", A),
            ("بالإنجليزية", A),
            ("Truth", A),
            ("in", A),
            ("Numbers", A),
            ("The", A),
            ("Wikipedia", A),
            ("Story", A),
            ("سيتم", A),
            ("إطلاقه", A),
            ("في", A),
            ("2008", N),
        ],
    ),
    ("مَرْحَبًا بِالْعَالَمِ", &[("مَرْحَبًا", A), ("بِالْعَالَمِ", A)]),
    ("السعر ١٢٬٣٤٥٫٦٧", &[("السعر", A), ("١٢٬٣٤٥٫٦٧", N)]),
    (
        "ویکی پدیای انگلیسی در تاریخ ۲۵ دی ۱۳۷۹ به صورت مکملی برای دانشنامهٔ تخصصی نوپدیا نوشته شد.",
        &[
            ("ویکی", A),
            ("پدیای", A),
            ("انگلیسی", A),
            ("در", A),
            ("تاریخ", A),
            ("۲۵", N),
            ("دی", A),
            ("۱۳۷۹", N),
            ("به", A),
            ("صورت", A),
            ("مکملی", A),
            ("برای", A),
            ("دانشنامهٔ", A),
            ("تخصصی", A),
            ("نوپدیا", A),
            ("نوشته", A),
            ("شد", A),
        ],
    ),
    (
        "ܘܝܩܝܦܕܝܐ (ܐܢܓܠܝܐ: Wikipedia)",
        &[("ܘܝܩܝܦܕܝܐ", A), ("ܐܢܓܠܝܐ", A), ("Wikipedia", A)],
    ),
    // --- Hebrew (WB7a/WB7b/WB7c) ---
    ("שלום עולם", &[("שלום", A), ("עולם", A)]),
    ("ג'", &[("ג'", A)]),
    ("א'ב", &[("א'ב", A)]),
    ("ת\"א", &[("ת\"א", A)]),
    ("ת\"", &[("ת", A)]),
    ("צה\"ל 2026", &[("צה\"ל", A), ("2026", N)]),
    ("\"שלום\"", &[("שלום", A)]),
    ("א\"a", &[("א", A), ("a", A)]),
    ("a\"א", &[("a", A), ("א", A)]),
    ("שָׁלוֹם", &[("שָׁלוֹם", A)]),
    // --- CJK: Chinese Han, Japanese Han/Hiragana/Katakana, Korean Hangul ---
    (
        "我是中国人。 １２３４ Ｔｅｓｔｓ ",
        &[
            ("我", I),
            ("是", I),
            ("中", I),
            ("国", I),
            ("人", I),
            ("１２３４", N),
            ("Ｔｅｓｔｓ", A),
        ],
    ),
    ("東京タワー", &[("東", I), ("京", I), ("タワー", KA)]),
    (
        "日本語ひらがなカタカナ",
        &[
            ("日", I),
            ("本", I),
            ("語", I),
            ("ひ", HI),
            ("ら", HI),
            ("が", HI),
            ("な", HI),
            ("カタカナ", KA),
        ],
    ),
    (
        "仮名遣い カタカナ",
        &[
            ("仮", I),
            ("名", I),
            ("遣", I),
            ("い", HI),
            ("カタカナ", KA),
        ],
    ),
    (
        "𩬅艱鍟䇹愯瀛",
        &[
            ("𩬅", I),
            ("艱", I),
            ("鍟", I),
            ("䇹", I),
            ("愯", I),
            ("瀛", I),
        ],
    ),
    ("さ\u{3099}", &[("さ\u{3099}", HI)]),
    ("サ\u{3099}", &[("サ\u{3099}", KA)]),
    ("壹\u{3099}", &[("壹\u{3099}", I)]),
    ("아\u{3099}", &[("아\u{3099}", HA)]),
    ("カタカナ_abc", &[("カタカナ_abc", A)]),
    ("カタカナabc", &[("カタカナ", KA), ("abc", A)]),
    ("カタカナ_123", &[("カタカナ_123", A)]),
    ("カタカナ_カタカナ", &[("カタカナ_カタカナ", A)]),
    ("カタカナ123", &[("カタカナ", KA), ("123", N)]),
    ("ーカタカナ", &[("ーカタカナ", KA)]),
    ("한국어", &[("한국어", HA)]),
    (
        "안녕하세요 한글입니다",
        &[("안녕하세요", HA), ("한글입니다", HA)],
    ),
    ("훈민정음", &[("훈민정음", HA)]),
    ("한국어123", &[("한국어123", A)]),
    ("한국어_123", &[("한국어_123", A)]),
    ("한국어_영어", &[("한국어_영어", A)]),
    ("한국어_", &[("한국어_", A)]),
    (
        "東京2026年",
        &[("東", I), ("京", I), ("2026", N), ("年", I)],
    ),
    (
        "こんにちは、世界！",
        &[
            ("こ", HI),
            ("ん", HI),
            ("に", HI),
            ("ち", HI),
            ("は", HI),
            ("世", I),
            ("界", I),
        ],
    ),
    // --- Southeast Asian (<SOUTHEAST_ASIAN>) ---
    (
        "การที่ได้ต้องแสดงว่างานดี. แล้วเธอจะไปไหน? ๑๒๓๔",
        &[
            ("การที่ได้ต้องแสดงว่างานดี", SA),
            ("แล้วเธอจะไปไหน", SA),
            ("๑๒๓๔", N),
        ],
    ),
    (
        "ສາທາລະນະລັດ ປະຊາທິປະໄຕ ປະຊາຊົນລາວ",
        &[("ສາທາລະນະລັດ", SA), ("ປະຊາທິປະໄຕ", SA), ("ປະຊາຊົນລາວ", SA)],
    ),
    ("မြန်မာစာ", &[("မြန်မာစာ", SA)]),
    ("ភាសាខ្មែរ", &[("ភាសាខ្មែរ", SA)]),
    ("สวัสดีครับ", &[("สวัสดีครับ", SA)]),
    ("ไทย English", &[("ไทย", SA), ("English", A)]),
    // --- Other world scripts ---
    (
        "Վիքիպեդիայի 13 միլիոն հոդվածները (4,600`)",
        &[
            ("Վիքիպեդիայի", A),
            ("13", N),
            ("միլիոն", A),
            ("հոդվածները", A),
            ("4,600", N),
        ],
    ),
    ("ዊኪፔድያ የባለ", &[("ዊኪፔድያ", A), ("የባለ", A)]),
    (
        "Γράφεται σε συνεργασία wiki",
        &[("Γράφεται", A), ("σε", A), ("συνεργασία", A), ("wiki", A)],
    ),
    ("Привет мир 2026", &[("Привет", A), ("мир", A), ("2026", N)]),
    ("საქართველო თბილისი", &[("საქართველო", A), ("თბილისი", A)]),
    ("नमस्ते दुनिया", &[("नमस्ते", A), ("दुनिया", A)]),
    (
        "སྣོན་མཛོད་དང་ལས་",
        &[("སྣོན", A), ("མཛོད", A), ("དང", A), ("ལས", A)],
    ),
    ("উইকিপিডিয়া রয়েছে", &[("উইকিপিডিয়া", A), ("রয়েছে", A)]),
    // --- Emojis, ZWJ, modifiers, flags, keycaps, presentation selectors, tags ---
    ("🚀", &[("🚀", E)]),
    ("💩 💩💩", &[("💩", E), ("💩", E), ("💩", E)]),
    ("👨‍👩‍👧‍👦", &[("👨‍👩‍👧‍👦", E)]),
    ("👩‍❤️‍👩", &[("👩‍❤️‍👩", E)]),
    ("👨🏼‍⚕️", &[("👨🏼‍⚕️", E)]),
    ("👩‍💻", &[("👩‍💻", E)]),
    ("🇹🇷", &[("🇹🇷", E)]),
    ("🇺🇸🇺🇸", &[("🇺🇸", E), ("🇺🇸", E)]),
    ("🇹🇷🇺🇸🇯🇵", &[("🇹🇷", E), ("🇺🇸", E), ("🇯🇵", E)]),
    ("🇦🇧🇨", &[("🇦🇧", E)]),
    ("👍🏽", &[("👍🏽", E)]),
    ("👋🏿", &[("👋🏿", E)]),
    ("🏽", &[("🏽", E)]),
    ("#️⃣", &[("#️⃣", E)]),
    ("*️⃣", &[("*️⃣", E)]),
    ("3️⃣", &[("3️⃣", E)]),
    ("3\u{20E3}", &[("3\u{20E3}", E)]),
    ("#\u{FE0E}", &[]),
    ("3\u{FE0E}", &[("3\u{FE0E}", N)]),
    ("\u{2B55}\u{FE0E}", &[("\u{2B55}", E)]),
    (
        "\u{2B55}\u{FE0E}\u{200D}\u{2B55}\u{FE0E}",
        &[("\u{2B55}", E), ("\u{200D}\u{2B55}", E)],
    ),
    ("🏴󠁧󠁢󠁥󠁮󠁧󠁿", &[("🏴󠁧󠁢󠁥󠁮󠁧󠁿", E)]),
    ("poo💩poo", &[("poo", A), ("💩", E), ("poo", A)]),
    ("💩中國💩", &[("💩", E), ("中", I), ("國", I), ("💩", E)]),
    ("© ® ™", &[("©", E), ("®", E), ("™", E)]),
    ("©2026", &[("©", E), ("2026", N)]),
    (
        "Quorix™ v3.10.1",
        &[("Quorix", A), ("™", E), ("v3.10.1", A)],
    ),
    // --- Mixed multilingual stress strings ---
    (
        "Hello İstanbul! 東京タワー 🚀👨‍👩‍👧‍👦 한국어 🇹🇷 👍🏽 การงาน 2026.12",
        &[
            ("Hello", A),
            ("İstanbul", A),
            ("東", I),
            ("京", I),
            ("タワー", KA),
            ("🚀", E),
            ("👨‍👩‍👧‍👦", E),
            ("한국어", HA),
            ("🇹🇷", E),
            ("👍🏽", E),
            ("การงาน", SA),
            ("2026.12", N),
        ],
    ),
    (
        "search(\"Türkiye'nin\", \"日本語\") == 42;",
        &[
            ("search", A),
            ("Türkiye'nin", A),
            ("日", I),
            ("本", I),
            ("語", I),
            ("42", N),
        ],
    ),
    (
        "a\u{1F680}b\u{1F1F9}\u{1F1F7}c",
        &[("a", A), ("🚀", E), ("b", A), ("🇹🇷", E), ("c", A)],
    ),
    ("𐌀 12345678𐌀", &[("𐌀", A), ("12345678𐌀", A)]),
    (
        "©\u{FE0F} ®\u{FE0F} ™\u{FE0F}",
        &[("©\u{FE0F}", E), ("®\u{FE0F}", E), ("™\u{FE0F}", E)],
    ),
    (
        "〰 〰\u{FE0F} 〽 〽\u{FE0F}",
        &[("〰", E), ("〰\u{FE0F}", E), ("〽", E), ("〽\u{FE0F}", E)],
    ),
    ("foo_bar\u{200D}🚀", &[("foo_bar\u{200D}", A), ("🚀", E)]),
    ("_\u{200D}🚀", &[("\u{200D}🚀", E)]),
    ("א\"א'א", &[("א\"א", A), ("א", A)]),
    ("0.1.2.3.4", &[("0.1.2.3.4", N)]),
    ("a:b:c:d:e", &[("a:b:c:d:e", A)]),
    ("1,234,567", &[("1,234,567", N)]),
    ("a'b.c:d", &[("a'b.c:d", A)]),
    ("foo's_bar", &[("foo's_bar", A)]),
    ("1.2_a.b", &[("1.2_a.b", A)]),
    ("東京_abc", &[("東", I), ("京", I), ("_abc", A)]),
    ("ひ_abc", &[("ひ", HI), ("_abc", A)]),
    ("あいう", &[("あ", HI), ("い", HI), ("う", HI)]),
    ("アイウ", &[("アイウ", KA)]),
    ("가나다", &[("가나다", HA)]),
    (
        "中文テスト한국어",
        &[("中", I), ("文", I), ("テスト", KA), ("한국어", HA)],
    ),
    ("a\u{0308}b", &[("a\u{0308}b", A)]),
    ("1\u{0308}2", &[("1\u{0308}2", N)]),
    ("x\u{2060}y", &[("x\u{2060}y", A)]),
    ("x\u{FEFF}y", &[("x\u{FEFF}y", A)]),
];

// Official Unicode 12.1.0 WordBreakTest.txt representative subset (280 cases).
const UCD_WB_CASES: &[(&str, &[&str])] = &[
    ("\u{1}\u{1}", &[]),
    ("\u{1}\u{B}", &[]),
    ("\u{1}\u{308}:", &[]),
    ("\u{1}\u{308}0", &["0"]),
    ("\u{1}\"", &[]),
    ("\u{1} ", &[]),
    ("\u{1}\u{308}\u{200D}", &[]),
    ("\u{1}\u{308}a'", &["a"]),
    ("\u{1}1'", &["1"]),
    ("\u{D}\u{1}", &[]),
    ("\u{D}\u{308}\u{B}", &[]),
    ("\u{D}\u{308}:", &[]),
    ("\u{D}_", &[]),
    ("\u{D}\"", &[]),
    ("\u{D}\u{308} ", &[]),
    ("\u{D}\u{308}\u{200D}", &[]),
    ("\u{D}a'\u{2060}", &["a"]),
    ("\u{D}1'", &["1"]),
    ("\u{A}\u{308}\u{1}", &[]),
    ("\u{A}\u{308}\u{B}", &[]),
    ("\u{A},", &[]),
    ("\u{A}_", &[]),
    ("\u{A}\u{308}\"", &[]),
    ("\u{A}\u{308} ", &[]),
    ("\u{A}a\u{2060}", &["a\u{2060}"]),
    ("\u{A}a'\u{2060}", &["a"]),
    ("\u{A}\u{308}1'", &["1"]),
    ("\u{B}\u{308}\u{1}", &[]),
    ("\u{B}\u{3031}", &["\u{3031}"]),
    ("\u{B},", &[]),
    ("\u{B}\u{308}_", &[]),
    ("\u{B}\u{308}\"", &[]),
    ("\u{B}\u{AD}", &[]),
    ("\u{B}a\u{2060}", &["a\u{2060}"]),
    ("\u{B}\u{308}a'\u{2060}", &["a"]),
    ("\u{B}\u{308}1'", &["1"]),
    ("\u{3031}\u{D}", &["\u{3031}"]),
    ("\u{3031}\u{3031}", &["\u{3031}\u{3031}"]),
    ("\u{3031}\u{308},", &["\u{3031}\u{308}"]),
    ("\u{3031}\u{308}_", &["\u{3031}\u{308}_"]),
    ("\u{3031}'", &["\u{3031}"]),
    ("\u{3031}\u{AD}", &["\u{3031}\u{AD}"]),
    (
        "\u{3031}\u{308}a\u{2060}",
        &["\u{3031}\u{308}", "a\u{2060}"],
    ),
    ("\u{3031}\u{308}a'\u{2060}", &["\u{3031}\u{308}", "a"]),
    ("\u{3031}1,", &["\u{3031}", "1"]),
    ("A\u{D}", &["A"]),
    ("A\u{308}\u{3031}", &["A\u{308}", "\u{3031}"]),
    ("A\u{308},", &["A\u{308}"]),
    ("A\u{1F1E6}", &["A"]),
    ("A'", &["A"]),
    ("A\u{308}\u{AD}", &["A\u{308}\u{AD}"]),
    ("A\u{308}a\u{2060}", &["A\u{308}a\u{2060}"]),
    ("Aa,", &["Aa"]),
    ("A1,", &["A1"]),
    (":\u{308}\u{D}", &[]),
    (":\u{308}\u{3031}", &["\u{3031}"]),
    (":.", &[]),
    (":\u{1F1E6}", &[]),
    (":\u{308}'", &[]),
    (":\u{308}\u{AD}", &[]),
    (":a:", &["a"]),
    (":a,", &["a"]),
    (":\u{308}1,", &["1"]),
    (",\u{308}\u{D}", &[]),
    (",A", &["A"]),
    (",.", &[]),
    (",\u{308}\u{1F1E6}", &[]),
    (",\u{308}'", &[]),
    (",\u{300}", &[]),
    (",a:", &["a"]),
    (",\u{308}a,", &["a"]),
    (",\u{308}1,", &["1"]),
    (".\u{A}", &[]),
    (".A", &["A"]),
    (".\u{308}.", &[]),
    (".\u{308}\u{1F1E6}", &[]),
    (".\u{231A}", &["\u{231A}"]),
    (".\u{300}", &[]),
    (".\u{308}a:", &["a"]),
    (".\u{308}a,", &["a"]),
    (".1.\u{2060}", &["1"]),
    ("0\u{A}", &["0"]),
    ("0\u{308}A", &["0\u{308}A"]),
    ("0\u{308}.", &["0\u{308}"]),
    ("0\u{5D0}", &["0\u{5D0}"]),
    ("0\u{231A}", &["0", "\u{231A}"]),
    ("0\u{308}\u{300}", &["0\u{308}\u{300}"]),
    ("0\u{308}a:", &["0\u{308}a"]),
    ("01:", &["01"]),
    ("01.\u{2060}", &["01"]),
    ("_\u{308}\u{A}", &[]),
    ("_\u{308}A", &["_\u{308}A"]),
    ("_0", &["_0"]),
    ("_\u{5D0}", &["_\u{5D0}"]),
    ("_\u{308}\u{231A}", &["\u{231A}"]),
    ("_\u{308}\u{300}", &[]),
    ("_a'", &["_a"]),
    ("_1:", &["_1"]),
    ("_\u{308}1.\u{2060}", &["_\u{308}1"]),
    ("\u{1F1E6}\u{308}\u{A}", &[]),
    ("\u{1F1E6}:", &[]),
    ("\u{1F1E6}0", &["0"]),
    ("\u{1F1E6}\u{308}\u{5D0}", &["\u{5D0}"]),
    ("\u{1F1E6}\u{308}\u{231A}", &["\u{231A}"]),
    ("\u{1F1E6}\u{200D}", &[]),
    ("\u{1F1E6}a'", &["a"]),
    ("\u{1F1E6}\u{308}1:", &["1"]),
    ("\u{1F1E6}\u{308}1.\u{2060}", &["1"]),
    ("\u{5D0}\u{B}", &["\u{5D0}"]),
    ("\u{5D0}:", &["\u{5D0}"]),
    ("\u{5D0}\u{308}0", &["\u{5D0}\u{308}0"]),
    ("\u{5D0}\u{308}\u{5D0}", &["\u{5D0}\u{308}\u{5D0}"]),
    ("\u{5D0} ", &["\u{5D0}"]),
    ("\u{5D0}\u{200D}", &["\u{5D0}\u{200D}"]),
    ("\u{5D0}\u{308}a'", &["\u{5D0}\u{308}a"]),
    ("\u{5D0}\u{308}1:", &["\u{5D0}\u{308}1"]),
    ("\"\u{1}", &[]),
    ("\"\u{B}", &[]),
    ("\"\u{308}:", &[]),
    ("\"\u{308}0", &["0"]),
    ("\"\"", &[]),
    ("\" ", &[]),
    ("\"\u{308}\u{200D}", &[]),
    ("\"\u{308}a'", &["a"]),
    ("\"1'", &["1"]),
    ("'\u{1}", &[]),
    ("'\u{308}\u{B}", &[]),
    ("'\u{308}:", &[]),
    ("'_", &[]),
    ("'\"", &[]),
    ("'\u{308} ", &[]),
    ("'\u{308}\u{200D}", &[]),
    ("'a'\u{2060}", &["a"]),
    ("'1'", &["1"]),
    ("\u{231A}\u{308}\u{1}", &["\u{231A}\u{308}"]),
    ("\u{231A}\u{308}\u{B}", &["\u{231A}\u{308}"]),
    ("\u{231A},", &["\u{231A}"]),
    ("\u{231A}_", &["\u{231A}"]),
    ("\u{231A}\u{308}\"", &["\u{231A}\u{308}"]),
    ("\u{231A}\u{308} ", &["\u{231A}\u{308}"]),
    ("\u{231A}a\u{2060}", &["\u{231A}", "a\u{2060}"]),
    ("\u{231A}\u{308}a'\u{2060}", &["\u{231A}\u{308}", "a"]),
    ("\u{231A}\u{308}1'", &["\u{231A}\u{308}", "1"]),
    (" \u{D}", &[]),
    (" \u{3031}", &["\u{3031}"]),
    (" \u{308},", &[]),
    (" \u{308}_", &[]),
    (" '", &[]),
    (" \u{AD}", &[]),
    (" \u{308}a\u{2060}", &["a\u{2060}"]),
    (" \u{308}a'\u{2060}", &["a"]),
    (" 1,", &["1"]),
    ("\u{AD}\u{D}", &[]),
    ("\u{AD}\u{308}\u{3031}", &["\u{3031}"]),
    ("\u{AD}\u{308},", &[]),
    ("\u{AD}\u{1F1E6}", &[]),
    ("\u{AD}'", &[]),
    ("\u{AD}\u{308}\u{AD}", &[]),
    ("\u{AD}\u{308}a\u{2060}", &["a\u{2060}"]),
    ("\u{AD}a,", &["a"]),
    ("\u{AD}1,", &["1"]),
    ("\u{300}\u{308}\u{D}", &[]),
    ("\u{300}\u{308}\u{3031}", &["\u{3031}"]),
    ("\u{300}.", &[]),
    ("\u{300}\u{1F1E6}", &[]),
    ("\u{300}\u{308}'", &[]),
    ("\u{300}\u{308}\u{AD}", &[]),
    ("\u{300}a:", &["a"]),
    ("\u{300}a,", &["a"]),
    ("\u{300}\u{308}1,", &["1"]),
    ("\u{200D}\u{308}\u{D}", &[]),
    ("\u{200D}A", &["A"]),
    ("\u{200D}.", &[]),
    ("\u{200D}\u{308}\u{1F1E6}", &[]),
    ("\u{200D}\u{308}'", &[]),
    ("\u{200D}\u{300}", &[]),
    ("\u{200D}a:", &["a"]),
    ("\u{200D}\u{308}a,", &["a"]),
    ("\u{200D}\u{308}1,", &["1"]),
    ("a\u{2060}\u{A}", &["a\u{2060}"]),
    ("a\u{2060}A", &["a\u{2060}A"]),
    ("a\u{2060}\u{308}.", &["a\u{2060}\u{308}"]),
    ("a\u{2060}\u{308}\u{1F1E6}", &["a\u{2060}\u{308}"]),
    ("a\u{2060}\u{231A}", &["a\u{2060}", "\u{231A}"]),
    ("a\u{2060}\u{300}", &["a\u{2060}\u{300}"]),
    ("a\u{2060}\u{308}a:", &["a\u{2060}\u{308}a"]),
    ("a\u{2060}\u{308}a,", &["a\u{2060}\u{308}a"]),
    ("a\u{2060}1.\u{2060}", &["a\u{2060}1"]),
    ("a:\u{A}", &["a"]),
    ("a:\u{308}A", &["a:\u{308}A"]),
    ("a:\u{308}.", &["a"]),
    ("a:\u{5D0}", &["a:\u{5D0}"]),
    ("a:\u{231A}", &["a", "\u{231A}"]),
    ("a:\u{308}\u{300}", &["a"]),
    ("a:\u{308}a:", &["a:\u{308}a"]),
    ("a:1:", &["a", "1"]),
    ("a:1.\u{2060}", &["a", "1"]),
    ("a'\u{308}\u{A}", &["a"]),
    ("a'\u{308}A", &["a'\u{308}A"]),
    ("a'0", &["a", "0"]),
    ("a'\u{5D0}", &["a'\u{5D0}"]),
    ("a'\u{308}\u{231A}", &["a", "\u{231A}"]),
    ("a'\u{308}\u{300}", &["a"]),
    ("a'a'", &["a'a"]),
    ("a'1:", &["a", "1"]),
    ("a'\u{308}1.\u{2060}", &["a", "1"]),
    ("a'\u{2060}\u{308}\u{A}", &["a"]),
    ("a'\u{2060}:", &["a"]),
    ("a'\u{2060}0", &["a", "0"]),
    ("a'\u{2060}\u{308}\u{5D0}", &["a'\u{2060}\u{308}\u{5D0}"]),
    ("a'\u{2060}\u{308}\u{231A}", &["a", "\u{231A}"]),
    ("a'\u{2060}\u{200D}", &["a"]),
    ("a'\u{2060}a'", &["a'\u{2060}a"]),
    ("a'\u{2060}\u{308}1:", &["a", "1"]),
    ("a'\u{2060}\u{308}1.\u{2060}", &["a", "1"]),
    ("a,\u{B}", &["a"]),
    ("a,:", &["a"]),
    ("a,\u{308}0", &["a", "0"]),
    ("a,\u{308}\u{5D0}", &["a", "\u{5D0}"]),
    ("a, ", &["a"]),
    ("a,\u{200D}", &["a"]),
    ("a,\u{308}a'", &["a", "a"]),
    ("a,\u{308}1:", &["a", "1"]),
    ("1:\u{1}", &["1"]),
    ("1:\u{B}", &["1"]),
    ("1:\u{308}:", &["1"]),
    ("1:\u{308}0", &["1", "0"]),
    ("1:\"", &["1"]),
    ("1: ", &["1"]),
    ("1:\u{308}\u{200D}", &["1"]),
    ("1:\u{308}a'", &["1", "a"]),
    ("1:1'", &["1", "1"]),
    ("1'\u{1}", &["1"]),
    ("1'\u{308}\u{B}", &["1"]),
    ("1'\u{308}:", &["1"]),
    ("1'_", &["1"]),
    ("1'\"", &["1"]),
    ("1'\u{308} ", &["1"]),
    ("1'\u{308}\u{200D}", &["1"]),
    ("1'a'\u{2060}", &["1", "a"]),
    ("1'1'", &["1'1"]),
    ("1,\u{308}\u{1}", &["1"]),
    ("1,\u{308}\u{B}", &["1"]),
    ("1,,", &["1"]),
    ("1,_", &["1"]),
    ("1,\u{308}\"", &["1"]),
    ("1,\u{308} ", &["1"]),
    ("1,a\u{2060}", &["1", "a\u{2060}"]),
    ("1,a'\u{2060}", &["1", "a"]),
    ("1,\u{308}1'", &["1,\u{308}1"]),
    ("1.\u{2060}\u{308}\u{1}", &["1"]),
    ("1.\u{2060}\u{3031}", &["1", "\u{3031}"]),
    ("1.\u{2060},", &["1"]),
    ("1.\u{2060}\u{308}_", &["1"]),
    ("1.\u{2060}\u{308}\"", &["1"]),
    ("1.\u{2060}\u{AD}", &["1"]),
    ("1.\u{2060}a\u{2060}", &["1", "a\u{2060}"]),
    ("1.\u{2060}\u{308}a'\u{2060}", &["1", "a"]),
    ("1.\u{2060}\u{308}1'", &["1.\u{2060}\u{308}1"]),
    (" \u{200D}\u{646}", &["\u{646}"]),
    ("\u{5D0}\"\u{5D0}", &["\u{5D0}\"\u{5D0}"]),
    ("\u{1F1E6}\u{1F1E7}\u{1F1E8}b", &["\u{1F1E6}\u{1F1E7}", "b"]),
    (
        "\u{1F6D1}\u{200D}\u{1F6D1}",
        &["\u{1F6D1}\u{200D}\u{1F6D1}"],
    ),
    ("\u{1F6D1}\u{1F6D1}", &["\u{1F6D1}", "\u{1F6D1}"]),
    ("1::a", &["1", "a"]),
    ("1_1:.a", &["1_1", "a"]),
    ("1_1:,a", &["1_1", "a"]),
    ("1_a.:a", &["1_a", "a"]),
    ("1_a..a", &["1_a", "a"]),
    ("1,:1", &["1", "1"]),
    ("1,.1", &["1", "1"]),
    ("1_1,,1", &["1_1", "1"]),
    ("a_1::1", &["a_1", "1"]),
    ("a_a:.1", &["a_a", "1"]),
    ("a_a:,1", &["a_a", "1"]),
    ("a.:a", &["a", "a"]),
    ("a..a", &["a", "a"]),
    ("a_1.,a", &["a_1", "a"]),
    ("a_1,:a", &["a_1", "a"]),
    ("a_a,.a", &["a_a", "a"]),
];

// Official Unicode 12.1.0 emoji-test.txt representative subset (80 cases).
const UCD_EMOJI_CASES: &[&str] = &[
    "\u{1F600}",
    "\u{1F922}",
    "\u{1F47A}",
    "\u{1F441}\u{FE0F}\u{200D}\u{1F5E8}\u{FE0F}",
    "\u{1F90F}\u{1F3FE}",
    "\u{1F446}\u{1F3FF}",
    "\u{1F91C}",
    "\u{1F933}",
    "\u{1F444}",
    "\u{1F468}\u{1F3FB}\u{200D}\u{1F9B0}",
    "\u{1F9D1}\u{1F3FD}\u{200D}\u{1F9B1}",
    "\u{1F9D3}",
    "\u{1F64E}\u{1F3FC}",
    "\u{1F645}\u{1F3FC}\u{200D}\u{2640}\u{FE0F}",
    "\u{1F481}\u{1F3FD}\u{200D}\u{2642}\u{FE0F}",
    "\u{1F9CF}\u{1F3FD}",
    "\u{1F647}\u{1F3FC}\u{200D}\u{2640}",
    "\u{1F937}\u{1F3FD}\u{200D}\u{2642}",
    "\u{1F469}\u{1F3FE}\u{200D}\u{2695}",
    "\u{1F468}\u{200D}\u{2696}\u{FE0F}",
    "\u{1F468}\u{1F3FC}\u{200D}\u{1F373}",
    "\u{1F9D1}\u{1F3FE}\u{200D}\u{1F4BC}",
    "\u{1F9D1}\u{1F3FB}\u{200D}\u{1F3A4}",
    "\u{1F468}\u{1F3FB}\u{200D}\u{2708}",
    "\u{1F468}\u{1F3FF}\u{200D}\u{1F692}",
    "\u{1F575}\u{1F3FC}\u{200D}\u{2642}\u{FE0F}",
    "\u{1F482}\u{1F3FF}\u{200D}\u{2640}",
    "\u{1F473}\u{200D}\u{2642}",
    "\u{1F930}\u{1F3FD}",
    "\u{1F9B8}\u{1F3FC}\u{200D}\u{2640}",
    "\u{1F9D9}\u{1F3FE}\u{200D}\u{2642}\u{FE0F}",
    "\u{1F9DB}\u{1F3FE}",
    "\u{1F9DC}\u{1F3FD}\u{200D}\u{2640}\u{FE0F}",
    "\u{1F486}\u{1F3FF}",
    "\u{1F487}\u{1F3FD}\u{200D}\u{2640}",
    "\u{1F9CD}\u{1F3FE}\u{200D}\u{2642}",
    "\u{1F9D1}\u{1F3FF}\u{200D}\u{1F9AF}",
    "\u{1F3C3}\u{1F3FC}",
    "\u{1F46F}\u{200D}\u{2640}\u{FE0F}",
    "\u{1F9D7}\u{200D}\u{2640}\u{FE0F}",
    "\u{1F3CC}\u{200D}\u{2640}",
    "\u{1F6A3}\u{1F3FB}\u{200D}\u{2642}",
    "\u{1F3CA}\u{1F3FF}\u{200D}\u{2640}",
    "\u{1F3CB}\u{1F3FC}\u{200D}\u{2642}",
    "\u{1F6B5}",
    "\u{1F938}\u{1F3FB}\u{200D}\u{2640}\u{FE0F}",
    "\u{1F93E}\u{1F3FF}",
    "\u{1F939}\u{1F3FD}\u{200D}\u{2640}",
    "\u{1F9D1}\u{1F3FB}\u{200D}\u{1F91D}\u{200D}\u{1F9D1}\u{1F3FE}",
    "\u{1F469}\u{1F3FB}\u{200D}\u{1F91D}\u{200D}\u{1F468}\u{1F3FC}",
    "\u{1F48F}",
    "\u{1F9B1}",
    "\u{1F43F}\u{FE0F}",
    "\u{1F41B}",
    "\u{1F95D}",
    "\u{1F359}",
    "\u{1F9CA}",
    "\u{1F3E8}",
    "\u{1F68E}",
    "\u{1F6E9}\u{FE0F}",
    "\u{1F566}",
    "\u{2602}\u{FE0F}",
    "\u{1F3C8}",
    "\u{1F5BC}\u{FE0F}",
    "\u{1F48E}",
    "\u{1F4BE}",
    "\u{1F4B1}",
    "\u{1F587}",
    "\u{1F9EA}",
    "\u{26A0}",
    "\u{269B}\u{FE0F}",
    "\u{1F53D}",
    "\u{2734}\u{FE0F}",
    "\u{1F170}",
    "\u{26AB}",
    "\u{1F1E6}\u{1F1F6}",
    "\u{1F1E9}\u{1F1EC}",
    "\u{1F1EE}\u{1F1F3}",
    "\u{1F1F2}\u{1F1FB}",
    "\u{1F1F8}\u{1F1F3}",
];

fn verify_utf16_offsets(input: &str, tokens: &[quorix_analysis::OwnedToken]) {
    let mut byte_cursor = 0usize;
    for tok in tokens {
        let rel = input[byte_cursor..]
            .find(&tok.text)
            .unwrap_or_else(|| panic!("token {:?} not found in {:?}", tok.text, input));
        let byte_start = byte_cursor + rel;
        let byte_end = byte_start + tok.text.len();
        let expected_start = utf8_to_utf16_len(&input[..byte_start]);
        let expected_end = utf8_to_utf16_len(&input[..byte_end]);
        assert_eq!(
            (tok.start_utf16, tok.end_utf16),
            (expected_start, expected_end),
            "UTF-16 offset mismatch for {:?} in {:?}",
            tok.text,
            input
        );
        byte_cursor = byte_end;
    }
}

#[test]
fn multilingual_golden_suite_550_plus_cases() {
    let total_cases = CURATED_GOLDEN.len() + UCD_WB_CASES.len() + UCD_EMOJI_CASES.len();
    assert!(
        total_cases >= 550,
        "expected >= 550 golden test cases, got {total_cases}"
    );

    let tokenizer = StandardTokenizer::new();
    let analyzer = Analyzer::from_tokenizer(tokenizer);
    let mut scratch = AnalysisScratch::new();

    for &(input, expected) in CURATED_GOLDEN {
        let stream_tokens = tokenizer.stream(input).collect_owned();
        let pipe_tokens = analyzer.pipeline(input, &mut scratch).collect_owned();
        assert_eq!(
            stream_tokens, pipe_tokens,
            "stream vs pipeline mismatch for {input:?}"
        );
        assert_eq!(
            stream_tokens.len(),
            expected.len(),
            "token count mismatch for {input:?}: got {stream_tokens:?}"
        );
        for (tok, &(exp_text, exp_kind)) in stream_tokens.iter().zip(expected) {
            assert_eq!(tok.text, exp_text, "text mismatch for {input:?}");
            assert_eq!(
                tok.kind, exp_kind,
                "kind mismatch for {exp_text:?} in {input:?}"
            );
            assert_eq!(
                tok.pos_inc, 1,
                "pos_inc mismatch for {exp_text:?} in {input:?}"
            );
            assert_eq!(
                tok.pos_len, 1,
                "pos_len mismatch for {exp_text:?} in {input:?}"
            );
        }
        verify_utf16_offsets(input, &stream_tokens);
    }

    for &(input, expected) in UCD_WB_CASES {
        let stream_tokens = tokenizer.stream(input).collect_owned();
        let pipe_tokens = analyzer.pipeline(input, &mut scratch).collect_owned();
        assert_eq!(
            stream_tokens, pipe_tokens,
            "UCD WB pipeline mismatch for {input:?}"
        );
        let texts: Vec<&str> = stream_tokens.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, expected, "UCD WB mismatch for {input:?}");
        for tok in &stream_tokens {
            assert_eq!(tok.pos_inc, 1);
            assert_eq!(tok.pos_len, 1);
        }
        verify_utf16_offsets(input, &stream_tokens);
    }

    for &input in UCD_EMOJI_CASES {
        let stream_tokens = tokenizer.stream(input).collect_owned();
        let pipe_tokens = analyzer.pipeline(input, &mut scratch).collect_owned();
        assert_eq!(
            stream_tokens, pipe_tokens,
            "UCD emoji pipeline mismatch for {input:?}"
        );
        assert_eq!(
            stream_tokens.len(),
            1,
            "expected 1 emoji token for {input:?}"
        );
        assert_eq!(stream_tokens[0].text, input);
        assert_eq!(stream_tokens[0].kind, TokenKind::Emoji);
        assert_eq!(stream_tokens[0].start_utf16, 0);
        assert_eq!(stream_tokens[0].end_utf16, utf8_to_utf16_len(input));
        assert_eq!(stream_tokens[0].pos_inc, 1);
        assert_eq!(stream_tokens[0].pos_len, 1);
    }
}

#[test]
fn max_token_length_default_custom_and_astral_utf16_boundaries() {
    // Default 255: exact boundary kept, 256 split into 255 + 1 chunks.
    let exact = "b".repeat(DEFAULT_MAX_TOKEN_LENGTH);
    let over = "c".repeat(DEFAULT_MAX_TOKEN_LENGTH + 1);
    let input = format!("x {exact} {over} y");
    let default_tok = StandardTokenizer::new();
    let tokens = default_tok.stream(&input).collect_owned();
    assert_eq!(tokens.len(), 5);
    assert_eq!(tokens[0].text, "x");
    assert_eq!(tokens[1].text, exact);
    assert_eq!(tokens[2].text, "c".repeat(DEFAULT_MAX_TOKEN_LENGTH));
    assert_eq!(tokens[2].pos_inc, 1);
    assert_eq!(tokens[3].text, "c");
    assert_eq!(tokens[3].pos_inc, 1);
    assert_eq!(tokens[4].text, "y");
    verify_utf16_offsets(&input, &tokens);

    // Astral emoji length counts in UTF-16 code units: full emoji is 11 UTF-16 units.
    let tok11 = StandardTokenizer::with_max_token_length(11);
    let t11 = tok11.stream("ok 👨‍👩‍👧‍👦 end").collect_owned();
    assert_eq!(t11.len(), 3);
    assert_eq!(t11[1].text, "👨‍👩‍👧‍👦");
    assert_eq!(t11[1].kind, TokenKind::Emoji);
    assert_eq!((t11[1].start_utf16, t11[1].end_utf16), (3, 14));

    // Oversized tokens are chunked at max_token_length UTF-16 code units.
    let tok5 = StandardTokenizer::with_max_token_length(5);
    let mut s5 = tok5.stream("oversized1 oversized2 alpha middlelong beta omega1 omega2");
    let t5 = s5.collect_owned();
    let summary: Vec<(&str, u32)> = t5.iter().map(|t| (t.text.as_str(), t.pos_inc)).collect();
    assert_eq!(
        summary,
        vec![
            ("overs", 1),
            ("ized1", 1),
            ("overs", 1),
            ("ized2", 1),
            ("alpha", 1),
            ("middl", 1),
            ("elong", 1),
            ("beta", 1),
            ("omega", 1),
            ("1", 1),
            ("omega", 1),
            ("2", 1),
        ]
    );
    assert_eq!(s5.trailing_skipped_positions(), 0);
}

#[test]
fn standard_tokenizer_in_analyzer_pipeline_with_char_and_token_filters() {
    let analyzer = Analyzer::builder(StandardTokenizer::with_max_token_length(8))
        .char_filter(CharReplaceFilter::new("<b>", ""))
        .char_filter(CharReplaceFilter::new("</b>", ""))
        .token_filter(LowercaseTokenFilter::new())
        .token_filter(StopWordFilter::new(["the", "and"]))
        .build();
    let mut scratch = AnalysisScratch::new();

    // "oversized" (9 UTF-16 units) is chunked into "oversize" + "d",
    // "The" and "and" are dropped by StopWordFilter and fold into next pos_inc.
    let mut pipe = analyzer.pipeline("<b>The</b> oversized and Quorix 🚀 東京", &mut scratch);
    let tokens = pipe.collect_owned();
    let summary: Vec<(&str, u32, TokenKind)> = tokens
        .iter()
        .map(|t| (t.text.as_str(), t.pos_inc, t.kind))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("oversize", 2, TokenKind::Alphanum),
            ("d", 1, TokenKind::Alphanum),
            ("quorix", 2, TokenKind::Alphanum),
            ("🚀", 1, TokenKind::Emoji),
            ("東", 1, TokenKind::Ideographic),
            ("京", 1, TokenKind::Ideographic),
        ]
    );
    assert_eq!((tokens[0].start_utf16, tokens[0].end_utf16), (11, 19));
    assert_eq!((tokens[1].start_utf16, tokens[1].end_utf16), (19, 20));
    assert_eq!((tokens[2].start_utf16, tokens[2].end_utf16), (25, 31));
    assert_eq!((tokens[3].start_utf16, tokens[3].end_utf16), (32, 34));
    assert_eq!((tokens[4].start_utf16, tokens[4].end_utf16), (35, 36));
    assert_eq!((tokens[5].start_utf16, tokens[5].end_utf16), (36, 37));

    // Reuse via reset().
    pipe.reset("<b>OK</b> 123");
    let reset_tokens = pipe.collect_owned();
    assert_eq!(reset_tokens.len(), 2);
    assert_eq!(reset_tokens[0].text, "ok");
    assert_eq!(reset_tokens[0].kind, TokenKind::Alphanum);
    assert_eq!(reset_tokens[1].text, "123");
    assert_eq!(reset_tokens[1].kind, TokenKind::Num);
    assert_eq!(
        (reset_tokens[1].start_utf16, reset_tokens[1].end_utf16),
        (10, 13)
    );
}
