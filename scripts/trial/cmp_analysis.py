"""Compare built-in analyzers, tokenizers, filters, stemmers, stopsets, and char filters via /_analyze."""

from __future__ import annotations

from typing import Any

from common import Pair, SuiteResult, run_standalone

SAMPLE_TEXT = (
    "The Quick-Brown foxes' jumped over 2 lazy dogs, didn't they? "
    "İstanbul'da IŞIK ılık çok güzel; e-mail: john.doe@example.com "
    "http://ex.com/a_b?c=1 Wi-Fi XML2PDF 3.14 naïve café"
)

LANGS = (
    "arabic armenian basque bengali brazilian bulgarian catalan cjk czech danish dutch english "
    "estonian finnish french galician german greek hindi hungarian indonesian irish italian "
    "latvian lithuanian norwegian persian portuguese romanian russian sorani spanish swedish "
    "turkish thai"
).split()

LANG_TEXTS = {
    "arabic": "الطلاب يدرسون في المدارس الكبيرة",
    "armenian": "աշակերտները սովորում են դպրոցներում",
    "basque": "ikasleak eskoletan ikasten ari dira",
    "bengali": "ছাত্ররা বিদ্যালয়ে পড়াশোনা করছে",
    "brazilian": "os estudantes estudam nas escolas brasileiras",
    "bulgarian": "учениците учат в училищата",
    "catalan": "els estudiants de l'escola estudien",
    "cjk": "東京都の学校 한국어 학교 ＡＢＣ ｶﾀｶﾅ",
    "czech": "studenti studují ve velkých školách",
    "danish": "eleverne læser i skolerne",
    "dutch": "de leerlingen studeren op de grote scholen",
    "english": "The students' studies were running happily",
    "estonian": "õpilased õpivad koolides",
    "finnish": "opiskelijat opiskelevat suurissa kouluissa",
    "french": "l'élève étudie dans les grandes écoles jusqu'ici",
    "galician": "os estudantes estudan nas escolas",
    "german": "die Schüler lernen in den größten Häusern",
    "greek": "Οι μαθητές μελετούν στα μεγάλα σχολεία",
    "hindi": "छात्र बड़े विद्यालयों में पढ़ते हैं",
    "hungarian": "a diákok a nagy iskolákban tanulnak",
    "indonesian": "para pelajar mempelajari pelajaran di sekolah",
    "irish": "tá na daltaí ag staidéar sna scoileanna",
    "italian": "gli studenti dell'università studiano nelle scuole",
    "latvian": "skolēni mācās lielajās skolās",
    "lithuanian": "mokiniai mokosi didelėse mokyklose",
    "norwegian": "elevene leser i de store skolene",
    "persian": "دانش‌آموزان در مدرسه‌های بزرگ می‌خوانند",
    "portuguese": "os estudantes estudam nas escolas portuguesas",
    "romanian": "elevii învață în școlile mari",
    "russian": "ученики учатся в больших школах",
    "sorani": "خوێندکارەکان لە قوتابخانەکان دەخوێنن",
    "spanish": "los estudiantes estudian en las escuelas grandes",
    "swedish": "eleverna läser i de stora skolorna",
    "turkish": "Öğrenciler İstanbul'daki büyük okullarda çalışıyorlar",
    "thai": "นักเรียนเรียนในโรงเรียนใหญ่",
}

FILTERS = (
    "apostrophe arabic_normalization asciifolding bengali_normalization cjk_bigram cjk_width classic "
    "common_grams decimal_digit delimited_payload dictionary_decompounder edge_ngram elision fingerprint "
    "flatten_graph german_normalization hindi_normalization indic_normalization keep keep_types "
    "keyword_marker keyword_repeat kstem length limit lowercase min_hash multiplexer ngram "
    "pattern_capture pattern_replace persian_normalization porter_stem predicate_token_filter "
    "remove_duplicates reverse scandinavian_folding scandinavian_normalization serbian_normalization "
    "shingle snowball sorani_normalization stemmer stemmer_override stop synonym synonym_graph trim "
    "truncate unique uppercase word_delimiter word_delimiter_graph brazilian_stem czech_stem "
    "dutch_stem french_stem german_stem russian_stem arabic_stem"
).split()

STEMMERS = (
    "arabic armenian basque bengali brazilian bulgarian catalan czech danish dutch dutch_kp english "
    "light_english lovins minimal_english porter2 possessive_english estonian finnish light_finnish "
    "french light_french minimal_french galician minimal_galician german german2 light_german "
    "minimal_german greek hindi hungarian light_hungarian indonesian light_indonesian irish italian "
    "light_italian latvian lithuanian norwegian light_norwegian minimal_norwegian light_nynorsk "
    "minimal_nynorsk portuguese light_portuguese minimal_portuguese portuguese_rslp romanian russian "
    "light_russian sorani spanish light_spanish spanish_plural swedish light_swedish turkish kstem "
    "porter nope"
).split()

SNOWBALL = (
    "Armenian Basque Catalan Danish Dutch English Estonian Finnish French German German2 Hungarian "
    "Irish Italian Kp Lithuanian Lovins Norwegian Porter Portuguese Romanian Russian Spanish Swedish "
    "Turkish Nope"
).split()

FILTER_CONFIGS: dict[str, dict[str, Any]] = {
    "stop list": {"type": "stop", "stopwords": ["quick", "the"], "ignore_case": True},
    "stop lang": {"type": "stop", "stopwords": "_turkish_"},
    "stop none": {"type": "stop", "stopwords": "_none_"},
    "stop trailing": {"type": "stop", "stopwords": ["fast"], "remove_trailing": False},
    "shingle": {"type": "shingle", "min_shingle_size": 2, "max_shingle_size": 3, "output_unigrams": False, "filler_token": "*"},
    "shingle sep": {"type": "shingle", "token_separator": "+", "output_unigrams_if_no_shingles": True},
    "shingle big": {"type": "shingle", "max_shingle_size": 9},
    "wdg": {"type": "word_delimiter_graph", "catenate_all": True, "preserve_original": True},
    "wdg2": {"type": "word_delimiter_graph", "catenate_words": True, "catenate_numbers": True, "generate_word_parts": False, "split_on_case_change": False, "stem_english_possessive": False},
    "wd": {"type": "word_delimiter", "split_on_numerics": False, "type_table": ["- => ALPHA"], "protected_words": ["Wi-Fi"]},
    "syn": {"type": "synonym", "synonyms": ["quick,fast", "lazy dogs => sleepy hounds", "fox => animal"]},
    "syn graph": {"type": "synonym_graph", "synonyms": ["over, on top of", "lazy dogs, sleepy hounds"]},
    "syn noexp": {"type": "synonym", "expand": False, "synonyms": ["quick,fast"]},
    "syn wn": {"type": "synonym", "format": "wordnet", "synonyms": ["s(100000001,1,'lazy',v,1,0).", "s(100000001,2,'idle',v,1,0)."]},
    "syn bad": {"type": "synonym", "synonyms": ["a => b => c"]},
    "len": {"type": "length", "min": 3, "max": 5},
    "limit": {"type": "limit", "max_token_count": 3, "consume_all_tokens": True},
    "edge": {"type": "edge_ngram", "min_gram": 2, "max_gram": 3, "preserve_original": True, "side": "back"},
    "ngram": {"type": "ngram", "min_gram": 2, "max_gram": 3, "preserve_original": True},
    "keep": {"type": "keep", "keep_words": ["quick", "dogs"], "keep_words_case": True},
    "keep types": {"type": "keep_types", "types": ["<NUM>"]},
    "keep types ex": {"type": "keep_types", "types": ["<NUM>"], "mode": "exclude"},
    "marker": {"type": "keyword_marker", "keywords": ["foxes"], "ignore_case": True},
    "marker pattern": {"type": "keyword_marker", "keywords_pattern": "j.*"},
    "override": {"type": "stemmer_override", "rules": ["foxes => wolf"]},
    "capture": {"type": "pattern_capture", "patterns": ["([a-z]+)", "(\\d+)"], "preserve_original": False},
    "replace": {"type": "pattern_replace", "pattern": "(o)(.)", "replacement": "$2$1", "all": False},
    "trunc": {"type": "truncate", "length": 3},
    "unique pos": {"type": "unique", "only_on_same_position": True},
    "multi": {"type": "multiplexer", "filters": ["lowercase", "lowercase, porter_stem", "uppercase"], "preserve_original": False},
    "cond": {"type": "condition", "filter": ["uppercase"], "script": {"source": "token.getTerm().length() < 5"}},
    "pred": {"type": "predicate_token_filter", "script": {"source": "token.type == '<NUM>' || token.position % 2 == 0"}},
    "ascii": {"type": "asciifolding", "preserve_original": True},
    "elision": {"type": "elision", "articles": ["didn"], "articles_case": True},
    "common": {"type": "common_grams", "common_words": ["the", "over"], "query_mode": True, "ignore_case": True},
    "payload": {"type": "delimited_payload", "delimiter": ".", "encoding": "identity"},
    "decomp": {"type": "dictionary_decompounder", "word_list": ["mail", "bull", "fox"], "min_subword_size": 3},
    "hyphen": {"type": "hyphenation_decompounder", "hyphenation_patterns_path": "x"},
    "fp": {"type": "fingerprint", "max_output_size": 20, "separator": "+"},
    "minhash": {"type": "min_hash", "hash_count": 1, "bucket_count": 4, "hash_set_size": 1},
    "lower tr": {"type": "lowercase", "language": "turkish"},
    "lower gr": {"type": "lowercase", "language": "greek"},
    "lower ir": {"type": "lowercase", "language": "irish"},
    "lower bad": {"type": "lowercase", "language": "x"},
    "cjk": {"type": "cjk_bigram", "output_unigrams": True, "ignored_scripts": ["han"]},
    "unknown": {"type": "nope"},
    "unknown opt": {"type": "length", "foo": 1},
    "string num": {"type": "length", "min": "3"},
    "bad num": {"type": "length", "min": "x"},
}

TOKENIZER_CONFIGS: dict[str, dict[str, Any]] = {
    "ngram": {"type": "ngram", "min_gram": 2, "max_gram": 3, "token_chars": ["letter", "digit"]},
    "ngram custom": {"type": "ngram", "min_gram": 2, "max_gram": 2, "token_chars": ["custom"], "custom_token_chars": "+-"},
    "ngram big": {"type": "ngram", "min_gram": 1, "max_gram": 5},
    "ngram bad": {"type": "ngram", "min_gram": 3, "max_gram": 2},
    "edge": {"type": "edge_ngram", "min_gram": 1, "max_gram": 4, "token_chars": ["letter"]},
    "path": {"type": "path_hierarchy", "delimiter": "/", "replacement": "-", "skip": 1},
    "path rev": {"type": "path_hierarchy", "delimiter": ".", "reverse": True},
    "pattern": {"type": "pattern", "pattern": "(\\w+)", "group": 1},
    "pattern flags": {"type": "pattern", "pattern": "[AEIOU]", "flags": "CASE_INSENSITIVE"},
    "std len": {"type": "standard", "max_token_length": 4},
    "ws len": {"type": "whitespace", "max_token_length": 4},
    "cg": {"type": "char_group", "tokenize_on_chars": ["whitespace", "-", "punctuation", "\n"]},
    "sp": {"type": "simple_pattern", "pattern": "[0-9]{1,2}"},
    "sps": {"type": "simple_pattern_split", "pattern": "[ ,]"},
    "kw": {"type": "keyword", "buffer_size": 5},
    "unknown": {"type": "nope"},
    "bad": {"type": "pattern", "pattern": "("},
}

CHAR_FILTERS: dict[str, Any] = {
    "html": "html_strip",
    "html esc": {"type": "html_strip", "escaped_tags": ["b"]},
    "mapping": {"type": "mapping", "mappings": [":) => _happy_", "ph => f", "\\u0020 => _"]},
    "mapping bad": {"type": "mapping", "mappings": ["a"]},
    "mapping dup": {"type": "mapping", "mappings": ["a => b", "a => c"]},
    "mapping empty": {"type": "mapping", "mappings": ["a => "]},
    "replace": {"type": "pattern_replace", "pattern": "(\\d+)-(?=\\d)", "replacement": "$1_"},
    "replace flags": {"type": "pattern_replace", "pattern": "B", "replacement": "x", "flags": "CASE_INSENSITIVE"},
    "unknown": "nope",
}

CHAR_TEXT = "<p>I&apos;m so <b>happy</b>&nbsp;:) <br/>phone 123-456-789 &lt;x&gt; &#39; <!-- c --> <script>x</script></p>"


def run(quorix_url: str, opensearch_url: str, only: str | None = None) -> SuiteResult:
    pair = Pair(quorix_url, opensearch_url, name="analysis", only=only)

    def analyze(name: str, body: dict[str, Any], text: Any = SAMPLE_TEXT) -> None:
        pair(name, "POST", "/_analyze", {"text": text, **body})

    for analyzer in "standard simple whitespace stop keyword pattern fingerprint".split():
        analyze(f"analyzer {analyzer}", {"analyzer": analyzer})
        analyze(f"analyzer empty {analyzer}", {"analyzer": analyzer}, "")
        analyze(f"analyzer list {analyzer}", {"analyzer": analyzer}, ["a b", "c D"])

    for lang in LANGS:
        analyze(f"lang {lang}", {"analyzer": lang}, LANG_TEXTS[lang])
        analyze(f"lang mixed {lang}", {"analyzer": lang})

    for tok in (
        "standard letter lowercase whitespace uax_url_email classic thai ngram edge_ngram keyword "
        "pattern simple_pattern simple_pattern_split char_group path_hierarchy"
    ).split():
        analyze(f"tokenizer {tok}", {"tokenizer": tok}, LANG_TEXTS["thai"] if tok == "thai" else SAMPLE_TEXT)

    for name, cfg in TOKENIZER_CONFIGS.items():
        text = "/usr/local/bin a-b+c 2024 foo.bar.baz" if name.startswith("path") else SAMPLE_TEXT
        analyze(f"tokenizer cfg {name}", {"tokenizer": cfg}, text)

    for flt in FILTERS:
        analyze(f"filter {flt}", {"tokenizer": "standard", "filter": [flt]})
        analyze(f"filter ws {flt}", {"tokenizer": "whitespace", "filter": ["lowercase", flt]})

    for name, cfg in FILTER_CONFIGS.items():
        analyze(f"cfg {name}", {"tokenizer": "standard", "filter": [cfg]}, "東京都 한국어 abc" if name == "cjk" else SAMPLE_TEXT)
        analyze(f"cfg lower {name}", {"tokenizer": "whitespace", "filter": ["lowercase", cfg]})

    for stemmer in STEMMERS:
        base_lang = next((l for l in LANGS if l in stemmer), {"dutch_kp": "dutch"}.get(stemmer, "norwegian" if "nynorsk" in stemmer else "english"))
        analyze(f"stemmer {stemmer}", {"tokenizer": "standard", "filter": ["lowercase", {"type": "stemmer", "language": stemmer}]}, f"{LANG_TEXTS[base_lang]} {LANG_TEXTS['english']}")

    for stemmer in SNOWBALL:
        text = LANG_TEXTS.get(stemmer.lower(), LANG_TEXTS["german" if stemmer == "German2" else "dutch" if stemmer == "Kp" else "english"])
        analyze(f"snowball {stemmer}", {"tokenizer": "standard", "filter": ["lowercase", {"type": "snowball", "language": stemmer}]}, text)

    for lang in LANGS:
        analyze(f"stopset {lang}", {"tokenizer": "standard", "filter": ["lowercase", {"type": "stop", "stopwords": f"_{lang}_"}]}, LANG_TEXTS[lang])

    for name, cfg in CHAR_FILTERS.items():
        analyze(f"char {name}", {"tokenizer": "standard", "char_filter": [cfg]}, CHAR_TEXT)
        analyze(f"char kw {name}", {"tokenizer": "keyword", "char_filter": [cfg]}, CHAR_TEXT)

    req_cases: dict[str, dict[str, Any]] = {
        "explain": {"analyzer": "standard", "explain": True},
        "explain chain": {"tokenizer": "standard", "filter": ["lowercase", "snowball"], "char_filter": ["html_strip"], "explain": True},
        "explain attrs": {"tokenizer": "standard", "filter": ["snowball"], "explain": True, "attributes": ["keyword"]},
        "both": {"analyzer": "standard", "tokenizer": "standard"},
        "filter only": {"filter": ["lowercase"]},
        "unknown analyzer": {"analyzer": "nope"},
        "unknown tokenizer": {"tokenizer": "nope"},
        "unknown filter": {"tokenizer": "standard", "filter": ["nope"]},
        "unknown key": {"foo": 1},
        "field": {"field": "x"},
        "normalizer": {"normalizer": "lowercase"},
        "custom": {"filter": ["lowercase", "asciifolding"]},
        "analyzer cfg": {"analyzer": {"type": "stop", "stopwords": ["a"]}},
    }
    for name, body in req_cases.items():
        analyze(f"req {name}", body, "The Naïve foxes")

    pair("req no text", "POST", "/_analyze", {"analyzer": "standard"})
    pair("req null", "POST", "/_analyze", {"analyzer": "standard", "text": None})
    pair("req number", "POST", "/_analyze", {"analyzer": "standard", "text": 5})
    pair("req none", "POST", "/_analyze")
    return pair.result


if __name__ == "__main__":
    run_standalone("analysis", run)
