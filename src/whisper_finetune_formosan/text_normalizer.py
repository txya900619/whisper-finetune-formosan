import re

# Every punctuation/symbol character that actually occurs in the `text` column of
# formospeech/ntu_formosan_corpus, formospeech/ilrdf_dicts, formospeech/klokah and
# formospeech/ithuan_formosan (checked against a full scan of all 42 dialects) is one of
# these six ASCII sentence-punctuation marks. Deliberately NOT included: U+2303 (⌃), which
# also occurs in the data but is a meaningful orthographic marker, not punctuation -
# stripping it (as transformers' BasicTextNormalizer would, since its category is Unicode
# Symbol) silently splits a word in two (e.g. "mimi⌃mi" -> "mimi mi").
_PUNCT_RE = re.compile(r"[.,!?;:]")


def normalize_formosan_text(text: str) -> str:
    """Lowercase and strip known sentence punctuation for WER/CER comparison.

    Unlike transformers' BasicTextNormalizer - which strips every Unicode
    punctuation/symbol/mark character - this only touches the fixed, known-safe set of
    punctuation above, so it can't accidentally eat a meaningful symbol that happens to
    fall into some Unicode punctuation/symbol category.
    """
    text = _PUNCT_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()
